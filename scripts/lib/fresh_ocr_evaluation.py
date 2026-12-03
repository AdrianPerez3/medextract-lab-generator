"""Run pinned OCR on sanitized, digest-bound image pages."""

from collections import Counter
import csv
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import platform
import re
import sys
from time import perf_counter

from ..audit_evaluation_artifacts import _object
from ..extract_ocr_rows import read_tsv
from .dataset_output import file_sha256, staged_output
from .ocr_rows import UNIT, _same_line, _words, predict_page


_FRAME = ("schema_version", "report_id", "view_id", "page", "image_sha256", "image_size")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IMAGE_FORMATS = ("PNG", "JPEG", "TIFF")
_PADDLE_NATIVE = "paddle-ppocrv5-cpu-v1"
_PADDLE_ASSEMBLED = "paddle-ppocrv5-cpu-line-assembly-v1"
_TESSERACT_NATIVE = "tesseract-native-v1"
_TESSERACT_STATUS = "tesseract-native-status-v1"


def _regular(path):
    if not path.is_file():
        raise ValueError(f"Expected a regular input file: {path.name}")
    return path


def _owned_image(root, relative):
    image = _regular((root / relative).resolve(strict=True))
    ancestry = Path(*image.parts[:len(root.parts)])
    if not ancestry.samefile(root):
        raise ValueError("Image path leaves the input manifest directory")
    return image


def _load_inputs(path, data):
    pages, keys = [], set()
    root = path.resolve(strict=True).parent
    for number, line in enumerate(BytesIO(data), 1):
        row = _object(line)
        if row.keys() != {*_FRAME, "image_path"}:
            raise ValueError(f"Input-only manifest line {number} has unexpected or missing fields")
        frame = {field: row[field] for field in _FRAME}
        report, view, page = frame["report_id"], frame["view_id"], frame["page"]
        size, digest = frame["image_size"], frame["image_sha256"]
        if (type(frame["schema_version"]) is not int or frame["schema_version"] != 3
                or not all(isinstance(x, str) and x.strip() for x in (report, view))
                or type(page) is not int or page < 1 or not isinstance(digest, str) or not _SHA256.fullmatch(digest)
                or not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or x < 1 for x in size)):
            raise ValueError(f"Invalid image frame at input-only manifest line {number}")
        key = report, view, page
        if key in keys:
            raise ValueError(f"Duplicate input page: {key}")
        keys.add(key)
        name = row["image_path"]
        if (not isinstance(name, str) or not name or "\\" in name or ":" in name
                or PurePosixPath(name).is_absolute() or any(part in ("", ".", "..") for part in name.split("/"))):
            raise ValueError(f"Invalid relative image path on line {number}")
        _owned_image(root, name)
        pages.append((frame, name))
    if not pages:
        raise ValueError("The input-only manifest requires at least one page")
    return root, pages


def _check_image(path, frame):
    from PIL import Image

    data = _regular(path).read_bytes()
    if sha256(data).hexdigest() != frame["image_sha256"]:
        raise ValueError(f"Image SHA-256 differs for {frame['report_id']} page {frame['page']}")
    try:
        with Image.open(BytesIO(data), formats=_IMAGE_FORMATS) as image:
            if getattr(image, "n_frames", 1) != 1 or list(image.size) != frame["image_size"]:
                raise ValueError("Image is multipage or differs from its declared dimensions")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("Normalize image orientation before creating the input manifest")
            image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a decodable native PNG, JPEG or TIFF page") from exc
    return data


def _word_at(words, point):
    occurrences = {word for word in words if [word.x, word.y] == point}
    return occurrences.pop() if len(occurrences) == 1 else None


def project_words(frame, tokens, status_lexicon=None):
    """Adapt legacy point pairs using only their underlying OCR word evidence.

    With a status lexicon, the printed status-only rows that the point pairs drop follow as accepted candidates
    carrying a `status` code. Without one, the output is the legacy projection.
    """
    width, height = frame["image_size"]
    predicted, review = predict_page(tokens, width, height, page=frame["page"])
    words = _words(tokens)
    items, decisions = [], []
    for kind, entries in (("accepted", predicted), ("review", review)):
        for entry in entries:
            name, value = entry["test_point"], entry["value_point"]
            fields = {"value": entry["value_text"]}
            anchors = {"test_name": name, "value": value}
            label, result = _word_at(words, name), _word_at(words, value)
            if label is not None and result is not None:
                name_words = sorted({word for word in words if _same_line(word, label)
                                     and label.left <= word.left < word.right <= result.left + 1},
                                    key=lambda word: (word.left, word.right, word.text))
                if name_words:
                    fields["test_name"] = " ".join(word.text for word in name_words)
                units = {word for word in words if _same_line(word, result)
                         and word.left >= result.right and UNIT.fullmatch(word.text)}
                if len(units) == 1:
                    unit = units.pop()
                    fields["unit"], anchors["unit"] = unit.text, [unit.x, unit.y]
            pid = f"ocr-{len(items) + 1:06d}"
            items.append({"prediction_id": pid, "fields": fields, "anchors": anchors})
            decision = {"status": kind, "candidate_ids": [pid], "image_sha256": frame["image_sha256"],
                        "reason": entry.get("reason", "legacy_point_pair")}
            if kind == "accepted":
                decision["selected_id"] = pid
            decisions.append(decision)
    if status_lexicon is not None:
        from .status_rows import status_candidates

        for candidate in status_candidates(tokens, predicted + review, status_lexicon, width=width, height=height):
            pid = f"ocr-{len(items) + 1:06d}"
            items.append({"prediction_id": pid, **candidate})
            decisions.append({"status": "accepted", "candidate_ids": [pid], "image_sha256": frame["image_sha256"],
                              "reason": "status_literal", "selected_id": pid})
    return {**frame, "engine_status": "completed", "predictions": items, "decisions": decisions}


def parse_tsv_page(frame, raw, status_lexicon=None):
    """Project a saved native one-page TSV using the fresh parser contract."""
    words, width, height = read_tsv(StringIO(raw.decode("utf-8-sig")))
    if [width, height] != frame["image_size"]:
        raise ValueError("TSV page size differs from the declared native image")
    if status_lexicon is None:
        return project_words(frame, words)
    return project_words(frame, words, status_lexicon)


def _adapter(config, directory):
    kind = config.get("adapter_id")
    if kind == _TESSERACT_NATIVE:
        from .tesseract_evaluation import TesseractAdapter

        return TesseractAdapter.from_config(config, directory), "tsv"
    if kind == _TESSERACT_STATUS:
        from .status_rows import read_lexicon
        from .tesseract_evaluation import TesseractAdapter

        read_lexicon(config.get("status_lexicon"))
        pinned = {key: value for key, value in config.items() if key != "status_lexicon"}
        return TesseractAdapter.from_config({**pinned, "adapter_id": _TESSERACT_NATIVE}, directory), "tsv"
    if kind in (_PADDLE_NATIVE, _PADDLE_ASSEMBLED):
        from .paddle_evaluation import PaddleAdapter

        return PaddleAdapter.from_config({**config, "adapter_id": _PADDLE_NATIVE}, directory), "json"
    raise ValueError("Unknown OCR adapter_id")


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n").encode("utf-8")


def _max_rss():
    try:
        import resource
    except ImportError:
        return None
    # getrusage uses bytes on macOS and KiB on Linux. Return per-process maxima
    # separately; these quantities cannot establish concurrent total memory.
    multiplier = 1 if sys.platform == "darwin" else 1024
    return {name: resource.getrusage(which).ru_maxrss * multiplier
            for name, which in (("driver", resource.RUSAGE_SELF), ("children", resource.RUSAGE_CHILDREN))}


def _code_hashes(extension, assembly, status=False):
    scripts = Path(__file__).resolve().parents[1]
    names = ["run_ocr_evaluation.py", "extract_ocr_rows.py", "lib/fresh_ocr_evaluation.py", "lib/ocr_rows.py",
             "audit_evaluation_artifacts.py", "lib/dataset_output.py",
             "lib/tesseract_evaluation.py" if extension == "tsv" else "lib/paddle_evaluation.py"]
    if assembly is not None:
        names.append("lib/paddle_line_assembly.py")
    if status:
        names.append("lib/status_rows.py")
    return {name: file_sha256(scripts / name) for name in names}


def run_fresh(manifest: Path, adapter_config: Path, output: Path) -> dict:
    """Publish one decision record for every audited input-only image page."""
    begin = perf_counter()
    manifest_data = _regular(manifest).read_bytes()
    config_data = _regular(adapter_config).read_bytes()
    input_root, pages = _load_inputs(manifest, manifest_data)
    config = _object(config_data)
    retain = config.pop("retain_raw", False)
    if type(retain) is not bool:
        raise ValueError("retain_raw must be boolean")
    adapter, extension = _adapter(config, adapter_config.resolve().parent)
    assembly = lexicon = None
    if config["adapter_id"] == _PADDLE_ASSEMBLED:
        from .paddle_line_assembly import ASSEMBLY_REVISION, assemble_paddle_words

        assembly = assemble_paddle_words
    elif config["adapter_id"] == _TESSERACT_STATUS:
        from .status_rows import STATUS_REVISION, read_lexicon

        lexicon = config.get("status_lexicon")
        read_lexicon(lexicon)
    code_hashes = _code_hashes(extension, assembly, lexicon is not None)
    startup_seconds = perf_counter() - begin
    counts = Counter()
    errors, timings, alignment, status_pages = [], [], [], []
    with staged_output(output) as stage:
        if retain:
            (stage / "raw").mkdir()
        predictions = stage / "predictions.jsonl"
        with predictions.open("xb") as stream:
            for number, (frame, image) in enumerate(pages, 1):
                started = perf_counter()
                image_bytes = _check_image(_owned_image(input_root, image), frame)
                decoded = perf_counter()
                raw = None
                engine_seconds = None
                try:
                    recognized = adapter.recognize(image_bytes)
                    engine_seconds = perf_counter() - decoded
                    if extension == "tsv":
                        raw = recognized
                        record = parse_tsv_page(frame, raw, lexicon)
                        if lexicon is not None:
                            status_pages.append({"ordinal": number, "status_candidates": sum(
                                "status" in item for item in record["predictions"])})
                    else:
                        raw, tokens = recognized
                        if assembly is not None:
                            native = _object(raw)
                            if native.get("native_size") != frame["image_size"]:
                                raise ValueError("Paddle result differs from the declared native image")
                            tokens, diagnostics = assembly(native)
                        record = project_words(frame, tokens)
                        if assembly is not None:
                            alignment.append({"ordinal": number, **diagnostics})
                except (TimeoutError, RuntimeError, ValueError, csv.Error) as exc:
                    status = "timeout" if isinstance(exc, TimeoutError) else "failed"
                    errors.append({"report_id": frame["report_id"], "view_id": frame["view_id"], "page": frame["page"],
                                   "status": status, "reason": str(exc)[:500]})
                    record = {**frame, "engine_status": status, "predictions": [], "decisions": []}
                counts[record["engine_status"]] += 1
                if retain and record["engine_status"] == "completed":
                    (stage / "raw" / f"{number:06d}.{extension}").write_bytes(raw)
                stream.write(_json_bytes(record))
                timings.append({"ordinal": number, "decode_seconds": decoded - started,
                                "engine_seconds": engine_seconds, "page_seconds": perf_counter() - started})
        adapter.verify_assets()
        inputs = {"manifest": sha256(manifest_data).hexdigest(), "adapter_config": sha256(config_data).hexdigest()}
        if (file_sha256(_regular(manifest)) != inputs["manifest"]
                or file_sha256(_regular(adapter_config)) != inputs["adapter_config"]):
            raise ValueError("Manifest or adapter configuration changed during inference")
        for frame, path in pages:
            if file_sha256(_owned_image(input_root, path)) != frame["image_sha256"]:
                raise ValueError("Source image changed during inference")
        if _code_hashes(extension, assembly, lexicon is not None) != code_hashes:
            raise ValueError("Adapter source changed during inference")
        hashes = {file.relative_to(stage).as_posix(): file_sha256(file)
                  for file in sorted(stage.rglob("*")) if file.is_file()}
        receipt = {
            "run_receipt_schema_version": 1, "mode": "fresh", "adapter_id": config["adapter_id"],
            "adapter": adapter.provenance, "projection": "legacy-point-pairs-with-ocr-words-v1",
            "input_sha256": inputs, "source_sha256": code_hashes,
            "output_sha256": hashes, "runtime": {"python": platform.python_version(),
                                                 "platform": platform.platform(), "machine": platform.machine(),
                                                 "processor": platform.processor(), "pillow": version("Pillow")},
            "coverage": {"expected_pages": len(pages), "emitted_pages": sum(counts.values()),
                         "engine_status": dict(counts), "retried_pages": 0, "failures": errors},
            "workers": 1, "startup_seconds": startup_seconds, "page_timings": timings,
            "elapsed_seconds": perf_counter() - begin, "peak_rss_bytes": _max_rss(),
        }
        if assembly is not None:
            receipt["word_assembly"] = {"revision": ASSEMBLY_REVISION, "pages": alignment}
        if lexicon is not None:
            receipt["status_rows"] = {"revision": STATUS_REVISION, "lexicon": lexicon,
                                      "lexicon_sha256": sha256(_json_bytes(lexicon)).hexdigest(), "pages": status_pages}
        (stage / "run_receipt.json").write_bytes(_json_bytes(receipt))
    return receipt
