"""Package the frozen v3 PDF split into portable ms-swift training streams."""

from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

from ..audit_evaluation_artifacts import _object
from .dataset_integrity import _dataset_entry, check_training_messages
from .dataset_output import file_sha256, staged_output
from .evaluation_source import PdfSplitSource, checked_labels, output_destination
from .evaluation_splits import PARTITIONS, assignment_bytes, build_splits, canonical_bytes
from .observations import Absent, parse_observation_v3
from .pdf_dataset_v3 import ABSENT_REPEAT_SCENARIO
from .training_answer import project_v3_training_answer


_STREAMS = ("sft", "dpo", "grpo")
_DPI = 144
_NEGATIVE_REVISION = "glucose-preview-visible-ocr-errors-v1"
_SYSTEM = "Transcribe los resultados de laboratorio del documento sintético. Devuelve solo JSON."
_FIELDS = "test_name, value, unit, reference_range, flag, panel"
_INSTRUCTION = (
    "Lee todas las páginas en orden. Devuelve un objeto con results y los campos {fields} "
    "por fila. Conserva los comparadores, separadores decimales y ceros finales."
)
_DECIMAL = re.compile(r"-?[0-9]+[.,][0-9]+")
_OPPOSITE = {"≤": "≥", "<": ">", "≥": "≤", ">": "<"}


def _split_file(path):
    if not path.is_file():
        raise ValueError(f"Expected a regular split file: {path.name}")
    return path


def _read_split(pdf, assignment_path):
    assignment_data = _split_file(assignment_path).read_bytes()
    assignment = _object(assignment_data)
    receipt_path = assignment_path.with_name("split_receipt.json")
    receipt_data = _split_file(receipt_path).read_bytes()
    receipt = _object(receipt_data)
    assignment_sha = sha256(assignment_data).hexdigest()
    if receipt.get("assignment_sha256") != assignment_sha or receipt.get("eligible") is not True:
        raise ValueError("The eligible split receipt does not match the assignment bytes")
    if assignment.get("source") != pdf.source or receipt.get("source") != pdf.source:
        raise ValueError("Split source does not match the current dataset metadata and manifest")
    audit_sha = receipt.get("e1_audit_sha256")
    if not isinstance(audit_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", audit_sha):
        raise ValueError("Split receipt is missing an E1 audit digest")
    native = pdf.verify_native()
    policy = receipt["policy"]
    rules = [{"split": split, "by": by, "values": [value]} for split, by, value in policy["holdouts"]]
    recomputed = build_splits(pdf.split_records(), split_policy={**policy, "holdouts": rules}, seed=receipt["seed"])
    expected_receipt = {**recomputed.receipt, "source": pdf.source, "native_checks": native["checks"],
                        "e1_audit_sha256": audit_sha, "assignment_sha256": assignment_sha}
    if (not recomputed.receipt["eligible"] or assignment_bytes(recomputed, pdf.source) != assignment_data
            or canonical_bytes(receipt) != canonical_bytes(expected_receipt)):
        raise ValueError("Frozen assignment or receipt differs from replay of the recorded policy")
    hashes = {assignment_path: assignment_sha, receipt_path: sha256(receipt_data).hexdigest()}
    return recomputed.assignments, receipt, hashes


def _negative(target):
    """Change one printed value with a fixed preview-specific error policy."""
    candidates = []
    for index, row in enumerate(target["results"]):
        value = row["value"]
        if _DECIMAL.fullmatch(value):
            candidates.append((index, value.replace(",", "").replace(".", ""), "lost_decimal_mark"))
        elif value[:1] in _OPPOSITE and _DECIMAL.fullmatch(value[1:]):
            candidates.append((index, _OPPOSITE[value[0]] + value[1:], "reversed_comparator"))
    if not candidates:
        raise ValueError("No supported DPO error for this PDF preview target")
    selector = int.from_bytes(sha256(canonical_bytes(target)).digest()[:8], "big")
    index, value, kind = candidates[selector % len(candidates)]
    rows = list(target["results"])
    rows[index] = {**rows[index], "value": value}
    return {"results": rows}, kind


def _render_pdf_pages(pdf_bytes, pages, root, split, report_id, raster_owners):
    import pypdfium2 as pdfium

    output = []
    with closing(pdfium.PdfDocument(pdf_bytes)) as document:
        if len(document) != pages:
            raise ValueError(f"PDF page count changed for {report_id}")
        for page_index in range(pages):
            number = page_index + 1
            relative = Path("images") / split / f"{report_id}_p{number:03d}.png"
            with closing(document[page_index]) as page, closing(page.render(scale=_DPI / 72)) as bitmap:
                with bitmap.to_pil().convert("RGB") as image:
                    pixels = sha256(canonical_bytes(["RGB", image.size]) + image.tobytes()).hexdigest()
                    if raster_owners.setdefault(pixels, split) != split:
                        raise ValueError(f"Exact raster crosses frozen partitions at {report_id} page {number}")
                    image.save(root / relative, format="PNG")
                    width, height = image.size
            output.append({"page": number, "path": relative.as_posix(), "width": width, "height": height,
                           "sha256": file_sha256(root / relative), "pixels_sha256": pixels})
    return output


def _training_rows(target, images, task, *, include_dpo=True):
    fields = _FIELDS + (", loinc" if task == "normalization" else "")
    instruction = _INSTRUCTION.format(fields=fields)
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": "<image>" * len(images) + instruction}]
    answer = canonical_bytes(target).decode("utf-8")
    conversation = [*messages, {"role": "assistant", "content": answer}]
    streams = {
        "sft": {"messages": conversation, "images": images},
        "grpo": {"messages": messages, "images": images, "solution": answer},
    }
    error = None
    if include_dpo:
        negative, error = _negative(target)
        streams["dpo"] = {"messages": conversation, "images": images,
                          "rejected_response": canonical_bytes(negative).decode("utf-8")}
    return streams, error


def _write_streams(pdf, assignments, root, task):
    records = {record["report_id"]: record for record in pdf.records()}
    report_counts = Counter()
    stream_counts = Counter()
    page_counts = Counter()
    errors = Counter()
    absent_repeat = pdf.meta["scenario"] == ABSENT_REPEAT_SCENARIO
    raster_owners = {}
    for split in PARTITIONS:
        (root / "images" / split).mkdir(parents=True)
    with ExitStack() as stack:
        files = {(kind, split): stack.enter_context((root / f"{kind}_{split}.jsonl").open("xb"))
                 for kind in _STREAMS for split in PARTITIONS}
        index = stack.enter_context((root / "example_index.jsonl").open("xb"))
        for assignment in assignments:
            split, report_id = assignment["split"], assignment["report_id"]
            if split == "quarantine":
                continue
            record = records[report_id]
            path = record["pdf"]
            data = _dataset_entry(pdf.root, path).read_bytes()
            digest = sha256(data).hexdigest()
            if digest != record["sha256"][path]:
                raise ValueError(f"PDF changed while packaging {report_id}")
            visible = checked_labels(pdf.root, record, "ground_truth")
            normalized = None
            if task == "normalization" or absent_repeat:
                label = checked_labels(pdf.root, record, "normalized_ground_truth")
                normalized = [parse_observation_v3(row) for row in label["results"]]
            target = project_v3_training_answer(visible, task=task, normalized=normalized)
            pages = _render_pdf_pages(data, record["pages"], root, split, report_id, raster_owners)
            images = [page["path"] for page in pages]
            include_dpo = not absent_repeat or any(not isinstance(row.result, Absent) for row in normalized)
            streams, error = _training_rows(target, images, task, include_dpo=include_dpo)
            for kind, row in streams.items():
                check_training_messages(kind, row["messages"], len(images))
                files[kind, split].write(canonical_bytes(row) + b"\n")
                stream_counts[kind, split] += 1
            report_counts[split] += 1
            page_counts[split] += len(pages)
            if error is not None:
                errors[error] += 1
            entry = {**assignment, "line": report_counts[split], "source_pdf": path, "source_pdf_sha256": digest,
                     "pages": pages, "dpo_error": error}
            if absent_repeat:
                entry["dpo_line"] = stream_counts["dpo", split] if include_dpo else None
            index.write(canonical_bytes(entry) + b"\n")
    return report_counts, stream_counts, page_counts, errors


def package_v3(dataset: Path, assignment_path: Path, output: Path | None, *, task="extraction"):
    if task not in ("extraction", "normalization"):
        raise ValueError("Unknown v3 packaging task")
    pdf = PdfSplitSource.read(dataset)
    destination = output_destination(pdf.root, output if output is not None else pdf.root / "training")
    assignments, receipt, split_hashes = _read_split(pdf, assignment_path)
    with staged_output(destination) as root:
        reports, streams, pages, errors = _write_streams(pdf, assignments, root, task)
        formats = {}
        for kind in _STREAMS:
            details = {}
            for split in PARTITIONS:
                name = f"{kind}_{split}.jsonl"
                path = root / name
                details[split] = {"file": name, "lines": streams[kind, split], "size_bytes": path.stat().st_size,
                                  "sha256": file_sha256(path)}
            formats[kind] = {"splits": {split: streams[kind, split] for split in PARTITIONS}, "split_details": details}
        from pypdfium2 import PDFIUM_INFO

        report = {
            "packaging_schema_version": 1, "dataset_schema_version": 3, "format_contract": "ms-swift-jsonl-v1",
            "task": task, "source": pdf.source, "seed": receipt["seed"],
            "assignment_sha256": receipt["assignment_sha256"],
            "split_receipt_sha256": split_hashes[assignment_path.with_name("split_receipt.json")],
            "input_sha256": receipt["input_sha256"], "policy_sha256": receipt["policy_sha256"],
            "e1_audit_sha256": receipt["e1_audit_sha256"], "native_checks": receipt["native_checks"],
            "quarantined_reports": len(receipt["quarantined"]),
            "raster": {"format": "PNG", "dpi": _DPI, "mode": "RGB", "pypdfium2": version("pypdfium2"),
                       "pdfium": PDFIUM_INFO.version, "pillow": version("Pillow")},
            "image_path_base": "package root", "pages": {split: pages[split] for split in PARTITIONS},
            "formats": formats, "total_lines": sum(streams.values()), "all_valid": True,
            "example_index": {"file": "example_index.jsonl", "lines": sum(reports.values()),
                              "sha256": file_sha256(root / "example_index.jsonl")},
            "dpo_negative_revision": _NEGATIVE_REVISION, "dpo_errors": dict(errors),
        }
        if pdf.meta["scenario"] == ABSENT_REPEAT_SCENARIO:
            report["dpo_skips"] = {
                "absent_only": {split: reports[split] - streams["dpo", split] for split in PARTITIONS},
            }
        (root / "packaging_report.json").write_bytes(
            (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        pdf.verify_snapshot()
        if any(file_sha256(_split_file(path)) != digest for path, digest in split_hashes.items()):
            raise ValueError("The frozen split assignment or receipt changed while packaging")
    print(f"Packaged {sum(reports.values())} reports into {destination}")
    return report
