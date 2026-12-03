"""Verify frozen evaluation inputs and replay the historical score contracts."""

from contextlib import ExitStack
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import platform
import re
import stat
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipDecompressionError

if __package__:
    from .extract_ocr_rows import read_tsv
    from .lib.ocr_rows import predict_page
    from .score_ocr_benchmark import benchmark, report_records
    from .score_paired_ocr import compare
    from .score_row_associations import score
else:
    from extract_ocr_rows import read_tsv
    from lib.ocr_rows import predict_page
    from score_ocr_benchmark import benchmark, report_records
    from score_paired_ocr import compare
    from score_row_associations import score


_ROOT = Path(__file__).resolve().parents[1]
_SHA256 = re.compile(r"[a-f0-9]{64}")
_COMPONENT = re.compile(r"[A-Za-z0-9_.-]+")
_LEDGER = "SHA256SUMS"
_MAX_FILE = 32 * 1024 * 1024
_MAX_ZIP_EXPANDED = 64 * 1024 * 1024
_MAX_MEMBERS = 1024
_CHECKS = ("registry", "asset", "inventory", "scorer", "results")
_MODES = ("score_replay", "regeneration", "fresh_inference", "aggregate_only")
_PUNCTUATION_GROUPS = {
    "clean": {"condition": "clean"},
    "photocopy": {"condition": "photocopy"},
    "original_design": {"draw": "original_design"},
    "new_fonts_mixed_marks": {"draw": "new_fonts_mixed_marks"},
}
_PAIRED_METHODS = {
    "paddle-only": None, "tesseract-only": None, "combined": None,
    "guard": "combined", "vl": "combined", "both": "combined",
}
_ROW_SCORER = "scripts/score_row_associations.py"
_OCR_SCORERS = {_ROW_SCORER, "scripts/score_ocr_benchmark.py"}
_REPLAY_CONTRACTS = {
    "row_associations_v1": ("saved_tsv", {_ROW_SCORER, "scripts/extract_ocr_rows.py", "scripts/lib/ocr_rows.py"}),
    "ocr_punctuation_v1": ("zip", _OCR_SCORERS),
    "paired_ocr_v1": ("zip", {*_OCR_SCORERS, "scripts/score_paired_ocr.py"}),
}


def _json(data):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def finite_number(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Invalid JSON number: {value}")
        return number

    return json.loads(data, object_pairs_hook=unique,
                      parse_float=finite_number, parse_constant=finite_number)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _safe_name(name):
    if (not isinstance(name, str) or any(
            part in (".", "..") or not _COMPONENT.fullmatch(part) or part.endswith(".")
            for part in name.split("/"))):
        raise ValueError(f"Invalid relative artifact name: {name!r}")
    return name


def _local(name):
    path = (_ROOT / _safe_name(name)).resolve(strict=True)
    if not Path(*path.parts[:len(_ROOT.parts)]).samefile(_ROOT):
        raise ValueError(f"Repository artifact leaves the source tree: {name}")
    return path


def _read(path):
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    with path.open("rb") as source:
        data = source.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE:
        raise ValueError(f"Replay input exceeds 32 MiB: {path.name}")
    return data


def _verify(data, digest, name):
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError(f"Invalid pinned SHA-256 for {name}")
    actual = _sha256(data)
    if actual != digest:
        raise ValueError(f"{name} SHA-256 mismatch (observed {actual})")
    return actual


def _verified_files(files):
    if not isinstance(files, dict) or not files:
        raise ValueError("Expected a nonempty pinned file inventory")
    result = {}
    for name, digest in files.items():
        data = _read(_local(name))
        _verify(data, digest, name)
        result[name] = data
    return result


def _registry_entry(data, baseline_id):
    registry = _json(data)
    if not isinstance(registry, dict) or type(registry.get("registry_schema_version")) is not int or (
            registry["registry_schema_version"] != 1 or not isinstance(registry.get("baselines"), list)):
        raise ValueError("Expected baseline registry schema version 1")
    entries = {}
    for entry in registry["baselines"]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid baseline entry")
        name = entry.get("baseline_id")
        if not isinstance(name, str) or not name or name in entries:
            raise ValueError(f"Missing or duplicate baseline ID: {name!r}")
        entries[name] = entry
    if baseline_id not in entries:
        raise ValueError(f"Unknown baseline ID: {baseline_id}")
    entry = entries[baseline_id]
    if (entry.get("reproduction_mode") not in _MODES or not isinstance(entry.get("artifact_kind"), str)
            or not isinstance(entry.get("known_errata"), list) or not isinstance(entry.get("runtime"), dict)
            or not isinstance(entry.get("expected"), dict) or not isinstance(entry.get("asset"), dict)
            or not {"source_commit", "data_revision", "sha256", "scorer"} <= entry.keys()):
        raise ValueError(f"Invalid metadata for baseline ID: {baseline_id}")
    if entry["source_commit"] is not None and (
            not isinstance(entry["source_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", entry["source_commit"])):
        raise ValueError("Invalid source commit in frozen registry")
    if entry["reproduction_mode"] == "score_replay":
        scorer = entry["scorer"]
        contract = _REPLAY_CONTRACTS.get(scorer.get("name")) if isinstance(scorer, dict) else None
        if contract is None or contract[0] != entry["artifact_kind"]:
            raise ValueError("Replay artifact kind and scorer do not match a supported contract")
        if not isinstance(scorer.get("files"), dict) or scorer["files"].keys() != contract[1]:
            raise ValueError("Pinned source files differ from the frozen scorer contract")
    return entry


def _verify_archive(archive, pin):
    entries = archive.infolist()
    if len(entries) > _MAX_MEMBERS or sum(item.file_size for item in entries) > _MAX_ZIP_EXPANDED:
        raise ValueError("ZIP exceeds the frozen replay inventory limits")
    members, portable_names = {}, set()
    for item in entries:
        name = _safe_name(item.orig_filename)
        portable = name.casefold()
        if portable in portable_names:
            raise ValueError(f"Duplicate ZIP member: {name}")
        if (item.filename != name or item.flag_bits & 1 or item.is_dir()
                or (item.create_system == 3 and stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG))):
            raise ValueError(f"ZIP member is not an unencrypted regular file: {name}")
        portable_names.add(portable)
        members[name] = item
    if _LEDGER not in members:
        raise ValueError("Missing ZIP checksum inventory")
    if members[_LEDGER].file_size > 256 * 1024:
        raise ValueError("ZIP checksum inventory is too large")
    ledger = archive.read(members[_LEDGER])
    _verify(ledger, pin["inventory_sha256"], "Checksum inventory")
    expected = {}
    for line in ledger.decode("utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not _SHA256.fullmatch(digest):
            raise ValueError("Invalid payload checksum record")
        _safe_name(name)
        if name == _LEDGER or name in expected:
            raise ValueError(f"Repeated payload checksum record: {name}")
        expected[name] = digest
    if (type(pin["payloads"]) is not int or len(expected) != pin["payloads"]
            or members.keys() - {_LEDGER} != expected.keys()):
        raise ValueError("ZIP inventory differs from its frozen checksum inventory")
    for name, digest in expected.items():
        with archive.open(members[name]) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Payload SHA-256 mismatch: {name}")
    return {"payloads": len(expected), "inventory_sha256": _sha256(ledger)}


def _punctuation_errata(archive, reports, spec):
    actual = {}
    for report_id, report in reports.items():
        visible = _json(archive.read(report["ground_truth"]))["results"]
        for index, row in enumerate(visible):
            if row["loinc"] == spec["loinc"] and row["unit"] == spec["unit"]:
                actual[report_id, index] = row["test_name"]
    annotated = {}
    for line in archive.read("errata.jsonl").splitlines():
        record = _json(line)
        index = record["result_index"]
        key = record["report_id"], index
        if (type(index) is not int or key in annotated or record["observed_loinc"] != spec["loinc"]
                or record["observed_unit"] != spec["unit"] or record["usable_for_terminology_matching"] is not False):
            raise ValueError("Invalid or repeated punctuation terminology erratum")
        annotated[key] = record["observed_test_name"]
    if actual != annotated or len(actual) != spec["affected_rows"]:
        raise ValueError("Punctuation errata differ from the preserved visible labels")
    return len(actual)


def _replay_punctuation(data, archive, errata):
    manifest = archive.read("reports.jsonl")
    reports = report_records(manifest.splitlines(), "reports.jsonl")
    pages = [name for report in reports.values() for name in report["images"]]
    if (any(report["pages"] != len(report["images"]) for report in reports.values())
            or len(set(pages)) != len(pages)
            or set(pages) != {name for name in archive.namelist() if name.startswith("images/")}):
        raise ValueError("Punctuation image inventory differs from the frozen report manifest")
    errata_rows = _punctuation_errata(archive, reports, errata[0])
    methods = benchmark(BytesIO(data))
    row_counts = {method["expected"] for method in methods.values()}
    if len(row_counts) != 1:
        raise ValueError("Punctuation methods scored different row denominators")
    return {
        "reports": len(reports), "pages": len(pages), "expected_rows": row_counts.pop(),
        "manifest_sha256": _sha256(manifest), "terminology_errata_rows": errata_rows,
        "all_methods": methods,
        "groups": {name: benchmark(BytesIO(data), **criteria) for name, criteria in _PUNCTUATION_GROUPS.items()},
    }


def _replay_paired(archive):
    manifest_name = "inputs/reports.jsonl"
    manifest = archive.read(manifest_name)
    reports = report_records(manifest.splitlines(), manifest_name)
    needed = {manifest_name, *(f"decisions/{method}.jsonl" for method in _PAIRED_METHODS)}
    for report in reports.values():
        for field in ("coordinates", "ground_truth"):
            relative = _safe_name(report[field])
            if not re.fullmatch(rf"{field}/[A-Za-z0-9_.-]+\.json", relative):
                raise ValueError(f"Unexpected paired {field} path: {relative}")
            needed.add(f"inputs/{relative}")
    with TemporaryDirectory(prefix="medextract-replay-") as directory:
        root = Path(directory)
        for name in sorted(needed):
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(archive.read(name))
        scores = {
            method: compare(root / manifest_name, root / f"decisions/{method}.jsonl",
                            root / f"decisions/{baseline}.jsonl" if baseline else None, include_rows=False)
            for method, baseline in _PAIRED_METHODS.items()
        }
    denominators = {(item["report_pairs"], item["paired_rows"]) for item in scores.values()}
    if len(denominators) != 1:
        raise ValueError("Paired methods scored different row denominators")
    pairs, rows = denominators.pop()
    return {
        "manifest_sha256": _sha256(manifest), "report_pairs": pairs, "paired_rows": rows,
        "methods": {method: {key: item[key] for key in ("views", "transitions")} for method, item in scores.items()},
    }


def _replay_rows(tsv, files):
    prefix = "examples/image-to-row/"
    words, width, height = read_tsv(StringIO(tsv.decode("utf-8-sig"), newline=""))
    predictions, review = predict_page(words, width, height, page=1)
    coords = _json(files[prefix + "coordinates.json"])
    visible = files["examples/visible.json"]
    swapped = _json(files[prefix + "swapped.json"])
    first, second = predictions[:2]
    control = [
        {"page": name["page"], "test_point": name["test_point"],
         "value_point": value["value_point"], "value_text": value["value_text"]}
        for name, value in ((first, second), (second, first))
    ]
    if swapped["predictions"] != control:
        raise ValueError("Swapped control differs from the first two saved TSV predictions")
    document = {"report_id": coords["report_id"], "space": "image-pixels", "page": 1,
                "width": width, "height": height, "predictions": predictions, "review": review}
    return {"saved_tsv": score(coords, visible, document, "image-pixels"),
            "swapped_control": score(coords, visible, swapped, "image-pixels"), "review": review}


def _measure(entry, data, archive, dependencies, published):
    name = entry["scorer"]["name"]
    expected = {key: value for key, value in entry["expected"].items() if key != "published"}
    if name == "row_associations_v1":
        return _replay_rows(data, dependencies), expected
    if name == "ocr_punctuation_v1":
        if (published["archive_sha256"] != entry["sha256"] or published["dataset_revision"] != entry["data_revision"]
                or any(published[key] != expected[key] for key in ("reports", "pages", "expected_rows"))):
            raise ValueError("Punctuation published table refers to a different frozen cohort")
        observed = _replay_punctuation(data, archive, entry["known_errata"])
        return observed, {**expected, "all_methods": published["all_methods"], "groups": published["groups"]}
    if name == "paired_ocr_v1":
        if (published["manifest_sha256"], published["report_pairs"], published["underlying_rows"],
                published["row_views"]) != (expected["manifest_sha256"], expected["report_pairs"],
                                             expected["paired_rows"], 2 * expected["paired_rows"]):
            raise ValueError("Paired published table refers to a different frozen cohort")
        return _replay_paired(archive), {**expected, "methods": published["methods"]}
    raise ValueError(f"Unknown frozen scorer: {name}")


def _same_result(actual, expected):
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)


def replay_baseline(baselines: Path, baseline_id: str, asset: Path | None = None) -> dict:
    """Replay a registered score scope from verified local bytes."""
    receipt = {
        "replay_schema_version": 1, "baseline_id": baseline_id, "passed": False, "registry_sha256": None,
        "asset": None, "observed": None, "replay_runtime": {"python": platform.python_version()},
        "checks": {name: {"status": "unavailable", "reason": "not_run"} for name in _CHECKS},
    }
    checks = receipt["checks"]
    check = "registry"
    try:
        registry = _read(baselines)
        receipt["registry_sha256"] = _sha256(registry)
        entry = _registry_entry(registry, baseline_id)
        for field in ("artifact_kind", "source_commit", "data_revision", "reproduction_mode",
                      "scorer", "expected", "runtime", "known_errata"):
            receipt[field] = entry[field]
        receipt["expected_asset_sha256"] = entry["sha256"]
        checks[check] = {"status": "pass"}
        if entry["reproduction_mode"] != "score_replay":
            checks["results"] = {"status": "unavailable", "reason": "baseline_has_no_score_replay"}
            return receipt

        check = "asset"
        pin = entry["asset"]
        if pin["origin"] == "caller" and (asset is None or not asset.exists()):
            checks[check] = {"status": "unavailable", "reason": "caller_supplied_asset_required"}
            return receipt
        if pin["origin"] not in ("caller", "repository"):
            raise ValueError("Invalid replay asset origin")
        data = _read(asset if asset is not None else _local(pin["path"]))
        receipt["asset"] = {"sha256": _sha256(data), "bytes": len(data)}
        _verify(data, entry["sha256"], "Outer asset")
        checks[check] = {"status": "pass"}

        with ExitStack() as stack:
            archive = None
            check = "inventory"
            if entry["artifact_kind"] == "zip":
                archive = stack.enter_context(ZipFile(BytesIO(data)))
                receipt["asset"].update(_verify_archive(archive, pin))
                checks[check] = {"status": "pass"}
            elif entry["artifact_kind"] == "saved_tsv":
                checks[check] = {"status": "unavailable", "reason": "not_an_archive"}
            else:
                raise ValueError("Unsupported replay artifact kind")

            check = "scorer"
            _verified_files(entry["scorer"]["files"])
            dependencies = _verified_files(pin["files"]) if "files" in pin else {}
            published = None
            if "published" in entry["expected"]:
                table = entry["expected"]["published"]
                files = _verified_files(table)
                if len(files) != 1:
                    raise ValueError("Expected exactly one pinned published score table")
                published = _json(next(iter(files.values())))
            checks[check] = {"status": "pass"}

            check = "results"
            observed, expected = _measure(entry, data, archive, dependencies, published)
            receipt["observed"] = observed
            mismatch = sorted(key for key in observed.keys() | expected.keys()
                              if key not in observed or key not in expected
                              or not _same_result(observed[key], expected[key]))
            if mismatch:
                raise ValueError("Frozen replay differs in: " + ", ".join(mismatch))
            checks[check] = {"status": "pass"}
            receipt["passed"] = True
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, BadZipFile, ZipDecompressionError) as exc:
        checks[check] = {"status": "fail", "reason": str(exc)}
    return receipt
