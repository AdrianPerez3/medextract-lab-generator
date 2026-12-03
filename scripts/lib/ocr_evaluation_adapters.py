"""Run OCR evaluation replays from exact saved decisions and scoring inputs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from ..audit_evaluation_artifacts import _object as decode_object
from .dataset_output import file_sha256, staged_output
from .lab_row_scoring import score_evaluation


_SHA256 = re.compile(r"[0-9a-f]{64}")
_PRODUCER_INPUTS = ("manifest", "adapter_config")
_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_REPLAY_SOURCES = (
    "scripts/run_ocr_evaluation.py",
    "scripts/lib/ocr_evaluation_adapters.py",
    "scripts/lib/lab_row_scoring.py",
    "scripts/lib/lab_row_geometry.py",
    "scripts/lib/dataset_output.py",
    "scripts/audit_evaluation_artifacts.py",
    "scripts/score_paired_ocr.py",
)


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _digest(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _producer(path: Path) -> tuple[dict, str]:
    """Read a fresh run receipt; return its attribution and the predictions digest it recorded.

    The adapter provenance digest covers its compact, key-sorted UTF-8 JSON, the form fresh receipts are written in.
    """
    if not path.is_file():
        raise ValueError("Producer receipt must be a regular file")
    data = path.read_bytes()
    try:
        receipt = decode_object(data)
    except ValueError as exc:
        raise ValueError("Producer receipt is not a valid JSON object") from exc
    version = receipt.get("run_receipt_schema_version")
    if receipt.get("mode") != "fresh" or type(version) is not int or version != 1:
        raise ValueError("Producer receipt must come from a fresh run with receipt schema version 1")
    adapter_id, adapter, inputs, outputs = (
        receipt.get(key) for key in ("adapter_id", "adapter", "input_sha256", "output_sha256"))
    if not isinstance(adapter_id, str) or not adapter_id.strip():
        raise ValueError("Producer receipt is incomplete: adapter_id")
    if not isinstance(adapter, dict) or not adapter:
        raise ValueError("Producer receipt is incomplete: adapter provenance")
    if (not isinstance(inputs, dict) or not inputs.keys() >= set(_PRODUCER_INPUTS)
            or not all(_digest(digest) for digest in inputs.values())):
        raise ValueError("Producer receipt is incomplete: input_sha256")
    if not isinstance(outputs, dict) or not _digest(outputs.get("predictions.jsonl")):
        raise ValueError("Producer receipt is incomplete: output_sha256 of predictions.jsonl")
    provenance = json.dumps(adapter, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    attribution = {
        "mode": "fresh",
        "adapter_id": adapter_id,
        "adapter_provenance_sha256": sha256(provenance.encode("utf-8")).hexdigest(),
        "receipt_sha256": sha256(data).hexdigest(),
        "input_sha256": dict(inputs),
    }
    return attribution, outputs["predictions.jsonl"]


def run_replay(manifest: Path, saved_predictions: Path, protocol: Path, output: Path,
               producer_receipt: Path | None = None) -> dict:
    """Score saved decisions and publish the score and receipt as one directory.

    With a fresh run's receipt that recorded these exact predictions, the receipt also names that producer.
    """
    inputs = {"manifest": manifest, "predictions": saved_predictions, "protocol": protocol}
    producer = recorded_predictions = None
    if producer_receipt is not None:
        producer, recorded_predictions = _producer(producer_receipt)
    started = perf_counter()
    source_digests = {name: file_sha256(_SOURCE_ROOT / name) for name in _REPLAY_SOURCES}
    score = score_evaluation(manifest, saved_predictions, protocol=protocol)
    scoring_seconds = perf_counter() - started
    input_digests = score["input_sha256"]
    if producer is not None and recorded_predictions != input_digests["predictions"]:
        raise ValueError("Producer receipt does not record the given predictions")
    runtime = {
        "python_version": sys.version.split()[0],
        "python_implementation": sys.implementation.name,
        "platform": sys.platform,
        "machine": os.uname().machine if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE"),
    }

    with staged_output(output) as stage:
        started = perf_counter()
        score_data = _json_bytes(score)
        (stage / "score.json").write_bytes(score_data)
        receipt = {
            "run_receipt_schema_version": 1,
            "mode": "replay",
            "adapter_id": "saved-predictions-v1",
            "input_sha256": input_digests,
            "output_sha256": {"score.json": sha256(score_data).hexdigest()},
            "source_sha256": source_digests,
            "score_schema_version": score["score_schema_version"],
            "protocol_schema_version": score["protocol_schema_version"],
            "track": score["track"],
            "coverage": score["coverage"],
            "runtime": runtime,
            "duration_seconds": {"scoring": scoring_seconds, "staging_score": perf_counter() - started},
        }
        if producer is not None:
            receipt["producer"] = producer
        (stage / "run_receipt.json").write_bytes(_json_bytes(receipt))
        for role, path in inputs.items():
            if not path.is_file() or file_sha256(path) != input_digests[role]:
                raise ValueError(f"Replay input changed: {role}")
        if producer is not None and (not producer_receipt.is_file()
                                     or file_sha256(producer_receipt) != producer["receipt_sha256"]):
            raise ValueError("Replay input changed: producer_receipt")
        for name, digest in source_digests.items():
            if file_sha256(_SOURCE_ROOT / name) != digest:
                raise ValueError(f"Replay source changed: {name}")
    return receipt
