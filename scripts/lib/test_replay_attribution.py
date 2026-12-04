"""A replay names the fresh run that produced its saved decisions, and only when asked to."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.lib import fresh_ocr_evaluation as fresh
from scripts.lib import ocr_evaluation_adapters as adapters
from scripts.run_ocr_evaluation import main


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "examples" / "lab-row-scoring"
_INPUTS = ("manifest.jsonl", "predictions.jsonl", "protocol.json")
_PLACEHOLDER_DIGEST = b"a" * 64
_FRAME = ("schema_version", "report_id", "view_id", "page", "image_sha256", "image_size")
# The replay receipt keys and replay sources at 966dca0, before producer attribution existed.
_UNATTRIBUTED_KEYS = {
    "run_receipt_schema_version", "mode", "adapter_id", "input_sha256", "output_sha256", "source_sha256",
    "score_schema_version", "protocol_schema_version", "track", "coverage", "runtime", "duration_seconds",
}
_UNATTRIBUTED_SOURCES = {
    "scripts/run_ocr_evaluation.py", "scripts/lib/ocr_evaluation_adapters.py", "scripts/lib/lab_row_scoring.py",
    "scripts/lib/lab_row_geometry.py", "scripts/lib/dataset_output.py", "scripts/audit_evaluation_artifacts.py",
    "scripts/score_paired_ocr.py",
}
_TSV_HEADER = b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
# One fictional printed row, "Prueba 0  4,4  mg/dL", as (text, left, top, right, bottom) word boxes.
_WORDS = (("Prueba", 6, 10, 32, 20), ("0", 34, 10, 40, 20), ("4,4", 56, 10, 72, 20), ("mg/dL", 88, 10, 112, 20))
_TSV = _TSV_HEADER + b"1\t1\t0\t0\t0\t0\t0\t0\t200\t240\t-1\t\n" + b"".join(
    f"5\t1\t1\t1\t1\t{n}\t{left}\t{top}\t{right - left}\t{bottom - top}\t96\t{text}\n".encode()
    for n, (text, left, top, right, bottom) in enumerate(_WORDS, 1))
_TOKENS = [(text, (left, top, right, bottom)) for text, left, top, right, bottom in _WORDS]
_TESSERACT = {"adapter_id": "tesseract-native-v1", "version": "5.5.2",
              "traineddata_sha256": {"spa": "1" * 64, "eng": "2" * 64}}
_TESSERACT_RETRAINED = {**_TESSERACT, "traineddata_sha256": {"spa": "3" * 64, "eng": "4" * 64}}
_PADDLE = {"adapter_id": "paddle-ppocrv5-cpu-v1", "engine": "PaddleOCR", "model": "PP-OCRv5 fictional weights · CPU"}


class Engine:
    """A recognizer double; the producer receipts still come from the real fresh runner."""

    def __init__(self, provenance, results):
        self.provenance = provenance
        self._results = iter(results)

    def recognize(self, data):
        assert isinstance(data, bytes)
        result = next(self._results)
        if isinstance(result, Exception):
            raise result
        return result

    def verify_assets(self):
        return None


@pytest.fixture
def cases(tmp_path):
    """Bind the fictional scoring fixture to a real raster so a fresh run and a replay share its two pages."""
    from PIL import Image

    root = tmp_path / "cases"
    root.mkdir()
    raster = root / "page.png"
    Image.new("L", (200, 240), 255).save(raster, format="PNG")
    digest = sha256(raster.read_bytes()).hexdigest().encode()
    manifest = root / "manifest.jsonl"
    manifest.write_bytes((FIXTURE / "manifest.jsonl").read_bytes().replace(_PLACEHOLDER_DIGEST, digest))
    protocol = root / "protocol.json"
    settings = json.loads((FIXTURE / "protocol.json").read_bytes())
    protocol.write_text(json.dumps({**settings, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest()}),
                        encoding="utf-8")
    pages = root / "input.jsonl"
    pages.write_bytes(b"".join(
        fresh._json_bytes({**{field: page[field] for field in _FRAME}, "image_path": raster.name})
        for page in map(json.loads, manifest.read_bytes().splitlines())))
    return {"manifest": manifest, "protocol": protocol, "pages": pages, "root": tmp_path}


def produce(cases, monkeypatch, name, adapter_id, provenance, results, extension):
    """Run the fresh runner with an engine double and return its predictions and receipt paths."""
    config = cases["root"] / f"{name}-adapter.json"
    config.write_text(json.dumps({"adapter_id": adapter_id}), encoding="utf-8")
    engine = Engine(provenance, results)
    monkeypatch.setattr(fresh, "_adapter", lambda *args, **kwargs: (engine, extension))
    output = cases["root"] / name
    fresh.run_fresh(cases["pages"], config, output)
    return output / "predictions.jsonl", output / "run_receipt.json"


def frozen_tesseract(cases, monkeypatch, name="frozen", provenance=_TESSERACT):
    return produce(cases, monkeypatch, name, "tesseract-native-v1", provenance, [_TSV, _TSV], "tsv")


def fresh_paddle(cases, monkeypatch):
    results = [(b'{"native_size":[200,240]}', _TOKENS), TimeoutError("fictional deadline")]
    return produce(cases, monkeypatch, "paddle", "paddle-ppocrv5-cpu-v1", _PADDLE, results, "json")


def canonical_sha256(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def replay(cases, predictions, output, receipt=None):
    return adapters.run_replay(cases["manifest"], predictions, cases["protocol"], output, producer_receipt=receipt)


def cli(cases, predictions, output, *extra):
    return main(["replay", "--manifest", str(cases["manifest"]), "--predictions", str(predictions),
                 "--protocol", str(cases["protocol"]), "--output", str(output), *map(str, extra)])


def without_timing(receipt):
    return {key: value for key, value in receipt.items() if key != "duration_seconds"}


def test_replay_records_producer_attribution(cases, monkeypatch):
    predictions, producer_path = frozen_tesseract(cases, monkeypatch)
    producer = json.loads(producer_path.read_bytes())
    assert producer["mode"] == "fresh" and producer["adapter"] == _TESSERACT
    expected = {
        "mode": "fresh",
        "adapter_id": "tesseract-native-v1",
        "adapter_provenance_sha256": canonical_sha256(_TESSERACT),
        "receipt_sha256": sha256(producer_path.read_bytes()).hexdigest(),
        "input_sha256": producer["input_sha256"],
    }

    output = cases["root"] / "attributed"
    receipt = replay(cases, predictions, output, producer_path)
    assert receipt["producer"] == expected
    assert json.loads((output / "run_receipt.json").read_bytes()) == receipt
    assert {path.name for path in output.iterdir()} == {"score.json", "run_receipt.json"}
    assert receipt["mode"] == "replay" and receipt["adapter_id"] == "saved-predictions-v1"
    assert receipt["input_sha256"]["predictions"] == producer["output_sha256"]["predictions.jsonl"]
    assert json.loads((output / "score.json").read_bytes())["coverage"]["engine_status"] == {"completed": 2}

    # Attribution adds one key; the score and every other receipt field match an unattributed replay.
    plain = replay(cases, predictions, cases["root"] / "plain")
    assert (output / "score.json").read_bytes() == (cases["root"] / "plain" / "score.json").read_bytes()
    assert without_timing({k: v for k, v in receipt.items() if k != "producer"}) == without_timing(plain)

    command = cases["root"] / "command"
    assert cli(cases, predictions, command, "--producer-receipt", producer_path) == 0
    assert json.loads((command / "run_receipt.json").read_bytes())["producer"] == expected

    # The provenance digest identifies the provenance itself; the receipt digest identifies the exact receipt bytes.
    reordered = cases["root"] / "reordered_receipt.json"
    reordered.write_text(json.dumps({key: dict(reversed(value.items())) if key == "adapter" else value
                                     for key, value in reversed(producer.items())}, indent=1), encoding="utf-8")
    attribution = replay(cases, predictions, cases["root"] / "reordered", reordered)["producer"]
    assert attribution == {**expected, "receipt_sha256": sha256(reordered.read_bytes()).hexdigest()}
    assert attribution["receipt_sha256"] != expected["receipt_sha256"]


def _set(path, value):
    def mutate(receipt):
        target = receipt
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


def _drop(path):
    def mutate(receipt):
        target = receipt
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
    return mutate


@pytest.mark.parametrize("change, message", [
    (_set(("mode",), "replay"), "must come from a fresh run"),
    (_set(("run_receipt_schema_version",), 2), "must come from a fresh run"),
    (_set(("run_receipt_schema_version",), True), "must come from a fresh run"),
    (_drop(("output_sha256", "predictions.jsonl")), "is incomplete: output_sha256"),
    (_drop(("output_sha256",)), "is incomplete: output_sha256"),
    (_set(("output_sha256", "predictions.jsonl"), "A" * 64), "is incomplete: output_sha256"),
    (_set(("output_sha256", "predictions.jsonl"), "0" * 64), "does not record the given predictions"),
    (_drop(("adapter_id",)), "is incomplete: adapter_id"),
    (_set(("adapter_id",), " "), "is incomplete: adapter_id"),
    (_drop(("adapter",)), "is incomplete: adapter provenance"),
    (_set(("adapter",), {}), "is incomplete: adapter provenance"),
    (_set(("adapter",), "tesseract"), "is incomplete: adapter provenance"),
    (_drop(("input_sha256",)), "is incomplete: input_sha256"),
    (_drop(("input_sha256", "adapter_config")), "is incomplete: input_sha256"),
    (_set(("input_sha256", "manifest"), "not a digest"), "is incomplete: input_sha256"),
    (lambda receipt: b"not json\n", "is not a valid JSON object"),
    (lambda receipt: b"[]\n", "is not a valid JSON object"),
    (lambda receipt: b'{"mode":"fresh","mode":"fresh"}\n', "is not a valid JSON object"),
])
def test_replay_rejects_mismatched_or_incomplete_producer_receipt(cases, monkeypatch, change, message):
    predictions, producer_path = frozen_tesseract(cases, monkeypatch)
    receipt = json.loads(producer_path.read_bytes())
    changed = change(receipt)
    tampered = cases["root"] / "tampered_receipt.json"
    tampered.write_bytes(changed if isinstance(changed, bytes) else json.dumps(receipt).encode())
    output = cases["root"] / "rejected"
    with pytest.raises(ValueError, match=f"Producer receipt {message}"):
        replay(cases, predictions, output, tampered)
    assert not output.exists()


def test_replay_rejects_another_runs_or_absent_producer_receipt(cases, monkeypatch, capsys):
    frozen_predictions, frozen_receipt = frozen_tesseract(cases, monkeypatch)
    paddle_predictions, paddle_receipt = fresh_paddle(cases, monkeypatch)
    output = cases["root"] / "rejected"
    for predictions, receipt in ((frozen_predictions, paddle_receipt), (paddle_predictions, frozen_receipt)):
        with pytest.raises(ValueError, match="Producer receipt does not record the given predictions"):
            replay(cases, predictions, output, receipt)
        assert not output.exists()
    with pytest.raises(ValueError, match="Producer receipt must be a regular file"):
        replay(cases, frozen_predictions, output, cases["root"] / "absent_receipt.json")
    assert not output.exists()

    assert cli(cases, frozen_predictions, output, "--producer-receipt", paddle_receipt) == 2
    assert "Producer receipt does not record the given predictions" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("change", ["append", "remove"])
def test_replay_aborts_when_producer_receipt_changes(cases, monkeypatch, change):
    predictions, producer_path = frozen_tesseract(cases, monkeypatch)
    actual_score = adapters.score_evaluation

    def score_then_mutate(*args, **kwargs):
        score = actual_score(*args, **kwargs)
        if change == "append":
            producer_path.write_bytes(producer_path.read_bytes() + b"\n")
        else:
            producer_path.unlink()
        return score

    monkeypatch.setattr(adapters, "score_evaluation", score_then_mutate)
    output = cases["root"] / "out"
    with pytest.raises(ValueError, match="Replay input changed: producer_receipt"):
        replay(cases, predictions, output, producer_path)
    assert not output.exists()


def test_replay_without_producer_is_unchanged(tmp_path):
    inputs = [FIXTURE / name for name in _INPUTS]
    receipts = {
        "positional": adapters.run_replay(*inputs, tmp_path / "positional"),
        "explicit": adapters.run_replay(*inputs, tmp_path / "explicit", producer_receipt=None),
    }
    assert main(["replay", "--manifest", str(inputs[0]), "--predictions", str(inputs[1]),
                 "--protocol", str(inputs[2]), "--output", str(tmp_path / "command")]) == 0
    receipts["command"] = json.loads((tmp_path / "command" / "run_receipt.json").read_bytes())

    for name, receipt in receipts.items():
        output = tmp_path / name
        assert {path.name for path in output.iterdir()} == {"score.json", "run_receipt.json"}
        assert (output / "score.json").read_bytes() == (FIXTURE / "score.json").read_bytes()
        assert json.loads((output / "run_receipt.json").read_bytes()) == receipt
        assert set(receipt) == _UNATTRIBUTED_KEYS
        assert set(receipt["source_sha256"]) == _UNATTRIBUTED_SOURCES
        assert receipt["mode"] == "replay" and receipt["adapter_id"] == "saved-predictions-v1"
        assert receipt["input_sha256"] == {
            role: sha256((FIXTURE / file).read_bytes()).hexdigest()
            for role, file in zip(("manifest", "predictions", "protocol"), _INPUTS)
        }
        assert receipt["output_sha256"] == {"score.json": sha256((output / "score.json").read_bytes()).hexdigest()}
    first = without_timing(receipts["positional"])
    assert all(without_timing(receipt) == first for receipt in receipts.values())


def test_two_producers_of_the_same_cases_are_attributed_separately(cases, monkeypatch):
    streams = {
        "frozen": frozen_tesseract(cases, monkeypatch),
        "retrained": frozen_tesseract(cases, monkeypatch, "retrained", _TESSERACT_RETRAINED),
        "paddle": fresh_paddle(cases, monkeypatch),
    }
    producers, scores = {}, {}
    for name, (predictions, producer_path) in streams.items():
        receipt = replay(cases, predictions, cases["root"] / f"replay-{name}", producer_path)
        producer = json.loads(producer_path.read_bytes())
        assert receipt["input_sha256"]["predictions"] == producer["output_sha256"]["predictions.jsonl"]
        assert receipt["producer"]["receipt_sha256"] == sha256(producer_path.read_bytes()).hexdigest()
        assert receipt["producer"]["adapter_provenance_sha256"] == canonical_sha256(producer["adapter"])
        producers[name] = receipt["producer"]
        scores[name] = json.loads((cases["root"] / f"replay-{name}" / "score.json").read_bytes())

    # The same cases: every producer read the same input pages and every replay scored the same manifest.
    assert len({producer["input_sha256"]["manifest"] for producer in producers.values()}) == 1
    assert len({json.dumps(score["input_sha256"]["manifest"]) for score in scores.values()}) == 1
    # Each replay is attributed to its own producer.
    assert len({producer["receipt_sha256"] for producer in producers.values()}) == 3
    assert len({producer["adapter_provenance_sha256"] for producer in producers.values()}) == 3
    assert producers["frozen"]["adapter_id"] == producers["retrained"]["adapter_id"] == "tesseract-native-v1"
    assert producers["paddle"]["adapter_id"] == "paddle-ppocrv5-cpu-v1"
    # Identical decisions from two models score identically; only the attribution tells them apart.
    assert json.dumps(scores["frozen"], sort_keys=True) == json.dumps(scores["retrained"], sort_keys=True)
    assert producers["frozen"] != producers["retrained"]
    assert scores["paddle"]["coverage"]["engine_status"] == {"completed": 1, "timeout": 1}
