"""Frozen replay must bind exact inputs without invoking inference."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE = _ROOT / "examples" / "lab-row-scoring"
_INPUTS = {"manifest": "manifest.jsonl", "predictions": "predictions.jsonl", "protocol": "protocol.json"}


def test_frozen_replay_requires_no_engine_or_image(tmp_path):
    script = """
import os
from pathlib import Path
import sys

def observe(event, args):
    if event in ('subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn'):
        raise AssertionError('Frozen replay invoked another process')
    if event == 'open' and isinstance(args[0], (str, bytes)):
        if Path(os.fsdecode(args[0])).suffix.lower() in ('.pdf', '.png', '.jpeg', '.jpg', '.tif', '.tiff'):
            raise AssertionError('Frozen replay opened a source image')

sys.addaudithook(observe)
sys.path.insert(0, sys.argv[1])
from scripts.lib.ocr_evaluation_adapters import run_replay
run_replay(*(Path(path) for path in sys.argv[2:]))
"""
    output = tmp_path / "out"
    process = subprocess.run(
        [sys.executable, "-B", "-S", "-c", script, str(_ROOT),
         *(str(_FIXTURE / name) for name in _INPUTS.values()), str(output)],
        cwd=tmp_path, capture_output=True,
    )
    assert process.returncode == 0, process.stderr.decode()
    assert {path.name for path in output.iterdir()} == {"score.json", "run_receipt.json"}
    score_bytes = (output / "score.json").read_bytes()
    assert score_bytes == (_FIXTURE / "score.json").read_bytes()

    receipt = json.loads((output / "run_receipt.json").read_bytes())
    assert receipt["mode"] == "replay" and receipt["run_receipt_schema_version"] == 1
    assert receipt["input_sha256"] == {
        role: sha256((_FIXTURE / name).read_bytes()).hexdigest() for role, name in _INPUTS.items()
    }
    assert receipt["output_sha256"] == {"score.json": sha256(score_bytes).hexdigest()}
    assert receipt["coverage"] == json.loads(score_bytes)["coverage"]
    assert receipt["runtime"]["python_version"] and receipt["duration_seconds"]["scoring"] >= 0
    assert receipt["source_sha256"]["scripts/lib/lab_row_scoring.py"] == sha256(
        (_ROOT / "scripts" / "lib" / "lab_row_scoring.py").read_bytes()).hexdigest()


def test_replay_rejects_invalid_frozen_decisions_without_output(tmp_path):
    from scripts.lib.ocr_evaluation_adapters import run_replay

    predictions = tmp_path / "predictions.jsonl"
    predictions.write_bytes(b"{}\n")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Invalid prediction page fields"):
        run_replay(_FIXTURE / "manifest.jsonl", predictions, _FIXTURE / "protocol.json", output)
    assert not output.exists()


@pytest.mark.parametrize("changed_role", _INPUTS)
def test_replay_aborts_when_scored_input_bytes_change(tmp_path, monkeypatch, changed_role):
    from scripts.lib import ocr_evaluation_adapters as adapters

    paths = {role: tmp_path / name for role, name in _INPUTS.items()}
    for path in paths.values():
        path.write_bytes((_FIXTURE / path.name).read_bytes())
    actual_score = adapters.score_evaluation

    def score_then_mutate(*args, **kwargs):
        score = actual_score(*args, **kwargs)
        changed = paths[changed_role]
        changed.write_bytes(changed.read_bytes() + b"\n")
        return score

    monkeypatch.setattr(adapters, "score_evaluation", score_then_mutate)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=f"Replay input changed: {changed_role}"):
        adapters.run_replay(*paths.values(), output)
    assert not output.exists()


def test_replay_does_not_replace_existing_output(tmp_path):
    from scripts.lib.ocr_evaluation_adapters import run_replay

    marker = tmp_path / "prior.txt"
    marker.write_bytes(b"existing receipt\n")
    with pytest.raises(ValueError, match="Output must be a new or empty directory"):
        run_replay(*(_FIXTURE / name for name in _INPUTS.values()), tmp_path)
    assert set(tmp_path.iterdir()) == {marker}
    assert marker.read_bytes() == b"existing receipt\n"
