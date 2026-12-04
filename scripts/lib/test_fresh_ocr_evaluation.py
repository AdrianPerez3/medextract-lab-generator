"""Test E3b input isolation, page outcomes and raw TSV projection."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.lib import fresh_ocr_evaluation as fresh
from scripts.lib.platform_support import symlink_or_skip


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "image-to-row"


class Recognizer:
    provenance = {"engine": "test double", "workers": 1}

    def __init__(self, bodies):
        self.bodies = iter(bodies)

    def recognize(self, data):
        assert isinstance(data, bytes)
        value = next(self.bodies)
        if isinstance(value, Exception):
            raise value
        return value

    def verify_assets(self):
        return None


def inputs(tmp_path, raster, *, count=1):
    manifest, config = tmp_path / "input.jsonl", tmp_path / "adapter.json"
    rows = [{"schema_version": 3, "report_id": "demo", "view_id": "clean", "page": number + 1,
             "image_sha256": sha256(raster.read_bytes()).hexdigest(), "image_size": [1191, 1684],
             "image_path": raster.name} for number in range(count)]
    manifest.write_bytes(b"".join(fresh._json_bytes(row) for row in rows))
    config.write_text('{"adapter_id":"tesseract-native-v1","retain_raw":true}', encoding="utf-8")
    return manifest, config, rows


def test_fresh_adapter_cannot_open_reference_labels(tmp_path, monkeypatch):
    raster = tmp_path / "page.jpg"
    raster.write_bytes((ROOT / "examples/report.jpg").read_bytes())
    manifest, config, rows = inputs(tmp_path, raster)
    raw = (EXAMPLE / "report.tsv").read_bytes()
    model = Recognizer([raw])
    monkeypatch.setattr(fresh, "_adapter", lambda cfg, directory: (model, "tsv"))
    assert {path.name for path in tmp_path.iterdir()} == {"page.jpg", "input.jsonl", "adapter.json"}
    output = tmp_path / "out"
    receipt = fresh.run_fresh(manifest, config, output)
    observed = json.loads((output / "predictions.jsonl").read_bytes())
    expected = fresh.parse_tsv_page({k: v for k, v in rows[0].items() if k != "image_path"}, raw)
    assert observed == expected
    assert len(observed["predictions"]) == 17
    assert (output / "raw/000001.tsv").read_bytes() == raw
    assert receipt["coverage"]["engine_status"] == {"completed": 1}
    assert "image_path" not in observed and "reference" not in observed["predictions"][0]["fields"]


def test_engine_failure_is_visible_and_has_no_partial_success_record(tmp_path, monkeypatch):
    raster = tmp_path / "page.jpg"
    raster.write_bytes((ROOT / "examples/report.jpg").read_bytes())
    manifest, config, _ = inputs(tmp_path, raster, count=3)
    raw = (EXAMPLE / "report.tsv").read_bytes()
    model = Recognizer([raw, RuntimeError("mock process exit"), TimeoutError("mock deadline")])
    monkeypatch.setattr(fresh, "_adapter", lambda cfg, directory: (model, "tsv"))
    output = tmp_path / "out"
    receipt = fresh.run_fresh(manifest, config, output)
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_bytes().splitlines()]
    assert [item["page"] for item in rows] == [1, 2, 3]
    assert [item["engine_status"] for item in rows] == ["completed", "failed", "timeout"]
    assert all(not item["predictions"] and not item["decisions"] for item in rows[1:])
    assert {path.name for path in (output / "raw").iterdir()} == {"000001.tsv"}
    assert len(receipt["coverage"]["failures"]) == 2


def test_paddle_assembly_profile_preserves_raw_bytes_and_enrolls_literal_word_projection(tmp_path, monkeypatch):
    raster = tmp_path / "page.jpg"
    raster.write_bytes((ROOT / "examples/report.jpg").read_bytes())
    manifest, config, _ = inputs(tmp_path, raster)
    config.write_bytes(fresh._json_bytes({"adapter_id": fresh._PADDLE_ASSEMBLED, "retain_raw": True}))
    raw = b'{"native_size":[1191,1684],"rec_texts":["4,4"],"text_word":[["4",",","4"]],"text_word_boxes":[[[1,2,3,4],[3,2,4,4],[4,2,5,4]]]}'
    model = Recognizer([(raw, [("4", [1, 2, 3, 4])])])
    monkeypatch.setattr(fresh, "_adapter", lambda cfg, directory: (model, "json"))

    def recognize(frame, words):
        assert words == [("4,4", [1, 2, 5, 4])]
        return {**frame, "engine_status": "completed", "predictions": [], "decisions": []}

    monkeypatch.setattr(fresh, "project_words", recognize)
    output = tmp_path / "out"
    receipt = fresh.run_fresh(manifest, config, output)
    assert receipt["adapter_id"] == fresh._PADDLE_ASSEMBLED
    assert receipt["word_assembly"] == {"revision": "paddle-line-literal-v1",
                                        "pages": [{"ordinal": 1, "aligned_lines": 1,
                                                   "fallback_lines": 0, "fallback_reasons": {}}]}
    assert "lib/paddle_line_assembly.py" in receipt["source_sha256"]
    assert (output / "raw/000001.json").read_bytes() == raw


@pytest.mark.parametrize("mutation", ("extra_reference", "bad_digest", "image_dimensions", "escape"))
def test_bad_inputs_leave_no_published_run(tmp_path, monkeypatch, mutation):
    raster = tmp_path / "page.jpg"
    raster.write_bytes((ROOT / "examples/report.jpg").read_bytes())
    manifest, config, rows = inputs(tmp_path, raster)
    if mutation == "extra_reference":
        rows[0]["ground_truth"] = "labels.json"
    elif mutation == "bad_digest":
        rows[0]["image_sha256"] = "0" * 64
    elif mutation == "image_dimensions":
        rows[0]["image_size"] = [1191, 10]
    else:
        raster.unlink()
        symlink_or_skip(raster, ROOT / "examples/report.jpg")
    manifest.write_bytes(fresh._json_bytes(rows[0]))
    monkeypatch.setattr(fresh, "_adapter", lambda cfg, directory: (Recognizer([]), "tsv"))
    output = tmp_path / "out"
    with pytest.raises(ValueError):
        fresh.run_fresh(manifest, config, output)
    assert not output.exists()


def test_fresh_rechecks_manifest_relative_symlinks_after_recognition(tmp_path, monkeypatch):
    source = tmp_path / "original.jpg"
    source.write_bytes((ROOT / "examples/report.jpg").read_bytes())
    other = tmp_path / "changed.jpg"
    other.write_bytes(source.read_bytes() + b"\n")
    raster = tmp_path / "page.jpg"
    symlink_or_skip(raster, source)
    manifest, config, _ = inputs(tmp_path, raster)
    raw = (EXAMPLE / "report.tsv").read_bytes()

    class SwitchingRecognizer(Recognizer):
        def recognize(self, data):
            raster.unlink()
            symlink_or_skip(raster, other)
            return raw

    monkeypatch.setattr(fresh, "_adapter", lambda cfg, directory: (SwitchingRecognizer([]), "tsv"))
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Source image changed"):
        fresh.run_fresh(manifest, config, output)
    assert not output.exists()
