"""Pinned optional Paddle model preflight and supported word output contract."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.lib import paddle_evaluation as paddle


@pytest.fixture
def config(tmp_path, monkeypatch):
    versions = {"paddleocr": "3.7.0", "paddlex": "3.7.2", "paddlepaddle": "3.3.1"}
    monkeypatch.setattr(paddle, "version", versions.__getitem__)
    dirs = {"detection": Path("det"), "recognition": Path("rec")}
    model_hashes = {}
    for role, relative in dirs.items():
        (tmp_path / relative).mkdir()
        model_hashes[role] = {}
        for name in ("inference.json", "inference.pdiparams", "inference.yml"):
            content = f"{role}:{name}".encode()
            (tmp_path / relative / name).write_bytes(content)
            model_hashes[role][name] = sha256(content).hexdigest()
    return {"adapter_id": "paddle-ppocrv5-cpu-v1", "text_detection_model_dir": "det",
            "text_recognition_model_dir": "rec", "model_sha256": model_hashes,
            "package_versions": versions}


def test_verified_local_models_are_staged_and_native_word_boxes_are_retained(config, tmp_path, monkeypatch):
    calls = []

    def build(assets, settings):
        assert {path.name for path in assets.values()} == {"PP-OCRv5_mobile_det", "latin_PP-OCRv5_mobile_rec"}
        assert (assets["detection"] / "inference.json").read_bytes() == b"detection:inference.json"
        assert (assets["recognition"] / "inference.yml").read_bytes() == b"recognition:inference.yml"
        assert assets["detection"].parent != tmp_path
        calls.append(settings)

        def run(image_bytes):
            assert image_bytes == b"image"
            assert (assets["detection"] / "inference.json").is_file()
            return [{
                "text_word": [["Glucosa", " ", "≤0,1"]],
                "text_word_boxes": [[[1, 2, 10, 12], [11, 2, 11, 12], [12, 2, 19, 12]]],
                "rec_texts": ["Glucosa ≤0,1"], "rec_boxes": [[1, 2, 19, 12]], "rec_scores": [0.9],
                "model_settings": {"use_doc_preprocessor": False, "use_textline_orientation": False},
                "text_det_params": {"limit_side_len": 64, "limit_type": "min", "thresh": 0.3,
                                    "max_side_limit": 4000, "box_thresh": 0.6, "unclip_ratio": 1.5},
                "return_word_box": True, "text_rec_score_thresh": 0.0,
            }], (20, 15)

        return run, {"opencv": "4.10.0"}

    monkeypatch.setattr(paddle, "_create_predictor", build)
    adapter = paddle.PaddleAdapter.from_config(config, tmp_path)
    assert calls == []
    raw, words = adapter.recognize(b"image")
    assert words == [("Glucosa", [1, 2, 10, 12]), ("≤0,1", [12, 2, 19, 12])]
    assert json.loads(raw)["text_word"] == [["Glucosa", " ", "≤0,1"]]
    assert json.loads(raw)["native_size"] == [20, 15]
    assert json.loads(raw)["text_word_boxes"] == [[[1, 2, 10, 12], [11, 2, 11, 12], [12, 2, 19, 12]]]
    assert adapter.recognize(b"image") == (raw, words)
    assert len(calls) == 1
    assert adapter.provenance["package_versions"] == {"paddleocr": "3.7.0", "paddlex": "3.7.2", "paddlepaddle": "3.3.1"}
    assert adapter.provenance["model_sha256"] == config["model_sha256"]
    assert adapter.provenance["device"] == "cpu"
    assert adapter.provenance["opencv"] == "4.10.0"


@pytest.mark.parametrize("change", ("missing", "wrong_bytes", "unlisted", "package_drift", "bad_revision"))
def test_bad_model_or_runtime_fails_without_engine_import(config, tmp_path, monkeypatch, change):
    def unexpected_engine(*args):
        pytest.fail("Paddle was initialized before verifying local artifacts and versions")

    monkeypatch.setattr(paddle, "_create_predictor", unexpected_engine)
    if change == "missing":
        (tmp_path / "rec" / "inference.yml").unlink()
        diagnostic = "missing.*inference.yml"
    elif change == "wrong_bytes":
        (tmp_path / "det" / "inference.pdiparams").write_bytes(b"changed")
        diagnostic = "SHA-256.*inference.pdiparams"
    elif change == "unlisted":
        config["model_sha256"]["detection"]["unexpected"] = "a" * 64
        diagnostic = "inventory"
    elif change == "package_drift":
        monkeypatch.setattr(paddle, "version", lambda name: "3.8.0")
        diagnostic = "version.*paddleocr"
    else:
        config["package_versions"] = {"paddleocr": "3.6.0", "paddlepaddle": "3.3.1", "paddlex": "3.7.2"}
        diagnostic = "package_versions"
    with pytest.raises(ValueError, match=diagnostic):
        paddle.PaddleAdapter.from_config(config, tmp_path)


@pytest.mark.parametrize("mutation,diagnostic", [
    ("line_only", "word boxes"),
    ("outer_cardinality", "single page"),
    ("short_boxes", "word box counts"),
    ("out_of_frame", "outside native image"),
    ("preprocessed", "preprocessing"),
    ("wrong_detector_settings", "detector settings"),
])
def test_pinned_model_rejects_unsupported_geometry(config, tmp_path, monkeypatch, mutation, diagnostic):
    result = {
        "text_word": [["4,4"]], "text_word_boxes": [[[1, 2, 8, 10]]],
        "rec_texts": ["4,4"], "rec_boxes": [[1, 2, 8, 10]], "rec_scores": [0.9],
        "model_settings": {"use_doc_preprocessor": False, "use_textline_orientation": False},
        "text_det_params": {"limit_side_len": 64, "limit_type": "min", "thresh": 0.3,
                            "max_side_limit": 4000, "box_thresh": 0.6, "unclip_ratio": 1.5},
        "return_word_box": True, "text_rec_score_thresh": 0.0,
    }
    pages = [result]
    if mutation == "line_only":
        result.pop("text_word_boxes")
    elif mutation == "outer_cardinality":
        pages.append(result)
    elif mutation == "short_boxes":
        result["text_word_boxes"] = [[]]
    elif mutation == "out_of_frame":
        result["text_word_boxes"] = [[[1, 2, 101, 10]]]
    elif mutation == "preprocessed":
        result["model_settings"]["use_doc_preprocessor"] = True
    elif mutation == "wrong_detector_settings":
        result["text_det_params"]["max_side_limit"] = 960

    monkeypatch.setattr(paddle, "_create_predictor", lambda *args: (lambda _: (pages, (100, 100)), {}))
    adapter = paddle.PaddleAdapter.from_config(config, tmp_path)
    with pytest.raises(ValueError, match=diagnostic):
        adapter.recognize(b"image")


def test_model_change_after_preflight_prevents_initialization(config, tmp_path, monkeypatch):
    adapter = paddle.PaddleAdapter.from_config(config, tmp_path)
    (tmp_path / "det" / "inference.json").write_bytes(b"changed")
    monkeypatch.setattr(paddle, "_create_predictor", lambda *args: pytest.fail("unverified bytes reached OCR"))
    with pytest.raises(ValueError, match="SHA-256.*inference.json"):
        adapter.recognize(b"image")
