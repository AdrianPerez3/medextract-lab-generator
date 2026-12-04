"""Pinned PP-OCRv5 CPU word extraction from verified local model artifacts."""

from collections.abc import Mapping
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


ADAPTER_ID = "paddle-ppocrv5-cpu-v1"
_PACKAGE_VERSIONS = {"paddleocr": "3.7.0", "paddlex": "3.7.2", "paddlepaddle": "3.3.1"}
_MODELS = {"detection": "PP-OCRv5_mobile_det", "recognition": "latin_PP-OCRv5_mobile_rec"}
_DIRECTORY_KEYS = {"detection": "text_detection_model_dir", "recognition": "text_recognition_model_dir"}
_MODEL_FILES = ("inference.json", "inference.pdiparams", "inference.yml")
_DEFAULT_SETTINGS = {
    "cpu_threads": 2,
    "text_recognition_batch_size": 6,
    "text_det_limit_side_len": 64,
    "text_det_limit_type": "min",
    "text_det_max_side_limit": 4000,
    "text_det_thresh": 0.3,
    "text_det_box_thresh": 0.6,
    "text_det_unclip_ratio": 1.5,
    "text_rec_score_thresh": 0.0,
}
_RAW_FIELDS = (
    "text_word", "text_word_boxes", "rec_texts", "rec_scores", "rec_boxes", "rec_polys", "dt_polys",
    "model_settings", "text_det_params", "return_word_box", "text_rec_score_thresh",
)


def _settings(config):
    settings = {key: config.get(key, default) for key, default in _DEFAULT_SETTINGS.items()}
    for key in ("cpu_threads", "text_recognition_batch_size", "text_det_limit_side_len"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"Paddle {key} must be a positive integer")
    if settings["text_det_limit_type"] not in ("min", "max"):
        raise ValueError("Paddle text_det_limit_type must be min or max")
    max_side = settings["text_det_max_side_limit"]
    if (type(max_side) is not int or max_side != 4000 or settings["text_det_limit_side_len"] > max_side):
        raise ValueError("Paddle 3.7 requires the resolved 4000-pixel detection limit")
    for key in ("text_det_thresh", "text_det_box_thresh", "text_rec_score_thresh", "text_det_unclip_ratio"):
        value = settings[key]
        if (type(value) not in (int, float) or not 0 <= value < float("inf")
                or (value > 1 if key != "text_det_unclip_ratio" else value == 0)):
            raise ValueError(f"Invalid Paddle {key}")
    return settings


def _create_predictor(assets, settings):
    # Explicit local model copies supply all dependencies for this pipeline.
    # PaddleX otherwise checks online model providers even with local weights.
    flag = "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"
    previous = os.environ.get(flag)
    os.environ[flag] = "True"
    try:
        import cv2
        import numpy as np
        from paddleocr import PaddleOCR

        kwargs = {name: value for name, value in settings.items() if name != "text_det_max_side_limit"}
        model = PaddleOCR(
            text_detection_model_name=_MODELS["detection"],
            text_detection_model_dir=str(assets["detection"]),
            text_recognition_model_name=_MODELS["recognition"],
            text_recognition_model_dir=str(assets["recognition"]),
            device="cpu",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            return_word_box=True,
            **kwargs,
        )
    finally:
        if previous is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = previous

    def predict(image_bytes):
        try:
            image = cv2.imdecode(
                np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
        except cv2.error as exc:
            raise ValueError(f"Paddle image decode failed: {exc}") from exc
        if image is None:
            raise ValueError("Paddle could not decode the source image")
        height, width = image.shape[:2]
        pages = [item.json["res"] for item in model.predict(image)]
        return pages, (width, height)

    return predict, {"opencv": cv2.__version__, "numpy": np.__version__}


def _word_output(pages, size, settings):
    if len(pages) != 1 or not isinstance(pages[0], Mapping):
        raise ValueError("Expected one Paddle result for the single page")
    result = pages[0]
    if result.get("return_word_box") is not True or any(name not in result for name in ("text_word", "text_word_boxes")):
        raise ValueError("Paddle result lacks native word boxes")
    preprocessing = result.get("model_settings", {})
    if preprocessing != {"use_doc_preprocessor": False, "use_textline_orientation": False}:
        raise ValueError("Paddle preprocessing changed the native coordinate frame")
    expected_det = {name: settings[f"text_det_{name}"] for name in (
        "limit_side_len", "limit_type", "max_side_limit", "thresh", "box_thresh", "unclip_ratio"
    )}
    if result.get("text_det_params") != expected_det or result.get("text_rec_score_thresh") != settings["text_rec_score_thresh"]:
        raise ValueError("Paddle resolved detector settings or recognition threshold differ from configuration")
    texts, boxes = result["text_word"], result["text_word_boxes"]
    line_texts = result.get("rec_texts")
    if (not all(isinstance(value, list) for value in (texts, boxes, line_texts))
            or len(texts) != len(boxes) or len(texts) != len(line_texts)):
        raise ValueError("Paddle line and word box counts differ")
    words = []
    width, height = size
    for row_texts, row_boxes in zip(texts, boxes, strict=True):
        if not isinstance(row_texts, list) or not isinstance(row_boxes, list) or len(row_texts) != len(row_boxes):
            raise ValueError("Paddle word box counts differ in a recognized line")
        for text, box in zip(row_texts, row_boxes, strict=True):
            if not isinstance(text, str):
                raise ValueError("Expected a literal Paddle word")
            if not text.strip():
                continue
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(value) not in (int, float) or not isfinite(value) for value in box)):
                raise ValueError("Expected a finite Paddle word box [left, top, right, bottom]")
            left, top, right, bottom = box
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("Paddle word box lies outside native image bounds or has no area")
            words.append((text, box))
    raw = {key: result[key] for key in _RAW_FIELDS if key in result}
    raw["native_size"] = list(size)
    data = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return data.encode("utf-8"), words


class PaddleAdapter:
    """Run local PP-OCRv5 CPU weights and return native pixel words."""

    def __init__(self, directories, model_hashes, settings):
        self._directories = directories
        self._model_hashes = model_hashes
        self._settings = settings
        self._stage = None
        self._predict = None
        self._runtime = {}

    @classmethod
    def from_config(cls, config, config_dir):
        required = {"adapter_id", "model_sha256", "package_versions", *_DIRECTORY_KEYS.values()}
        if (not isinstance(config, dict) or not required <= config.keys()
                or config.keys() - required - _DEFAULT_SETTINGS.keys() or config["adapter_id"] != ADAPTER_ID):
            raise ValueError("Invalid Paddle adapter configuration")
        if config["package_versions"] != _PACKAGE_VERSIONS:
            raise ValueError("Paddle package_versions must match the pinned adapter versions")
        inventory = config["model_sha256"]
        if not isinstance(inventory, dict) or inventory.keys() != _MODELS.keys():
            raise ValueError("Paddle model_sha256 must provide the exact detection and recognition inventory")
        directories, hashes = {}, {}
        for role, key in _DIRECTORY_KEYS.items():
            directory = config[key]
            if not isinstance(directory, str) or not directory.strip():
                raise ValueError(f"Paddle {key} must declare a local directory")
            directories[role] = (Path(config_dir) / directory).resolve()
            members = inventory[role]
            if (not isinstance(members, dict) or members.keys() != set(_MODEL_FILES)
                    or any(not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None
                           for value in members.values())):
                raise ValueError(f"Invalid Paddle {role} model hash inventory")
            hashes[role] = dict(members)
        adapter = cls(directories, hashes, _settings(config))
        adapter.verify_assets()
        return adapter

    def _read_models(self, target=None):
        for role, directory in self._directories.items():
            for name in _MODEL_FILES:
                path = directory / name
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Paddle {role} model file missing or nonregular: {name}")
                data = path.read_bytes()
                if sha256(data).hexdigest() != self._model_hashes[role][name]:
                    raise ValueError(f"Paddle {role} model SHA-256 mismatch: {name}")
                if target is not None:
                    (target[role] / name).write_bytes(data)

    def verify_assets(self):
        self._read_models()
        for package, expected in _PACKAGE_VERSIONS.items():
            try:
                loaded = version(package)
            except PackageNotFoundError as exc:
                raise ValueError(f"Required Paddle package {package} version {expected} is missing") from exc
            if loaded != expected:
                raise ValueError(f"Unexpected Paddle version for {package}: expected {expected}, found {loaded}")

    @property
    def provenance(self):
        return {
            "adapter_id": ADAPTER_ID,
            "device": "cpu",
            "package_versions": dict(_PACKAGE_VERSIONS),
            "model_names": dict(_MODELS),
            "model_sha256": {role: dict(files) for role, files in self._model_hashes.items()},
            "settings": dict(self._settings),
            "preprocessing": "native-BGR-decode-exif-ignored",
            "orientation_classify": False,
            "doc_unwarping": False,
            "textline_orientation": False,
            "enable_mkldnn": False,
            "return_word_box": True,
            **self._runtime,
        }

    def recognize(self, image_bytes):
        if self._predict is None:
            stage = TemporaryDirectory(prefix="medextract-paddle-models-")
            targets = {role: Path(stage.name) / model for role, model in _MODELS.items()}
            try:
                for directory in targets.values():
                    directory.mkdir()
                self._read_models(target=targets)
                self._predict, self._runtime = _create_predictor(targets, self._settings)
            except BaseException:
                stage.cleanup()
                raise
            self._stage = stage
        records, size = self._predict(image_bytes)
        return _word_output(records, size, self._settings)
