"""Exercise capture recipes through their pinned backends on a synthetic raster."""

from hashlib import sha256
from io import BytesIO
import json
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest

from scripts.lib.capture_recipes import (
    RasterPage, capture_page, derive_capture_seed, get_capture_recipe,
)
from scripts.lib.degradation_engine import DegradationEngine
from scripts.make_paired_views import photocopy_settings, write_photocopy


@pytest.fixture
def source():
    image = Image.new("RGB", (131, 167), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 10, 20, 21), fill="black")
    draw.rectangle((71, 131, 84, 148), fill="black")
    draw.line((10, 20, 120, 108), fill="#853118", width=2)
    return RasterPage(np.asarray(image)[..., ::-1], "a" * 64, 1, 137, (68.8, 87.6))


def test_source_hash_excludes_array_padding_and_binds_color_layout(source):
    expected = sha256(b'["medextract-raster-v1",131,167,"BGR"]\n' + source.pixels.tobytes()).hexdigest()
    assert source.source_raster_sha256 == expected
    contiguous = RasterPage(np.ascontiguousarray(source.pixels), source.pdf_sha256, 1, 137, source.pdf_size)
    assert contiguous.source_raster_sha256 == expected
    assert RasterPage(source.pixels[..., ::-1], source.pdf_sha256, 1, 137, source.pdf_size).source_raster_sha256 != expected


def test_seed_uses_canonical_sha_prefix_and_separates_page_view_and_revision():
    key = '[42,"rép",1,"scan",2]'.encode()
    expected = int.from_bytes(sha256(key).digest()[:8], "big")
    assert derive_capture_seed(42, "rép", 1, "scan", 2) == expected
    changed = [
        derive_capture_seed(42, "rép", 2, "scan", 2),
        derive_capture_seed(42, "rép", 1, "copy", 2),
        derive_capture_seed(42, "rép", 1, "scan", 1),
    ]
    assert len(set([*changed, expected])) == 4


def test_clean_encodes_once_and_matches_the_direct_quality_85_jpeg(source, tmp_path, monkeypatch):
    baseline = tmp_path / "direct.jpg"
    assert cv2.imwrite(str(baseline), source.pixels, [cv2.IMWRITE_JPEG_QUALITY, 85])
    encoded = []
    real = cv2.imencode

    def monitor(suffix, pixels, options):
        encoded.append((suffix, list(options)))
        return real(suffix, pixels, options)

    monkeypatch.setattr(cv2, "imencode", monitor)
    capture = capture_page(source, get_capture_recipe("clean-v2"), 123)
    assert capture.image_bytes == baseline.read_bytes()
    assert encoded == [(".jpg", [cv2.IMWRITE_JPEG_QUALITY, 85])]
    assert capture.sha256 == sha256(capture.image_bytes).hexdigest()
    assert capture.source_raster_sha256 == source.source_raster_sha256
    assert capture.seed_hex == "000000000000007b"
    assert capture.geometry_stages == ()
    assert (capture.recipe_id, capture.recipe_revision, capture.encoding) == ("clean-v2", 2, "JPEG")
    with Image.open(BytesIO(capture.image_bytes)) as decoded:
        assert decoded.size == (capture.width, capture.height) == (131, 167)


@pytest.mark.parametrize("seed", (123, 456, 2**64 - 1))
def test_photocopy_matches_the_frozen_encoder_and_records_the_choices(source, tmp_path, seed):
    image = Image.fromarray(source.pixels[..., ::-1])
    image.info["dpi"] = (source.dpi, source.dpi)
    baseline = tmp_path / "photocopy.jpg"
    write_photocopy(image, baseline, seed=seed)
    capture = capture_page(source, get_capture_recipe("photocopy-v1"), seed)
    assert capture.image_bytes == baseline.read_bytes()
    assert capture.source_raster_sha256 == source.source_raster_sha256
    assert capture.geometry_stages == ()
    fraction, blur, quality, resized_size = photocopy_settings(image.size, seed)
    operations = {operation["name"]: operation["parameters"] for operation in capture.operations}
    assert operations["resample_down"]["fraction"] == fraction
    assert operations["resample_down"]["size"] == list(resized_size)
    assert operations["gaussian_blur"]["radius"] == blur
    assert operations["jpeg_encode"]["quality"] == quality
    with Image.open(BytesIO(capture.image_bytes)) as decoded:
        assert decoded.mode == "L" and decoded.info["dpi"] == (137, 137)
        assert decoded.size == (capture.width, capture.height) == image.size


@pytest.mark.parametrize("tier", (0, 1, 2, 3, 4, "mixed", None))
def test_camera_uses_the_legacy_rng_stream_and_exposes_edge_geometry(source, tier):
    seed = 394
    rng = random.Random(seed)
    expected_tier = rng.choices(range(5), weights=(0.05, 0.20, 0.35, 0.25, 0.15), k=1)[0] if (
        tier is None or tier == "mixed"
    ) else tier
    expected = DegradationEngine().degrade(source.pixels, expected_tier, rng)
    success, encoded = cv2.imencode(".jpg", expected, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert success
    capture = capture_page(source, get_capture_recipe("camera-v1"), seed, camera_tier=tier)
    assert capture.image_bytes == encoded.tobytes()
    assert capture.resolved_tier == expected_tier
    json.dumps([capture.operations, capture.geometry_stages], allow_nan=False)
    stages = [op for op in capture.operations if op["applied"] and op["geometry"] == "projective"]
    if tier == 0:
        assert not stages and not capture.geometry_stages
    if tier == 2:
        assert [stage["name"] for stage in stages] == ["perspective", "rotation"]
    for operation, stage in zip(stages, capture.geometry_stages, strict=True):
        assert stage["name"] == operation["name"]
        assert stage["canvas"] == operation["canvas"]
        assert stage["clip"] == operation["clip"]
        center = np.asarray(operation["matrix"]) @ np.array([30.0 - 0.5, 56.0 - 0.5, 1.0])
        edge = np.asarray(stage["matrix"]) @ np.array([30.0, 56.0, 1.0])
        assert edge[:2] / edge[2] == pytest.approx(center[:2] / center[2] + 0.5)


@pytest.mark.parametrize("seed", (True, -1, 2**64))
def test_invalid_capture_seed_is_rejected(source, seed):
    with pytest.raises(ValueError, match="64-bit"):
        capture_page(source, get_capture_recipe("clean-v2"), seed)


def test_invalid_recipe_frame_and_tier_fail_closed(source):
    with pytest.raises(ValueError, match="capture recipe"):
        get_capture_recipe("camera-v99")
    with pytest.raises(ValueError, match="camera"):
        capture_page(source, get_capture_recipe("clean-v2"), 1, camera_tier=0)
    with pytest.raises(ValueError, match="tier"):
        capture_page(source, get_capture_recipe("camera-v1"), 1, camera_tier=True)
    with pytest.raises(ValueError, match="uint8 BGR"):
        RasterPage(source.pixels[..., 0], "a" * 64, 1, 137, source.pdf_size)
