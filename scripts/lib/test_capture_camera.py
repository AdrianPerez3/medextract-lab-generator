"""Verify that camera receipts describe the actual seeded raster operations."""

import json
from math import hypot
from random import Random

import cv2
import numpy as np
import pytest

from scripts.lib.degradation_engine import DegradationEngine
from scripts.lib.report_geometry import build_projection


@pytest.mark.parametrize("tier", range(5))
@pytest.mark.parametrize("grayscale", (False, True))
def test_camera_trace_preserves_legacy_pixels_and_rng_state(tier, grayscale):
    values = np.arange(99 * 131, dtype=np.uint16).reshape(99, 131).astype(np.uint8)
    image = values if grayscale else np.stack((values, values ^ 37, values ^ 91), axis=-1)
    original = image.copy()
    engine = DegradationEngine()
    old_rng, trace_rng = Random(42), Random(42)
    plain = engine.degrade(image, tier, old_rng)
    traced, trace = engine.degrade_with_trace(image, tier, trace_rng)
    np.testing.assert_array_equal(traced, plain)
    np.testing.assert_array_equal(image, original)
    assert trace_rng.getstate() == old_rng.getstate()
    assert trace["tier"] == tier and trace["numpy_seed"] == 478163327
    assert json.loads(json.dumps(trace, allow_nan=False)) == trace
    operations = trace["operations"]
    assert all(set(operation) >= {"name", "applied", "geometry"} for operation in operations)
    assert operations[-2 if grayscale else -1]["name"] == "jpeg_roundtrip"
    if grayscale:
        assert (operations[0]["name"], operations[-1]["name"]) == ("grayscale_to_bgr", "bgr_to_grayscale")
    if tier == 0:
        assert [operation["name"] for operation in operations if operation["geometry"] == "projective"] == []
    if tier == 4:
        by_name = {operation["name"]: operation for operation in operations}
        assert by_name["finger_occlusion"]["geometry"] == "identity"
        assert by_name["resolution_loss"]["intermediate_canvas"] == [65, 49]
        assert by_name["resolution_loss"]["canvas"] == [131, 99]


def test_seed_18_records_skipped_rotation_and_corner_blur_without_sampling_again():
    image = np.full((99, 131, 3), 230, dtype=np.uint8)
    engine = DegradationEngine()
    rng, comparison = Random(18), Random(18)
    tracked, trace = engine.degrade_with_trace(image, 1, rng)
    np.testing.assert_array_equal(tracked, engine.degrade(image, 1, comparison))
    assert rng.getstate() == comparison.getstate()
    assert trace["numpy_seed"] == 778526663
    steps = {operation["name"]: operation for operation in trace["operations"]}
    assert list(steps) == ["perspective", "rotation", "corner_blur", "brightness_contrast", "vignette", "jpeg_roundtrip"]
    assert steps["rotation"] == {"name": "rotation", "applied": False, "geometry": "identity",
                                 "angle_deg": pytest.approx(-0.08090983940742724),
                                 "reason": "angle_below_threshold"}
    assert steps["corner_blur"] == {"name": "corner_blur", "applied": False, "geometry": "identity",
                                    "sigma_pixels": pytest.approx(0.4583311147008101),
                                    "reason": "sigma_below_threshold"}


def test_trace_matrices_are_the_actual_opencv_warps_and_project_the_marker(monkeypatch):
    applied = []

    def observe(function, name):
        def wrapper(image, matrix, size, **kwargs):
            result = function(image, matrix, size, **kwargs)
            recorded_matrix = matrix.tolist()
            if name == "rotation":
                recorded_matrix.append([0.0, 0.0, 1.0])
            applied.append((name, recorded_matrix, size, kwargs, result.copy()))
            return result
        return wrapper

    monkeypatch.setattr(cv2, "warpPerspective", observe(cv2.warpPerspective, "perspective"))
    monkeypatch.setattr(cv2, "warpAffine", observe(cv2.warpAffine, "rotation"))
    width, height = 179, 131
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(image, (67, 56), 4, (255, 255, 255), -1)
    _, trace = DegradationEngine().degrade_with_trace(image, 3, Random(42))
    warps = [operation for operation in trace["operations"] if operation["geometry"] == "projective"]
    assert [op["name"] for op in warps] == ["perspective", "rotation"]
    for step, (name, matrix, canvas, kwargs, _) in zip(warps, applied, strict=True):
        assert step["applied"] is True and step["name"] == name
        assert step["matrix"] == matrix
        assert step["canvas"] == list(canvas) == [width, height]
        assert step["clip"] == [0, 0, width, height]
        assert step["interpolation"] == "linear" and kwargs["flags"] == cv2.INTER_LINEAR
        assert step["border_mode"] == "constant" and kwargs["borderMode"] == cv2.BORDER_CONSTANT
        assert step["border_bgr"] == list(kwargs["borderValue"])

    into_centers = np.array(((1, 0, -0.5), (0, 1, -0.5), (0, 0, 1)))
    into_edges = np.array(((1, 0, 0.5), (0, 1, 0.5), (0, 0, 1)))
    stages = [((into_edges @ stage["matrix"] @ into_centers).tolist(), stage["canvas"]) for stage in warps]
    projection = build_projection((width, height), (width, height), stages)
    source = (67.5, 56.5)
    # Sample the actual warp output before the later tone and blur steps.
    weights = np.maximum(applied[-1][-1][:, :, 0].astype(np.float64) - 190, 0)
    moments = cv2.moments(weights)
    measured = tuple(moments[key] / moments["m00"] + 0.5 for key in ("m10", "m01"))
    assert hypot(*(a - b for a, b in zip(projection.forward(source), measured))) <= 0.5
    assert hypot(*(a - b for a, b in zip(projection.inverse(measured), source))) <= 0.5


def test_tier4_trace_binds_actual_occlusion_resize_and_jpeg_parameters(monkeypatch):
    calls = {name: [] for name in ("ellipse", "resize", "imencode")}

    def observe(function, name):
        def wrapper(*args, **kwargs):
            calls[name].append((args[1:], kwargs))
            return function(*args, **kwargs)
        return wrapper

    for name in calls:
        monkeypatch.setattr(cv2, name, observe(getattr(cv2, name), name))
    image = np.full((99, 131, 3), 235, dtype=np.uint8)
    _, trace = DegradationEngine().degrade_with_trace(image, 4, Random(42))
    operations = {step["name"]: step for step in trace["operations"]}

    (ellipse_args, _), = calls["ellipse"]
    center, axes, angle, start, end, fill, thickness, line = ellipse_args
    occlusion = operations["finger_occlusion"]
    assert (occlusion["center"], occlusion["axes"], occlusion["angle_deg"], occlusion["fill_bgr"]) == (
        list(center), list(axes), angle, list(fill),
    )
    assert (start, end, thickness, line) == (0, 360, -1, cv2.LINE_AA)

    resize = operations["resolution_loss"]
    assert calls["resize"] == [((tuple(resize["intermediate_canvas"]),), {"interpolation": cv2.INTER_AREA}),
                               ((tuple(resize["canvas"]),), {"interpolation": cv2.INTER_LINEAR})]
    assert resize["geometry"] == "identity"
    # The first positional argument to imencode is the extension, before the image.
    (encode_args, _), = calls["imencode"]
    _, params = encode_args
    assert params == [int(cv2.IMWRITE_JPEG_QUALITY), operations["jpeg_roundtrip"]["quality"]]
