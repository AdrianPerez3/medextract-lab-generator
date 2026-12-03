"""Verify registered geometry against analytical points and real raster markers."""

from math import hypot

import pytest

from scripts.lib.lab_row_geometry import build_geometry


def rectangle(left, top, right, bottom):
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def test_geometry_identity_and_measured_width_height_ratios():
    from scripts.lib.report_geometry import build_projection

    projection = build_projection((595, 842), (1133, 1603))
    source = (297.5, 421)
    assert projection.forward(source) == (566.5, 801.5)
    assert projection.inverse((566.5, 801.5)) == source
    projected = projection.project_polygon(rectangle(0, 0, 595, 842))
    assert projected.polygon == rectangle(0, 0, 1133, 1603)
    assert projected.clipped_stages == () and projected.empty_reason is None


def test_non_commuting_camera_transforms_reproject_in_order():
    from scripts.lib.report_geometry import build_projection

    perspective = ((1, 0.25, 3), (0.1, 1, 2), (0.002, 0.001, 1))
    rotation = ((0, -1, 90), (1, 0, 0), (0, 0, 1))
    projection = build_projection((80, 40), (120, 100), ((perspective, (120, 100)), (rotation, (100, 120))))
    # (12,8) is (18,20) on the clean raster. The first step divides by
    # 1 + 18*.002 + 20*.001. The second step is (90 - y, x).
    expected = (90 - 23.8 / 1.056, 26 / 1.056)
    assert projection.forward((12, 8)) == pytest.approx(expected)
    assert projection.inverse(expected) == pytest.approx((12, 8))


def test_polygon_clipping_keeps_earlier_warp_crop():
    from scripts.lib.report_geometry import build_projection

    right = ((1, 0, 60), (0, 1, 0), (0, 0, 1))
    left = ((1, 0, -60), (0, 1, 0), (0, 0, 1))
    projection = build_projection((100, 100), (100, 100), ((right, (100, 100)), (left, (100, 100))))
    # The composed matrix is the identity. The first canvas nevertheless
    # crops everything with source x > 40, even if the second moves it back.
    clipped = projection.project_polygon(rectangle(30, 5, 60, 25))
    assert set(clipped.polygon) == set(rectangle(30, 5, 40, 25))
    assert clipped.clipped_stages == (1,) and clipped.empty_reason is None
    assert projection.forward((35, 15)) == projection.inverse((35, 15)) == (35, 15)
    assert projection.forward((50, 15)) is None and projection.inverse((50, 15)) is None
    empty = projection.project_polygon(rectangle(40, 5, 45, 25))
    assert empty.polygon == () and empty.clipped_stages == (1,) and empty.empty_reason == "outside_canvas"
    assert projection.project_polygon(()).empty_reason == "empty_source"


@pytest.mark.parametrize("matrix, reason", (
    (((1, 0, 0), (0, 1, 0), (0, 0, float("inf"))), "finite"),
    (((1, 0, 0), (0, 0, 0), (0, 0, 1)), "singular"),
    (((1, 0, 0), (0, 1, 0), (-0.02, 0, 1)), "horizon"),
    (((1, 0, 0), (0, 1, 0), (-1, 0, 100)), "horizon"),
))
def test_reject_nonfinite_singular_and_horizon_crossing_matrices(matrix, reason):
    from scripts.lib.report_geometry import build_projection

    with pytest.raises(ValueError, match=reason):
        build_projection((100, 100), (100, 100), ((matrix, (150, 150)),))


def test_scoring_rejects_point_in_envelope_only():
    from scripts.lib.report_geometry import build_projection

    shear = ((1, 1, 0), (0, 1, 0), (0, 0, 1))
    projection = build_projection((100, 100), (100, 100), ((shear, (100, 100)),))
    cell = projection.project_polygon(rectangle(0, 10, 10, 20))
    geometry = build_geometry((100, 100), ((0, "value", cell.polygon),))
    assert cell.polygon == ((10, 10), (20, 10), (30, 20), (20, 20))
    assert geometry.locate((12, 19)) == (None, None, "outside_cell")
    assert geometry.locate((19, 19)) == (None, None, "boundary")
    assert geometry.locate((22, 19)) == (0, "value", "inside")


def test_forward_and_inverse_match_real_opencv_warped_marker():
    import cv2
    import numpy as np

    from scripts.lib.report_geometry import build_projection

    canvas = (160, 120)
    native_center = (57, 41)
    image = np.zeros((canvas[1], canvas[0]), dtype=np.uint8)
    cv2.circle(image, native_center, 3, 255, -1)
    perspective = np.array(((1, 0.06, 4), (0.03, 1, 2), (0.0004, 0.0003, 1)))
    rotation = np.vstack((cv2.getRotationMatrix2D((80, 60), 12, 1), (0, 0, 1)))
    first = cv2.warpPerspective(image, perspective, canvas, flags=cv2.INTER_LINEAR)
    final = cv2.warpPerspective(first, rotation, canvas, flags=cv2.INTER_LINEAR)
    moments = cv2.moments(final)
    measured = tuple(moments[key] / moments["m00"] + 0.5 for key in ("m10", "m01"))

    # OpenCV indexes pixel centers at integer coordinates. The continuous
    # edge frame moves them to halves, independently of the scorer kernel.
    into_centers = np.array(((1, 0, -0.5), (0, 1, -0.5), (0, 0, 1)))
    into_edges = np.array(((1, 0, 0.5), (0, 1, 0.5), (0, 0, 1)))
    stages = tuple(((into_edges @ model @ into_centers).tolist(), canvas) for model in (perspective, rotation))
    projection = build_projection((80, 80), canvas, stages)
    source = ((native_center[0] + 0.5) / 2, (native_center[1] + 0.5) / 1.5)
    assert hypot(*(a - b for a, b in zip(projection.forward(source), measured))) <= 0.5
    inverse = projection.inverse(measured)
    assert hypot((inverse[0] - source[0]) * 2, (inverse[1] - source[1]) * 1.5) <= 0.5
