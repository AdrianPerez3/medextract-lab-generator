"""R3.2 per-view projection records built from capture-v1 traces and v3 sidecars."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest


DIGEST = "a" * 64


def _cjson(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _shift(dx):
    return [[1.0, 0.0, float(dx)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _view(stages=(), *, page=1, size=(100, 100)):
    """A synthetic capture-v1 record on a 100×100 point page rendered at 72 DPI."""
    import numpy as np

    width, height = size
    transform = np.diag((width / 100, height / 100, 1.0))
    for matrix, _ in stages:
        transform = np.asarray(matrix) @ transform
    return {
        "capture_schema_version": 1, "report_id": "RPT_000000", "case_id": "case", "episode_id": "episode",
        "view_id": f"camera-v1-{page:032x}", "page": page, "dpi": 72,
        "source_pdf": {"path": "pdfs/RPT_000000.pdf", "sha256": DIGEST, "size_points": [100.0, 100.0]},
        "source_ground_truth_sha256": "b" * 64, "source_coordinates_sha256": "c" * 64,
        "source_raster_sha256": "d" * 64, "recipe_id": "camera-v1", "recipe_revision": 1,
        "seed_hex": "0" * 16, "resolved_tier": 2, "numpy_seed": 7, "operations": [],
        "path": f"images/camera-v1-{page:032x}.jpg", "sha256": "e" * 64, "encoding": "JPEG",
        "width": width, "height": height, "geometry_space": "image-pixel-edges",
        "geometry_stages": [{"name": f"warp-{index}", "matrix": matrix, "canvas": list(canvas),
                             "clip": [0, 0, *canvas]} for index, (matrix, canvas) in enumerate(stages, 1)],
        "pdf_to_image": transform.tolist(),
    }


def _sources(pages):
    """Visible, normalized and coordinate payloads for one report spanning the given pages."""
    labels, normalized, coordinate_pages = [], [], []
    index = 0
    for number, rows in enumerate(pages, 1):
        page_rows = []
        for top in rows:
            obs = f"obs-{index}"
            labels.append({"observation_id": obs, "loinc": "2345-7", "test_name": "Glucose", "value": "90.1",
                           "unit": "mg/dL", "reference_range": "", "flag": None, "panel": "Specimen"})
            normalized.append({"observation_id": obs, "loinc": "2345-7",
                               "result": {"kind": "quantity", "value": "90.1", "unit": "mg/dL"}})
            page_rows.append({"result_index": index, "loinc": "2345-7", "observation_id": obs,
                              "bbox": [10, top, 90, top + 10],
                              "cells": {"test_name": [10, top, 40, top + 10], "value": [40, top, 70, top + 10],
                                        "unit": [70, top, 90, top + 10]}})
            index += 1
        coordinate_pages.append({"page": number, "width": 100, "height": 100, "rows": page_rows})
    coordinates = {"schema_version": 2, "report_id": "RPT_000000", "coordinate_space": "pdf_points_top_left",
                   "ground_truth_sha256": "b" * 64, "pages": coordinate_pages}
    return labels, normalized, coordinates


def _project(view, sources, **overrides):
    from scripts.lib.capture_geometry import project_view

    labels, normalized, coordinates = sources
    context = {"reports_sha256": "f" * 64, "normalized_ground_truth_sha256": "9" * 64, "page_count": 1,
               "capture_record_sha256": "8" * 64, "requested_tier": 2, "recipe_parameters": {}}
    context.update(overrides)
    return project_view(view, labels, normalized, coordinates, **context)


def test_report_grouping_is_stable_page_independent_and_independently_reproducible():
    from scripts.lib.capture_geometry import report_view_id, source_report_group_id

    group = source_report_group_id("f" * 64, "RPT_000000", DIGEST)
    expected = sha256(_cjson(["medextract-source-report-group-v1", "f" * 64, "RPT_000000", DIGEST])).hexdigest()
    assert group == "srg-" + expected[:32]
    view = report_view_id(group, "camera-v1", 1, 137, "mixed")
    expected_view = sha256(_cjson(["medextract-report-view-v1", group, "camera-v1", 1, 137, "mixed"])).hexdigest()
    assert view == "rv-" + expected_view[:32]
    # The grouping key changes with any capture setting but never with the page.
    assert len({view, report_view_id(group, "camera-v1", 1, 144, "mixed"),
                report_view_id(group, "camera-v1", 1, 137, 2), report_view_id(group, "clean-v2", 2, 137, None)}) == 4
    assert source_report_group_id("f" * 64, "RPT_000000_v2", DIGEST) != group


def test_clean_raster_size_is_recovered_from_bound_matrix_and_rejects_drift_beyond_tolerance():
    from scripts.lib.capture_geometry import clean_raster_size

    view = _view(((_shift(3), (100, 100)),))
    assert clean_raster_size(view) == (100, 100)
    # One ulp is what another BLAS/FMA build may produce for the same product; strict replay checks it exactly.
    rounded = deepcopy(view)
    rounded["pdf_to_image"][0][0] = float.fromhex("0x1.0000000000001p+0")
    assert clean_raster_size(rounded) == (100, 100)
    drifted = deepcopy(view)
    drifted["pdf_to_image"][0][2] += 1e-6
    with pytest.raises(ValueError, match="pdf_to_image"):
        clean_raster_size(drifted)
    integral = deepcopy(view)
    integral["pdf_to_image"][2][2] = 1
    with pytest.raises(ValueError, match="pdf_to_image"):
        clean_raster_size(integral)
    floating = deepcopy(view)
    floating["width"] = 100.0
    with pytest.raises(ValueError, match="integers"):
        clean_raster_size(floating)
    # PDFium rounds each rendered axis up; a recorded raster wider than ceil(points × dpi/72) is foreign.
    wrong = _view(size=(101, 100))
    wrong["pdf_to_image"] = [[1.01, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="raster size"):
        clean_raster_size(wrong)


def test_intermediate_crop_stays_lost_after_a_compensating_warp():
    # Stage 1 moves the page 45 px right on a 100 px canvas and crops; stage 2 moves it back.
    # The composite matrix is the identity, so a composite-only projection would claim the full cell.
    view = _view(((_shift(45), (100, 100)), (_shift(-45), (100, 100))))
    assert view["pdf_to_image"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    record = _project(view, _sources([[20]]))
    row = record["rows"][0]
    value, unit = row["cells"]["value"], row["cells"]["unit"]
    assert value["geometry_state"] == "partial" and value["clipped_stages"] == [1]
    assert value["polygon"] == [[40.0, 20.0], [55.0, 20.0], [55.0, 30.0], [40.0, 30.0]]
    assert value["empty_reason"] is None
    assert unit["geometry_state"] == "outside" and unit["polygon"] == [] and unit["empty_reason"] == "outside_canvas"
    assert row["cells"]["test_name"]["geometry_state"] == "complete"
    assert row["scoring_eligible"] is False and row["region"]["geometry_state"] == "partial"
    assert record["counts"]["cells_partial"] == 1 and record["counts"]["cells_outside"] == 1


def test_identity_view_keeps_full_rectangles_and_declares_layers_separately():
    record = _project(_view(), _sources([[20]]))
    row = record["rows"][0]
    assert row["cells"]["value"] == {
        "source_box": [40, 20, 70, 30], "content": "printed", "geometry_state": "complete",
        "polygon": [[40.0, 20.0], [70.0, 20.0], [70.0, 30.0], [40.0, 30.0]], "clipped_stages": [],
        "empty_reason": None}
    assert row["scoring_eligible"] is True and row["result_kind"] == "quantity"
    assert record["legibility"] == "not_assessed"
    assert record["geometry_policy_id"] == "conservative-complete-cells-v1"
    assert record["page_region"]["geometry_state"] == "complete"


def test_rows_join_by_result_index_and_observation_not_by_repeated_loinc():
    from scripts.lib.capture_geometry import project_view

    labels, normalized, coordinates = _sources([[20], [20]])
    view = _view(page=2)
    record = _project(view, (labels, normalized, coordinates), page_count=2)
    assert [(row["result_index"], row["observation_id"]) for row in record["rows"]] == [(1, "obs-1")]
    swapped = deepcopy(coordinates)
    swapped["pages"][1]["rows"][0]["observation_id"] = "obs-0"
    with pytest.raises(ValueError, match="observation"):
        _project(view, (labels, normalized, swapped), page_count=2)
    wrong_code = deepcopy(normalized)
    wrong_code[1]["loinc"] = "14749-6"
    with pytest.raises(ValueError, match="LOINC"):
        _project(view, (labels, wrong_code, coordinates), page_count=2)
    assert callable(project_view)


def test_sidecar_page_frame_must_match_recorded_pdf_frame():
    labels, normalized, coordinates = _sources([[20]])
    coordinates["pages"][0]["width"] = 100.01
    with pytest.raises(ValueError, match="frame"):
        _project(_view(), (labels, normalized, coordinates))


@pytest.mark.parametrize("tier", (1, 2, 3))
def test_rendered_anchors_reproject_through_the_camera_recipe_within_half_a_pixel(tier):
    """Known dark disks pass through the production camera-v1 recipe, including blur and JPEG.

    Tier 4 adds finger occlusion and heavy motion blur. Those change legibility and bias a
    photometric centroid, so they belong to legibility evidence rather than this geometry gate.
    """
    from math import hypot

    import cv2
    import numpy as np

    from scripts.lib.capture_recipes import RasterPage, capture_page, get_capture_recipe
    from scripts.lib.report_geometry import build_projection

    width, height, pdf = 1165, 1507, (612.0, 792.0)  # Letter rendered at 137 DPI
    anchors = [(x, y) for x in (80, 306, 532) for y in (90, 396, 702)]
    pixels = np.full((height, width, 3), 255, np.uint8)
    rows, columns = np.mgrid[0:height, 0:width]
    for x, y in anchors:
        center = (x * width / pdf[0], y * height / pdf[1])
        pixels[(columns + 0.5 - center[0]) ** 2 + (rows + 0.5 - center[1]) ** 2 <= 49] = 0
    measured = 0
    for seed in (1000, 1004):
        captured = capture_page(RasterPage(pixels, DIGEST, 1, 137, pdf), get_capture_recipe("camera-v1"), seed,
                                camera_tier=tier)
        assert captured.geometry_stages, "the control must exercise recorded warps"
        image = cv2.imdecode(np.frombuffer(captured.image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE).astype(float)
        projection = build_projection(pdf, (width, height),
                                      [(stage["matrix"], stage["canvas"]) for stage in captured.geometry_stages])
        for anchor in anchors:
            predicted = projection.forward(anchor)
            if predicted is None:
                continue
            left, top = int(predicted[0]) - 14, int(predicted[1]) - 14
            if left < 0 or top < 0 or left + 29 > image.shape[1] or top + 29 > image.shape[0]:
                continue
            window = image[top:top + 29, left:left + 29]
            border = np.concatenate((window[0], window[-1], window[:, 0], window[:, -1]))
            weight = np.clip(np.median(border) - window, 0, None)
            weight[weight < 0.5 * weight.max()] = 0
            ys, xs = np.mgrid[0:29, 0:29]
            found = (float((weight * (xs + 0.5)).sum() / weight.sum() + left),
                     float((weight * (ys + 0.5)).sum() / weight.sum() + top))
            assert hypot(found[0] - predicted[0], found[1] - predicted[1]) <= 0.5
            back = projection.inverse(found)
            assert hypot((back[0] - anchor[0]) * width / pdf[0], (back[1] - anchor[1]) * height / pdf[1]) <= 0.5
            measured += 1
    assert measured >= 8


def test_tuple_eligibility_needs_printed_name_and_value():
    labels, normalized, coordinates = _sources([[20]])
    labels[0]["value"] = ""
    record = _project(_view(), (labels, normalized, coordinates))
    row = record["rows"][0]
    assert row["cells"]["value"]["geometry_state"] == "complete" and row["cells"]["value"]["content"] == "blank"
    assert row["scoring_eligible"] is False and record["counts"]["rows_eligible"] == 0


def test_only_polygon_shape_errors_become_degenerate_cells():
    from scripts.lib.capture_geometry import _polygon_record
    from scripts.lib.report_geometry import ProjectedPolygon

    class Collinear:
        def project_polygon(self, vertices):
            return ProjectedPolygon(((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)), ())

    assert _polygon_record(Collinear(), [0, 0, 2, 2], (10, 10)) == {
        "source_box": [0, 0, 2, 2], "geometry_state": "degenerate", "polygon": [], "clipped_stages": [],
        "empty_reason": "degenerate_polygon"}
    with pytest.raises(ValueError, match="integer"):
        _polygon_record(Collinear(), [0, 0, 2, 2], (10.0, 10))
