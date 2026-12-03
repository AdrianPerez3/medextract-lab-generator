"""Versioned per-view page, row and cell geometry for detached capture-v1 bundles (R3.2).

Each projection record maps one retained PDF page view to the final image through the
recorded, ordered capture stages. Source cells come from the dataset's coordinate sidecar,
rows join by ``result_index`` and ``observation_id``, and every polygon is clipped at every
stage canvas. Geometry state, printed content, result kind and legibility stay separate.
"""

from hashlib import sha256
import json
from math import ceil, isfinite

from .lab_row_geometry import build_geometry
from .report_geometry import build_projection


PROJECTION_SCHEMA_VERSION = 1
PROJECTION_POLICY_ID = "medextract-capture-projection-v1"
GEOMETRY_POLICY_ID = "conservative-complete-cells-v1"
GEOMETRY_SPACE = "image-pixel-edges"
RASTER_DIGEST_RULE = "medextract-raster-v1"
FRAME_TOLERANCE_POINTS = 0.001
CELL_ROLES = ("test_name", "value", "unit", "reference_range", "flag", "previous_value")
ELIGIBILITY_ROLES = ("test_name", "value")
PROFILE_FIELDS = ("report_profile", "template_family_id", "layout_id", "layout_revision")
# Structural readback recomputes trace-derived matrices with NumPy, whose matmul rounding (FMA, BLAS
# build) differs across hosts. Exact equality is enforced by strict replay on the pinned runtime.
MATRIX_REL_TOLERANCE = 1e-12
MATRIX_ABS_TOLERANCE = 1e-9
_GROUP_RULE = "medextract-source-report-group-v1"
_VIEW_RULE = "medextract-report-view-v1"
_HEX = frozenset("0123456789abcdef")


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def matrices_close(stored, computed):
    """Stored entries are finite floats within the declared tolerance of a recomputed 3×3 matrix."""
    from math import isclose

    return (isinstance(stored, list) and len(stored) == 3 and len(computed) == 3
            and all(isinstance(row, list) and len(row) == 3 for row in stored)
            and all(type(value) is float and isfinite(value)
                    and isclose(value, other, rel_tol=MATRIX_REL_TOLERANCE, abs_tol=MATRIX_ABS_TOLERANCE)
                    for row, other_row in zip(stored, computed) for value, other in zip(row, other_row)))


def _digest(value, label):
    if not is_sha256(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def source_report_group_id(reports_sha256: str, report_id: str, pdf_sha256: str) -> str:
    """Group every page of one retained report issue in one source dataset."""
    key = [_GROUP_RULE, _digest(reports_sha256, "Source manifest digest"), _text(report_id, "Report ID"),
           _digest(pdf_sha256, "Source PDF digest")]
    return "srg-" + sha256(canonical_json(key)).hexdigest()[:32]


def report_view_id(group_id: str, recipe_id: str, recipe_revision: int, dpi: int, requested_tier) -> str:
    """Name one report captured under one bundle's settings, independent of its pages."""
    if (not isinstance(group_id, str) or not group_id.startswith("srg-") or type(recipe_revision) is not int
            or recipe_revision < 1 or type(dpi) is not int or dpi < 1
            or not (requested_tier is None or requested_tier == "mixed" or type(requested_tier) is int)):
        raise ValueError("Invalid report view grouping inputs")
    key = [_VIEW_RULE, group_id, _text(recipe_id, "Recipe ID"), recipe_revision, dpi, requested_tier]
    return "rv-" + sha256(canonical_json(key)).hexdigest()[:32]


def _frame(values, label):
    if (not isinstance(values, list) or len(values) != 2
            or not all(type(value) in (int, float) and isfinite(value) and value > 0 for value in values)):
        raise ValueError(f"{label} must contain two positive finite numbers")
    return tuple(values)


def _stage_pairs(view):
    stages = view["geometry_stages"]
    if not isinstance(stages, list):
        raise ValueError("Capture geometry stages must be a list")
    pairs = []
    for stage in stages:
        if not isinstance(stage, dict) or not {"matrix", "canvas"} <= stage.keys():
            raise ValueError("Each capture geometry stage needs a matrix and canvas")
        pairs.append((stage["matrix"], stage["canvas"]))
    return pairs


def _matrix(value):
    import numpy as np

    if (not isinstance(value, list) or len(value) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in value)
            or any(type(item) not in (int, float) or not isfinite(item) for row in value for item in row)):
        raise ValueError("Capture matrices must be finite 3 by 3 arrays")
    return np.asarray(value, dtype=np.float64)


def clean_raster_size(view: dict) -> tuple[int, int]:
    """Recover the PDFium raster size bound by ``pdf_to_image`` and check it against the render rule."""
    import numpy as np

    width, height = _frame(view["source_pdf"]["size_points"], "PDF page size")
    dpi = view["dpi"]
    if type(dpi) is not int or dpi < 1:
        raise ValueError("Capture DPI must be a positive integer")
    if any(type(view[key]) is not int or view[key] < 1 for key in ("width", "height")):
        raise ValueError("Capture width and height must be positive integers")
    stages = _stage_pairs(view)
    recorded = _matrix(view["pdf_to_image"])
    applied = np.eye(3)
    for matrix, _ in stages:
        applied = _matrix(matrix) @ applied
    try:
        scale = np.linalg.solve(applied, recorded)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Capture geometry stages are singular") from exc
    clean = (round(float(scale[0][0]) * width), round(float(scale[1][1]) * height))
    # pypdfium2 PdfPage.render sizes each axis as ceil(points × scale) with scale = dpi / 72.
    rendered = (ceil(width * (dpi / 72)), ceil(height * (dpi / 72)))
    if clean != rendered:
        raise ValueError(f"Recorded raster size {clean} disagrees with PDFium's rendered size {rendered}")
    transform = np.diag((clean[0] / width, clean[1] / height, 1.0))
    for matrix, _ in stages:
        transform = np.asarray(matrix) @ transform
    if not matrices_close(view["pdf_to_image"], transform.tolist()):
        raise ValueError("Recorded pdf_to_image differs from the measured raster scale and ordered stages")
    final = stages[-1][1] if stages else list(clean)
    if canonical_json(final) != canonical_json([view["width"], view["height"]]):
        raise ValueError("Capture dimensions disagree with the applied geometry")
    return clean


def _polygon_record(projection, box, image_size, *, source_box=True):
    if (not isinstance(image_size, (tuple, list)) or len(image_size) != 2
            or any(type(value) is not int or value < 1 for value in image_size)):
        raise ValueError("Image size must contain positive integer width and height")
    if (not isinstance(box, list) or len(box) != 4
            or not all(type(value) in (int, float) and isfinite(value) for value in box)
            or not box[0] < box[2] or not box[1] < box[3]):
        raise ValueError("Source boxes must be finite [left, top, right, bottom] with positive extent")
    left, top, right, bottom = box
    projected = projection.project_polygon(((left, top), (right, top), (right, bottom), (left, bottom)))
    record = {"source_box": box} if source_box else {}
    clipped = list(projected.clipped_stages)
    if projected.empty_reason is not None:
        return {**record, "geometry_state": "outside", "polygon": [], "clipped_stages": clipped,
                "empty_reason": projected.empty_reason}
    polygon = []
    for point in projected.polygon:
        if not polygon or polygon[-1] != point:
            polygon.append(point)
    if len(polygon) > 1 and polygon[0] == polygon[-1]:
        polygon.pop()
    try:
        build_geometry(image_size, ((0, "cell", polygon),))
    except ValueError:
        # Exact rational clipping can leave a sliver that is not a valid convex cell after
        # float conversion. Keep the reason explicit instead of substituting a rectangle.
        return {**record, "geometry_state": "degenerate", "polygon": [], "clipped_stages": clipped,
                "empty_reason": "degenerate_polygon"}
    return {**record, "geometry_state": "partial" if clipped else "complete",
            "polygon": [list(point) for point in polygon], "clipped_stages": clipped, "empty_reason": None}


def _content(value):
    if value is None or value == "":
        return "blank"
    if not isinstance(value, str):
        raise ValueError("Visible label cells must hold text or null")
    return "printed"


def project_view(view: dict, labels: list, normalized: list, coordinates: dict, *, reports_sha256: str,
                 normalized_ground_truth_sha256: str, page_count: int, capture_record_sha256: str,
                 requested_tier, recipe_parameters: dict) -> dict:
    """Return the versioned projection record for one capture-v1 page view."""
    page = view["page"]
    pdf = view["source_pdf"]
    pdf_size = _frame(pdf["size_points"], "PDF page size")
    clean = clean_raster_size(view)
    image_size = (view["width"], view["height"])
    projection = build_projection(pdf_size, clean, _stage_pairs(view))
    pages = coordinates["pages"]
    if type(page_count) is not int or not isinstance(pages, list) or len(pages) != page_count:
        raise ValueError("Coordinate sidecar page count differs from the report")
    if type(page) is not int or not 1 <= page <= page_count:
        raise ValueError("Capture page lies outside the report")
    entry = pages[page - 1]
    if entry["page"] != page:
        raise ValueError("Coordinate sidecar pages are out of order")
    sidecar_frame = (entry["width"], entry["height"])
    if any(type(value) not in (int, float) or not abs(value - size) <= FRAME_TOLERANCE_POINTS
           for value, size in zip(sidecar_frame, pdf_size, strict=True)):
        raise ValueError("Coordinate sidecar page frame differs from the recorded PDF frame")
    by_observation = {}
    for item in normalized:
        identity = item["observation_id"]
        if identity in by_observation:
            raise ValueError("Repeated normalized observation ID")
        by_observation[identity] = item
    rows = []
    for row in entry["rows"]:
        index = row["result_index"]
        if type(index) is not int or not 0 <= index < len(labels):
            raise ValueError("Coordinate row result_index lies outside the visible labels")
        label = labels[index]
        identity = row["observation_id"]
        if label["observation_id"] != identity:
            raise ValueError(f"Coordinate row observation differs from the visible label at result_index {index}")
        observation = by_observation.get(identity)
        if observation is None:
            raise ValueError(f"Missing normalized observation {identity}")
        if not row["loinc"] == label["loinc"] == observation["loinc"]:
            raise ValueError(f"LOINC disagrees across sidecar, visible and normalized rows for {identity}")
        cells = row["cells"]
        if not isinstance(cells, dict) or not cells.keys() <= set(CELL_ROLES) or not set(ELIGIBILITY_ROLES) <= cells.keys():
            raise ValueError(f"Unexpected coordinate cell roles for {identity}")
        projected = {role: {"source_box": cells[role], "content": _content(label[role]),
                            **_polygon_record(projection, cells[role], image_size, source_box=False)}
                     for role in CELL_ROLES if role in cells}
        rows.append({
            "result_index": index, "observation_id": identity, "loinc": row["loinc"],
            "result_kind": observation["result"]["kind"],
            "scoring_eligible": all(projected[role]["geometry_state"] == "complete"
                                    and projected[role]["content"] == "printed" for role in ELIGIBILITY_ROLES),
            "region": _polygon_record(projection, row["bbox"], image_size),
            "cells": projected,
        })
    states = [cell["geometry_state"] for row in rows for cell in row["cells"].values()]
    group = source_report_group_id(reports_sha256, view["report_id"], pdf["sha256"])
    return {
        "projection_schema_version": PROJECTION_SCHEMA_VERSION, "projection_policy_id": PROJECTION_POLICY_ID,
        "geometry_policy_id": GEOMETRY_POLICY_ID, "geometry_space": GEOMETRY_SPACE,
        "report_id": view["report_id"], "case_id": view["case_id"], "episode_id": view["episode_id"],
        **{field: view[field] for field in PROFILE_FIELDS if field in view},
        "page": page, "page_count": page_count, "view_id": view["view_id"],
        "source_report_group_id": group,
        "report_view_id": report_view_id(group, view["recipe_id"], view["recipe_revision"], view["dpi"],
                                         requested_tier),
        "capture_record_sha256": _digest(capture_record_sha256, "Capture record digest"),
        "source": {"pdf_path": pdf["path"], "pdf_sha256": pdf["sha256"], "size_points": list(pdf_size),
                   "ground_truth_sha256": view["source_ground_truth_sha256"],
                   "normalized_ground_truth_sha256": _digest(normalized_ground_truth_sha256,
                                                             "Normalized label digest"),
                   "coordinates_sha256": view["source_coordinates_sha256"]},
        "raster": {"digest_rule": RASTER_DIGEST_RULE, "sha256": view["source_raster_sha256"],
                   "size": list(clean), "dpi": view["dpi"]},
        "image": {"path": view["path"], "sha256": view["sha256"], "encoding": view["encoding"],
                  "size": list(image_size)},
        "recipe": {"recipe_id": view["recipe_id"], "recipe_revision": view["recipe_revision"],
                   "parameters": recipe_parameters, "requested_tier": requested_tier,
                   "resolved_tier": view["resolved_tier"], "seed_hex": view["seed_hex"],
                   "numpy_seed": view["numpy_seed"]},
        "stages": [{"name": stage["name"], "matrix": stage["matrix"], "canvas": stage["canvas"]}
                   for stage in view["geometry_stages"]],
        "legibility": "not_assessed",
        "page_region": _polygon_record(projection, [0, 0, *pdf_size], image_size),
        "rows": rows,
        "counts": {"rows": len(rows), "rows_eligible": sum(row["scoring_eligible"] for row in rows),
                   "cells": len(states), **{f"cells_{state}": states.count(state)
                                            for state in ("complete", "partial", "outside", "degenerate")}},
    }
