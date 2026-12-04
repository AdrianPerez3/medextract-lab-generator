"""Reconcile a schema-v2 generator run from artifacts on disk."""

import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from contextlib import closing
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from random import Random

from reportlab.lib.pagesizes import A4

from .template_engine import printed_panel_name


_REPORT_SEED_BITS = 53
_REPORT_SEED_SPACE = 1 << _REPORT_SEED_BITS
_LAYOUT_SOURCES = {"scripts/lib/report_layout.py", "scripts/lib/pdf_renderer.py"}


def _check_generator_sources(recorded, paths, verify_source, *, prefix=""):
    from .dataset_output import file_sha256

    error = f"Invalid {prefix}generator source inventory"
    if not isinstance(recorded, dict) or any(
            not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            for digest in recorded.values()):
        raise ValueError(error)
    current = recorded.get("generate_complete_synthetic.py") == file_sha256(paths["generate_complete_synthetic.py"])
    # Earlier generators performed layout and painting inside the CLI module.
    if recorded.keys() != paths.keys() and (current or recorded.keys() != paths.keys() - _LAYOUT_SOURCES):
        raise ValueError(error)
    if verify_source:
        for name in recorded:
            if file_sha256(paths[name]) != recorded[name]:
                raise ValueError(f"Generator source differs for {name}")
    return current


def _reject_constant(value: str):
    raise ValueError(f"Invalid JSON number: {value}")


# The standard library accepts NaN and Infinity unless explicitly disabled.
decode_json = json.JSONDecoder(parse_constant=_reject_constant).decode


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return decode_json(stream.read())


def json_lines(path, *, digest=None):
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if digest is not None:
                digest.update(line)
            try:
                record = decode_json(line.decode("utf-8"))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path.name}:{number}: expected a record")
            yield record


def check_training_messages(kind, messages, image_count, *, optional_system=False):
    roles = ["system", "user"] if kind == "grpo" else ["system", "user", "assistant"]
    if optional_system and isinstance(messages, list) and len(messages) == len(roles) - 1:
        roles = roles[1:]  # Older schema-v2 producers could omit the system turn.
    if (not isinstance(messages, list) or len(messages) != len(roles)
            or any(not isinstance(m, dict) or m.get("role") != role for m, role in zip(messages, roles))):
        raise ValueError(f"{kind} message roles are invalid")
    if any(not isinstance(m.get("content"), str) for m in messages):
        raise ValueError(f"{kind} message content must be text")
    if messages[roles.index("user")]["content"].count("<image>") != image_count:
        raise ValueError(f"{kind} image token count differs from page count")


def check_training_record(kind, row, images, truth):
    if row["images"] != images:
        raise ValueError(f"{kind} page references differ from the report manifest")
    messages = row["messages"]
    check_training_messages(kind, messages, len(images))
    target = row["solution"] if kind == "grpo" else messages[-1]["content"]
    if decode_json(target) != truth:
        raise ValueError(f"{kind} target differs from the visible ground truth")
    if kind == "dpo":
        rejected = decode_json(row["rejected_response"])
        if not isinstance(rejected, dict) or not isinstance(rejected.get("results"), list) or rejected == truth:
            raise ValueError("DPO needs a distinct, structured negative example")


def check_projection(visible, normalized, columns, sections, european, reference_policy="simulated", simulation_revision=1,
                     *, print_names=None, template_text_revision=1):
    from .value_generator import ValueGenerator
    from .correlation_engine import _AUTO_DIFFERENTIAL
    differential = {}
    if type(columns) is not int or columns not in (3, 4, 5, 6) or type(sections) is not bool or type(european) is not bool:
        raise ValueError("Invalid report layout")
    aliases = print_names if print_names is not None else {}
    raw = {row["loinc"]: row for row in normalized}
    if len(raw) != len(normalized):
        raise ValueError("Duplicate analyte in a synthetic report")
    if len(visible) != len(raw) or {row["loinc"] for row in visible} != raw.keys():
        raise ValueError("Visible and normalized analyte identities differ")
    has_total_cholesterol = any(row["loinc"] == "2093-3" and row["unit"] == "mg/dL" for row in normalized)
    for row in visible:
        code = row["loinc"]
        original = raw[code]
        expected_name = aliases.get(code, " ".join(original["test_name"].split()))
        if row["test_name"] != expected_name or row["unit"] != original["unit"]:
            raise ValueError(f"Name or unit differs from the expected visible label for {code}")
        value, reference = original["value"], original["reference_range"]
        if original["flag"] not in (None, "L", "H", "A"):
            raise ValueError("Unknown normalized flag")
        if reference_policy == "omitted" and (reference != "" or original["flag"] is not None):
            raise ValueError("Omitted reference policy forbids normalized reference intervals and flags")
        if row["unit"]:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("Invalid finite numeric value")
            if reference_policy == "simulated":
                bounds = [float(x) for x in reference.split(" - ")]
                if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or bounds[0] > bounds[1]:
                    raise ValueError("Invalid finite numeric reference interval")
                if ValueGenerator._compute_flag(numeric, *bounds) != original["flag"]:
                    raise ValueError("Flag disagrees with normalized value and reference interval")
                reference = ValueGenerator._format_ref_range(*bounds, european)
            if row["loinc"] in _AUTO_DIFFERENTIAL and row["unit"] == "%":
                differential[row["loinc"]] = Decimal(value)
                value = ValueGenerator._format_number_dp(numeric, 2, european)
            else:
                value = ValueGenerator._format_number(numeric, european)
                # Rebalancing prints exact tenths for these two components only
                # when the same report contains total cholesterol in mg/dL.
                if (row["value"] != value and simulation_revision >= 4 and has_total_cholesterol
                        and row["loinc"] in {"2085-9", "2089-1"} and row["unit"] == "mg/dL"
                        and Decimal(original["value"]) == Decimal(f"{numeric:.1f}")):
                    value = ValueGenerator._format_number_dp(numeric, 1, european)
        elif simulation_revision >= 4 and reference_policy == "simulated" and value in {"Negativo", "Positivo"}:
            expected_flag = "A" if value == "Positivo" else None
            if reference != "Negativo" or original["flag"] != expected_flag:
                raise ValueError("Simulated binary reference or flag disagrees with the answer")
        elif simulation_revision >= 2 and reference_policy == "simulated" and (value.startswith("1:") or reference.startswith("< 1:")):
            dilution = re.fullmatch(r"1:([1-9][0-9]*)", value)
            threshold = re.fullmatch(r"< 1:([1-9][0-9]*)", reference)
            if not dilution or (not threshold and reference != value):
                raise ValueError("Invalid simulated dilution or reference")
            flag = "H" if threshold and int(dilution[1]) >= int(threshold[1]) else None
            if original["flag"] != flag:
                raise ValueError("Simulated titre flag disagrees with the printed reference")
        expected = (value, reference if columns >= 4 else "", original["flag"] if columns >= 5 else None,
                    printed_panel_name(original["panel"], template_text_revision) if sections else "")
        if (row["value"], row["reference_range"], row["flag"], row["panel"]) != expected:
            raise ValueError(f"Visible result differs from the normalized value or layout for {row['loinc']}")
    total = sum(differential.values())
    if (any(v < 0 or v > 100 for v in differential.values()) or total > 100
            or (len(differential) == len(_AUTO_DIFFERENTIAL) and total != 100)):
        raise ValueError("Automated leukocyte differential percentages are inconsistent")


_COORDINATE_FIELDS = ("test_name", "value", "unit", "reference_range", "flag", "method")
_PAGE_SIZE_TOLERANCE = 0.001  # PDF serialization rounds the ReportLab page dimensions.
_GRID_TOLERANCE = 1e-8  # Independently accumulated consecutive row baselines can differ by a few ULPs.
_NAMED_WIDTH_TOLERANCE = 0.001  # pt: the Poppler auditor's tolerance (_EPS) for the same registered-width check
# Base-14 fonts are not embedded: the reader paints a substitute whose accented or round glyphs may rise a few
# hundredths of a point beyond the AFM ascent that sizes a heading box. Allow 0.02 em vertically, nothing more.
_FONT_SUBSTITUTION_EM = 0.02


def _effective_font_size(text, position) -> float:
    """The glyph's size on the page: the Tf size scaled by the character's text and graphics matrices."""
    from math import sqrt
    from pypdfium2 import raw

    matrix = raw.FS_MATRIX()
    if not raw.FPDFText_GetMatrix(text.raw, position, matrix):
        return 0.0
    return raw.FPDFText_GetFontSize(text.raw, position) * sqrt(abs(matrix.a * matrix.d - matrix.b * matrix.c))


def _glyph_inside_heading(box, glyph, size) -> bool:
    """A heading glyph (left, top, right, bottom; top-left coordinates) lies in its box within the substitution slack."""
    x0, y0, x1, y1 = box
    left, top, right, bottom = glyph
    if not size > 0:
        return False
    slack = _FONT_SUBSTITUTION_EM * size
    return x0 <= left <= right <= x1 and y0 - slack <= top <= bottom <= y1 + slack


def _point(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _check_a4_dimensions(size, number, box):
    if not all(abs(observed - expected) <= _PAGE_SIZE_TOLERANCE for observed, expected in zip(size, A4)):
        width, height = size
        raise ValueError(
            f"PDF page {number} {box} dimensions disagree with A4 "
            f"(expected {A4[0]:.3f} × {A4[1]:.3f} pt, measured {width:.3f} × {height:.3f} pt)"
        )


def _check_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4 or not all(_point(value) for value in box):
        raise ValueError("Invalid coordinate bbox")
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Coordinate bbox lies outside the page or has no area")
    return left, top, right, bottom


def _check_coordinate_pages(receipt, record, labels, pdf_sizes, image_sizes, *, schema_version=1, stacked=False,
                            fields=None, widths=None):
    """Check the sidecar's pages, rows and cells. `fields` names a named-column family's cells in column order and
    `widths` maps each of them to its registered share of the row width, which each cell must span. By default the
    cells are the positional prefix of _COORDINATE_FIELDS that the record's column count selects."""
    if (fields is None) != (widths is None) or (widths is not None and set(widths) != set(fields)):
        raise ValueError("Named-column cells need exactly one registered width each")
    expected_keys = {"schema_version", "report_id", "ground_truth_sha256", "coordinate_space", "pages"}
    if (not isinstance(receipt, dict) or set(receipt) != expected_keys or type(receipt["schema_version"]) is not int
            or receipt["schema_version"] != schema_version or receipt["report_id"] != record["report_id"]
            or receipt["coordinate_space"] != "pdf_points_top_left"
            or receipt["ground_truth_sha256"] != record["sha256"][record["ground_truth"]]):
        raise ValueError("Coordinate schema, identity, coordinate space or ground truth hash differs")
    pages = receipt["pages"]
    if not isinstance(pages, list) or len(pages) != record["pages"]:
        raise ValueError("Coordinate page count differs from the manifest")
    fields = _COORDINATE_FIELDS[:record["column_count"]] if fields is None else tuple(fields)
    row_keys = {"result_index", "loinc", "bbox", "cells"}
    if schema_version == 2:
        row_keys.add("observation_id")
    index = 0
    for number, page in enumerate(pages, 1):
        page_keys = {"page", "width", "height", "rows"}
        if image_sizes:
            page_keys.add("image")
        if (not isinstance(page, dict) or set(page) != page_keys
                or type(page["page"]) is not int or page["page"] != number):
            raise ValueError("Invalid coordinate page order or fields")
        width, height = page["width"], page["height"]
        # JPEG-only output retains no vector page. This renderer always uses A4.
        expected = pdf_sizes[number - 1] if pdf_sizes else A4
        if any(not _point(v) or not actual - _PAGE_SIZE_TOLERANCE <= v <= actual + _PAGE_SIZE_TOLERANCE
               for v, actual in zip((width, height), expected)):
            raise ValueError("Coordinate page dimensions disagree with the media")
        if image_sizes:
            image = page["image"]
            w, h = image_sizes[number - 1]
            if (not isinstance(image, dict) or set(image) != {"path", "width", "height"}
                    or image["path"] != record["images"][number - 1]
                    or type(image["width"]) is not int or type(image["height"]) is not int
                    or (image["width"], image["height"]) != (w, h)):
                raise ValueError("Coordinate image path or dimensions disagree with the decoded JPEG")
        if not isinstance(page["rows"], list):
            raise ValueError("Invalid coordinate page rows")
        previous_bottom = 0
        for row in page["rows"]:
            if (not isinstance(row, dict) or set(row) != row_keys
                    or type(row["result_index"]) is not int or row["result_index"] != index
                    or index >= len(labels) or row["loinc"] != labels[index]["loinc"]):
                raise ValueError("Coordinate result index or LOINC differs from visible ground truth")
            if schema_version == 2 and row["observation_id"] != labels[index]["observation_id"]:
                raise ValueError(f"Coordinate observation_id differs at result {index} on page {number}")
            left, top, right, bottom = _check_box(row["bbox"], width, height)
            if previous_bottom - top > _GRID_TOLERANCE:
                raise ValueError("Coordinate rows overlap or are out of order")
            previous_bottom = bottom
            cells = row["cells"]
            if not isinstance(cells, dict) or set(cells) != set(fields):
                raise ValueError("Coordinate cell fields differ from the report columns")
            if stacked:
                _check_stacked_cells(cells, fields, (left, top, right, bottom), width, height)
                index += 1
                continue
            edge = left
            for field in fields:
                x0, y0, x1, y1 = _check_box(cells[field], width, height)
                if not (left <= x0 and x1 <= right and top <= y0 and y1 <= bottom):
                    raise ValueError("Coordinate cells must fit inside the row")
                if (x0 < edge or max(x0 - edge, y0 - top, bottom - y1) > _GRID_TOLERANCE):
                    raise ValueError("Coordinate cells do not partition the row in column order")
                edge = x1
            if right - edge > _GRID_TOLERANCE:
                raise ValueError("Coordinate cells do not cover the row")
            # Right-aligned neighbours leave blank space a moved edge can cross without touching a glyph.
            if widths is not None and any(
                    abs(cells[field][2] - cells[field][0] - (right - left) * widths[field]) > _NAMED_WIDTH_TOLERANCE
                    for field in fields):
                raise ValueError("Coordinate cells differ from the registered column widths")
            index += 1
    if index != len(labels):
        raise ValueError("Coordinate rows do not cover every visible result")


def _check_stacked_cells(cells, fields, row, width, height):
    left, top, right, bottom = row
    bands = [(fields[:3], (0.58, 0.24, 0.18))]
    if len(fields) > 3:
        bands.append((fields[3:], (1.0,) if len(fields) == 4 else (0.68, 0.32)))
    for names, ratios in bands:
        edge = left
        band_bottom = None
        for field, ratio in zip(names, ratios, strict=True):
            x0, y0, x1, y1 = _check_box(cells[field], width, height)
            if band_bottom is None:
                band_bottom = y1
            if (max(abs(x0 - edge), abs(x1 - x0 - (right - left) * ratio),
                    abs(y0 - top), abs(y1 - band_bottom)) > _GRID_TOLERANCE
                    or y1 > bottom + _GRID_TOLERANCE):
                raise ValueError("Coordinate cells do not fit their stacked band")
            edge = x1
        top = band_bottom
    if abs(top - bottom) > _GRID_TOLERANCE:
        raise ValueError("Coordinate stacked bands do not cover their row")


def _pdf_glyphs(text):
    # Bounded text can include partly intersecting glyphs. Read tight ink boxes
    # using PDFium's own character-index space instead.
    from pypdfium2 import raw

    for position in range(text.count_chars()):
        char = chr(raw.FPDFText_GetUnicode(text.raw, position))
        if char not in "\x00\r\n":
            yield position, char, text.get_charbox(position)


def _matches_pdf_lines(expected, lines):
    """Match literal lines, allowing a wrap between or within words."""
    from unicodedata import normalize

    remaining = normalize("NFC", expected)
    for chars in lines:
        line = normalize("NFC", "".join(chars).strip())
        if not remaining.startswith(line):
            return False
        remaining = remaining[len(line):].removeprefix(" ")
    return not remaining


class PDFTextGeometryError(ValueError):
    """A result cell's PDF glyphs disagree with the visible annotation."""


def _pdf_text_has_normal_fill(obj, *, rgb=None):
    from ctypes import byref, c_uint
    from pypdfium2 import raw

    color = [c_uint() for _ in range(4)]
    return (raw.FPDFTextObj_GetTextRenderMode(obj.raw) == 0
            and raw.FPDFClipPath_CountPaths(raw.FPDFPageObj_GetClipPath(obj.raw)) <= 0
            and raw.FPDFPageObj_GetFillColor(obj.raw, *(byref(value) for value in color))
            and color[-1].value != 0
            and (rgb is None or (color[-1].value == 255 and tuple(channel.value for channel in color[:3]) == rgb)))


def _check_coordinate_pdf_text(page, text, glyphs, entry, labels, *, require_paint=False, stacked=False, fields=None):
    """Assign each glyph to its cell and preserve on-line literal spacing.

    `fields` names a named-column family's cells in column order (left to right); by default they are the positional
    prefix of _COORDINATE_FIELDS with as many fields as the first row has cells.
    """
    from bisect import bisect_right
    from ctypes import byref, c_double, c_void_p, cast
    from unicodedata import normalize
    from pypdfium2 import raw

    rows = entry["rows"]
    if not rows:
        return
    fields = _COORDINATE_FIELDS[:len(rows[0]["cells"])] if fields is None else tuple(fields)
    bottoms = [row["bbox"][3] for row in rows]
    edges = [[row["cells"][field][2] for field in fields] for row in rows]
    observed = [[[] for _ in fields] for _ in rows]
    checked_objects = set()
    height = page.get_height()
    for position, char, (left, bottom, right, top) in glyphs:
        x, y = (left + right) / 2, height - (bottom + top) / 2
        r = bisect_right(bottoms, y)
        if r == len(rows) or y < rows[r]["bbox"][1] or x < rows[r]["bbox"][0]:
            continue
        if stacked:
            c = next((index for index, field in enumerate(fields)
                      if _in_bbox((x, y), rows[r]["cells"][field])), len(fields))
            if c == len(fields) and not char.isspace() and _in_bbox((x, y), rows[r]["bbox"]):
                raise PDFTextGeometryError(f"PDF glyph outside its stacked cell on page {entry['page']}")
        else:
            c = bisect_right(edges[r], x)
        if c < len(fields):
            if require_paint and not char.isspace():
                field = fields[c]
                identifier = rows[r]["observation_id"]
                location = f"{field} cell for observation_id {identifier} on page {entry['page']}"
                x0, y0, x1, y1 = rows[r]["cells"][field]
                if not (x0 <= left <= right <= x1 and y0 <= height - top <= height - bottom <= y1):
                    raise PDFTextGeometryError(f"PDF glyph leaves its {location}")
                obj = text.get_textobj(position)
                if obj is None:
                    raise PDFTextGeometryError(f"Missing PDF text object in {location}")
                identity = cast(obj.raw, c_void_p).value
                if identity not in checked_objects:
                    if not _pdf_text_has_normal_fill(obj, rgb=(0, 0, 0)):
                        raise PDFTextGeometryError(f"Hidden, clipped or unexpected fill in {location}")
                    checked_objects.add(identity)
            observed[r][c].append((position, char))
    origin_x, baseline = c_double(), c_double()
    for row, observed_cells in zip(rows, observed):
        label = labels[row["result_index"]]
        for field, glyphs_in_cell in zip(fields, observed_cells):
            expected = normalize("NFC", label.get(field) or "")
            actual = normalize("NFC", "".join(char for _, char in glyphs_in_cell).strip())
            if actual == expected:
                continue
            # Only consult glyph baselines when wrapping could account for
            # the difference. A same-line space can change a token's meaning.
            if actual.replace(" ", "") == expected.replace(" ", ""):
                lines = {}
                for position, char in glyphs_in_cell:
                    if not raw.FPDFText_GetCharOrigin(text.raw, position, byref(origin_x), byref(baseline)):
                        break
                    lines.setdefault(baseline.value, []).append(char)
                else:
                    if len(lines) > 1 and _matches_pdf_lines(expected, (lines[y] for y in sorted(lines, reverse=True))):
                        continue
            context = f" for observation_id {row['observation_id']}" if require_paint else ""
            raise PDFTextGeometryError(f"Coordinate {field} cell{context} disagrees with PDF text on page {entry['page']}")


def _in_bbox(point, box):
    x, y = point
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


def _check_heading_layout(layout, report_id, pages, labels, normalized, coordinates, *, panel_order=None):
    if set(layout) != {"report_id", "pages"} or layout["report_id"] != report_id:
        raise ValueError("Invalid PDF section heading record")
    entries = layout["pages"]
    if not isinstance(entries, list) or len(entries) != pages:
        raise ValueError("Invalid PDF section heading page count")
    starts = []
    for page_number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or set(entry) != {"first_result", "headings"}:
            raise ValueError("Invalid PDF section heading page declaration")
        start = entry["first_result"]
        # Page one may contain only report metadata if the first section
        # and row need the full continuation-page height.
        minimum = starts[-1] + 1 if page_number > 2 else 0
        if type(start) is not int or not minimum <= start < len(labels):
            raise ValueError(f"Invalid PDF section heading result order on page {page_number}")
        starts.append(start)
    if starts[0] != 0:
        raise ValueError("Invalid PDF section heading first result")
    if panel_order is None:
        sections = {row["loinc"]: row["panel"] for row in normalized}
        panel_order = [sections[row["loinc"]] for row in labels]
    for index, (entry, stop) in enumerate(zip(entries, starts[1:] + [len(labels)])):
        start = entry["first_result"]
        rows = coordinates["pages"][index]["rows"] if coordinates is not None else None
        if rows is not None and [row["result_index"] for row in rows] != list(range(start, stop)):
            raise ValueError(f"PDF section heading result order disagrees with coordinates on page {index + 1}")
        expected = [i for i in range(start, stop) if labels[i]["panel"] and
                    (i == start or panel_order[i] != panel_order[i - 1])]
        if not isinstance(entry["headings"], list):
            raise ValueError(f"Invalid PDF section heading geometry on page {index + 1}")
        results = []
        for heading in entry["headings"]:
            if not isinstance(heading, list) or len(heading) != 2 or type(heading[0]) is not int:
                raise ValueError(f"Invalid PDF section heading geometry on page {index + 1}")
            results.append(heading[0])
        if results != expected:
            raise ValueError(f"PDF section heading indices disagree with the panel order on page {index + 1}")
    return entries


def _check_pdf_headings(page, text, glyphs, entry, labels, page_number, rows):
    """Match each heading to its visible panel against PDF glyph positions."""
    from bisect import bisect_right
    from ctypes import byref, c_double, c_void_p, cast
    from pypdfium2 import raw

    page_left, page_bottom, page_right, page_top = page.get_bbox()
    height = page.get_height()
    boxes = []
    for index, bbox in entry["headings"]:
        box = _check_box(bbox, page.get_width(), height)
        x0, y0, x1, y1 = box
        if (not (page_left <= x0 < x1 <= page_right and page_bottom <= height - y1 < height - y0 <= page_top)
                or (boxes and y0 < boxes[-1][3])):
            raise ValueError(f"PDF section heading lies outside its area on page {page_number}")
        if rows is not None:
            offset = index - entry["first_result"]
            left, top, right, _ = rows[offset]["bbox"]
            preceding_bottom = rows[offset - 1]["bbox"][3] if offset else 0
            if (abs(y1 - top) > _GRID_TOLERANCE or abs(x0 - left) > _GRID_TOLERANCE
                    or x1 + _GRID_TOLERANCE < right or y0 + _GRID_TOLERANCE < preceding_bottom):
                raise ValueError(f"PDF section heading overlaps or moves away from its result row on page {page_number}")
        boxes.append(box)

    bottoms = [box[3] for box in boxes]
    observed = [{} for _ in boxes]
    checked_objects = set()
    x, baseline = c_double(), c_double()
    for position, char, (left, bottom, right, top) in glyphs:
        y = height - (bottom + top) / 2
        index = bisect_right(bottoms, y)
        if index == len(boxes) or y < boxes[index][1]:
            continue
        x0, y0, x1, y1 = boxes[index]
        if not char.isspace():
            size = _effective_font_size(text, position)
            if not _glyph_inside_heading((x0, y0, x1, y1), (left, height - top, right, height - bottom), size):
                raise ValueError(f"PDF section heading glyph leaves its area on page {page_number}")
            obj = text.get_textobj(position)
            if obj is None:
                raise ValueError(f"Missing PDF section heading text object on page {page_number}")
            identity = cast(obj.raw, c_void_p).value
            if identity not in checked_objects:
                if not _pdf_text_has_normal_fill(obj):
                    raise ValueError(f"PDF section heading has hidden or clipped text on page {page_number}")
                checked_objects.add(identity)
        if raw.FPDFText_GetCharOrigin(text.raw, position, byref(x), byref(baseline)):
            observed[index].setdefault(baseline.value, []).append(char)

    for (result, _), lines in zip(entry["headings"], observed):
        ordered = (lines[y] for y in sorted(lines, reverse=True))
        if not _matches_pdf_lines(labels[result]["panel"], ordered):
            raise ValueError(f"PDF section heading disagrees with result {result} on page {page_number}")


def _dataset_entry(root: Path, relative: str, *, directory: bool = False, optional: bool = False) -> Path | None:
    """Verify a known child of the resolved root or of a checked artifact directory."""
    path = root / relative
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        if optional:
            return None
        raise ValueError(f"Missing dataset artifact: {relative}") from exc
    # NTFS junctions and other redirecting reparse points need resolution
    # even when lstat does not report a symbolic-link mode.
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        try:
            path = path.resolve(strict=True)
            # Path comparison's case rules can differ from those of the
            # filesystem. Check the identity of the resolved root ancestor.
            ancestor = Path(*path.parts[:len(root.parts)])
            if not ancestor.samefile(root):
                raise ValueError(f"Dataset artifact path leaves the dataset: {relative}")
            info = path.stat()
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Cannot resolve dataset artifact: {relative}") from exc
    valid_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid_type:
        expected = "a directory" if directory else "a regular file"
        raise ValueError(f"Invalid dataset artifact type for {relative}: expected {expected}")
    return path


def _checked_json(path, relative, digests):
    """Check the manifest hash and decode the same UTF-8 bytes."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digests[relative]:
        raise ValueError(f"File digest differs for {relative}")
    return decode_json(data.decode("utf-8"))


def _check_runtime_metadata(meta, fmt):
    python = meta.get("python_version")
    if not isinstance(python, str) or not python.strip():
        raise ValueError("Invalid python_version in metadata.json: expected a nonempty string")
    versions = meta.get("runtime_versions")
    if not isinstance(versions, dict):
        raise ValueError("Invalid runtime_versions in metadata.json: expected an object")
    required = {"reportlab", "numpy"}
    if fmt != "pdf":
        required.update({"opencv", "Pillow", "pypdfium2", "PDFium"})
    missing = required - versions.keys()
    if missing:
        raise ValueError("Missing runtime_versions entries in metadata.json: " + ", ".join(sorted(missing)))
    for name, version in versions.items():
        if not name.strip() or not isinstance(version, str) or not version.strip():
            raise ValueError(f"Invalid runtime_versions entry {name!r} in metadata.json: "
                             "expected a nonempty name and version string")


def check_run(root: Path, data_dir: Path, minimum: int, verify_source: bool = False, *,
              terminology_pack: Path | None = None, include_receipt: bool = False):
    import pypdfium2
    from PIL import Image
    from .dataset_output import PDF_HEADINGS_NAME, file_sha256
    from .input_pack import PACK_SIMULATION_REVISION, RECEIPT_NAME, resolve_input_pack
    from .report_composer import ReportComposer, _VETERINARY_KEYWORDS
    from .terminology import CATALOG_PATH, admitted_range, load_terms
    from .value_generator import (
        ERRONEOUS_PLASMA_TERMS, NONACTIVE_283_ADDITIONS, PROJECT_RANGE_SOURCES, SIMULATION_REVISION,
        UNSUPPORTED_REPORTING_METHODS,
    )

    root = root.resolve(strict=True)
    meta = read_json(_dataset_entry(root, "metadata.json"))
    version, count, fmt = meta.get("schema_version"), meta.get("count"), meta.get("format")
    if type(version) is not int or version != 2 or type(count) is not int or count <= 0 or fmt not in {"jpg", "pdf", "both"}:
        raise ValueError("Invalid schema version, report count or format")
    recorded_minimum = meta["min_loinc_coverage"]
    if type(recorded_minimum) is not int or recorded_minimum < 0:
        raise ValueError("Invalid minimum coverage in metadata")
    policy_keys = {"dpi", "reference_policy", "numeric_vocabulary", "profile_kind"}
    modern = bool(policy_keys.intersection(meta))
    if modern and (not policy_keys.issubset(meta) or meta["reference_policy"] not in {"omitted", "simulated"}
                   or meta["numeric_vocabulary"] not in {"guarded", "extended_simulation"}
                   or meta["profile_kind"] != "synthetic_generation_scenario" or type(meta["dpi"]) is not int
                   or not 72 <= meta["dpi"] <= 600):
        raise ValueError("Invalid render or simulation policy metadata")
    heading_revision = meta.get("pdf_heading_revision")
    heading_path = root / PDF_HEADINGS_NAME
    if ("pdf_heading_revision" in meta and
            (type(heading_revision) is not int or heading_revision != 1 or not modern or fmt == "jpg")):
        raise ValueError("Invalid PDF section heading revision")
    if heading_path.is_symlink() or (heading_path.exists() and not heading_path.is_file()):
        raise ValueError("Invalid PDF section heading artifact")
    heading_path = _dataset_entry(root, PDF_HEADINGS_NAME, optional=True)
    if (heading_path is not None) != (heading_revision == 1):
        raise ValueError("PDF section heading revision and artifact presence disagree")
    tiers = meta.get("tiers")
    coordinates = meta.get("coordinates", False)
    if type(coordinates) is not bool or (coordinates and not modern):
        raise ValueError("Invalid coordinates metadata")
    coordinate_dir = root / "coordinates"
    if coordinate_dir.is_symlink() or (coordinate_dir.exists() and not coordinate_dir.is_dir()):
        raise ValueError("Invalid coordinates directory")
    coordinate_dir = _dataset_entry(root, "coordinates", directory=True, optional=True)
    if not coordinates and coordinate_dir is not None and any(coordinate_dir.iterdir()):
        raise ValueError("Undeclared coordinates artifacts")
    if coordinates:
        if coordinate_dir is None:
            raise ValueError("Missing coordinates directory")
        if fmt != "pdf":
            if (not isinstance(tiers, list) or len(tiers) != 5 or not all(_point(v) for v in tiers)
                    or not 1 - 1e-8 <= tiers[0] <= 1 + 1e-8 or any(tiers[1:])):
                raise ValueError("Coordinate images require clean tier 0")
    reports_path = _dataset_entry(root, "reports.jsonl")
    coverage_path = _dataset_entry(root, "coverage_report.json")
    inventory = {}
    for folder in ("ground_truth", "normalized_ground_truth", "pdfs", "images"):
        directory = _dataset_entry(root, folder, directory=True, optional=True)
        inventory[folder] = set(os.listdir(directory)) if directory is not None else set()
    if coordinates:
        inventory["coordinates"] = set(os.listdir(coordinate_dir))
    reference_policy = meta.get("reference_policy", "simulated")
    revision = meta.get("simulation_revision", 1)
    if (type(revision) is not int or not 1 <= revision <= PACK_SIMULATION_REVISION
            or (revision >= 2 and not modern)):
        raise ValueError("Invalid simulation revision")
    first_seed = None
    if revision >= 4:
        _check_runtime_metadata(meta, fmt)
        # Bound individual weights before math.isclose converts the total to float.
        if (not isinstance(tiers, list) or len(tiers) != 5
                or not all(_point(v) and 0 <= v <= 1 + 1e-8 for v in tiers)
                or not math.isclose(sum(tiers), 1.0, abs_tol=1e-8)):
            raise ValueError("Invalid degradation tier weights in metadata.json: "
                             "expected five finite nonnegative probabilities totaling 1")
        run_seed = meta.get("seed")
        if type(run_seed) is not int:
            raise ValueError("Invalid dataset seed in metadata.json: expected an integer")
        if count > _REPORT_SEED_SPACE:
            raise ValueError(f"Report count exceeds the 53-bit seed schedule: {count}")
        # Reproduce the schedule used by the public schema-v2 generator
        # from simulation revision 4 onward.
        first_seed = Random(str(run_seed)).getrandbits(_REPORT_SEED_BITS)
    pack = None
    receipt_path = root / RECEIPT_NAME
    if revision == PACK_SIMULATION_REVISION:
        if terminology_pack is None:
            raise ValueError("This run requires its compiled --terminology-pack")
        pack = resolve_input_pack(terminology_pack)
        if meta.get("terminology_pack") != pack.run_receipt or meta["numeric_vocabulary"] != pack.receipt["numeric_vocabulary"]:
            raise ValueError("Run terminology pack receipt or policy differs from the supplied pack")
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise ValueError("Run admission receipt differs from the supplied pack")
        receipt_path = _dataset_entry(root, RECEIPT_NAME)
        if receipt_path.read_bytes() != pack.receipt_bytes:
            raise ValueError("Run admission receipt differs from the supplied pack")
    elif terminology_pack is not None or "terminology_pack" in meta or os.path.lexists(receipt_path):
        raise ValueError("Compiled terminology pack inputs require a pack-backed run")
    name_style = meta.get("name_style", "catalog")
    if name_style not in ("catalog", "routine-es") or (revision < 4 and name_style != "catalog"):
        raise ValueError("Invalid test name style for simulation revision")
    text_revision = meta.get("template_text_revision", 1)
    if type(text_revision) is not int or text_revision not in (1, 2) or (text_revision == 2 and name_style != "routine-es"):
        raise ValueError("Invalid template text revision for test name style")
    extended = meta.get("numeric_vocabulary") != "guarded"
    print_names = {}
    try:
        composer = ReportComposer(str(data_dir), include_heuristic_numerics=extended, name_style=name_style,
                                  strict_input_ranges=revision >= 5, input_pack=pack)
    except ValueError as exc:
        # An archived custom input may consist exclusively of a now-excluded
        # term. Its artifact vocabulary is still reconstructed below.
        if revision >= 4 or str(exc) != "No eligible LOINC terms in supplied synthetic ranges":
            raise
        input_paths = {key: data_dir / f"{key}.json" for key in ("reference_ranges", "loinc_metadata", "panel_definitions")}
        input_paths["loinc_2_82"] = CATALOG_PATH
        units, name_keys = {}, {}
    else:
        input_paths = composer.input_paths
        print_names = composer.print_names
        name_keys = {code: {" ".join(label.split()) for label in composer.allowed_names(code)}
                     for code in composer.eligible_loincs}
        units = {code: set(composer.allowed_units(code)) for code in composer.eligible_loincs}
    terms = load_terms() if pack is None else pack.terms
    if revision < 4:
        # Reconstruct only for reading historical artifacts. No historical
        # policy is exposed to generation or to caller-supplied range files.
        input_paths = {key:path for key,path in input_paths.items() if key != "simulation_policy"}
        ranges = read_json(input_paths["reference_ranges"])
        metadata = read_json(input_paths["loinc_metadata"])
        former = {code for code in terms if terms[code]["scale"] == "Ord"} | UNSUPPORTED_REPORTING_METHODS
        if revision < 3:
            former |= NONACTIVE_283_ADDITIONS
        else:
            former -= NONACTIVE_283_ADDITIONS
        if revision == 1:
            former |= ERRONEOUS_PLASMA_TERMS
        for code in former.intersection(terms, ranges):
            details = metadata.get(code, {})
            description = f"{details.get('COMPONENT','')} {details.get('LONG_COMMON_NAME','')}".lower()
            if any(word in description for word in _VETERINARY_KEYWORDS):
                continue
            entry = admitted_range(terms[code], ranges[code])
            if entry and (not entry["unit"] or extended or ranges[code].get("source") not in PROJECT_RANGE_SOURCES
                          or code in {"5803-2", "5811-5"}):
                units[code] = {entry["unit"]}
        name_keys = {code: {" ".join(name.split()) for labels in terms[code]["names"].values() for name in labels}
                     for code in units}
    eligible = set(units)
    digest = hashlib.sha256("\n".join(sorted(eligible)).encode()).hexdigest()
    if not eligible or meta["eligible_loincs_sha256"] != digest:
        raise ValueError("Eligible code set differs from the recorded input")
    expected_inputs = set(input_paths)
    if pack is not None:
        expected_inputs.add("terminology_pack_manifest")
        if meta["input_sha256"].get("terminology_pack_manifest") != pack.manifest_sha256:
            raise ValueError("Supplied terminology pack digest differs from the recorded run")
    if expected_inputs != set(meta["input_sha256"]):
        raise ValueError("Input hash inventory differs")
    sources = meta["source_sha256"]
    from generate_complete_synthetic import GENERATOR_SOURCES, PACK_GENERATOR_SOURCES
    generator_sources = PACK_GENERATOR_SOURCES if pack is not None else GENERATOR_SOURCES
    current_generator = _check_generator_sources(sources, generator_sources, verify_source)
    if modern and current_generator and fmt != "jpg" and heading_revision is None:
        raise ValueError("Current generator requires PDF section heading geometry")
    if name_style == "routine-es" and text_revision == 1 and current_generator:
        raise ValueError("Current routine-es generator requires template text revision 2")
    current_value_source = GENERATOR_SOURCES["scripts/lib/value_generator.py"]
    if (modern and revision < SIMULATION_REVISION and
            file_sha256(current_value_source) == sources["scripts/lib/value_generator.py"]):
        raise ValueError(f"Current generator source requires simulation revision {SIMULATION_REVISION}")
    for key, path in input_paths.items():
        if file_sha256(Path(path)) != meta["input_sha256"].get(key):
            raise ValueError(f"Generation input digest differs for {key}")
    streams = {}
    for kind in ("sft", "dpo", "grpo"):
        path = _dataset_entry(root, f"{kind}_train.jsonl", optional=True)
        if type(meta[kind]) is not bool or (path is not None) != meta[kind]:
            raise ValueError(f"Enabled {kind} flag and file presence disagree")
        if meta[kind]:
            if fmt == "pdf":
                raise ValueError("An image-conditioned export was declared for PDF-only output")
            streams[kind] = json_lines(path)

    code_counts = Counter()
    profiles = Counter()
    regions = Counter()
    seeds = set()
    names = set()
    n_pages = n_images = n_reports = 0
    reports_digest = hashlib.sha256() if include_receipt else None
    manifests = json_lines(reports_path, digest=reports_digest)
    heading_records = [json_lines(heading_path)] if heading_revision else []
    for records in zip_longest(manifests, *streams.values(), *heading_records):
        rec = records[0]
        report_id = f"RPT_{n_reports:06d}"
        try:
            if any(item is None for item in records) or rec["report_id"] != report_id:
                raise ValueError("Out-of-order, duplicate or missing record")
            n_reports += 1
            pages = rec["pages"]
            if type(pages) is not int or pages < 1:
                raise ValueError("Invalid page count")
            seed = rec["seed"]
            if type(seed) is not int or (first_seed is None and seed in seeds):
                raise ValueError("Invalid or duplicate report seed")
            if first_seed is None:
                seeds.add(seed)
            else:
                expected_seed = (first_seed + n_reports - 1) % _REPORT_SEED_SPACE
                if seed != expected_seed:
                    raise ValueError(
                        "Report seed disagrees with metadata.json seed schedule "
                        f"(expected {expected_seed}, recorded {seed})"
                    )
            if revision >= 4:
                tier = rec["tier"]
                if (fmt == "pdf" and tier is not None) or (fmt != "pdf" and (type(tier) is not int or tier not in range(5))):
                    raise ValueError("Invalid degradation tier for output format")
            if type(rec["result_count"]) is not int or rec["result_count"] <= 0:
                raise ValueError("Invalid result_count")
            if ("reference_policy" in rec) != modern or (modern and rec["reference_policy"] != reference_policy):
                raise ValueError("Manifest reference policy disagrees with metadata")
            images = rec["images"]
            pdf = f"pdfs/{report_id}.pdf" if fmt != "jpg" else None
            if (rec["pdf"] != pdf or not isinstance(images, list)
                    or len(images) != (pages if fmt != "pdf" else 0)):
                raise ValueError("Unexpected PDF or page-image paths")
            for index, path in enumerate(images, 1):
                suffix = "" if index == 1 else f"_p{index:03d}"
                if path != f"images/{report_id}{suffix}.jpg":
                    raise ValueError("Unexpected PDF or page-image paths")
            coordinate_path = f"coordinates/{report_id}.json"
            if coordinates:
                if rec.get("coordinates") != coordinate_path or (root / coordinate_path).is_symlink():
                    raise ValueError("Unexpected coordinate path or symlink")
                if images and (type(rec.get("tier")) is not int or rec["tier"] != 0):
                    raise ValueError("Coordinate images require clean tier 0")
            elif "coordinates" in rec:
                raise ValueError("Undeclared coordinates in manifest")
            if revision >= 4 and images and tiers[tier] == 0:
                raise ValueError(f"Degradation tier {tier} has zero weight in metadata.json")
            artifacts = images + ([pdf] if pdf else []) + [
                f"ground_truth/{report_id}.json", f"normalized_ground_truth/{report_id}.json"
            ]
            if coordinates:
                artifacts.append(coordinate_path)
            if set(rec["sha256"]) != set(artifacts):
                raise ValueError("Digest inventory differs from expected files")
            paths = {}
            for relative in artifacts:
                folder, filename = relative.split("/", 1)
                if filename not in inventory[folder]:
                    raise ValueError(f"Missing dataset artifact: {relative}")
                paths[relative] = _dataset_entry(root, relative)
                inventory[folder].remove(filename)
            image_sizes = []
            for image in images:
                with closing(Image.open(paths[image])) as page:
                    if page.format != "JPEG" or min(page.size) < 1:
                        raise ValueError(f"Invalid JPEG {image}")
                    if modern:
                        # PDFium rounds the A4 point dimensions upwards, subject
                        # to floating-point precision at exact pixel boundaries.
                        for dimension, millimeters in zip(page.size, (210, 297)):
                            exact = millimeters * meta["dpi"] / 25.4
                            if not math.ceil(exact - 0.001) <= dimension <= math.ceil(exact + 0.001):
                                raise ValueError(f"JPEG dimensions disagree with DPI for {image}")
                    if coordinates:
                        image_sizes.append(page.size)
                    page.load()  # Decode pixels as well as validating the JPEG header.
            for relative in images + ([pdf] if pdf else []):
                if file_sha256(paths[relative]) != rec["sha256"][relative]:
                    raise ValueError(f"File digest differs for {relative}")
            targets = {}
            for field in ("ground_truth", "normalized_ground_truth"):
                expected = f"{field}/{report_id}.json"
                if rec[field] != expected:
                    raise ValueError(f"Unexpected {field} path")
                target = _checked_json(paths[expected], expected, rec["sha256"])
                results = target["results"]
                if not isinstance(results, list) or not results or len(results) != rec["result_count"]:
                    raise ValueError(f"Invalid {field} result count")
                for row in results:
                    code = row["loinc"]
                    if code not in eligible:
                        raise ValueError(f"Ineligible LOINC {code}")
                    if set(row) != {"loinc", "unit", "test_name", "value", "reference_range", "flag", "panel"}:
                        raise ValueError("Invalid result fields")
                    if not all(isinstance(row[key], str) for key in ("unit", "test_name", "reference_range", "panel", "value")) or not row["value"].strip():
                        raise ValueError("Missing or invalid result text")
                    # Normalized annotations retain the selected same-code catalog name.
                    # check_projection verifies each printed name against that exact row.
                    if ((field == "normalized_ground_truth" and " ".join(row["test_name"].split()) not in name_keys[code])
                            or row["unit"] not in units[code]):
                        raise ValueError(f"Name or unit is inconsistent with LOINC {code}")
                    if revision >= 4 and terms[code]["scale"] == "Ord" and row["value"] not in {"Positivo", "Negativo"}:
                        raise ValueError(f"Unexpected literal binary answer for {code}")
                    if revision >= 4 and terms[code]["property"] == "Titr" and not re.fullmatch(r"1:[1-9][0-9]*", row["value"]):
                        raise ValueError(f"Invalid synthetic dilution format for {code}")
                    if field == "ground_truth":
                        code_counts[code] += 1
                        names.add(row["test_name"])
                targets[field] = target
            labels = targets["ground_truth"]["results"]
            check_projection(labels, targets["normalized_ground_truth"]["results"], rec["column_count"], rec["show_sections"],
                             meta["european"], reference_policy, revision, print_names=print_names,
                             template_text_revision=text_revision)
            if revision >= 5:
                for field, target in targets.items():
                    for row in target["results"]:
                        if row["unit"]:
                            composer.check_reported_value(row["loinc"], row["value"],
                                                          european=field == "ground_truth" and meta["european"])
            receipt = _checked_json(paths[coordinate_path], coordinate_path, rec["sha256"]) if coordinates else None
            if pdf:
                with closing(pypdfium2.PdfDocument(paths[pdf])) as doc:
                    if len(doc) != pages:
                        raise ValueError("PDF page count disagrees with manifest")
                    sizes = []
                    for number in range(1, pages + 1):
                        size = doc.get_page_size(number - 1)
                        _check_a4_dimensions(size, number, "canvas")
                        sizes.append(size)
                    if coordinates:
                        _check_coordinate_pages(receipt, rec, labels, sizes, image_sizes)
                    layout = (_check_heading_layout(records[-1], report_id, pages, labels,
                                                    targets["normalized_ground_truth"]["results"], receipt)
                              if heading_revision else None)
                    for index in range(pages):
                        with closing(doc[index]) as page:
                            # An A4 crop can conceal a larger medium. The
                            # direct accessor skips inherited MediaBox values.
                            # For those pages only the canvas size is checked.
                            medium = page.get_mediabox(fallback_ok=False)
                            if medium is not None:
                                # A PDF rectangle can list either corner first.
                                x0, y0, x1, y1 = medium
                                _check_a4_dimensions((abs(x1 - x0), abs(y1 - y0)), index + 1, "MediaBox")
                            if not modern:
                                continue
                            with closing(page.get_textpage()) as textpage:
                                text = textpage.get_text_bounded()
                                if ("DOCUMENTO SINTÉTICO DE ENTRENAMIENTO" not in text or
                                        ("INTERVALOS Y ALERTAS SIMULADOS" in text) != (reference_policy == "simulated")):
                                    raise ValueError(f"Incorrect synthetic training notice on PDF page {index + 1}")
                                headings = layout is not None and bool(layout[index]["headings"])
                                glyphs = _pdf_glyphs(textpage)
                                if coordinates and headings:
                                    glyphs = tuple(glyphs)
                                if coordinates:
                                    _check_coordinate_pdf_text(page, textpage, glyphs, receipt["pages"][index], labels)
                                if headings:
                                    rows = receipt["pages"][index]["rows"] if coordinates else None
                                    _check_pdf_headings(page, textpage, glyphs, layout[index], labels, index + 1, rows)
            elif coordinates:
                _check_coordinate_pages(receipt, rec, labels, [], image_sizes)
            for kind, row in zip(streams, records[1:]):
                check_training_record(kind, row, images, targets["ground_truth"])
            profiles[rec["profile"]] += 1
            regions[rec["region"]] += 1
            n_pages += pages
            n_images += len(images)
        except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
            error_type = PDFTextGeometryError if isinstance(exc, PDFTextGeometryError) else ValueError
            raise error_type(f"{report_id}: {exc}") from exc
    if n_reports != count:
        raise ValueError(f"Expected {count} reports, found {n_reports}")
    for folder, remaining in inventory.items():
        if remaining:
            relative = f"{folder}/{min(remaining)}"
            if folder == "coordinates":
                raise ValueError(f"Unexpected entries in coordinates directory: {relative}")
            raise ValueError(f"Unexpected files in {folder}: {relative}")
    minimum = max(minimum, recorded_minimum)
    if any(code_counts[code] < minimum for code in eligible):
        raise ValueError(f"Minimum coverage of {minimum} not reached for every eligible code")
    coverage = read_json(coverage_path)
    expected = {"total_reports": count, "failures": 0, "total_pages": n_pages, "total_images": n_images,
                "loinc_counts": {code: code_counts[code] for code in eligible},
                "total_loincs_in_dict": len(eligible), "unique_loincs_covered": len(code_counts),
                "unique_synonyms_used": len(names), "min_loinc_count": min(code_counts[code] for code in eligible),
                "max_loinc_count": max(code_counts.values()),
                "mean_loinc_count": round(sum(code_counts.values()) / len(eligible), 2),
                "loinc_coverage_pct": round(100 * len(code_counts) / len(eligible), 2), "profiles": dict(profiles), "regions": dict(regions)}
    for field, value in expected.items():
        actual = coverage.get(field)
        if isinstance(value, dict):
            valid_type = isinstance(actual, dict) and all(type(n) is int for n in actual.values())
        elif type(value) is int:
            valid_type = type(actual) is int
        else:
            valid_type = type(actual) in (int, float)
        if not valid_type or actual != value:
            raise ValueError(f"coverage_report.json disagrees with observed {field}")
    report = {"passed": True, "reports": count, "pages": n_pages, "images": n_images,
              "results": sum(code_counts.values()), "unique_loincs": len(code_counts), "exports": list(streams),
              "pdf_section_headings": "verified" if heading_revision else "unavailable"}
    if reports_digest is not None:
        if fmt == "jpg":
            pdf = {"status": "unavailable", "reason": "no_retained_pdf"}
        elif not coordinates:
            pdf = {"status": "unavailable", "reason": "no_result_coordinates"}
        else:
            pdf = {"status": "pass"}
        report["reports_sha256"] = reports_digest.hexdigest()
        report["checks"] = {"artifact_integrity": {"status": "pass"}, "pdf_text_geometry": pdf}
    return report
