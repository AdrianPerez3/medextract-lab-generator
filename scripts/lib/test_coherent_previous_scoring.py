"""Day 16b: the previous-result column through capture, projection and anchored row scoring.

The real pipeline runs end to end: generate ``coherent-previous-v1`` PDFs, capture them as ``clean-v2`` and
``camera-v1`` views, project the coordinate sidecar into each image, prepare paired E3 scoring and score with the
``score_lab_rows.py`` CLI. Every anchor is the centroid of a projected polygon, and every expected outcome is counted
from the projection geometry and the visible labels, never from scorer code.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

import generate_complete_synthetic as generator


SCORE_CLI = Path(__file__).resolve().parents[1] / "score_lab_rows.py"
NAMESPACE = "d16b-previous-scoring"
VIEWS = (("clean", "clean-v2"), ("camera", "camera-v1"))
# E3 scored field -> projected cell role (capture_scoring.E3_FIELDS, restated so the test does not import it).
E3_ROLES = {"test_name": "test_name", "value": "value", "unit": "unit", "reference": "reference_range"}
PRINTED_FIELDS = ("test_name", "value", "unit", "reference_range", "flag", "panel")
_PLAIN_DECIMAL = re.compile(r"[0-9]+(?:,[0-9]+)?")  # an es-ES result literal: unsigned, decimal comma

PROFILES = ("es-ES", "es-MX", "en-US")

# Base commit 7e1269a, extracted with `git archive 7e1269a` into a scratch directory and run there once on
# 2026-12-01 (same host and virtualenv): generate_complete_synthetic.py --schema-version 3 --format pdf
# --scenario coherent-routine-v1 --report-profile es-ES --template-family sectioned-table --count 2 --seed 42
# --case-namespace d16b-old-projection --workers 1, then capture_report_views.py --dpi 144 and
# project_capture_views.py for each recipe. Day 16c recomputed BASE_PROJECTION_SHA256,
# BASE_OLD_PROJECTION_DOCUMENTS_SHA256 and BASE_CLEAN_ROWS_SHA256 once from those 7e1269a outputs, regenerated with
# the 7e1269a scripts (cwd = the extracted tree) on 2026-12-01: the earlier raw pins (clean-v2 6b01e73b…, camera-v1
# 8df55b0c…, rows e7bf2de4…) were first reproduced from them byte for byte, then this file's canonical helpers were
# applied to them.
# BASE_PROJECTION_SHA256: SHA-256 of _canonical_projection(projection.jsonl). Each file embeds raster and JPEG
# digests, and camera-v1 also embeds NumPy/OpenCV stage matrices, so both are runtime-specific.
BASE_PROJECTION_SHA256 = {
    "clean-v2": "87e674814703e057b829b522293c49b690ab8aa04b7633b0d6f9be440e6b637a",
    "camera-v1": "1b3c3a1d2fd9e4f2e4cfe0c03e6a113d2ced5203623a8ef51511da001389b039",
}
# _documents_tree of that 7e1269a dataset: its PDFs and labels, byte for byte.
BASE_OLD_PROJECTION_DOCUMENTS_SHA256 = "0ff6db30bcf761a58b33f8a8c7ec6ebbd3797b35017bfcd7a5da955f420d34cc"
# The capture runtime those digests were taken under: the capture_bundle._PINNED_RUNTIME fields of the runtime that
# the 7e1269a capture bundles' metadata.json recorded (capture_bundle.current_runtime() gives the same shape).
BASE_CAPTURE_RUNTIME = {
    "python": "3.11.9", "machine": "arm64", "pdfium": "159.0.8149.0@sourcebuild-toolchained",
    "packages": {"Pillow": "13.0.0", "numpy": "2.4.6", "opencv-python-headless": "4.14.0.94", "pypdfium2": "5.15.2"},
    "pillow_jpeg": "6.2", "opencv_threads": 16,
    "opencv_build_sha256": "c201b5ba726b7370afc3cb0d338454e2964afe1aa907849908b27850ecc043cf",
}
# Runtime-independent part of the same clean-v2 projection: SHA-256 of the canonical JSON (_encoded) of each record's
# report_id, page, page_region and rows (floats rounded by _rounded), which come from sidecar boxes and an exact scale
# only.
BASE_CLEAN_ROWS_SHA256 = "0f8ae4fb50868fa13ab214da9bd0c1d2703518419b3fc8c3679f574eeb2bcf92"
# SHA-256 of scripts/lib/capture_geometry.py at 7e1269a, as a retained projection bundle records it.
BASE_CAPTURE_GEOMETRY_SHA256 = "3f251b76c60239ac42057256595fa39a063c755e2e1e163862508e25ca803474"
# 7e1269a again: coherent-routine-v1 --template-family sectioned-table --count 6 --seed 42
# --case-namespace d16b-row-edges --workers 1 per profile, regenerated with the 7e1269a scripts on 2026-12-01. Its
# coordinates/ trees first reproduced the earlier raw pins (es-ES bbfcb71a…, es-MX 39788d40…, en-US 1afef4fe…); in
# those 7e1269a sidecars 70, 58 and 56 of 200 adjacent row pairs overlap by float rounding. Day 16c shares the edges,
# so the sidecars are pinned by _canonical_coordinates_tree and the PDFs and labels by _documents_tree.
EDGE_NAMESPACE = "d16b-row-edges"
BASE_SECTIONED_COORDINATES_SHA256 = {
    "es-ES": "e73539590bcc562815b605a91cad38006aa2c0d84de5f7a4e75cdc6bf4efa489",
    "es-MX": "2c20d4dc3da8a23da7474b6376e6e15354540d9b4edcd3769af2f5bba56eef2c",
    "en-US": "f2889952c3e416f62e08e7dce944ee8ea89f3e92d235a61471ed16ff13eb78e0",
}
BASE_SECTIONED_DOCUMENTS_SHA256 = {
    "es-ES": "80e7b3c30de9b232fd022f0b1c853be3cd1158e9a5731f520833d2c0cd300aaf",
    "es-MX": "c864f9b8003e673807afe1600cce059d8e7712c9927f4ee4950afe480a45b6cc",
    "en-US": "9c027f2acd377467998d4dd93d91fcc5b8528d40b99cbfc1b04f515ef263549e",
}


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _read(path):
    return json.loads(path.read_bytes())


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _write_jsonl(path, items):
    path.write_bytes(b"".join(_encoded(item) + b"\n" for item in items))
    return path


def _generate(root, *flags, namespace=NAMESPACE, count=6):
    assert generator.main(["--schema-version", "3", "--format", "pdf", *flags, "--count", str(count),
                           "--seed", "42", "--case-namespace", namespace, "--workers", "1",
                           "--output", str(root)]) == 0
    return root


def _capture_and_project(dataset, root, label, recipe):
    from scripts.capture_report_views import main as capture
    from scripts.project_capture_views import main as project

    captures, geometry = root / label, root / f"{label}-geometry"
    assert capture(["--dataset", str(dataset), "--output", str(captures), "--capture-recipe", recipe,
                    "--dpi", "144"]) == 0
    assert project(["--dataset", str(dataset), "--captures", str(captures), "--output", str(geometry)]) == 0
    return captures, geometry


def _labels(dataset):
    """Visible rows by report ID, from the dataset's own manifest paths."""
    return {record["report_id"]: _read(dataset / record["ground_truth"])["results"]
            for record in lines(dataset / "reports.jsonl")}


# --- Canonical digests: outputs compared with 7e1269a apart from float rounding of coordinates --------------------
# Day 16c moved row bottoms (and the cell boxes built from them) by at most float rounding. These digests round every
# coordinate float to 6 decimals and re-derive each digest that is chained from a coordinate file, so a pin taken from
# 7e1269a outputs still proves that nothing else changed. Every other byte is compared as it is.

def _rounded(value):
    """The JSON value with every float rounded to 6 decimals; integers, strings, booleans and null are kept."""
    if type(value) is float:
        return round(value, 6)
    if type(value) is list:
        return [_rounded(item) for item in value]
    if type(value) is dict:
        return {key: _rounded(item) for key, item in value.items()}
    return value


# Key order of a schema-3 coordinate sidecar as pdf_dataset_v3 and pdf_renderer write it; every 7e1269a sidecar behind
# the pins has exactly these orders, with its cells in reading order.
_SIDECAR_KEYS = ("schema_version", "report_id", "coordinate_space", "ground_truth_sha256", "pages")
_PAGE_KEYS = ("page", "width", "height", "rows")
_ROW_KEYS = ("result_index", "loinc", "bbox", "cells", "observation_id")


def _canonical_sidecar_sha256(path):
    """SHA-256 of a schema-3 coordinate sidecar's canonical JSON (_encoded) with every float rounded to 6 decimals.

    The digest sorts keys and drops formatting, so the file's own form is asserted first. Its bytes must be the
    producer's encoding (generate_complete_synthetic._write_json_artifact with allow_nan=False: ensure_ascii=False,
    default separators, no indent, no trailing newline). Re-dumping keeps whatever key order was read, so the key
    order is asserted separately: fixed for the sidecar, page and row objects, and cells in reading order (band, then
    left edge), which is the order the layout lists its columns in.
    """
    raw = path.read_bytes()
    sidecar = json.loads(raw)
    assert raw == json.dumps(sidecar, ensure_ascii=False, allow_nan=False).encode("utf-8"), path
    assert tuple(sidecar) == _SIDECAR_KEYS, path
    for page in sidecar["pages"]:
        assert tuple(page) == _PAGE_KEYS, path
        for row in page["rows"]:
            cells = row["cells"]
            assert tuple(row) == _ROW_KEYS, (path, row["result_index"])
            assert list(cells) == sorted(cells, key=lambda role: (cells[role][1], cells[role][0])), (
                path, row["result_index"])
    return sha256(_encoded(_rounded(sidecar))).hexdigest()


def _canonical_coordinates_tree(dataset):
    """SHA-256 over the sorted "<file>\\t<canonical sidecar sha256>\\n" lines of coordinates/."""
    files = sorted((dataset / "coordinates").iterdir())
    assert files
    return sha256("".join(f"{path.name}\t{_canonical_sidecar_sha256(path)}\n" for path in files)
                  .encode()).hexdigest()


def _canonical_reports(dataset):
    """reports.jsonl bytes with each coordinate-file digest re-derived from the canonical sidecar.

    The stated digest must match the sidecar on disk and occur once in its line. Every other byte is kept.
    """
    canonical = []
    for line in (dataset / "reports.jsonl").read_bytes().splitlines(keepends=True):
        record = json.loads(line)
        if record.get("coordinates") is not None:
            sidecar = dataset / record["coordinates"]
            stated = record["sha256"][record["coordinates"]]
            assert stated == sha256(sidecar.read_bytes()).hexdigest() and line.count(stated.encode()) == 1
            line = line.replace(stated.encode(), _canonical_sidecar_sha256(sidecar).encode())
        canonical.append(line)
    return b"".join(canonical)


def _documents_tree(dataset):
    """SHA-256 over the "<path>\\t<sha256>\\n" lines of the PDFs, visible labels and normalized labels (folder by
    folder, each sorted), digested as they are on disk: these must stay byte-identical."""
    folders = ("pdfs", "ground_truth", "normalized_ground_truth")
    files = {folder: sorted((dataset / folder).iterdir()) for folder in folders}
    assert all(files.values())
    return sha256("".join(f"{path.relative_to(dataset).as_posix()}\t{sha256(path.read_bytes()).hexdigest()}\n"
                          for folder in folders for path in files[folder]).encode()).hexdigest()


def _report_identities(record, reports_sha256):
    """The source_report_group_id and report_view_id a projection record derives from a reports.jsonl digest."""
    from scripts.lib.capture_geometry import report_view_id, source_report_group_id

    recipe = record["recipe"]
    group = source_report_group_id(reports_sha256, record["report_id"], record["source"]["pdf_sha256"])
    return group, report_view_id(group, recipe["recipe_id"], recipe["recipe_revision"], record["raster"]["dpi"],
                                 recipe["requested_tier"])


def _canonical_projection(dataset, captures, geometry):
    """projection.jsonl bytes with every row float rounded and each value chained from a coordinate digest re-derived.

    A record states its sidecar's digest, the digest of its capture record (which states the sidecar's digest too),
    and two IDs derived from the reports.jsonl digest. Each is first checked against the files on disk, then
    recomputed from the canonical sidecar and the canonical reports.jsonl. Every other value is kept, and the
    re-encoding of each record must reproduce its line byte for byte.
    """
    reports_sha256 = sha256((dataset / "reports.jsonl").read_bytes()).hexdigest()
    canonical_reports_sha256 = sha256(_canonical_reports(dataset)).hexdigest()
    sidecars = {record["report_id"]: dataset / record["coordinates"] for record in lines(dataset / "reports.jsonl")}
    capture_lines = {}
    for line in (captures / "captures.jsonl").read_bytes().splitlines():
        view = json.loads(line)
        capture_lines[view["view_id"], view["page"]] = line
    canonical = []
    for line in (geometry / "projection.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        assert _encoded(record) == line
        sidecar, capture = sidecars[record["report_id"]], capture_lines[record["view_id"], record["page"]]
        stated = sha256(sidecar.read_bytes()).hexdigest()
        assert record["source"]["coordinates_sha256"] == json.loads(capture)["source_coordinates_sha256"] == stated
        assert record["capture_record_sha256"] == sha256(capture).hexdigest() and capture.count(stated.encode()) == 1
        assert (record["source_report_group_id"], record["report_view_id"]) == _report_identities(record,
                                                                                                    reports_sha256)
        rounded = _canonical_sidecar_sha256(sidecar)
        record["source"]["coordinates_sha256"] = rounded
        record["capture_record_sha256"] = sha256(capture.replace(stated.encode(), rounded.encode())).hexdigest()
        record["source_report_group_id"], record["report_view_id"] = _report_identities(record,
                                                                                         canonical_reports_sha256)
        record["rows"] = _rounded(record["rows"])
        canonical.append(_encoded(record) + b"\n")
    return b"".join(canonical)


def _heading_pages(dataset):
    """Each report's printed section headings per page: reports.jsonl heading_layout (schema 3) or, for schema 2,
    pdf_headings.jsonl."""
    records = lines(dataset / "reports.jsonl")
    if all("heading_layout" in record for record in records):
        return {record["report_id"]: record["heading_layout"]["pages"] for record in records}
    return {layout["report_id"]: layout["pages"] for layout in lines(dataset / "pdf_headings.jsonl")}


def _row_pairs(dataset):
    """Every pair of rows printed one after the other on a page, with the box of the section heading printed between
    them, or None."""
    headings = _heading_pages(dataset)
    for record in lines(dataset / "reports.jsonl"):
        coordinates = _read(dataset / record["coordinates"])
        for page, layout in zip(coordinates["pages"], headings[record["report_id"]], strict=True):
            sections = dict(layout["headings"])
            for upper, lower in zip(page["rows"], page["rows"][1:]):
                yield record["report_id"], upper, lower, sections.get(lower["result_index"])


def _assert_shared_edges(dataset):
    """Adjacent rows meet at one exact edge, and a section heading between two rows fills exactly the gap.

    Stacked-panel cells form two bands, so a row is compared through its box and its cells' outer edges: the lowest
    cell edge of the upper row and the highest cell edge of the lower row. A heading box starts at the upper row's
    bottom and ends at the lower row's top. No cell of the upper row may reach below the lower row's top. Returns how
    many pairs were joined and how many were separated.
    """
    counts = Counter()
    for report_id, upper, lower, heading in _row_pairs(dataset):
        where = (report_id, upper["result_index"])
        edge = lower["bbox"][1]
        if heading is not None:
            assert upper["bbox"][3] <= edge, (where, upper["bbox"][3], edge)
            assert (heading[1], heading[3]) == (upper["bbox"][3], edge), (where, heading, upper["bbox"][3], edge)
            counts["separated"] += 1
        else:
            assert upper["bbox"][3] == edge, (where, upper["bbox"][3], edge)
            assert max(cell[3] for cell in upper["cells"].values()) == edge, where
            assert min(cell[1] for cell in lower["cells"].values()) == edge, where
            counts["joined"] += 1
        assert all(cell[3] <= edge for cell in upper["cells"].values()), where
    return counts


def _centroid(polygon):
    # The vertex mean of a convex polygon with positive area lies strictly inside it.
    return [sum(axis) / len(polygon) for axis in zip(*polygon)]


def _printed(cell):
    return cell["geometry_state"] == "complete" and cell["content"] == "printed"


@pytest.mark.parametrize("profile", PROFILES)
def test_cumulative_rows_share_exact_edges(tmp_path, profile):
    """Adjacent cumulative-table rows share one exact edge, so the frozen scorer sees touching cells, not overlapping ones.

    The scorer compares cell interiors with exact rationals. A row bottom one float ULP below the next row's top is an
    overlap there, and it refuses the whole page. Rows separated by a section heading must not overlap either. Since
    Day 16c the older families share their edges too: with the same inputs their sidecars equal 7e1269a's apart from
    float rounding, and their PDFs and labels are byte-identical.
    """
    cumulative = _generate(tmp_path / "cumulative", "--scenario", "coherent-previous-v1", "--report-profile", profile,
                           namespace=EDGE_NAMESPACE)
    counts = _assert_shared_edges(cumulative)
    assert counts["joined"] >= 1 and counts["separated"] >= 1
    # Every cumulative cell spans its row, so each role meets the next row's cell of that role at the shared edge.
    for report_id, upper, lower, heading in _row_pairs(cumulative):
        if heading is None:
            assert all(upper["cells"][role][3] == lower["cells"][role][1] for role in upper["cells"]), (
                report_id, upper["result_index"])
    sectioned = _generate(tmp_path / "sectioned", "--scenario", "coherent-routine-v1", "--report-profile", profile,
                          "--template-family", "sectioned-table", namespace=EDGE_NAMESPACE)
    assert _canonical_coordinates_tree(sectioned) == BASE_SECTIONED_COORDINATES_SHA256[profile]
    assert _documents_tree(sectioned) == BASE_SECTIONED_DOCUMENTS_SHA256[profile]
    counts = _assert_shared_edges(sectioned)
    assert counts["joined"] >= 1 and counts["separated"] >= 1


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """es-ES, six reports, captured as clean-v2 and camera-v1 at 144 dpi, projected and prepared as paired E3."""
    from scripts.prepare_capture_scoring import main as prepare

    root = tmp_path_factory.mktemp("previous-scoring")
    dataset = _generate(root / "pdfs", "--scenario", "coherent-previous-v1", "--report-profile", "es-ES")
    views, options = {}, []
    for label, recipe in VIEWS:
        captures, geometry = _capture_and_project(dataset, root, label, recipe)
        views[label] = (captures, geometry)
        options += ["--view", label, str(captures), str(geometry)]
    scoring = root / "scoring"
    assert prepare(["--dataset", str(dataset), *options, "--output", str(scoring)]) == 0
    records = {(record["report_id"], record["report_view_id"], record["page"]): record
               for label, _ in VIEWS for record in lines(views[label][1] / "projection.jsonl")}
    return {"dataset": dataset, "views": views, "scoring": scoring, "pages": lines(scoring / "manifest.jsonl"),
            "records": records, "labels": _labels(dataset)}


def _score(tmp_path, name, manifest, protocol, predictions):
    """Run the score_lab_rows.py CLI as a recipient would and return its JSON result."""
    path = _write_jsonl(tmp_path / f"{name}.jsonl", predictions)
    command = [sys.executable, "-B", "-S", str(SCORE_CLI), "--manifest", str(manifest), "--predictions", str(path),
               "--protocol", str(protocol)]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True)
    assert completed.returncode == 0, completed.stderr.decode()
    return json.loads(completed.stdout)


def _plain_value_change(current, previous):
    """The previous literal differs from the current one as a plain value, so only the value text is wrong.

    Each literal is either an unsigned decimal or a word literal (an absent result such as ``No realizado``), and two
    decimals differ in their significant digits, so the difference is neither a reformat of the same number nor a
    power-of-ten slip. Comparators and signs, which the scorer reports under their own names, are left out.
    """
    if current == previous or not all(_PLAIN_DECIMAL.fullmatch(text) or not any(c.isdigit() for c in text)
                                      for text in (current, previous)):
        return False
    if _PLAIN_DECIMAL.fullmatch(current) and _PLAIN_DECIMAL.fullmatch(previous):
        return current.replace(",", "").strip("0") != previous.replace(",", "").strip("0")
    return True


def _select(variant, row, visible):
    """Whether a projected row takes part in a variant, decided from projection geometry and labels only."""
    if not row["scoring_eligible"]:
        return False
    if variant == "exact":  # also for layouts without a previous-result column
        return True
    has_previous = bool(row["cells"]["previous_value"]["polygon"])
    if variant == "previous_column":
        return has_previous
    if variant == "previous_text":
        return _plain_value_change(visible["value"], visible["previous_value"])
    if variant == "tie":
        return has_previous and visible["value"] == visible["previous_value"]
    raise AssertionError(variant)


def _candidate(variant, row, visible):
    """Anchors at the centroids of projected polygons; text from the visible label."""
    fields, anchors = {}, {}
    for field, role in E3_ROLES.items():
        cell = row["cells"].get(role)
        if cell is not None and _printed(cell):
            fields[field], anchors[field] = visible[role], _centroid(cell["polygon"])
    if variant in ("previous_column", "tie"):
        anchors["value"] = _centroid(row["cells"]["previous_value"]["polygon"])
    if variant in ("previous_column", "previous_text", "tie"):
        fields["value"] = visible["previous_value"]
    return {"prediction_id": f"{variant}-{row['observation_id']}", "fields": fields, "anchors": anchors}


def _predictions(pipeline, variant):
    """One prediction page per manifest page, in manifest order, with every candidate accepted.

    Counts are kept per paired condition; an unpaired package has none, so they are kept under None.
    """
    stream, selected = [], Counter()
    for page in pipeline["pages"]:
        record = pipeline["records"][page["report_id"], page["view_id"], page["page"]]
        labels = pipeline["labels"][page["report_id"]]
        candidates = []
        for row in record["rows"]:
            visible = labels[row["result_index"]]
            if _select(variant, row, visible):
                candidates.append(_candidate(variant, row, visible))
                selected[page.get("condition")] += 1
        stream.append({key: page[key] for key in ("schema_version", "report_id", "view_id", "page",
                                                   "image_sha256", "image_size")}
                      | {"engine_status": "completed", "predictions": candidates, "decisions": [
                          {"candidate_ids": [c["prediction_id"]], "selected_id": c["prediction_id"],
                           "status": "accepted", "reason": "control", "image_sha256": page["image_sha256"]}
                          for c in candidates]})
    return stream, selected


def _rows_by_view(pipeline):
    rows = {label: [] for label, _ in VIEWS}
    for page in pipeline["pages"]:
        record = pipeline["records"][page["report_id"], page["view_id"], page["page"]]
        rows[page["condition"]].extend(record["rows"])
    return rows


def _states(**counts):
    return {state: count for state, count in counts.items() if count}


def test_clean_and_camera_views_score_previous_column_reads_as_wrong_column(pipeline, tmp_path):
    scoring = pipeline["scoring"]
    manifest, protocol = scoring / "manifest.jsonl", scoring / "protocol.json"
    assert _read(protocol)["track"] == "anchored"
    # Every nonempty projected previous_value polygon is a manifest distractor, in row order; empty ones are not.
    for page in pipeline["pages"]:
        record = pipeline["records"][page["report_id"], page["view_id"], page["page"]]
        expected = [row["cells"]["previous_value"]["polygon"] for row in record["rows"]
                    if row["cells"]["previous_value"]["polygon"]]
        assert expected
        assert [item["polygon"] for item in page.get("distractors", ())
                if item["column"] == "previous_value"] == expected
    rows = _rows_by_view(pipeline)
    assert {label: len(items) for label, items in rows.items()} == {"clean": 156, "camera": 156}
    labels = pipeline["labels"]
    visible = {row["observation_id"]: row for items in labels.values() for row in items}
    results = {variant: _score(tmp_path, variant, manifest, protocol, _predictions(pipeline, variant)[0])
               for variant in ("exact", "previous_column", "previous_text", "tie")}
    for label, _ in VIEWS:
        view_rows = rows[label]
        eligible = sum(row["scoring_eligible"] for row in view_rows)
        unavailable = len(view_rows) - eligible
        count = {variant: sum(_select(variant, row, visible[row["observation_id"]]) for row in view_rows)
                 for variant in ("previous_column", "previous_text", "tie")}
        assert eligible >= 1 and min(count.values()) >= 1, (label, eligible, count)
        summary = {variant: result["strata"]["view"][label] for variant, result in results.items()}
        # (a) every anchor on the current cells with the current text: exact.
        exact = summary["exact"]
        assert exact["tuple"]["matched"] == exact["tuple"]["expected"] == exact["tuple"]["submitted"] == eligible
        assert exact["association"]["matched"] == eligible
        assert exact["headline_errors"] == {} and exact["row_states"] == _states(exact=eligible,
                                                                                 unavailable=unavailable)
        # (b) the value anchor in the previous cell with the previous text: wrong_column, and no tuple, association or
        # value-field credit. Field credit is recorded per anchor, so a test name or unit read in its own printed,
        # complete cell keeps its own point (docs/dataset-schema-v3.md, "Checks and scoring"). This scenario prints
        # no reference range, so that field has nothing to keep.
        moved = summary["previous_column"]
        assert moved["tuple"]["submitted"] == count["previous_column"]
        assert moved["tuple"]["matched"] == moved["association"]["matched"] == 0
        assert moved["headline_errors"] == {"wrong_column": count["previous_column"]}
        assert moved["geometry"] == {"wrong_column": count["previous_column"]}
        assert moved["row_states"] == _states(missing=eligible, unavailable=unavailable)
        assert moved["fields"]["value"]["matched"] == 0
        kept = {field: sum(_select("previous_column", row, visible[row["observation_id"]])
                           and _printed(row["cells"][field]) for row in view_rows) for field in ("test_name", "unit")}
        assert kept["test_name"] == count["previous_column"] and kept["unit"] >= 1, kept
        assert {field: moved["fields"][field]["matched"] for field in kept} == kept
        # (c) the value anchor in the current cell with a differing previous text: a located wrong value.
        copied = summary["previous_text"]
        assert copied["tuple"]["submitted"] == copied["association"]["matched"] == count["previous_text"]
        assert copied["tuple"]["matched"] == 0
        assert copied["headline_errors"] == {"wrong_value": count["previous_text"]}
        assert copied["row_states"] == _states(wrong=count["previous_text"], unavailable=unavailable,
                                               missing=eligible - count["previous_text"])
        # (d) real ties, previous text identical to the current text, anchored in the previous cell: no credit.
        tie = summary["tie"]
        assert tie["tuple"]["submitted"] == count["tie"]
        assert tie["tuple"]["matched"] == tie["association"]["matched"] == 0
        assert tie["headline_errors"] == {"wrong_column": count["tie"]}
        assert tie["row_states"] == _states(missing=eligible, unavailable=unavailable)
        assert tie["fields"]["value"]["matched"] == 0
    # In each view, the first tie in label order (report, then printed row) among the rows that view can score
    # (eligible, with a nonempty previous polygon: _select, from projection geometry and labels only) is scored there,
    # with no row credit. Camera warps vary by platform, so each view picks its own first tie.
    order = {row["observation_id"]: (report_id, index) for report_id, items in labels.items()
             for index, row in enumerate(items)}
    first = {label: min((row["observation_id"] for row in rows[label]
                         if _select("tie", row, visible[row["observation_id"]])), key=order.__getitem__)
             for label, _ in VIEWS}
    scored = {label: set() for label, _ in VIEWS}
    for page, detail in zip(pipeline["pages"], results["tie"]["pages"], strict=True):
        for proposal in detail["accepted"]:
            assert proposal["headline_error"] == "wrong_column" and proposal["observation_id"] is None
            scored[page["condition"]].add(proposal["prediction_id"].removeprefix("tie-"))
    assert all(first[label] in scored[label] for label, _ in VIEWS), (first, scored)


def test_camera_view_keeps_previous_distractor_or_skips_empty(pipeline, tmp_path):
    """Crop a real camera view through its previous column and below its middle row, then re-project it.

    Rows above the cut keep a partially clipped previous polygon, which must stay a distractor. Rows below it lose
    every polygon, and their empty previous cell must be skipped without error.
    """
    from types import SimpleNamespace

    from scripts.lib.capture_bundle import projection_records, read_capture_bundle
    from scripts.lib.capture_recipes import get_capture_recipe
    from scripts.lib.capture_scoring import _e3_page
    from scripts.lib.evaluation_source import PdfSplitSource

    dataset = pipeline["dataset"]
    captures, geometry = pipeline["views"]["camera"]
    bundle = read_capture_bundle(captures)
    original = lines(geometry / "projection.jsonl")
    index = next(number for number, record in enumerate(original)
                 if all(row["scoring_eligible"] for row in record["rows"]))
    view, line, rows = bundle.records[index], bundle.lines[index], original[index]["rows"]
    middle = rows[len(rows) // 2]["cells"]
    width = int(_centroid(middle["previous_value"]["polygon"])[0])
    height = int(_centroid(middle["value"]["polygon"])[1])
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    cropped = {**view, "width": width, "height": height,
               "geometry_stages": [*view["geometry_stages"],
                                   {"name": "crop", "matrix": identity, "canvas": [width, height]}]}
    source = PdfSplitSource.read(dataset)
    ((_, record),) = projection_records(source, SimpleNamespace(lines=(line,), records=(cropped,), meta=bundle.meta),
                                        get_capture_recipe("camera-v1"))
    previous = [row["cells"]["previous_value"] for row in record["rows"]]
    states = Counter(cell["geometry_state"] for cell in previous)
    assert states["partial"] >= 1 and states["outside"] >= 1, states
    assert not any(cell["polygon"] for cell in previous if cell["geometry_state"] in ("outside", "degenerate"))
    labels = pipeline["labels"][record["report_id"]]
    page = _e3_page(record, labels, "camera", False)
    kept = [cell["polygon"] for cell in previous if cell["polygon"]]
    assert [item["polygon"] for item in page["distractors"] if item["column"] == "previous_value"] == kept
    assert len(kept) == states["partial"] + states["complete"] < len(previous)
    partial = [row for row in record["rows"]
               if row["scoring_eligible"] and row["cells"]["previous_value"]["geometry_state"] == "partial"]
    assert partial
    candidates = [_candidate("previous_column", row, labels[row["result_index"]]) for row in partial]
    manifest = _write_jsonl(tmp_path / "manifest.jsonl", [page])
    protocol = tmp_path / "protocol.json"
    protocol.write_bytes(_encoded({"protocol_schema_version": 1, "track": "anchored",
                                   "coordinate_space": "image-pixels"}) + b"\n")
    prediction = {key: page[key] for key in ("schema_version", "report_id", "view_id", "page", "image_sha256",
                                             "image_size")} | {
        "engine_status": "completed", "predictions": candidates, "decisions": [
            {"candidate_ids": [c["prediction_id"]], "selected_id": c["prediction_id"], "status": "accepted",
             "reason": "control", "image_sha256": page["image_sha256"]} for c in candidates]}
    metrics = _score(tmp_path, "cropped", manifest, protocol, [prediction])["metrics"]
    assert metrics["headline_errors"] == {"wrong_column": len(partial)}
    assert metrics["tuple"]["matched"] == metrics["association"]["matched"] == 0
    assert metrics["fields"]["value"]["matched"] == 0
    assert metrics["fields"]["test_name"]["matched"] == sum(_printed(row["cells"]["test_name"]) for row in partial)


@pytest.mark.parametrize("profile", ("es-ES", "es-MX", "en-US"))
def test_training_answer_never_contains_previous_values(tmp_path, profile):
    """Answers equal the visible rows' six printed fields, which are the current results.

    They are compared with the printed rows, not the typed current observations: when the current result is absent,
    the row prints the previous result's unit, and the answer correctly carries that printed unit.
    """
    from scripts.lib.observations import parse_observation_v3
    from scripts.lib.training_answer import project_v3_training_answer

    dataset = _generate(tmp_path / "pdfs", "--scenario", "coherent-previous-v1", "--report-profile", profile)
    differing = absent_current_with_unit = 0
    for record in lines(dataset / "reports.jsonl"):
        visible = _read(dataset / record["ground_truth"])
        normalized = _read(dataset / record["normalized_ground_truth"])
        rows = visible["results"]
        assert all("previous_value" in row and "previous_observation_id" in row for row in rows)
        printed = [{field: row[field] for field in PRINTED_FIELDS} for row in rows]
        observations = [parse_observation_v3(item) for item in normalized["results"]]
        extraction = project_v3_training_answer(visible)
        normalization = project_v3_training_answer(visible, task="normalization", normalized=observations)
        assert extraction == {"results": printed}
        assert normalization == {"results": [{**fields, "loinc": row["loinc"]} for fields, row in zip(printed, rows)]}
        previous_ids = {row["previous_observation_id"] for row in rows}
        assert previous_ids == {item["observation_id"] for item in normalized["previous_results"]}
        for answer in (extraction, normalization):
            text = json.dumps(answer, ensure_ascii=False)
            assert "previous_value" not in text and "previous_observation_id" not in text
            assert not any(identity in text for identity in previous_ids)
            assert all(set(row) <= {*PRINTED_FIELDS, "loinc"} for row in answer["results"])
        differing += sum(row["value"] != row["previous_value"] for row in rows)
        absent_current_with_unit += sum(not any(c.isdigit() for c in row["value"]) and bool(row["unit"])
                                        for row in rows)
    # Not vacuous: previous literals differ from the answers, and an absent current row keeps its printed unit.
    assert differing >= 1 and absent_current_with_unit >= 1


@pytest.mark.parametrize(("label", "recipe"), VIEWS)
def test_old_capture_projection_unchanged(tmp_path, label, recipe):
    """A Day 16 coherent-routine-v1 capture projects to what 7e1269a produced, apart from float rounding of the
    coordinates; only the drift flag differs.

    The projection is compared canonically (_canonical_projection): row floats rounded to 6 decimals, and the values
    chained from the sidecar digest re-derived. The source PDFs and labels must be byte-identical. The whole-file
    digests hold under the recorded capture runtime only. Elsewhere camera-v1 is skipped, while clean-v2 still compares
    its runtime-independent rows and the drift-flag receipts.
    """
    from scripts.lib.capture_bundle import _runtime_mismatch, current_runtime, validate_capture_views

    drift = _runtime_mismatch(BASE_CAPTURE_RUNTIME, current_runtime())
    if recipe == "camera-v1" and drift is not None:
        pytest.skip(f"The camera-v1 projection digest was recorded under another capture runtime ({drift} differs); "
                    "its stage matrices and image bytes depend on that runtime")
    dataset = _generate(tmp_path / "pdfs", "--scenario", "coherent-routine-v1", "--report-profile", "es-ES",
                        "--template-family", "sectioned-table", namespace="d16b-old-projection", count=2)
    assert _documents_tree(dataset) == BASE_OLD_PROJECTION_DOCUMENTS_SHA256
    captures, geometry = _capture_and_project(dataset, tmp_path, label, recipe)
    records = lines(geometry / "projection.jsonl")
    if recipe == "clean-v2":
        rows = [{key: record[key] for key in ("report_id", "page", "page_region")} | {"rows": _rounded(record["rows"])}
                for record in records]
        assert sha256(_encoded(rows)).hexdigest() == BASE_CLEAN_ROWS_SHA256
    if drift is None:
        assert sha256(_canonical_projection(dataset, captures, geometry)).hexdigest() == BASE_PROJECTION_SHA256[recipe]
    assert not any("previous_value" in row["cells"] for record in records for row in record["rows"])
    # The bundle 7e1269a retains for these inputs differs only in its recorded capture_geometry.py digest.
    retained = tmp_path / f"{label}-retained"
    shutil.copytree(geometry, retained)
    meta = _read(retained / "metadata.json")
    assert meta["implementation_sha256"]["scripts/lib/capture_geometry.py"] != BASE_CAPTURE_GEOMETRY_SHA256
    meta["implementation_sha256"]["scripts/lib/capture_geometry.py"] = BASE_CAPTURE_GEOMETRY_SHA256
    (retained / "metadata.json").write_bytes(_encoded(meta) + b"\n")
    current = validate_capture_views(dataset, captures, projection=geometry)
    old = validate_capture_views(dataset, captures, projection=retained)
    assert current["passed"] and old["passed"], (current, old)
    assert current["projection_claims"]["implementation_matches_current"] is True
    assert old["projection_claims"]["implementation_matches_current"] is False
    for receipt in (current, old):
        del receipt["projection_claims"]["implementation_matches_current"]
        del receipt["inputs"]["projection"]["metadata_sha256"]  # metadata.json bytes hold the drift
    assert old == current
