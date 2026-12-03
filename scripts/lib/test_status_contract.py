"""Day 17 E3 status contract: result kinds, absent-result status codes and a status lexicon, all opt-in.

``prepare_capture_scoring.py --status-contract`` adds each manifest row's ``result_kind`` (and, for an absent result,
its HL7 data-absent-reason ``status``) plus ``status_contract: 1`` and the ``status_lexicon`` to the protocol. Only then
does ``lab_row_scoring`` accept those keys and a per-candidate ``status`` code, and add a ``status`` section. Without
the contract every output stays byte-identical.

Synthetic pages are built from rectangles here. The real pipeline (generate, capture, project, prepare) supplies the
coherent and glucose data. Every expected outcome is counted from projection geometry, visible and normalized labels
and the dataset's own glossary resources, never from scorer code.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

import generate_complete_synthetic as generator
from scripts.lib.lab_row_scoring import score_evaluation


ROOT = Path(__file__).resolve().parents[2]
SCORE_CLI = ROOT / "scripts" / "score_lab_rows.py"
GOLDEN = ROOT / "examples" / "lab-row-scoring"
RESOURCES = Path(__file__).resolve().with_name("resources")
NAMESPACE = "d17-status-contract"
DIGEST = "a" * 64
FIELDS = ("test_name", "value", "unit", "reference")
# E3 scored field -> projected cell role (restated so the test does not import capture_scoring).
E3_ROLES = {"test_name": "test_name", "value": "value", "unit": "unit", "reference": "reference_range"}
OUTCOMES = ("exact", "misread", "mislocated", "missing", "review", "ambiguous", "unavailable")
CLASSES = ("status_as_value", "value_as_status", "wrong_status")
LEXICON = [{"literal": "Error de cálculo", "code": "error"}, {"literal": "No realizado", "code": "not-performed"}]

# SHA-256 of the scoring manifest that commit 966dca0 (before the status contract) prepares for each fixture below,
# with every page's image_sha256 replaced by "masked" and re-encoded canonically (_masked). Regenerated on 2026-12-02
# from `git archive 966dca0` in a scratch directory, with the same generator arguments, clean-v2 at 137 dpi, and the
# pinned interpreter. Clean-v2 polygons come from sidecar boxes and an exact scale, so only the JPEG digests depend
# on the capture runtime; they are masked.
BASE_V1_MASKED_MANIFEST_SHA256 = {
    "routine": "b88861b0ad831925116d21fd8efd4d94f3de73165235b6f43d237a7d0f0aa196",
    "glucose": "55e9fe37ed7d1ec6498b59d98a7bb6bf2d3cf0b94b605a539a66aa706cc0e1bf",
}


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _read(path):
    return json.loads(path.read_bytes())


def _jsonl(items):
    return b"".join(_encoded(item) + b"\n" for item in items)


def _masked(pages):
    return sha256(_jsonl({**page, "image_sha256": "masked"} for page in pages)).hexdigest()


# --- Synthetic pages --------------------------------------------------------------------------------------------

def rect(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def row(number, value, *, kind="quantity", status=None, unit="mg/dL"):
    """A printed row; the unit cell is blank (with its polygon) when no unit is printed, as for absent results."""
    y = 10 + number * 15
    cells = {
        "test_name": {"visibility": "visible", "text": f"Prueba {number}", "polygon": rect(5, y, 50, y + 12)},
        "value": {"visibility": "visible", "text": value, "polygon": rect(51, y, 84, y + 12)},
        "unit": ({"visibility": "visible", "text": unit, "polygon": rect(85, y, 115, y + 12)} if unit else
                 {"visibility": "blank", "text": "", "polygon": rect(85, y, 115, y + 12)}),
        "reference": {"visibility": "absent"},
    }
    result = {"observation_id": f"obs-{number}", "cells": cells}
    if kind is not None:
        result["result_kind"] = kind
    if status is not None:
        result["status"] = status
    return result


def absent(number, literal="No realizado", code="not-performed"):
    return row(number, literal, kind="absent", status=code, unit="")


def candidate(name, number, value, *, unit=None, value_point=None, name_point=None, **extra):
    y = 15 + number * 15
    result = {"prediction_id": name,
              "anchors": {"test_name": name_point or [20, y], "value": value_point or [64, y]},
              "fields": {"test_name": f"Prueba {number}", "value": value}}
    if unit:
        result["anchors"]["unit"], result["fields"]["unit"] = [100, y], unit
    return {**result, **extra}


def page(*rows, **rest):
    return {"schema_version": 3, "report_id": "RPT_1", "view_id": "clean", "page": 1, "image_size": [200, 240],
            "image_sha256": DIGEST, "rows": list(rows), **rest}


def predict(reference, *items, reviews=()):
    key = {field: reference[field] for field in
           ("schema_version", "report_id", "view_id", "page", "image_size", "image_sha256")}
    excluded = {name for names in reviews for name in names}
    decisions = [{"candidate_ids": [item["prediction_id"]], "selected_id": item["prediction_id"],
                  "status": "accepted", "reason": "synthetic_control", "image_sha256": DIGEST}
                 for item in items if item["prediction_id"] not in excluded]
    decisions.extend({"candidate_ids": list(names), "status": "review", "reason": "low_confidence",
                      "image_sha256": DIGEST} for names in reviews)
    return {**key, "engine_status": "completed", "predictions": list(items), "decisions": decisions}


def score(tmp_path, pages, outputs, *, contract=True, **settings):
    protocol = {"protocol_schema_version": 1, "coordinate_space": "image-pixels", "track": "anchored", **settings}
    if contract:
        protocol.update(status_contract=1, status_lexicon=LEXICON)
    (tmp_path / "manifest.jsonl").write_bytes(_jsonl(pages))
    (tmp_path / "predictions.jsonl").write_bytes(_jsonl(outputs))
    (tmp_path / "protocol.json").write_bytes(_encoded(protocol) + b"\n")
    return score_evaluation(tmp_path / "manifest.jsonl", tmp_path / "predictions.jsonl",
                            protocol=tmp_path / "protocol.json")


def kinds(**rows):
    """rows_by_result_kind with every outcome present, e.g. kinds(absent={"exact": 1})."""
    return {kind: {outcome: counts.get(outcome, 0) for outcome in OUTCOMES} for kind, counts in rows.items()}


def classes(**counts):
    return {name: counts.get(name, 0) for name in CLASSES}


# --- The real pipeline ------------------------------------------------------------------------------------------

def _pipeline(root, scenario, profile, family, count):
    """Generate, capture clean-v2 at 137 dpi, project, and prepare once without and once with the contract."""
    from scripts.capture_report_views import capture_dataset
    from scripts.prepare_capture_scoring import main as prepare
    from scripts.project_capture_views import main as project

    dataset = root / "pdfs"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--scenario", scenario,
                           "--report-profile", profile, "--template-family", family, "--count", str(count),
                           "--seed", "42", "--case-namespace", NAMESPACE, "--workers", "1",
                           "--output", str(dataset)]) == 0
    captures, geometry = root / "clean", root / "geometry"
    capture_dataset(dataset, captures, "clean-v2", dpi=137)
    assert project(["--dataset", str(dataset), "--captures", str(captures), "--output", str(geometry)]) == 0
    packages = {}
    for name, options in (("v1", ()), ("status", ("--status-contract",))):
        packages[name] = root / name
        assert prepare(["--dataset", str(dataset), "--view", "clean", str(captures), str(geometry),
                        "--output", str(packages[name]), *options]) == 0
    reports = lines(dataset / "reports.jsonl")
    return {
        "dataset": dataset, "profile": profile, "packages": packages,
        "records": {(record["report_id"], record["report_view_id"], record["page"]): record
                    for record in lines(geometry / "projection.jsonl")},
        "visible": {report["report_id"]: _read(dataset / report["ground_truth"])["results"] for report in reports},
        "normalized": {item["observation_id"]: item["result"] for report in reports
                       for item in _read(dataset / report["normalized_ground_truth"])["results"]},
    }


@pytest.fixture(scope="module")
def routine(tmp_path_factory):
    """coherent-routine-v1, es-ES: six cases, whose schedule marks first-visit measurements not performed."""
    return _pipeline(tmp_path_factory.mktemp("routine"), "coherent-routine-v1", "es-ES", "sectioned-table", 6)


@pytest.fixture(scope="module")
def glucose(tmp_path_factory):
    """glucose-absent-repeat-v1, en-US: a not-performed first episode and its measured repeat."""
    return _pipeline(tmp_path_factory.mktemp("glucose"), "glucose-absent-repeat-v1", "en-US", "stacked-panel", 1)


def _glossary_lexicon(profile):
    literals = _read(RESOURCES / "coherent_report_glossary.json")["profiles"][profile]["absent_literals"]
    return [{"literal": literal, "code": code} for literal, code in sorted((v, k) for k, v in literals.items())]


def _profile_lexicon(profile):
    # The glucose scenarios print one typed absence, not-performed, as the profile's absent literal.
    literal = _read(RESOURCES / "report_profiles.json")["profiles"][profile]["absent_literal"]
    return [{"literal": literal, "code": "not-performed"}]


def _centroid(polygon):
    # The vertex mean of a convex polygon with positive area lies strictly inside it.
    return [sum(axis) / len(polygon) for axis in zip(*polygon)]


def _printed(cell):
    return cell["geometry_state"] == "complete" and cell["content"] == "printed"


def _oracle(row, visible):
    fields, anchors = {}, {}
    for field, role in E3_ROLES.items():
        cell = row["cells"].get(role)
        if cell is not None and _printed(cell):
            fields[field], anchors[field] = visible[role], _centroid(cell["polygon"])
    return {"prediction_id": row["observation_id"], "fields": fields, "anchors": anchors}


def _stream(pipeline, package, build):
    """One prediction page per manifest page; build(row, visible) returns a candidate or None."""
    stream = []
    for reference in lines(pipeline["packages"][package] / "manifest.jsonl"):
        record = pipeline["records"][reference["report_id"], reference["view_id"], reference["page"]]
        labels = pipeline["visible"][reference["report_id"]]
        items = [item for item in (build(row, labels[row["result_index"]]) for row in record["rows"]) if item]
        stream.append(predict(reference, *items) | {"decisions": [
            {"candidate_ids": [item["prediction_id"]], "selected_id": item["prediction_id"], "status": "accepted",
             "reason": "control", "image_sha256": reference["image_sha256"]} for item in items]})
    return stream


def _score_package(tmp_path, pipeline, package, stream, name):
    predictions = tmp_path / f"{name}.jsonl"
    predictions.write_bytes(_jsonl(stream))
    folder = pipeline["packages"][package]
    return score_evaluation(folder / "manifest.jsonl", predictions, protocol=folder / "protocol.json")


def _strip_status(result):
    """A contract score without its status sections, row annotations and the two changed input digests."""
    result = json.loads(json.dumps(result))
    summaries = [result["metrics"], *(item for axis in result["strata"].values() for item in axis.values())]
    for summary in summaries:
        del summary["status"]
    for detail in result["pages"]:
        for item in detail["rows"]:
            for key in ("result_kind", "outcome", "status_class"):
                del item[key]
    for key in ("manifest", "protocol"):
        del result["input_sha256"][key]
    return result


# --- Tests ------------------------------------------------------------------------------------------------------

def test_v1_outputs_byte_identical_without_contract(routine, glucose, tmp_path):
    # The frozen golden: the CLI's stdout is the stored score.json byte for byte, with and without --summary.
    command = [sys.executable, "-B", "-S", str(SCORE_CLI), "--manifest", str(GOLDEN / "manifest.jsonl"),
               "--predictions", str(GOLDEN / "predictions.jsonl"), "--protocol", str(GOLDEN / "protocol.json")]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, check=True)
    assert completed.stdout == (GOLDEN / "score.json").read_bytes()
    summary = json.loads(subprocess.run([*command, "--summary"], cwd=tmp_path, capture_output=True,
                                        check=True).stdout)
    expected = _read(GOLDEN / "score.json")
    del expected["pages"]
    assert summary == expected and "status" not in summary["metrics"]

    for name, pipeline in (("routine", routine), ("glucose", glucose)):
        v1, status = (pipeline["packages"][key] for key in ("v1", "status"))
        manifest = (v1 / "manifest.jsonl").read_bytes()
        pages = lines(v1 / "manifest.jsonl")
        # Without the flag, the manifest is 966dca0's (JPEG digests masked) and the protocol is the plain v1 protocol.
        assert _masked(pages) == BASE_V1_MASKED_MANIFEST_SHA256[name]
        assert (v1 / "protocol.json").read_bytes() == _encoded(
            {"coordinate_space": "image-pixels", "manifest_sha256": sha256(manifest).hexdigest(),
             "protocol_schema_version": 1, "track": "anchored"}) + b"\n"
        # With the flag, removing exactly the added keys gives the v1 bytes back.
        stripped = [{**item, "rows": [{key: value for key, value in entry.items()
                                       if key not in ("result_kind", "status")} for entry in item["rows"]]}
                    for item in lines(status / "manifest.jsonl")]
        assert _jsonl(stripped) == manifest
        protocol = _read(status / "protocol.json")
        assert protocol.pop("status_contract") == 1 and protocol.pop("status_lexicon")
        assert protocol == {**_read(v1 / "protocol.json"),
                            "manifest_sha256": sha256((status / "manifest.jsonl").read_bytes()).hexdigest()}
        for other in ("crosswalk.jsonl", "inputs/inputs.jsonl"):
            assert (status / other).read_bytes() == (v1 / other).read_bytes()

        # The same oracle stream scores the same on both packages; only the contract adds its status sections.
        stream = _stream(pipeline, "v1", _oracle)
        plain = _score_package(tmp_path, pipeline, "v1", stream, f"{name}-oracle")
        assert "status" not in plain["metrics"] and not any(
            "status" in item for axis in plain["strata"].values() for item in axis.values())
        assert not any({"result_kind", "outcome", "status_class"} & item.keys()
                       for detail in plain["pages"] for item in detail["rows"])
        contract = _score_package(tmp_path, pipeline, "status", stream, f"{name}-oracle")
        plain = json.loads(json.dumps(plain))
        plain["input_sha256"] = {key: value for key, value in plain["input_sha256"].items()
                                 if key not in ("manifest", "protocol")}
        assert _strip_status(contract) == plain


def test_manifest_carries_result_kind_and_status_only_with_flag(routine, glucose):
    for pipeline, expected_lexicon in ((routine, _glossary_lexicon("es-ES")), (glucose, _profile_lexicon("en-US"))):
        v1, status = (pipeline["packages"][key] for key in ("v1", "status"))
        assert not any({"result_kind", "status"} & entry.keys()
                       for item in lines(v1 / "manifest.jsonl") for entry in item["rows"])
        assert not {"status_contract", "status_lexicon"} & _read(v1 / "protocol.json").keys()
        kinds_seen = Counter()
        for item in lines(status / "manifest.jsonl"):
            for entry in item["rows"]:
                result = pipeline["normalized"][entry["observation_id"]]
                kinds_seen[result["kind"]] += 1
                assert entry["result_kind"] == result["kind"]
                if result["kind"] == "absent":
                    assert result["reason_system"] == "http://terminology.hl7.org/CodeSystem/data-absent-reason"
                    assert entry["status"] == result["reason"]
                else:
                    assert "status" not in entry
        assert kinds_seen["absent"] >= 1 and kinds_seen["quantity"] >= 1, kinds_seen
        manifest = (status / "manifest.jsonl").read_bytes()
        assert _read(status / "protocol.json") == {
            "coordinate_space": "image-pixels", "manifest_sha256": sha256(manifest).hexdigest(),
            "protocol_schema_version": 1, "track": "anchored", "status_contract": 1,
            "status_lexicon": expected_lexicon}
        meta = _read(status / "metadata.json")
        assert meta["files"]["protocol.json"] == sha256((status / "protocol.json").read_bytes()).hexdigest()
        assert meta["files"]["manifest.jsonl"] == sha256(manifest).hexdigest()
    # Every printed absence literal of the profile is declared, not only the ones this cohort happens to print.
    assert len(_glossary_lexicon("es-ES")) == 6


def test_exact_status_literal_without_code_is_exact(tmp_path):
    reference = page(absent(0), row(1, "4,4"), strata={"profile": "es-ES"})
    result = score(tmp_path, [reference], [predict(reference, candidate("status", 0, "No realizado"),
                                                   candidate("number", 1, "4,4", unit="mg/dL"))])
    status = result["metrics"]["status"]
    assert status == {"rows_by_result_kind": kinds(absent={"exact": 1}, quantity={"exact": 1}),
                      "status_classes": classes(), "status_code": {"submitted": 0, "agree": 0, "disagree": 0}}
    assert result["metrics"]["tuple"]["matched"] == 2 and result["metrics"]["row_states"] == {"exact": 2}
    assert result["strata"]["profile"]["es-ES"]["status"] == status
    assert [(item["result_kind"], item["outcome"], item["status_class"]) for item in result["pages"][0]["rows"]] == [
        ("absent", "exact", None), ("quantity", "exact", None)]


@pytest.mark.parametrize(("case", "rows", "value", "expected"), (
    ("status_as_value", "absent", "4,4", "status_as_value"),
    ("wrong_status", "absent", "Error de cálculo", "wrong_status"),
    ("value_as_status", "quantity", "No realizado", "value_as_status"),
    # Controls: whitespace folds before the lexicon is consulted, and an empty value submits no text at all.
    ("folded_status", "absent", "No  realizado", None),
    ("empty_value", "absent", "", None),
    ("other_number", "quantity", "44", None),
))
def test_status_classes(tmp_path, case, rows, value, expected):
    printed = absent(0) if rows == "absent" else row(0, "4,4")
    unit = None if rows == "absent" else "mg/dL"
    reference = page(printed, row(1, "5,0"))
    result = score(tmp_path, [reference], [predict(reference, candidate(case, 0, value, unit=unit),
                                                   candidate("control", 1, "5,0", unit="mg/dL"))])
    status = result["metrics"]["status"]
    # The submission is located in the printed row's own cells, so the row is a misread, never missing.
    if rows == "absent":
        assert status["rows_by_result_kind"] == kinds(absent={"misread": 1}, quantity={"exact": 1})
    else:
        assert status["rows_by_result_kind"] == kinds(quantity={"misread": 1, "exact": 1})
    assert status["status_classes"] == classes(**({expected: 1} if expected else {}))
    assert result["pages"][0]["rows"][0]["status_class"] == expected
    assert result["metrics"]["row_states"] == {"wrong": 1, "exact": 1}


def test_mislocated_needs_the_value_anchor_inside_the_rows_own_cells(tmp_path):
    reference = page(row(0, "4,4"), row(1, "5,1"), absent(2), absent(3), row(4, "6,0"), row(5, "7,2"), absent(6),
                     row(7, "8,3"), absent(8), row(9, "9,1"), row(10, "9,9"),
                     distractors=[{"column": "previous_value", "polygon": rect(120, 70, 150, 82)}])
    no_name_anchor = candidate("no-name-anchor", 8, "No realizado")
    del no_name_anchor["anchors"]["test_name"]
    out = predict(
        reference,
        # Name in row 0, value in row 1's value cell: a wrong-row candidate mislocates row 1 only.
        candidate("wrong-row", 0, "5,1", value_point=[64, 30]),
        # The value anchor in absent row 2's blank unit cell: wrong column.
        candidate("wrong-column", 2, "No realizado", value_point=[100, 45]),
        # The name anchor on the name cell's right edge (boundary), the value inside row 3's value cell.
        candidate("boundary", 3, "No realizado", name_point=[50, 60]),
        # The value anchor in the previous-result distractor: not one of row 4's cells, so row 4 stays missing.
        candidate("previous-column", 4, "6,0", value_point=[135, 75]),
        # An associated review keeps the review state.
        candidate("review", 5, "7,2", unit="mg/dL"),
        # The name anchor in the gap between cells (outside_cell), the value inside row 6's value cell.
        candidate("gap", 6, "No realizado", name_point=[50.5, 105]),
        # Only accepted candidates mislocate: a wrong-column review leaves row 7 missing.
        candidate("misplaced-review", 7, "8,3", value_point=[100, 120]),
        # A missing name anchor or one off the page is no geometry error of the four: rows 8 and 9 stay missing.
        no_name_anchor,
        candidate("name-off-page", 9, "9,1", name_point=[-1, 150]),
        # A row that is not otherwise missing keeps its state, although a failed candidate's value lies inside it.
        candidate("exact-10", 10, "9,9", unit="mg/dL"),
        candidate("wrong-column-10", 10, "9,9", value_point=[100, 165]),
        candidate("wrong-column-5", 5, "7,2", value_point=[100, 90]),
        reviews=(("review",), ("misplaced-review",)),
    )
    result = score(tmp_path, [reference], [out])
    assert result["metrics"]["status"]["rows_by_result_kind"] == kinds(
        quantity={"missing": 4, "mislocated": 1, "review": 1, "exact": 1}, absent={"mislocated": 3, "missing": 1})
    assert [item["outcome"] for item in result["pages"][0]["rows"]] == [
        "missing", "mislocated", "mislocated", "mislocated", "missing", "review", "mislocated", "missing", "missing",
        "missing", "exact"]
    # The v1 row states are unchanged: every mislocated row is still missing there.
    assert result["metrics"]["row_states"] == {"missing": 9, "review": 1, "exact": 1}


def test_ambiguous_rows_take_no_status_class(tmp_path):
    reference = page(absent(0), row(1, "4,4"))
    # Each row gets two disagreeing accepted tuples, the first of them a status error if it stood alone.
    out = predict(reference, candidate("number-first", 0, "4,4"), candidate("status", 0, "No realizado"),
                  candidate("status-first", 1, "No realizado", unit="mg/dL"), candidate("number", 1, "4,4",
                                                                                     unit="mg/dL"))
    status = score(tmp_path, [reference], [out])["metrics"]["status"]
    assert status["rows_by_result_kind"] == kinds(absent={"ambiguous": 1}, quantity={"ambiguous": 1})
    assert status["status_classes"] == classes()


def test_status_lexicon_and_row_codes_follow_the_dataset_labels():
    """The lexicon comes from the glossary resources; each row's code from its normalized label, for every code."""
    from scripts.lib.capture_scoring import _e3_page, status_lexicon
    from scripts.lib.observations import Absent, Observation
    from scripts.lib.pdf_dataset_v3 import visible_row

    glossary = _read(RESOURCES / "coherent_report_glossary.json")["profiles"]
    union = sorted({(literal, code) for profile in ("es-ES", "es-MX") for code, literal in
                    glossary[profile]["absent_literals"].items()})
    assert status_lexicon("coherent-routine-v1", ["es-ES", "es-MX"]) == [
        {"literal": literal, "code": code} for literal, code in union]
    assert {"literal": "No aplica", "code": "not-applicable"} in status_lexicon("coherent-routine-v1", ["es-MX"])
    assert status_lexicon("coherent-previous-v1", ["en-US"]) == _glossary_lexicon("en-US")
    assert status_lexicon("glucose-absent-repeat-v1", ["en-US", "es-MX"]) == sorted(
        _profile_lexicon("en-US") + _profile_lexicon("es-MX"), key=lambda entry: entry["literal"])
    # Without a report profile the glucose preview prints its own literal; the lexicon follows the generator.
    hl7 = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
    observation = Observation("obs", "specimen", "2345-7", "2.82", "Glucose", "2026-01-01", "cancelled", "policy",
                              Absent("not-performed", hl7), panel_id="draw-1")
    printed = visible_row(observation, True)["value"]
    assert status_lexicon("glucose-repeat-draw-v1", [None]) == [{"literal": printed, "code": "not-performed"}]
    with pytest.raises(ValueError, match="glossary"):
        status_lexicon("coherent-routine-v1", [None])

    def cell(number, x0, x1):
        return {"geometry_state": "complete", "content": "printed", "polygon": rect(x0, 10 + number * 15, x1,
                                                                                    22 + number * 15)}

    record = {"report_id": "RPT_X", "report_view_id": "view-x", "page": 1,
              "image": {"sha256": DIGEST, "size": [200, 100]}, "recipe": {"resolved_tier": None, "recipe_id": "r"},
              "raster": {"dpi": 137}, "rows": [
                  {"result_index": index, "observation_id": f"obs-{index}", "result_kind": kind,
                   "cells": {"test_name": cell(index, 5, 50), "value": cell(index, 51, 84)}}
                  for index, kind in enumerate(("absent", "absent", "quantity"))]}
    labels = [{"test_name": name, "value": value, "unit": "", "reference_range": ""}
              for name, value in (("Hematíes", "Error de cálculo"), ("VCM", "No calculable"), ("Glucosa", "92"))]
    results = {"obs-0": {"kind": "absent", "reason": "error", "reason_system": hl7},
               "obs-1": {"kind": "absent", "reason": "not-a-number", "reason_system": hl7},
               "obs-2": {"kind": "quantity", "decimal": "92", "ucum": "mg/dL"}}
    literals = {entry["literal"]: entry["code"] for entry in _glossary_lexicon("es-ES")}
    rows = _e3_page(record, labels, "clean", False, (results, literals))["rows"]
    assert [(entry["result_kind"], entry.get("status")) for entry in rows] == [
        ("absent", "error"), ("absent", "not-a-number"), ("quantity", None)]
    assert not any({"result_kind", "status"} & entry.keys() for entry in _e3_page(record, labels, "clean",
                                                                                  False)["rows"])
    for changed, match in (({"obs-0": {**results["obs-0"], "reason": "unknown"}}, "disagrees"),
                           ({"obs-1": {**results["obs-1"], "reason_system": "local"}}, "data-absent-reason"),
                           ({"obs-2": {"kind": "absent", "reason": "error", "reason_system": hl7}}, "kind")):
        with pytest.raises(ValueError, match=match):
            _e3_page(record, labels, "clean", False, ({**results, **changed}, literals))
    labels[2]["value"] = "No realizado"
    with pytest.raises(ValueError, match="disagrees"):
        _e3_page(record, labels, "clean", False, (results, literals))


def test_misread_mislocated_missing_are_separated_per_result_kind(routine, tmp_path):
    """Each eligible row of each result kind takes the next variant in turn, in manifest and printed order."""
    variants = ("exact", "misread", "mislocated", "missing", "swap")
    profile = routine["profile"]
    glossary = _read(RESOURCES / "coherent_report_glossary.json")["profiles"][profile]["absent_literals"]
    turn, chosen, expected_outcome = Counter(), Counter(), {}

    def build(row, visible):
        result = routine["normalized"][row["observation_id"]]
        kind = result["kind"]
        if not row["scoring_eligible"]:
            chosen[kind, "unavailable"] += 1
            expected_outcome[row["observation_id"]] = "unavailable"
            return None
        variant = variants[turn[kind] % len(variants)]
        turn[kind] += 1
        chosen[kind, variant] += 1
        expected_outcome[row["observation_id"]] = {"swap": "misread"}.get(variant, variant)
        if variant == "missing":
            return None
        item = _oracle(row, visible)
        if variant == "exact" and kind == "absent":
            item["status"] = result["reason"]
        elif variant == "misread":
            item["fields"]["value"] = "0" if kind == "absent" else visible["value"] + "9"
        elif variant == "mislocated":
            unit = row["cells"]["unit"]
            assert unit["geometry_state"] == "complete" and unit["polygon"], row["observation_id"]
            item["anchors"]["value"] = _centroid(unit["polygon"])
        elif variant == "swap":
            if kind == "absent":
                code, literal = next((code, literal) for code, literal in sorted(glossary.items())
                                     if literal != visible["value"])
                item["fields"]["value"], item["status"] = literal, code
            else:
                item["fields"]["value"] = glossary["not-performed"]
        return item

    stream = _stream(routine, "status", build)
    result = _score_package(tmp_path, routine, "status", stream, "variants")
    for kind in ("absent", "quantity"):
        assert all(chosen[kind, variant] >= 1 for variant in variants), (kind, chosen)
    expected = {kind: {"exact": chosen[kind, "exact"], "misread": chosen[kind, "misread"] + chosen[kind, "swap"],
                       "mislocated": chosen[kind, "mislocated"], "missing": chosen[kind, "missing"],
                       "unavailable": chosen[kind, "unavailable"]}
                for kind in sorted({kind for kind, _ in chosen})}
    status = result["metrics"]["status"]
    assert status["rows_by_result_kind"] == kinds(**expected)
    assert status["status_classes"] == classes(status_as_value=chosen["absent", "misread"],
                                               wrong_status=chosen["absent", "swap"],
                                               value_as_status=chosen["quantity", "swap"])
    assert status["status_code"] == {"submitted": chosen["absent", "exact"] + chosen["absent", "swap"],
                                     "agree": chosen["absent", "exact"], "disagree": chosen["absent", "swap"]}
    assert {item["observation_id"]: item["outcome"] for detail in result["pages"]
            for item in detail["rows"]} == expected_outcome
    # One page-level stratum value holds every page, so it repeats the whole status section.
    assert result["strata"]["profile"][profile]["status"] == status
    # Without the contract the same rows are scored, but mislocated rows are indistinguishable from missing ones.
    plain_stream = [{**out, "predictions": [{key: value for key, value in item.items() if key != "status"}
                                            for item in out["predictions"]]} for out in stream]
    plain = _score_package(tmp_path, routine, "v1", plain_stream, "variants-v1")
    total = {outcome: sum(counts[outcome] for counts in expected.values()) for outcome in
             ("exact", "misread", "mislocated", "missing", "unavailable")}
    assert plain["metrics"]["row_states"] == {key: value for key, value in {
        "exact": total["exact"], "wrong": total["misread"], "missing": total["mislocated"] + total["missing"],
        "unavailable": total["unavailable"]}.items() if value}


@pytest.mark.parametrize("mutation", ("lexicon_only", "contract_two", "contract_true", "contract_float",
                                      "row_kind", "row_status", "candidate_status"))
def test_status_keys_rejected_without_contract(tmp_path, mutation):
    reference = page(row(0, "4,4", kind=None))
    item = candidate("p", 0, "4,4", unit="mg/dL")
    settings = {}
    if mutation == "lexicon_only":
        settings["status_lexicon"] = LEXICON
    elif mutation.startswith("contract_"):
        settings.update(status_contract={"contract_two": 2, "contract_true": True, "contract_float": 1.0}[mutation],
                        status_lexicon=LEXICON)
    elif mutation == "row_kind":
        reference["rows"][0]["result_kind"] = "quantity"
    elif mutation == "row_status":
        reference["rows"][0]["status"] = "not-performed"
    else:
        item["status"] = "not-performed"
    label = {"row_kind": "reference row", "row_status": "reference row", "candidate_status": "candidate"}.get(
        mutation, "protocol")
    # Rejected exactly as today: the same message as any other undeclared key in that record.
    with pytest.raises(ValueError, match=f"^Invalid {label} fields$" if label == "protocol" else
                       f"Invalid {label} fields$"):
        score(tmp_path, [reference], [predict(reference, item)], contract=False, **settings)
    assert score(tmp_path, [page(row(0, "4,4", kind=None))],
                 [predict(page(row(0, "4,4", kind=None)), candidate("p", 0, "4,4", unit="mg/dL"))],
                 contract=False)["metrics"]["row_states"] == {"exact": 1}


@pytest.mark.parametrize(("mutation", "reason"), (
    ("no_kind", "result kind"), ("unknown_kind", "result kind"), ("absent_without_status", "result kind"),
    ("status_on_quantity", "result kind"), ("code_outside_lexicon", "result kind"),
    ("literal_code_mismatch", "disagrees with the status lexicon"),
    ("quantity_prints_status", "disagrees with the status lexicon"),
    ("unsorted_lexicon", "sorted and unique"), ("duplicate_lexicon", "sorted and unique"),
    ("empty_lexicon", "sorted and unique"), ("no_lexicon", "sorted and unique"),
    ("conflicting_lexicon", "two codes"), ("transcription", "anchored"), ("blank_candidate_status", "Candidate status"),
))
def test_contract_inputs_are_validated(tmp_path, mutation, reason):
    rows = [absent(0), row(1, "4,4")]
    item = candidate("p", 0, "No realizado")
    lexicon = list(LEXICON)
    settings = {"status_contract": 1, "status_lexicon": lexicon}
    reference = page(*rows)
    assert score(tmp_path, [reference], [predict(reference, item)], contract=False, **settings)[
        "metrics"]["status"]["rows_by_result_kind"] == kinds(absent={"exact": 1}, quantity={"missing": 1})
    if mutation == "no_kind":
        del rows[1]["result_kind"]
    elif mutation == "unknown_kind":
        rows[1]["result_kind"] = "numeric"
    elif mutation == "absent_without_status":
        del rows[0]["status"]
    elif mutation == "status_on_quantity":
        rows[1]["status"] = "not-performed"
    elif mutation == "code_outside_lexicon":  # the value is clipped, so only the code itself can be checked
        rows[0]["status"] = "masked"
        rows[0]["cells"]["value"] = {"visibility": "clipped"}
    elif mutation == "literal_code_mismatch":
        rows[0]["status"] = "error"
    elif mutation == "quantity_prints_status":
        rows[1]["cells"]["value"]["text"] = "Error de cálculo"
    elif mutation == "unsorted_lexicon":
        lexicon.reverse()
    elif mutation == "duplicate_lexicon":
        lexicon.append(lexicon[-1])
    elif mutation == "conflicting_lexicon":  # sorted and unique, but it folds onto "No realizado"
        lexicon.insert(1, {"literal": "No  realizado", "code": "unknown"})
    elif mutation == "empty_lexicon":
        lexicon.clear()
    elif mutation == "no_lexicon":
        del settings["status_lexicon"]
    elif mutation == "transcription":
        settings["track"] = "transcription"
        item["anchors"] = {}
    else:
        item["status"] = " "
    reference = page(*rows)
    with pytest.raises(ValueError, match=reason):
        score(tmp_path, [reference], [predict(reference, item)], contract=False, **settings)


def test_paired_views_agree_on_result_kind_and_status(tmp_path):
    clean = page(absent(0), row(1, "4,4"), pair_id="pair", condition="clean")
    copy = page(absent(0), row(1, "4,4"), view_id="copy", pair_id="pair", condition="copy")
    copy["rows"][0]["cells"]["value"] = {"visibility": "clipped"}  # clipped, so only the declared code differs
    outputs = [predict(clean, candidate("a", 0, "No realizado")), predict(copy)]
    result = score(tmp_path, [clean, copy], outputs, paired_conditions=["clean", "copy"])
    assert result["transitions"]["registered_views"]["matrix"] == {"exact": {"unavailable": 1},
                                                                   "missing": {"missing": 1}}
    copy["rows"][0]["status"] = "error"
    with pytest.raises(ValueError, match="underlying printed observation"):
        score(tmp_path, [clean, copy], outputs, paired_conditions=["clean", "copy"])


def test_status_code_agreement_is_scored_separately(tmp_path):
    reference = page(absent(0), absent(1), row(2, "4,4"), absent(3, "Error de cálculo", "error"))
    out = predict(reference,
                  candidate("agree", 0, "No realizado", status="not-performed"),
                  # A literal-exact status with the wrong code stays exact; only the code disagrees.
                  candidate("disagree", 1, "No realizado", status="error"),
                  candidate("code-on-quantity", 2, "4,4", unit="mg/dL", status="not-performed"),
                  # Not associated with any row: submitted, but neither agreeing nor disagreeing.
                  candidate("unplaced", 3, "Error de cálculo", value_point=[180, 60], status="error"))
    result = score(tmp_path, [reference], [out])
    status = result["metrics"]["status"]
    assert status["status_code"] == {"submitted": 4, "agree": 1, "disagree": 2}
    assert status["rows_by_result_kind"] == kinds(absent={"exact": 2, "missing": 1}, quantity={"exact": 1})
    assert status["status_classes"] == classes()
    assert result["metrics"]["tuple"]["matched"] == 3
    # The candidate code is evidence on the accepted proposal, next to the literal fields.
    proposals = {item["prediction_id"]: item for item in result["pages"][0]["accepted"]}
    assert proposals["disagree"]["status"] == "error" and proposals["disagree"]["headline_error"] is None

    # Code credit is per row, as for terminology: identical accepted tuples on one row give at most one agreement
    # (or one disagreement when their codes are not exactly the row's status), while every code stays submitted.
    (duplicates := tmp_path / "duplicates").mkdir()
    reference = page(absent(0), absent(1), absent(2))
    out = predict(reference,
                  candidate("same-a", 0, "No realizado", status="not-performed"),
                  candidate("same-b", 0, "No realizado", status="not-performed"),
                  candidate("mixed-a", 1, "No realizado", status="not-performed"),
                  candidate("mixed-b", 1, "No realizado", status="error"),
                  # A duplicate without a code neither adds nor blocks the row's single agreement.
                  candidate("uncoded", 2, "No realizado"),
                  candidate("coded", 2, "No realizado", status="not-performed"))
    result = score(duplicates, [reference], [out])
    status = result["metrics"]["status"]
    assert status["status_code"] == {"submitted": 5, "agree": 2, "disagree": 1}
    assert status["rows_by_result_kind"] == kinds(absent={"exact": 3})
    assert result["metrics"]["tuple"]["matched"] == 3

    # Disagreeing accepted tuples make the row ambiguous: no code credit either way, but both codes are submitted.
    (ambiguous := tmp_path / "ambiguous").mkdir()
    reference = page(absent(0))
    out = predict(reference,
                  candidate("reading-a", 0, "No realizado", status="not-performed"),
                  candidate("reading-b", 0, "Error de cálculo", status="not-performed"))
    status = score(ambiguous, [reference], [out])["metrics"]["status"]
    assert status["status_code"] == {"submitted": 2, "agree": 0, "disagree": 0}
    assert status["rows_by_result_kind"] == kinds(absent={"ambiguous": 1})
