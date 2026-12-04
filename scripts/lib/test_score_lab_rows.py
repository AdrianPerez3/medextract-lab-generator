"""Discriminating tests for the E3a registered-page scoring contract."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.lib.lab_row_scoring import score_evaluation


FIELDS = ("test_name", "value", "unit", "reference")
DIGEST = "a" * 64
PATH = Path(__file__).resolve().parents[1] / "score_lab_rows.py"


def rect(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def row(number, value, *, unit="mg/dL", visibility="visible", term=None):
    y = 10 + number * 15
    cells = {
        "test_name": {"visibility": "visible", "text": f"Prueba {number}", "polygon": rect(5, y, 50, y + 12)},
        "value": {"visibility": visibility, "polygon": rect(51, y, 84, y + 12)},
        "unit": {"visibility": "visible", "text": unit, "polygon": rect(85, y, 115, y + 12)},
        "reference": {"visibility": "absent"},
    }
    if visibility == "visible":
        cells["value"]["text"] = value
    result = {"observation_id": f"obs-{number}", "cells": cells}
    if term is not None:
        result["terminology"] = term
    return result


def candidate(name, number, *, value="4,4", unit="mg/dL", value_row=None, value_x=64, **changes):
    y = 15 + number * 15
    result = {"prediction_id": name, "anchors": {"test_name": [20, y], "value": [value_x, y if value_row is None
                                                                      else 15 + value_row * 15],
                                               "unit": [100, y]},
              "fields": {"test_name": f"Prueba {number}", "value": value, "unit": unit}}
    return {**result, **changes}


def view(*rows, page=1, view_id="clean", **rest):
    return {"schema_version": 3, "report_id": "RPT_1", "view_id": view_id, "page": page,
            "image_size": [200, 240], "image_sha256": DIGEST, "rows": list(rows), **rest}


def predict(page, *items, reviews=(), engine="completed", **extra):
    key = {field: page[field] for field in
           ("schema_version", "report_id", "view_id", "page", "image_size", "image_sha256")}
    key["image_size"] = list(key["image_size"])
    excluded = {pid for ids in reviews for pid in ids}
    decisions = [{"candidate_ids": [item["prediction_id"]], "selected_id": item["prediction_id"],
                  "status": "accepted", "reason": "synthetic_control", "image_sha256": DIGEST}
                 for item in items if item["prediction_id"] not in excluded]
    decisions.extend({"candidate_ids": list(ids), "status": "review", "reason": "low_confidence",
                      "image_sha256": DIGEST} for ids in reviews)
    return {**key, "engine_status": engine, "predictions": list(items), "decisions": decisions, **extra}


def write(path, data, jsonl=False):
    lines = data if jsonl else [data]
    path.write_bytes(b"".join(json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
                              for line in lines))
    return path


def inputs(path, pages, outputs, *, track="anchored", **settings):
    return (write(path / "manifest.jsonl", pages, True), write(path / "predictions.jsonl", outputs, True),
            write(path / "protocol.json", {"protocol_schema_version": 1, "coordinate_space": "image-pixels",
                                           "track": track, **settings}))


def run(path, pages, outputs, **settings):
    manifest, predictions, protocol = inputs(path, pages, outputs, **settings)
    return score_evaluation(manifest, predictions, protocol=protocol)


def test_equal_numeric_cross_row_and_previous_column_receive_no_credit(tmp_path):
    page = view(row(0, "4,4"), row(1, "4,4"),
                distractors=[{"column": "previous_value", "polygon": rect(120, 10, 155, 22)}])
    result = run(tmp_path, [page], [predict(page, candidate("different-row", 0, value_row=1),
                                         candidate("prior-column", 0, value_x=140))])
    metrics = result["metrics"]
    assert metrics["tuple"]["matched"] == metrics["association"]["matched"] == 0
    assert metrics["tuple"]["submitted"] == metrics["tuple"]["expected"] == 2
    assert metrics["headline_errors"] == {"wrong_column": 1, "wrong_row": 1}
    assert metrics["wrong_row_offsets"] == {"1": 1}


def test_conflicting_duplicate_is_ambiguous_and_all_predictions_are_counted(tmp_path):
    page = view(row(0, "4,4"), row(1, "−0,8", unit="10³/µL"))
    out = predict(page, candidate("first", 0), candidate("conflict", 0, value="44"),
                  candidate("identical-a", 1, value="−0,8", unit="10³/µL"),
                  candidate("identical-b", 1, value="−0,8", unit="10³/µL"))
    result = run(tmp_path, [page], [out])
    metrics = result["metrics"]
    assert metrics["row_states"] == {"ambiguous": 1, "exact": 1}
    assert metrics["tuple"] == {"matched": 1, "expected": 2, "submitted": 4,
                                 "precision": 0.25, "recall": 0.5, "f1": 1/3}
    assert metrics["association"]["matched"] == 2
    assert metrics["identical_duplicate_extras"] == 1


def test_visibility_omissions_reported_without_hiding_bad_output(tmp_path):
    clipped = row(1, None, visibility="clipped")
    clipped["cells"]["unit"] = {"visibility": "blank", "text": "", "polygon": rect(85, 25, 115, 37)}
    page = view(row(0, "≤0,1"), clipped)
    second = view(row(2, "negativo"), page=2)
    zero = candidate("review", 0, value="0,1")
    fabrication = candidate("made-up", 1)
    fabrication["fields"]["reference"] = "2-5"
    result = run(tmp_path, [page, second], [predict(page, zero, fabrication, reviews=(("review",),)),
                                           predict(second, engine="timeout")])
    stats = result["metrics"]
    assert stats["tuple"]["matched"] == 0 and stats["tuple"]["expected"] == 2
    assert stats["tuple"]["submitted"] == 1
    assert stats["row_states"] == {"missing": 1, "review": 1, "unavailable": 1}
    assert stats["visible_cells"]["clipped"] == 1
    assert stats["fabricated_fields"] == {"absent": 1, "blank": 1, "clipped": 1}
    assert stats["review"] == {"proposals": 1, "distinct_rows": 1, "unassigned_proposals": 0}
    assert result["coverage"]["engine_status"] == {"completed": 1, "timeout": 1}


@pytest.mark.parametrize("mutation", ("hash", "dimensions", "missing_page", "orphan", "reused", "duplicate_keys"))
def test_invalid_stream_has_no_score(tmp_path, mutation):
    page = view(row(0, "4,4"))
    out = predict(page, candidate("p", 0))
    if mutation == "hash":
        out["image_sha256"] = "b" * 64
    if mutation == "dimensions":
        out["image_size"][0] = 0
    if mutation == "orphan":
        out["decisions"] = []
    if mutation == "reused":
        out["decisions"] *= 2
    manifest, predictions, protocol = inputs(tmp_path, [page], [] if mutation == "missing_page" else [out])
    if mutation == "duplicate_keys":
        predictions.write_bytes(predictions.read_bytes().replace(b'"page":1', b'"page":1,"page":1'))
    result = subprocess.run([sys.executable, "-B", "-S", str(PATH), "--manifest", str(manifest),
                             "--predictions", str(predictions), "--protocol", str(protocol)],
                            cwd=tmp_path, capture_output=True)
    assert result.returncode == 2
    assert result.stdout == b"" and result.stderr


def test_polygon_envelope_and_boundary_are_not_owners(tmp_path):
    first = row(0, "4,4")
    first["cells"]["value"]["polygon"] = [[52, 10], [83, 10], [83, 22]]
    page = view(first)
    inside = candidate("inside", 0, value_x=78)
    outside = candidate("outside", 0, value_x=53)
    boundary = candidate("boundary", 0)
    boundary["anchors"]["value"] = [83, 15]
    result = run(tmp_path, [page], [predict(page, inside, outside, boundary)])
    assert result["metrics"]["tuple"]["matched"] == 1
    assert result["metrics"]["headline_errors"] == {"boundary": 1, "outside_cell": 1}
    first["cells"]["unit"]["polygon"] = rect(82, 10, 110, 22)
    with pytest.raises(ValueError, match="overlap"):
        run(tmp_path, [page], [predict(page)])


def test_transcription_only_has_no_association_credit(tmp_path):
    page = view(row(0, "4,4"), row(1, "4,4"))
    predicted = candidate("literal", 0, anchors={})
    result = run(tmp_path, [page], [predict(page, predicted)], track="transcription")
    assert result["metrics"]["association"] is None
    assert result["metrics"]["tuple"] is None
    assert result["metrics"]["transcription"]["tuple"]["matched"] == 1
    assert result["metrics"]["transcription"]["tuple"]["expected"] == 2


def test_terminology_eligibility_and_unassigned_code_precision(tmp_path):
    a = {"code": "2345-7", "eligible": True, "ambiguous_alias": True}
    b = {"code": "11556-8", "eligible": False, "reason": "published_erratum"}
    page = view(row(0, "4,4", term=a), row(1, "4,4", term=b), loinc_version="2.82")
    result = run(tmp_path, [page], [predict(page, candidate("exact", 0, canonical_code="2345-7"),
                                         candidate("excluded", 1, canonical_code="11556-8"),
                                         candidate("unlocated", 1, value_x=180, canonical_code="2951-2"),
                                         loinc_version="2.82")], loinc_version="2.82")
    terminology = result["metrics"]["terminology"]
    assert terminology["micro"]["matched"] == terminology["micro"]["expected"] == 1
    assert terminology["micro"]["submitted"] == 2
    assert terminology["excluded_submissions"] == 1
    assert terminology["excluded_gold_by_reason"] == {"published_erratum": 1}
    assert terminology["ambiguous_alias"]["expected"] == 1
    assert terminology["macro_gold_classes"] == terminology["predicted_only_code_submissions"] == 1
    assert terminology["macro"]["precision"] == 1.0
    assert result["metrics"]["tuple"]["matched"] == 2


def test_literal_error_classes_and_optional_cell_anchor(tmp_path):
    page = view(row(0, "4,4"), row(1, "−0,8", unit="10³/µL"), row(2, "≤0,1"), row(3, "4,40"))
    first, second, third, fourth = (candidate("magnitude", 0, value="44"),
                                   candidate("sign-and-magnitude", 1, value="8,0", unit="10³/μL"),
                                   candidate("inequality", 2, value="<0,1"),
                                   candidate("format", 3, value="4.4"))
    fourth["anchors"]["unit"] = [100, 45]
    result = run(tmp_path, [page], [predict(page, first, second, third, fourth)])
    assert result["metrics"]["association"]["matched"] == 4
    assert result["metrics"]["tuple"]["matched"] == 0
    proposals = {proposal["prediction_id"]: proposal for proposal in result["pages"][0]["accepted"]}
    assert proposals["magnitude"]["headline_error"] == "power_of_ten"
    assert set(proposals["sign-and-magnitude"]["flags"]) >= {"sign", "power_of_ten", "wrong_unit"}
    assert proposals["sign-and-magnitude"]["headline_error"] == "sign_and_power_of_ten"
    assert proposals["inequality"]["headline_error"] == "wrong_inequality"
    assert set(proposals["format"]["flags"]) >= {"format_only", "fractional_precision", "decimal_mark", "wrong_row"}
    assert proposals["format"]["headline_error"] == "wrong_row"


def test_paired_and_baseline_transitions_bind_occurrences_and_image_identity(tmp_path):
    clean = view(row(0, "4,4"), row(1, "44"), pair_id="pair-a", condition="clean")
    photocopy = view(row(1, "44"), row(0, "4,4"), view_id="copy", pair_id="pair-a", condition="copy")
    good = predict(clean, candidate("clean-a", 0), candidate("clean-b", 1, value="44"))
    bad = predict(photocopy, candidate("copy-a", 0),
                  candidate("copy-b", 1, value="44"), reviews=(("copy-b",),))
    manifest, predictions, protocol = inputs(tmp_path, [clean, photocopy], [good, bad],
                                             paired_conditions=["clean", "copy"])
    baseline = write(tmp_path / "baseline.jsonl", [good, predict(photocopy, engine="failed")], True)
    result = score_evaluation(manifest, predictions, protocol=protocol, baseline=baseline)
    assert result["transitions"]["registered_views"] == {
        "from": "clean", "to": "copy", "pairs": 1, "rows": 2, "matrix": {"exact": {"exact": 1, "review": 1}}}
    assert result["transitions"]["baseline_to_current"] == {
        "rows": 4, "matrix": {"exact": {"exact": 2}, "missing": {"exact": 1, "review": 1}}}
    bad["image_sha256"] = "f" * 64
    write(baseline, [good, bad], True)
    with pytest.raises(ValueError, match="image SHA-256"):
        score_evaluation(manifest, predictions, protocol=protocol, baseline=baseline)


def test_empty_completed_page_and_out_of_frame_submission(tmp_path):
    clean = view(row(0, "4,4"))
    empty = view(page=2)
    bad = candidate("out", 0, value_x=200)
    result = run(tmp_path, [clean, empty], [predict(clean, bad), predict(empty)])
    assert result["coverage"]["completed_fraction"] == 1.0
    assert result["metrics"]["headline_errors"] == {"outside_page": 1}
    assert result["metrics"]["selective"]["associated_row_error_rate"] is None


def test_paired_conditions_reject_reused_views_and_disagreeing_absence(tmp_path):
    first = view(row(0, "4,4"), pair_id="one", condition="clean")
    second = view(row(1, "44"), page=2, pair_id="two", condition="clean")
    copy_one = view(row(0, "4,4"), view_id="copy-one", pair_id="one", condition="copy")
    copy_two = view(row(1, "44"), view_id="copy-two", pair_id="two", condition="copy")
    with pytest.raises(ValueError, match="multiple pairs"):
        run(tmp_path, [first, second, copy_one, copy_two],
            [predict(page) for page in (first, second, copy_one, copy_two)],
            paired_conditions=["clean", "copy"])
    copy_one["rows"][0]["cells"]["reference"] = {"visibility": "visible", "text": "2–5",
                                                "polygon": rect(116, 10, 150, 22)}
    with pytest.raises(ValueError, match="underlying printed observation"):
        run(tmp_path, [first, copy_one], [predict(first), predict(copy_one)], paired_conditions=["clean", "copy"])


def test_emitting_a_literal_into_another_rows_blank_cell_counts_fabrication(tmp_path):
    second = row(1, "44")
    second["cells"]["unit"] = {"visibility": "blank", "text": "", "polygon": rect(85, 25, 115, 37)}
    page = view(row(0, "4,4"), second)
    located = candidate("wrong-unit-row", 0)
    located["anchors"]["unit"] = [100, 30]
    result = run(tmp_path, [page], [predict(page, located)])
    assert result["metrics"]["headline_errors"] == {"wrong_row": 1}
    assert result["metrics"]["fabricated_fields"] == {"blank": 1}


def test_frozen_readback_literal_and_decision_golden(tmp_path):
    fixture = PATH.parents[1] / "examples" / "lab-row-scoring"
    command = [sys.executable, "-B", "-S", str(PATH), "--manifest", str(fixture / "manifest.jsonl"),
               "--predictions", str(fixture / "predictions.jsonl"), "--protocol", str(fixture / "protocol.json")]
    actual = subprocess.run(command, cwd=tmp_path, capture_output=True, check=True)
    expected = json.loads((fixture / "score.json").read_bytes())
    assert json.loads(actual.stdout) == expected
    redirected = subprocess.run(command, cwd=tmp_path, capture_output=True, check=True,
                                env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert redirected.stdout == actual.stdout
    summary = subprocess.run([*command, "--summary"], cwd=tmp_path, capture_output=True, check=True)
    del expected["pages"]
    assert json.loads(summary.stdout) == expected
