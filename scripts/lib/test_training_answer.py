"""Check that v3 targets contain only the selected observable fields."""

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
import hashlib
import json

import pytest

from scripts.lib.observations import Quantity
from scripts.lib.pdf_dataset_v3 import case_observations, visible_row
from scripts.lib.training_answer import project_v3_training_answer


PRINTED = {
    "test_name": "Glucosa", "value": "≤0,050", "unit": "mg/dL",
    "reference_range": "< 0,10", "flag": None, "panel": "Muestra 2",
}


def test_v3_training_projection_omits_unobservable_lineage_ids():
    visible = {
        "report_id": "hidden-report", "replaces_report_id": "hidden-prior",
        "results": [
            {**PRINTED, "loinc": "2345-7", "observation_id": "hidden-obs-1",
             "specimen_id": "hidden-specimen", "case_id": "hidden-case", "episode_id": "hidden-episode",
             "effective_at": "hidden-date", "status": "corrected", "measurement_policy_id": "hidden-policy",
             "normalized": {"decimal": "1000.999", "details": ["hidden-raw"]}, "bbox": [0, 0, 1, 1]},
            {**PRINTED, "loinc": "2345-7", "observation_id": "hidden-obs-2"},
        ],
    }
    snapshot = deepcopy(visible)
    answer = project_v3_training_answer(visible)
    # A repeated visible row is its own target row even when all literals match.
    assert answer == {"results": [PRINTED, PRINTED]}
    serialized = json.dumps(answer, ensure_ascii=False)
    assert "hidden-" not in serialized and "loinc" not in serialized
    assert "≤0,050" in serialized and "1000.999" not in serialized
    assert visible == snapshot
    answer["results"][0]["value"] = "mutation"
    assert answer["results"][1] == PRINTED and visible == snapshot


def test_v3_extraction_does_not_reformat_any_printed_field():
    rows = [
        {**PRINTED, "value": " <0,050 ", "reference_range": "", "flag": "A", "panel": ""},
        {**PRINTED, "test_name": "Anticuerpos", "value": "1:80", "unit": ""},
        {**PRINTED, "test_name": "Ensayo", "value": "No realizado", "unit": ""},
        {**PRINTED, "test_name": "Unidad", "value": "1,60", "unit": "µg/mL"},
    ]
    assert project_v3_training_answer({"results": rows}) == {"results": rows}


def test_v3_normalization_adds_only_the_linked_loinc_in_visible_order():
    _, _, (glucose, repeat) = case_observations("training", 42, 0)
    cholesterol = replace(
        repeat, loinc="2093-3", catalog_name="Cholesterol [Mass/volume] in Serum or Plasma",
        result=Quantity(Decimal("170.00"), "mg/dL"),
    )
    visible = {"results": [
        {**visible_row(cholesterol, True), "test_name": "Colesterol total"},
        visible_row(glucose, True),
    ]}
    expected = project_v3_training_answer(visible)
    expected["results"][0]["loinc"] = "2093-3"
    expected["results"][1]["loinc"] = "2345-7"
    assert project_v3_training_answer(visible, task="normalization", normalized=(glucose, cholesterol)) == expected


def test_v3_extraction_target_is_independent_of_hidden_terminology_and_identity():
    _, _, (serum, _) = case_observations("training", 42, 0)
    blood = replace(serum, observation_id="another-observation", specimen_id="another-specimen",
                    loinc="2339-0", catalog_name="Glucose [Mass/volume] in Blood")
    serum_label = {"results": [visible_row(serum, True)]}
    blood_label = {"results": [visible_row(blood, True)]}
    assert project_v3_training_answer(serum_label) == project_v3_training_answer(blood_label)
    assert project_v3_training_answer(serum_label, task="normalization", normalized=[serum])["results"][0]["loinc"] == "2345-7"
    assert project_v3_training_answer(blood_label, task="normalization", normalized=[blood])["results"][0]["loinc"] == "2339-0"


@pytest.mark.parametrize(("change", "diagnostic"), [
    ("missing-links", "typed normalized observations"),
    ("raw-links", "typed normalized observations"),
    ("duplicates", "Duplicate normalized observation_id"),
    ("wrong-code", "Visible LOINC differs"),
    ("unknown-id", "Unknown visible observation_id"),
])
def test_v3_normalization_requires_a_verified_link_shape(change, diagnostic):
    _, _, observations = case_observations("training", 42, 0)
    visible = {"results": [visible_row(obs, True) for obs in observations]}
    if change == "missing-links":
        observations = None
    elif change == "raw-links":
        observations = [{"observation_id": "raw"}]
    elif change == "duplicates":
        observations = (observations[0], observations[0])
    elif change == "wrong-code":
        visible["results"][0]["loinc"] = "2093-3"
    else:
        visible["results"][0]["observation_id"] = "unknown"
    with pytest.raises(ValueError, match=diagnostic):
        project_v3_training_answer(visible, task="normalization", normalized=observations)


@pytest.mark.parametrize("label", [{}, {"results": []}, {"results": None}, {"results": "junk"}, {"results": [None]}])
def test_v3_projection_rejects_invalid_visible_label_shape(label):
    with pytest.raises(ValueError, match=r"visible.*(result|row)"):
        project_v3_training_answer(label)


@pytest.mark.parametrize(("field", "value"), [
    ("test_name", ""), ("value", 0.05), ("value", {"observation_id": "nested"}),
    ("unit", False), ("reference_range", None), ("flag", ["hidden"]), ("panel", "missing"),
])
def test_v3_projection_rejects_missing_or_nonscalar_print_fields(field, value):
    row = PRINTED.copy()
    if value == "missing":
        del row[field]
    else:
        row[field] = value
    with pytest.raises(ValueError, match=field):
        project_v3_training_answer({"results": [row]})


def test_v3_projection_rejects_an_unknown_task():
    with pytest.raises(ValueError, match="Unknown training task"):
        project_v3_training_answer({"results": [PRINTED]}, task="automatic")


def test_v3_projection_follows_verified_rows_across_two_pdf_pages(tmp_path):
    from generate_complete_synthetic import render_simple_pdf
    from scripts.lib.dataset_integrity_v3 import _check_pdf
    from scripts.lib.report_composer import ReportContent, ReportTest
    from scripts.lib.template_engine import _cols_3

    _, _, (base, censored) = case_observations("multipage", 42, 0)
    results = [
        Quantity(Decimal("87.40"), "mg/dL"), Quantity(Decimal("87.40"), "mg/dL"),
        censored.result, replace(censored.result, comparator="<"),
        *(Quantity(Decimal(f"{80 + i}.00"), "mg/dL") for i in range(4, 70)),
    ]
    observations = [
        replace(base, observation_id=f"obs-{i}", specimen_id=f"specimen-{i}", result=result)
        for i, result in enumerate(results)
    ]
    labels = [visible_row(obs, True) for obs in observations]
    tests = [ReportTest(
        loinc=label["loinc"], display_name=label["test_name"], value=label["value"], unit=label["unit"],
        ref_range="", flag=None, panel_name=label["panel"], is_numeric=True,
    ) for label in labels]
    report = ReportContent(
        "RPT_000000", "Caso sintético", 45, "—", "RPT_000000", "02/01/2030",
        "Laboratorio sintético", "Prueba de dos páginas", "Equipo de simulación",
        [("Muestra 1", tests)], "training-fixture", "spain", {},
    )
    path = tmp_path / "multipage.pdf"
    geometry, headings = [], []
    page_count = render_simple_pdf(
        report, {"columns": _cols_3(), "template_text_revision": 2}, path,
        coordinate_pages=geometry, heading_pages=headings,
    )
    assert page_count == 2
    for page in geometry:
        for row in page["rows"]:
            row["observation_id"] = labels[row["result_index"]]["observation_id"]
    visible = {"results": labels}
    visible_data = json.dumps(visible, ensure_ascii=False, indent=2).encode("utf-8")
    (tmp_path / "ground_truth.json").write_bytes(visible_data)
    visible_sha256 = hashlib.sha256(visible_data).hexdigest()
    record = {
        "report_id": report.report_id, "pages": page_count, "column_count": 3,
        "ground_truth": "ground_truth.json", "sha256": {"ground_truth.json": visible_sha256},
        "heading_layout": {"report_id": report.report_id, "pages": headings},
    }
    sidecar = {"schema_version": 2, "report_id": report.report_id, "coordinate_space": "pdf_points_top_left",
               "ground_truth_sha256": visible_sha256, "pages": geometry}
    (tmp_path / "coordinates.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    _check_pdf(path.read_bytes(), record, labels, sidecar, observations)
    answer = project_v3_training_answer(visible)
    expected = ["87,40", "87,40", "≤0,050", "<0,050", *(f"{80 + i},00" for i in range(4, 70))]
    assert [row["value"] for row in answer["results"]] == expected
    boundary = len(geometry[0]["rows"])
    assert geometry[1]["rows"][0]["observation_id"] == f"obs-{boundary}"
    assert [row["value"] for row in answer["results"][boundary - 1:boundary + 1]] == [
        f"{80 + boundary - 1},00", f"{80 + boundary},00",
    ]
    assert "observation_id" not in json.dumps(answer, ensure_ascii=False)
    (tmp_path / "answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=2), encoding="utf-8")
