"""Exercise independent locale and layout audit against generated PDF artifacts."""

from contextlib import closing
from ctypes import cast, create_string_buffer
from hashlib import sha256
import json
import shutil
from subprocess import check_output
from xml.etree import ElementTree

import pypdfium2 as pdfium
import pytest

import generate_complete_synthetic as generator
from scripts.audit_evaluation_artifacts import _Audit, _audit_page_cells, _check_stacked_cells, audit_dataset
from scripts.lib.pdf_renderer import render_simple_pdf
from scripts.lib.report_composer import ReportContent, ReportTest
from scripts.lib.report_profiles import get_report_profile
from scripts.lib.template_engine import _cols_5


@pytest.fixture
def poppler():
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftotext")):
        pytest.skip("This test needs the optional Poppler tools")


def _generate(root, profile, family="sectioned-table", scenario_options=()):
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--count", "1", "--workers", "1",
                           "--seed", "19", "--case-namespace", "audit-locales", "--report-profile", profile,
                           "--template-family", family, "--output", str(root), *scenario_options]) == 0
    return json.loads((root / "reports.jsonl").read_bytes().splitlines()[0])


def _rewrite(root, record, field, data):
    path = record[field]
    (root / path).write_bytes(data)
    record["sha256"][path] = sha256(data).hexdigest()
    (root / "reports.jsonl").write_bytes((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))


@pytest.mark.parametrize("profile, paper, assay, comparator, panel", (
    ("es-ES", (595.276, 841.890), "Glucosa", "≤0,050", "Muestra 2"),
    ("es-MX", (612, 792), "Glucosa", "≤0.050", "Muestra 2"),
    ("en-US", (612, 792), "Glucose", "≤0.050", "Specimen 2"),
))
@pytest.mark.parametrize("family, columns", (("sectioned-table", 5), ("stacked-panel", 3)))
def test_independent_audit_binds_profiles_and_families(tmp_path, poppler, profile, paper, assay, comparator, panel,
                                                      family, columns):
    root = tmp_path / "run"
    record = _generate(root, profile, family)
    assert (record["report_profile"], record["template_family_id"], record["layout_id"], record["layout_revision"]) == (
        profile, family, family + "-standard", 1,
    )
    metadata = json.loads((root / "metadata.json").read_bytes())
    assert metadata["paper_points"] == pytest.approx(paper, abs=0.001)
    rows = json.loads((root / record["ground_truth"]).read_bytes())["results"]
    assert (rows[1]["test_name"], rows[1]["value"], rows[1]["panel"]) == (assay, comparator, panel)
    report = audit_dataset(root, expected_count=1, pdf_oracle="poppler")
    assert report["passed"], report["failures"]
    assert {key: report["checks"][key]["status"] for key in ("media", "geometry", "pdf_cells")} == {
        "media": "pass", "geometry": "pass", "pdf_cells": "pass",
    }
    assert report["observed"]["pdf_cells_checked"] == 2 * columns
    assert report["observed"]["pdf_profile_fields_checked"] == (17 if columns == 5 else 12)


@pytest.mark.parametrize("scenario_options, rows, fields", (
    (("--include-correction",), 4, 24),
    (("--scenario", "glucose-absent-repeat-v1"), 2, 22),
))
def test_profiled_correction_and_absence_keep_independent_oracle(tmp_path, poppler, scenario_options, rows, fields):
    root = tmp_path / "run"
    _generate(root, "en-US", "stacked-panel", scenario_options)
    report = audit_dataset(root, expected_count=2, pdf_oracle="poppler")
    assert report["passed"], report["failures"]
    assert report["checks"]["pdf_cells"]["status"] == "pass"
    assert report["observed"]["unique_observations"] == 2
    assert report["observed"]["pdf_cells_checked"] == 3 * rows
    assert report["observed"]["pdf_profile_fields_checked"] == fields
    if rows == 2:
        assert report["observed"]["pdf_header_fields_checked"] == 6
        assert report["observed"]["absent_rows"] == report["observed"]["quantity_rows"] == 1


def test_rehashed_a4_pdf_cannot_pass_as_us_letter(tmp_path, poppler):
    root = tmp_path / "run"
    record = _generate(root, "en-US")
    with closing(pdfium.PdfDocument(root / record["pdf"])) as pdf, closing(pdf[0]) as page:
        for name in ("FPDFPage_SetMediaBox", "FPDFPage_SetCropBox"):
            getattr(pdfium.raw, name)(page, 0.0, 0.0, 595.2756, 841.8898)
        changed = tmp_path / "wrong-paper.pdf"
        pdf.save(changed)
    _rewrite(root, record, "pdf", changed.read_bytes())
    for oracle in (None, "poppler"):
        report = audit_dataset(root, expected_count=1, pdf_oracle=oracle)
        assert report["checks"]["media"]["status"] == "fail"
        assert any(finding["check"] == "media" and "Letter" in finding["message"] for finding in report["failures"])


@pytest.mark.parametrize("original, replacement, field", (
    ("Glucose", "Glucosa", "test_name"),
    ("Date: 01/02/2030", "Date: 02/01/2030", "date"),
    ("SYNTHETIC TRAINING DOCUMENT", "EXAMPLE TRAINING DOCUMENT", "training_notice"),
    ("Reference interval", "Intervalo", "reference_range"),
))
def test_rehashed_translated_or_reformatted_pdf_text_fails(tmp_path, poppler, original, replacement, field):
    root = tmp_path / "run"
    record = _generate(root, "en-US")
    changed = tmp_path / "changed.pdf"
    with closing(pdfium.PdfDocument(root / record["pdf"])) as pdf, closing(pdf[0]) as page:
        with closing(page.get_textpage()) as text:
            candidates = []
            for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT]):
                obj.textpage = text
                if obj.extract().strip() == original:
                    candidates.append(obj)
            assert candidates, original
            encoded = create_string_buffer(replacement.encode("utf-16-le") + b"\0\0")
            assert pdfium.raw.FPDFText_SetText(candidates[0], cast(encoded, pdfium.raw.FPDF_WIDESTRING))
        page.gen_content()
        pdf.save(changed)
    _rewrite(root, record, "pdf", changed.read_bytes())
    report = audit_dataset(root, expected_count=1, pdf_oracle="poppler")
    assert report["checks"]["media"]["status"] == "pass"
    assert report["checks"]["geometry"]["status"] == "pass"
    assert report["checks"]["pdf_cells"]["status"] == "fail"
    assert any(finding.get("field") == field for finding in report["failures"])


def test_rehashed_translated_label_fails_trusted_profile_projection(tmp_path):
    root = tmp_path / "run"
    record = _generate(root, "en-US", "stacked-panel")
    labels = json.loads((root / record["ground_truth"]).read_bytes())
    geometry = json.loads((root / record["coordinates"]).read_bytes())
    labels["results"][0]["test_name"] = "Glucosa"
    _rewrite(root, record, "ground_truth", json.dumps(labels).encode("utf-8"))
    geometry["ground_truth_sha256"] = record["sha256"][record["ground_truth"]]
    _rewrite(root, record, "coordinates", json.dumps(geometry).encode("utf-8"))
    report = audit_dataset(root, expected_count=1)
    assert report["checks"]["manifest"]["status"] == "pass"
    assert report["checks"]["labels"]["status"] == "fail"
    assert any("profile" in finding["message"] for finding in report["failures"] if finding["check"] == "labels")


@pytest.mark.parametrize("mutation, diagnostic", (("layout_revision", "Manifest presentation"),
                                                  ("font_metrics_sha256", "font_metrics_sha256"),
                                                  ("paper_points", "paper_points")))
def test_audit_binds_trusted_presentation_declarations(tmp_path, mutation, diagnostic):
    root = tmp_path / "run"
    record = _generate(root, "en-US", "stacked-panel")
    if mutation == "layout_revision":
        record[mutation] = True
        path, value = root / "reports.jsonl", record
    else:
        path = root / "metadata.json"
        value = json.loads(path.read_bytes())
        value[mutation] = ({name: "0" * 64 for name in value[mutation]} if mutation == "font_metrics_sha256"
                           else [595.2756, 841.8898])
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    report = audit_dataset(root, expected_count=1)
    assert report["checks"]["manifest"]["status"] == "fail"
    assert any(diagnostic in finding["message"] for finding in report["failures"] if finding["check"] == "manifest")


def test_poppler_assigns_actual_secondary_band_words_by_vertical_position(tmp_path, poppler):
    panel = "Specimen 1"
    assay = ReportTest("2345-7", "Glucose", "96.25", "mg/dL", "70–99", "H", panel, True)
    report = ReportContent("RPT_BAND", "Synthetic case 1", 45, "—", "RPT_BAND", "01/02/2030",
                           "Synthetic laboratory", "Synthetic report example", "Simulation team",
                           [(panel, [assay])], "layout", "spain", {})
    path, coordinates = tmp_path / "two-band.pdf", []
    assert render_simple_pdf(report, {"columns": _cols_5()}, path, coordinate_pages=coordinates,
                             profile=get_report_profile("en-US"), template_family="stacked-panel") == 1
    tagged = check_output(["pdftotext", "-bbox-layout", "-enc", "UTF-8", str(path), "-"])
    page = ElementTree.fromstring(tagged).find(".//{http://www.w3.org/1999/xhtml}page")
    (coords,) = coordinates
    (row,) = coords["rows"]
    fields = ("test_name", "value", "unit", "reference_range", "flag")
    labels = [{"test_name": "Glucose", "value": "96.25", "unit": "mg/dL", "reference_range": "70–99", "flag": "H"}]
    _check_stacked_cells(row["cells"], row["bbox"], fields, 612, 792)
    state = _Audit(1)
    _audit_page_cells(state, "RPT_BAND", page, coords, labels, fields, paper=(612, 792), paper_name="Letter", stacked=True)
    assert state.failures == []
    assert state.observed["pdf_cells_checked"] == 5
    row["cells"]["reference_range"][1] -= 1
    with pytest.raises(ValueError, match="layout bands"):
        _check_stacked_cells(row["cells"], row["bbox"], fields, 612, 792)
