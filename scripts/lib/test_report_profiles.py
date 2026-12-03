"""Check the opt-in profile registry, visible projection and PDF producer."""

import json
from contextlib import closing
from dataclasses import replace

import pypdfium2
import pytest

import generate_complete_synthetic as generator
from . import report_profiles
from .pdf_dataset_v3 import absent_repeat_observations, case_observations, visible_row
from .pdf_renderer import render_simple_pdf
from .report_composer import ReportContent, ReportTest
from .report_profiles import get_layout_family, get_report_profile, presentation_metadata


@pytest.mark.parametrize(("profile_id", "paper", "day", "decimal", "name", "absent", "panel", "column"), [
    ("es-ES", "A4", "27/11/2025", ",", "Glucosa", "No realizado", "Muestra 1", "Prueba"),
    ("es-MX", "Letter", "27/11/2025", ".", "Glucosa", "No realizado", "Muestra 1", "Estudio"),
    ("en-US", "Letter", "11/27/2025", ".", "Glucose", "Not performed", "Specimen 1", "Test"),
])
def test_report_profile_paper_and_date_policy(profile_id, paper, day, decimal, name, absent, panel, column):
    profile = get_report_profile(profile_id)
    assert profile.paper_size == paper
    assert profile.paper_points == pytest.approx((595.27559055, 841.88976378) if paper == "A4" else (612, 792))
    assert profile.format_date("2025-11-27") == day
    assert profile.column_titles[0] == column
    assert profile.assay_label("2345-7") == name
    with pytest.raises(ValueError, match="2345-7"):
        profile.assay_label("6690-2")
    _, _, (_, censored) = case_observations("profile-proof", 42, 0)
    _, _, (missing,) = absent_repeat_observations("profile-proof", 42, 0, 0)
    assert visible_row(censored, True, profile=profile)["value"] == f"≤0{decimal}050"
    assert visible_row(missing, True, profile=profile)["value"] == absent
    assert visible_row(missing, True, profile=profile)["panel"] == panel
    assert visible_row(missing, True, profile=profile)["unit"] == ""


def test_profile_metadata_binds_registry_and_measured_base_fonts():
    profile = get_report_profile("en-US")
    family = get_layout_family("stacked-panel")
    manifest = presentation_metadata(profile, family)
    assert manifest["report_profile"] == "en-US"
    assert manifest["template_family_id"] == "stacked-panel"
    assert manifest["layout_id"] == "stacked-panel-standard"
    assert type(manifest["layout_revision"]) is int and manifest["layout_revision"] == 1
    assert manifest["paper_points"] == [612, 792]
    assert len(manifest["report_profiles_sha256"]) == 64
    assert set(manifest["font_metrics_sha256"]) == {"Helvetica", "Helvetica-Bold", "Symbol"}
    assert all(len(value) == 64 for value in manifest["font_metrics_sha256"].values())


@pytest.mark.parametrize("flags", [
    ["--report-profile", "en-US"],
    ["--template-family", "stacked-panel"],
])
def test_profile_and_family_require_schema_v3(flags):
    with pytest.raises(SystemExit, match="2"):
        generator.parse_args(flags)


@pytest.mark.parametrize("legacy", [["--european"], ["--no-european"], ["--name-style", "routine-es"]])
def test_legacy_flags_require_the_legacy_schema(legacy):
    with pytest.raises(SystemExit, match="2"):
        generator.parse_args([
            "--schema-version", "3", "--format", "pdf", "--case-namespace", "profile-probe",
            "--report-profile", "es-ES", *legacy,
        ])
    assert generator.parse_args(["--schema-version", "3", "--format", "pdf", "--case-namespace", "old",
                                 "--no-european"]).european is False


def test_profile_metadata_checks_fonts_separately_from_the_trusted_record(monkeypatch):
    profile, family = get_report_profile("en-US"), get_layout_family("sectioned-table")
    expected = presentation_metadata(profile, family)
    monkeypatch.setattr(report_profiles, "font_metrics_sha256", lambda: {"Helvetica": "bad"})
    with pytest.raises(ValueError, match="font metrics differ"):
        presentation_metadata(profile, family)
    assert presentation_metadata(profile, family, verify_font_metrics=False) == expected


def _generate(tmp_path, name, *settings):
    output = tmp_path / name
    assert generator.main([
        "--schema-version", "3", "--format", "pdf", "--case-namespace", "report-profile-test",
        "--count", "1", "--workers", "1", "--output", str(output), *settings,
    ]) == 0
    return output


def _records(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def _inspect(root, record):
    with closing(pypdfium2.PdfDocument(root / record["pdf"])) as document:
        assert len(document) == 1
        with closing(document[0]) as page, closing(page.get_textpage()) as text:
            return page.get_size(), " ".join(text.get_text_range().split())


@pytest.mark.parametrize("family_id", ("sectioned-table", "stacked-panel"))
def test_three_profiles_preserve_observations_and_render_literal_variants(tmp_path, family_id):
    legacy = _generate(tmp_path, "legacy", "--include-correction")
    family = get_layout_family(family_id)
    for profile_id in ("es-ES", "es-MX", "en-US"):
        root = _generate(tmp_path, profile_id, "--include-correction", "--report-profile", profile_id,
                         "--template-family", family_id)
        profile = get_report_profile(profile_id)
        metadata = json.loads((root / "metadata.json").read_bytes())
        presentation = presentation_metadata(profile, family)
        assert {name: metadata[name] for name in presentation} == presentation
        assert metadata["european"] == (profile.decimal_separator == ",")
        assert metadata["source_sha256"]["scripts/lib/resources/report_profiles.json"] == presentation["report_profiles_sha256"]
        for record, original in zip(_records(root), _records(legacy), strict=True):
            for field in ("report_id", "case_id", "episode_id", "replaces_report_id", "issued_at"):
                assert record[field] == original[field]
            assert (root / record["normalized_ground_truth"]).read_bytes() == (
                legacy / original["normalized_ground_truth"]
            ).read_bytes()
            size, text = _inspect(root, record)
            assert size == pytest.approx(profile.paper_points, abs=0.001)
            assert profile.assay_label("2345-7") in text
            assert profile.page_notice in text
            assert f"{profile.header_labels['date']}: {profile.format_date('2030-01-02')}" in text
            assert f"{profile.header_labels['patient']}: {profile.case_name(1)}" in text
            assert f"{profile.header_labels['age']}: 45 {profile.header_labels['age_many']}" in text
            assert "ID: RPT_000000" in text
            corrected = record["report_status"] == "corrected"
            assert profile.issue_notice(corrected=corrected, report_id=record["report_id"]) in text
            assert ("<" if corrected else "≤") + "0" + profile.decimal_separator + "050" in text
            assert all(profile.panel_title(slot) in text for slot in (1, 2))
            if family.column_count == 5:
                assert all(title in text for title in profile.column_titles)
            else:
                assert profile.column_titles[3] not in text
            coordinates = json.loads((root / record["coordinates"]).read_bytes())
            assert len(coordinates["pages"][0]["rows"][0]["cells"]) == record["column_count"] == family.column_count


def test_profiled_absent_repeat_localizes_issues_and_preserves_missing_value(tmp_path):
    flags = ("--scenario", "glucose-absent-repeat-v1")
    legacy = _generate(tmp_path, "legacy", *flags)
    root = _generate(tmp_path, "english", *flags, "--report-profile", "en-US")
    profile = get_report_profile("en-US")
    for slot, (record, original) in enumerate(zip(_records(root), _records(legacy), strict=True)):
        assert (root / record["normalized_ground_truth"]).read_bytes() == (
            legacy / original["normalized_ground_truth"]
        ).read_bytes()
        _, text = _inspect(root, record)
        assert profile.issue_notice(repeat_episode=slot) in text
        assert f"Date: 01/0{2 + slot}/2030" in text
        assert "ID: RPT_000000" in text
        if slot == 0:
            assert "Not performed" in text
            assert "mg/dL" not in text


def test_family_only_defaults_to_spanish_and_profiles_do_not_use_legacy_column_aliases(tmp_path):
    root = _generate(tmp_path, "only-family", "--template-family", "stacked-panel")
    record, = _records(root)
    assert record["report_profile"] == "es-ES"
    assert record["template_family_id"] == "stacked-panel"
    _, text = _inspect(root, record)
    assert get_report_profile("es-ES").issue_notice() in text


def test_profile_missing_glyph_has_a_diagnostic(tmp_path):
    profile = get_report_profile("es-ES")
    malformed = replace(profile, column_titles=("Prueba 🧪", *profile.column_titles[1:]))
    row = ReportTest("2345-7", "Glucosa", "0,50", "mg/dL", "", None, "Muestra 1", True)
    report = ReportContent("RPT_TEST", "Caso sintético", 45, "—", "SIM", "02/01/2030", "Laboratorio sintético",
                           "Ejemplo", "Equipo de simulación", [("Muestra 1", [row])], "test", "spain", {})
    path = tmp_path / "bad.pdf"
    with pytest.raises(ValueError, match=r"column heading.*Unsupported glyph U\+1F9EA"):
        render_simple_pdf(report, {}, path, profile=malformed)
    assert not path.exists()
