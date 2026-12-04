"""Exercise registered report presentations through the public generator."""

from hashlib import sha256
import json
import shutil

import pytest

import generate_complete_synthetic as generator
from scripts.audit_evaluation_artifacts import audit_dataset
from scripts.lib.dataset_integrity_v3 import check_pdf_run


_PROFILES = ("es-ES", "es-MX", "en-US")
_FAMILIES = ("sectioned-table", "stacked-panel")


def generate(root, profile, family, *options):
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--case-namespace", "locale-test",
                           "--report-profile", profile, "--template-family", family,
                           "--count", "1", "--workers", "1", "--output", str(root), *options]) == 0


def records(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def rehash(root, metadata, relative):
    metadata["sha256"][relative] = sha256((root / relative).read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_three_profiles_preserve_observations_and_render_literal_variants(tmp_path):
    reference = None
    for locale in _PROFILES:
        for family in _FAMILIES:
            root = tmp_path / f"{locale}-{family}"
            generate(root, locale, family, "--scenario", "glucose-absent-repeat-v1")
            report = check_pdf_run(root, 0, True, include_receipt=True)
            assert report["reports"] == report["results"] == 2
            assert report["cells"] == 2 * (5 if family == "sectioned-table" else 3)
            assert report["report_profile"] == locale and report["template_family_id"] == family
            issues = records(root)
            normalized = [(root / issue["normalized_ground_truth"]).read_bytes() for issue in issues]
            if reference is None:
                reference = normalized
            assert normalized == reference
            absent, quantity = [json.loads((root / item["ground_truth"]).read_bytes())["results"][0]
                                for item in issues]
            decimal = json.loads(normalized[1])["results"][0]["result"]["decimal"]
            assert absent["value"] == ("Not performed" if locale == "en-US" else "No realizado")
            assert absent["unit"] == "" and quantity["unit"] == "mg/dL"
            assert quantity["test_name"] == ("Glucose" if locale == "en-US" else "Glucosa")
            assert quantity["value"] == (decimal.replace(".", ",") if locale == "es-ES" else decimal)


@pytest.mark.parametrize("family", _FAMILIES)
def test_forced_letter_continuation_passes_both_pdf_validators(tmp_path, monkeypatch, family):
    original = generator.render_simple_pdf

    def use_tall_rows(report, config, output, **options):
        return original(report, {**config, "row_height_factor": 19}, output, **options)

    monkeypatch.setattr(generator, "render_simple_pdf", use_tall_rows)
    root = tmp_path / "continued"
    generate(root, "en-US", family)
    assert records(root)[0]["pages"] == 2
    assert check_pdf_run(root, 0, True, include_receipt=True)["pages"] == 2
    if shutil.which("pdfinfo") and shutil.which("pdftotext"):
        receipt = audit_dataset(root, expected_count=1, pdf_oracle="poppler")
        assert receipt["passed"], receipt["failures"]
        assert receipt["observed"]["pdf_cells_checked"] == (10 if family == "sectioned-table" else 6)


def test_wrong_letter_frame_fails_even_with_matching_coordinates_and_updated_hashes(tmp_path):
    root = tmp_path / "wrong-frame"
    generate(root, "es-MX", "sectioned-table")
    issue, = records(root)
    pdf = root / issue["pdf"]
    before = pdf.read_bytes()
    assert before.count(b"/MediaBox [ 0 0 612 792 ]") == 1
    pdf.write_bytes(before.replace(b"/MediaBox [ 0 0 612 792 ]", b"/MediaBox [ 0 0 600 792 ]"))
    coords = root / issue["coordinates"]
    data = json.loads(coords.read_bytes())
    data["pages"][0]["width"] = 600
    write(coords, data)
    rehash(root, issue, issue["pdf"])
    rehash(root, issue, issue["coordinates"])
    write(root / "reports.jsonl", issue)
    with pytest.raises(ValueError, match="MediaBox disagrees with the selected profile paper"):
        check_pdf_run(root, 0, False, include_receipt=True)


def test_correction_localizes_literals_without_changing_semantic_lineage(tmp_path):
    root = tmp_path / "corrected"
    generate(root, "en-US", "sectioned-table", "--include-correction")
    assert check_pdf_run(root, 0, True, include_receipt=True)["corrected_reports"] == 1
    original, amended = records(root)
    assert original["report_id"] == amended["replaces_report_id"]
    assert original["case_id"] == amended["case_id"] and original["episode_id"] == amended["episode_id"]
    rows = [json.loads((root / record["ground_truth"]).read_bytes())["results"] for record in (original, amended)]
    assert [items[1]["value"] for items in rows] == ["≤0.050", "<0.050"]
    assert rows[0][1]["observation_id"] == rows[1][1]["observation_id"]


def test_profiled_run_cannot_claim_a_pre_layout_source_inventory(tmp_path):
    root = tmp_path / "old-source-shape"
    generate(root, "es-MX", "stacked-panel")
    path = root / "metadata.json"
    metadata = json.loads(path.read_bytes())
    metadata["source_sha256"].pop("scripts/lib/report_layout.py")
    metadata["source_sha256"].pop("scripts/lib/pdf_renderer.py")
    metadata["source_sha256"]["generate_complete_synthetic.py"] = "0" * 64
    write(path, metadata)
    with pytest.raises(ValueError, match="Invalid schema-v3 generator source inventory"):
        check_pdf_run(root, 0, False, include_receipt=True)
