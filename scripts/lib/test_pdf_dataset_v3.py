"""Exercise the schema-v3 preview through the generator and validator CLIs."""

from contextlib import closing
from ctypes import cast, create_string_buffer
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pypdfium2 as pdfium
import pytest

import generate_complete_synthetic as generator
from scripts.lib.dataset_output import file_sha256
from scripts.lib.platform_support import symlink_or_skip
from scripts.validate_synthetic_dataset import main as validate


ARGS = ["--schema-version", "3", "--format", "pdf", "--case-namespace", "test-population"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def write_manifest(root, rows):
    (root / "reports.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("pdf-v3") / "run"
    assert generator.main([*ARGS, "--count", "2", "--workers", "1", "--output", str(root)]) == 0
    return root


def test_v3_pdf_validates_both_observations_of_one_loinc(dataset, capsys):
    assert validate(["--dataset", str(dataset), "--verify-source", "--expected-count", "2",
                     "--json-receipt"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["dataset_schema_version"] == 3 and receipt["results"] == 4
    assert receipt["checks"]["artifact_integrity"]["status"] == "pass"
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "pass"
    row = manifest(dataset)[0]
    observations = read(dataset / row["normalized_ground_truth"])["results"]
    labels = read(dataset / row["ground_truth"])["results"]
    assert [item["loinc"] for item in observations] == ["2345-7", "2345-7"]
    assert len({item["specimen_id"] for item in observations}) == 2
    assert labels[1]["value"] == "≤0,050"
    boxes = read(dataset / row["coordinates"])
    assert boxes["schema_version"] == 2
    assert [box["observation_id"] for box in boxes["pages"][0]["rows"]] == [
        item["observation_id"] for item in labels]


def test_v3_stable_ids_across_worker_count_and_decimal_display(dataset, tmp_path):
    other = tmp_path / "other"
    subprocess.run([sys.executable, str(Path(generator.__file__)), *ARGS,
                    "--count", "3", "--workers", "2", "--no-european", "--output", str(other)],
                   check=True, capture_output=True)
    other_manifest = manifest(other)
    assert len({item["case_id"] for item in other_manifest}) == 3
    for before, after in zip(manifest(dataset), other_manifest[:2], strict=True):
        assert (before["case_id"], before["episode_id"]) == (after["case_id"], after["episode_id"])
        assert read(dataset / before["normalized_ground_truth"]) == read(other / after["normalized_ground_truth"])
        assert read(dataset / before["ground_truth"]) != read(other / after["ground_truth"])
    assert validate(["--dataset", str(other), "--verify-source"]) == 0


def test_v3_population_namespace_separates_independent_cases(dataset, tmp_path):
    root = tmp_path / "other"
    assert generator.main([
        "--schema-version", "3", "--format", "pdf", "--case-namespace", "independent",
        "--count", "1", "--workers", "1", "--output", str(root),
    ]) == 0
    original, other = manifest(dataset)[0], manifest(root)[0]
    assert original["case_id"] != other["case_id"] and original["episode_id"] != other["episode_id"]
    before = read(dataset / original["normalized_ground_truth"])["results"]
    after = read(root / other["normalized_ground_truth"])["results"]
    for field in ("observation_id", "specimen_id"):
        assert {row[field] for row in before}.isdisjoint(row[field] for row in after)


@pytest.mark.parametrize(("mutation", "expected"), [
    ("swap-visible-ids", "Visible value differs for observation_id"),
    ("swap-coordinate-ids", "Coordinate observation_id differs"),
    ("namespace", "Case or episode identity differs"),
    ("reverse-manifest", "Unexpected report ID"),
    ("page-count", "PDF page count differs"),
    ("wrong-format", "Invalid schema-v3 PDF metadata"),
    ("contradictory-setting", "Invalid schema-v3 PDF metadata"),
    ("reorder-normalized", None),
])
def test_v3_checks_sources_and_links_after_hash_refresh(tmp_path, dataset, capsys, mutation, expected):
    root = tmp_path / "run"
    shutil.copytree(dataset, root)
    rows = manifest(root)
    rec = rows[0]
    if mutation in {"swap-visible-ids", "swap-coordinate-ids"}:
        path = root / rec["coordinates"]
        coordinates = read(path)
        first, second = coordinates["pages"][0]["rows"]
        first["observation_id"], second["observation_id"] = second["observation_id"], first["observation_id"]
        if mutation == "swap-visible-ids":
            labels_path = root / rec["ground_truth"]
            labels = read(labels_path)
            first, second = labels["results"]
            first["observation_id"], second["observation_id"] = second["observation_id"], first["observation_id"]
            write(labels_path, labels)
            rec["sha256"][rec["ground_truth"]] = file_sha256(labels_path)
            coordinates["ground_truth_sha256"] = rec["sha256"][rec["ground_truth"]]
        write(path, coordinates)
        rec["sha256"][rec["coordinates"]] = file_sha256(path)
    elif mutation in {"namespace", "wrong-format", "contradictory-setting"}:
        path = root / "metadata.json"
        metadata = read(path)
        settings = {"namespace": {"case_namespace": "another-population"}, "wrong-format": {"format": "both"},
                    "contradictory-setting": {"coordinates": False, "sft": True}}
        metadata.update(settings[mutation])
        write(path, metadata)
    elif mutation == "reverse-manifest":
        rows.reverse()
    elif mutation == "page-count":
        rec["pages"] = 2
    else:
        path = root / rec["normalized_ground_truth"]
        normalized = read(path)
        normalized["results"].reverse()
        write(path, normalized)
        rec["sha256"][rec["normalized_ground_truth"]] = file_sha256(path)
    write_manifest(root, rows)
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == (0 if expected is None else 1)
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["dataset_schema_version"] == 3
    if expected:
        assert expected in receipt["error"]
        assert receipt["checks"]["artifact_integrity"]["status"] == "fail"


@pytest.mark.parametrize(("mutation", "diagnostic"), [
    ("value", "disagrees with PDF text"), ("hidden", "Hidden"),
    ("white", "unexpected fill"), ("hidden-notice", "synthetic training notice"),
])
def test_v3_rejects_modified_pdf_with_valid_digest(tmp_path, dataset, capsys, mutation, diagnostic):
    root = tmp_path / "run"
    shutil.copytree(dataset, root)
    rows = manifest(root)
    rec = rows[0]
    path = root / rec["pdf"]
    original = read(root / rec["ground_truth"])["results"][0]["value"]
    geometry = read(root / rec["coordinates"])
    left, top, right, bottom = geometry["pages"][0]["rows"][0]["cells"]["value"]
    if mutation == "hidden-notice":
        original = "DOCUMENTO SINTÉTICO DE ENTRENAMIENTO"
    changed_pdf = tmp_path / "changed.pdf"
    with closing(pdfium.PdfDocument(path)) as doc, closing(doc[0]) as page:
        with closing(page.get_textpage()) as text:
            for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT]):
                x0, y0, x1, y1 = obj.get_bounds()
                if mutation != "hidden-notice" and not (
                    left <= (x0 + x1) / 2 < right and top <= page.get_height() - (y0 + y1) / 2 < bottom
                ):
                    continue
                obj.textpage = text
                if obj.extract().strip() == original:
                    if mutation in {"hidden", "hidden-notice"}:
                        assert pdfium.raw.FPDFTextObj_SetTextRenderMode(obj.raw, 3)
                    elif mutation == "white":
                        assert pdfium.raw.FPDFPageObj_SetFillColor(obj.raw, 255, 255, 255, 255)
                    else:
                        altered = ("8" if original[0] != "8" else "9") + original[1:]
                        encoded = create_string_buffer(altered.encode("utf-16-le") + b"\0\0")
                        assert pdfium.raw.FPDFText_SetText(obj, cast(encoded, pdfium.raw.FPDF_WIDESTRING))
                    break
            else:
                pytest.fail("Expected the value to be painted in the PDF")
        page.gen_content()
        doc.save(changed_pdf)
    shutil.copyfile(changed_pdf, path)
    rec["sha256"][rec["pdf"]] = file_sha256(path)
    write_manifest(root, rows)
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert "RPT_000000" in receipt["error"] and "page 1" in receipt["error"]
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "fail"
    assert diagnostic in receipt["error"]


def test_v3_rejects_external_pdf_alias_even_if_digest_matches(tmp_path, dataset, capsys):
    root = tmp_path / "run"
    shutil.copytree(dataset, root)
    path = root / manifest(root)[0]["pdf"]
    external = tmp_path / "outside.pdf"
    path.rename(external)
    symlink_or_skip(path, external)
    assert validate(["--dataset", str(root), "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert "Dataset artifact path leaves the dataset" in receipt["error"]


def test_v3_rejects_unlinked_text_in_the_pdf_result_area(tmp_path, monkeypatch, capsys):
    from reportlab.pdfgen.canvas import Canvas

    root = tmp_path / "run"
    save = Canvas.save

    def add_unlinked_result(canvas):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColorRGB(0, 0, 0)
        canvas.drawString(62, 500, "Glucosa 86,70 mg/dL")
        save(canvas)

    monkeypatch.setattr(Canvas, "save", add_unlinked_result)
    assert generator.main([*ARGS, "--count", "1", "--workers", "1", "--output", str(root)]) == 0
    capsys.readouterr()
    assert validate(["--dataset", str(root), "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert "Unlinked text in the PDF result area on page 1" in receipt["error"]
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "fail"


@pytest.fixture(scope="module")
def corrected_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("pdf-correction") / "run"
    assert generator.main([*ARGS, "--count", "2", "--workers", "1", "--include-correction",
                           "--output", str(root)]) == 0
    return root


def test_v3_corrected_report_keeps_original_and_lineage(dataset, corrected_dataset, capsys):
    plain = manifest(dataset)
    original, other, corrected = manifest(corrected_dataset)
    assert (original["report_version"], original["report_status"], original["replaces_report_id"]) == (1, "final", None)
    assert (corrected["report_version"], corrected["report_status"]) == (2, "corrected")
    assert corrected["report_id"] == original["report_id"] + "_v2"
    assert corrected["replaces_report_id"] == original["report_id"]
    assert corrected["issued_at"] > original["issued_at"]
    assert (corrected["case_id"], corrected["episode_id"]) == (original["case_id"], original["episode_id"])
    for before, after in zip(plain, (original, other), strict=True):
        assert before["sha256"] == after["sha256"]
        for relative in before["sha256"]:
            assert (dataset / relative).read_bytes() == (corrected_dataset / relative).read_bytes()
    before = read(corrected_dataset / original["normalized_ground_truth"])["results"]
    after = read(corrected_dataset / corrected["normalized_ground_truth"])["results"]
    assert before[0] == after[0] and before[1]["result"]["comparator"] == "<="
    assert after[1] == {**before[1], "status": "corrected",
                        "result": {**before[1]["result"], "comparator": "<"}}
    labels = read(corrected_dataset / corrected["ground_truth"])["results"]
    assert labels[1]["value"] == "<0,050"
    with closing(pdfium.PdfDocument(corrected_dataset / corrected["pdf"])) as document:
        with closing(document[0]) as page, closing(page.get_textpage()) as text:
            drawn = text.get_text_bounded()
            assert "Informe corregido (versión 2)" in drawn and "<0,050" in drawn
    assert validate(["--dataset", str(corrected_dataset), "--verify-source",
                     "--expected-count", "3", "--json-receipt"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["reports"] == 3 and receipt["corrected_reports"] == 1 and receipt["cases"] == 2
    assert receipt["results"] == 6 and receipt["unique_observations"] == 4
    assert receipt["checks"]["artifact_integrity"]["status"] == "pass"
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "pass"


@pytest.mark.parametrize(("mutation", "diagnostic"), [
    ("self", "cannot replace itself"),
    ("missing", "Correction predecessor"),
    ("cross-case", "Correction predecessor"),
    ("version", "Invalid report version"),
    ("boolean-version", "Invalid report version"),
    ("status", "Invalid report status"),
    ("issue-time", "issued after"),
    ("original-status", "Invalid report status: expected final"),
    ("original-predecessor", "An original report cannot replace"),
    ("missing-original-record", "Unexpected report ID"),
    ("missing-original-pdf", "Missing or unexpected artifact pdf"),
    ("wrong-observation", "Normalized observations disagree"),
])
def test_v3_rejects_invalid_correction_lineage(tmp_path, corrected_dataset, capsys, mutation, diagnostic):
    root = tmp_path / "run"
    shutil.copytree(corrected_dataset, root)
    rows = manifest(root)
    original, other, corrected = rows
    if mutation in {"self", "missing", "cross-case"}:
        previous = {"self": corrected["report_id"], "missing": "RPT_999999", "cross-case": other["report_id"]}
        corrected["replaces_report_id"] = previous[mutation]
    elif mutation in {"version", "boolean-version"}:
        corrected["report_version"] = True if mutation == "boolean-version" else 3
    elif mutation == "status":
        corrected["report_status"] = "appended"
    elif mutation == "issue-time":
        corrected["issued_at"] = original["issued_at"]
    elif mutation == "original-status":
        original["report_status"] = "corrected"
    elif mutation == "original-predecessor":
        original["replaces_report_id"] = other["report_id"]
    elif mutation == "missing-original-record":
        rows.pop(0)
    elif mutation == "missing-original-pdf":
        (root / original["pdf"]).unlink()
    else:
        path = root / corrected["normalized_ground_truth"]
        normalized = read(path)
        normalized["results"][1]["specimen_id"] = normalized["results"][0]["specimen_id"]
        write(path, normalized)
        corrected["sha256"][corrected["normalized_ground_truth"]] = file_sha256(path)
    write_manifest(root, rows)
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checks"]["artifact_integrity"]["status"] == "fail"
    assert diagnostic in receipt["error"]


def test_v3_rejects_original_pdf_substituted_for_correction(tmp_path, corrected_dataset, capsys):
    root = tmp_path / "run"
    shutil.copytree(corrected_dataset, root)
    rows = manifest(root)
    original, _, corrected = rows
    path = root / corrected["pdf"]
    shutil.copyfile(root / original["pdf"], path)
    corrected["sha256"][corrected["pdf"]] = file_sha256(path)
    write_manifest(root, rows)
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "fail"
    assert corrected["report_id"] in receipt["error"]


def test_v3_training_answer_projects_each_verified_issue_separately(corrected_dataset, capsys):
    from scripts.lib.observations import parse_observation_v3
    from scripts.lib.training_answer import project_v3_training_answer

    assert validate(["--dataset", str(corrected_dataset), "--verify-source", "--json-receipt"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "pass"
    original, _, corrected = manifest(corrected_dataset)
    for record, literal in ((original, "≤0,050"), (corrected, "<0,050")):
        visible = read(corrected_dataset / record["ground_truth"])
        normalized = read(corrected_dataset / record["normalized_ground_truth"])
        observations = tuple(parse_observation_v3(row) for row in reversed(normalized["results"]))
        expected = {"results": [
            {"test_name": "Glucosa", "value": visible["results"][0]["value"], "unit": "mg/dL",
             "reference_range": "", "flag": None, "panel": "Muestra 1"},
            {"test_name": "Glucosa", "value": literal, "unit": "mg/dL",
             "reference_range": "", "flag": None, "panel": "Muestra 2"},
        ]}
        assert project_v3_training_answer(visible) == expected
        normalized_answer = {"results": [{**row, "loinc": "2345-7"} for row in expected["results"]]}
        assert project_v3_training_answer(visible, task="normalization", normalized=observations) == normalized_answer
    assert original["report_id"] == corrected["replaces_report_id"]


@pytest.mark.parametrize(("version", "literal", "diagnostic"), [
    (0, "≤0,050", "disagrees with PDF text"),
    (0, "Ejemplo de informe en español", "original issue notice"),
    (-1, "<0,050", "disagrees with PDF text"),
    (-1, "Informe corregido (versión 2) · RPT_000000_v2", "hidden correction notice"),
])
def test_v3_checks_each_retained_version_in_pdf(tmp_path, corrected_dataset, capsys, version, literal, diagnostic):
    root = tmp_path / "run"
    shutil.copytree(corrected_dataset, root)
    rows = manifest(root)
    record = rows[version]
    pdf_path = root / record["pdf"]
    changed = tmp_path / "changed.pdf"
    # The original comparator may use a separate font object. Change the
    # following decimal digits so the mutation stays within the value cell.
    target = literal.removeprefix("≤")
    with closing(pdfium.PdfDocument(pdf_path)) as doc, closing(doc[0]) as page:
        with closing(page.get_textpage()) as text:
            matches = []
            for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT]):
                obj.textpage = text
                if obj.extract().strip() in (literal, target):
                    matches.append(obj)
            (obj,) = matches
            if diagnostic == "hidden correction notice":
                assert pdfium.raw.FPDFTextObj_SetTextRenderMode(obj.raw, 3)
            else:
                altered = ("Informe corregido (versión 2) · RPT_000000_v2" if diagnostic == "original issue notice"
                           else obj.extract().strip().replace("050", "060"))
                encoded = create_string_buffer(altered.encode("utf-16-le") + b"\0\0")
                assert pdfium.raw.FPDFText_SetText(obj, cast(encoded, pdfium.raw.FPDF_WIDESTRING))
        page.gen_content()
        doc.save(changed)
    shutil.copyfile(changed, pdf_path)
    record["sha256"][record["pdf"]] = file_sha256(pdf_path)
    write_manifest(root, rows)
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "fail"
    assert record["report_id"] in receipt["error"] and diagnostic in receipt["error"]


def test_v3_correction_does_not_satisfy_coverage_for_another_draw(tmp_path, capsys, corrected_dataset):
    output = tmp_path / "run"
    assert generator.main([*ARGS, "--count", "2", "--workers", "1", "--include-correction",
                           "--min-loinc-coverage", "5", "--output", str(output)]) == 1
    assert not output.exists()
    capsys.readouterr()
    assert validate(["--dataset", str(corrected_dataset), "--min-loinc", "5", "--json-receipt"]) == 1
    assert "distinct draw count" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("flags", [
    ["--schema-version", "3", "--format", "pdf"],
    ["--schema-version", "3", "--format", "jpg", "--case-namespace", "test"],
    ["--schema-version", "2", "--case-namespace", "test"],
    ["--include-correction", "--format", "pdf"],
    [*ARGS, "--simulated-reference-ranges"],
])
def test_v3_requires_explicit_supported_options(tmp_path, flags):
    root = tmp_path / "run"
    with pytest.raises(SystemExit) as exc:
        generator.main([*flags, "--output", str(root)])
    assert exc.value.code == 2 and not root.exists()
