"""Exercise the independent E1 reader against retained generator artifacts."""

from contextlib import closing
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import warnings
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

import generate_complete_synthetic as generator
from scripts.audit_evaluation_artifacts import _A4, _Audit, _audit_page_cells, main
from scripts.lib.platform_support import symlink_or_skip


_BENCHMARKS = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


def replay(capsys, baseline, *options, registry=None, expect=0):
    assert main(["replay", "--baselines", str(registry or _BENCHMARKS / "baselines-v1.json"),
                 "--baseline", baseline, *options]) == expect
    result = json.loads(capsys.readouterr().out)
    assert result["replay_schema_version"] == 1
    assert result["passed"] is (expect == 0)
    return result


def test_frozen_replay_counts_and_errata(capsys):
    paired = replay(capsys, "paired-photocopy-v1")
    published = json.loads((_BENCHMARKS / "paired-photocopy-results.json").read_bytes())
    assert paired["reproduction_mode"] == "score_replay"
    assert paired["observed"]["paired_rows"] == published["underlying_rows"] == 280
    assert paired["observed"]["report_pairs"] == 40
    assert paired["observed"]["methods"] == published["methods"]
    assert paired["checks"]["inventory"]["status"] == "pass"
    assert paired["asset"]["payloads"] == 134
    pending = replay(capsys, "ocr-punctuation-v1", expect=2)
    assert pending["expected"]["expected_rows"] == 624
    assert pending["known_errata"][0]["affected_rows"] == 23
    assert pending["known_errata"][0]["loinc"] == "11556-8"
    assert pending["checks"]["asset"]["status"] == "unavailable"
    assert pending["observed"] is None


def test_frozen_tsv_replay_includes_the_swapped_control(capsys):
    receipt = replay(capsys, "row-association-example-v1")
    assert receipt["observed"]["saved_tsv"]["association_and_exact_value"]["matched_rows"] == 12
    assert receipt["observed"]["swapped_control"]["exact_text_at_value_cell"] == 2
    assert receipt["observed"]["swapped_control"]["prediction_geometry"]["different_row"] == 2


@pytest.mark.parametrize(("mutation", "stage"), [
    ("wrong_scorer_files", "registry"), ("wrong_artifact_kind", "registry"), ("boolean_count", "results"),
])
def test_replay_checks_registry_scope_and_result_types(tmp_path, capsys, mutation, stage):
    config = json.loads((_BENCHMARKS / "baselines-v1.json").read_bytes())
    baseline = "row-association-example-v1"
    entry = next(row for row in config["baselines"] if row["baseline_id"] == baseline)
    if mutation == "wrong_scorer_files":
        entry["scorer"]["files"] = entry["asset"]["files"]
    elif mutation == "wrong_artifact_kind":
        entry["artifact_kind"] = "zip"
    else:
        entry["expected"]["saved_tsv"]["rows_without_test_anchor"] = False
    registry = tmp_path / "baselines.json"
    registry.write_text(json.dumps(config), encoding="utf-8")
    receipt = replay(capsys, baseline, registry=registry, expect=2)
    assert receipt["checks"][stage]["status"] == "fail"


@pytest.mark.parametrize(("mutation", "message"), [
    ("changed", "Payload SHA-256 mismatch"),
    ("duplicate", "Duplicate ZIP member"),
    ("unlisted", "ZIP inventory differs"),
    ("bad_inventory_digest", "Checksum inventory SHA-256 mismatch"),
])
def test_archive_inventory_and_digest_are_complete(tmp_path, capsys, mutation, message):
    asset = tmp_path / "repacked.zip"
    source = _BENCHMARKS / "paired-photocopy-replay.zip"
    with ZipFile(source) as original, ZipFile(asset, "w") as changed:
        for name in original.namelist():
            data = original.read(name)
            if (mutation == "changed" and name == "README.md"
                    or mutation == "bad_inventory_digest" and name == "SHA256SUMS"):
                data += b"\n"
            changed.writestr(name, data)
        if mutation == "duplicate":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                changed.writestr("README.md", b"duplicate")
        if mutation == "unlisted":
            changed.writestr("unlisted.txt", b"unlisted")

    registry = tmp_path / "baselines.json"
    config = json.loads((_BENCHMARKS / "baselines-v1.json").read_bytes())
    selected = next(row for row in config["baselines"] if row["baseline_id"] == "paired-photocopy-v1")
    selected["sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    registry.write_text(json.dumps(config), encoding="utf-8")
    receipt = replay(capsys, "paired-photocopy-v1", "--asset", str(asset), registry=registry, expect=2)
    assert receipt["checks"]["asset"]["status"] == "pass"
    assert receipt["checks"]["inventory"]["status"] == "fail"
    assert message in receipt["checks"]["inventory"]["reason"]
    assert receipt["observed"] is None


def test_aggregate_baseline_cannot_pass_replay(capsys):
    receipt = replay(capsys, "historical-70000", expect=2)
    assert receipt["reproduction_mode"] == "aggregate_only"
    assert receipt["expected"]["reports"] == 70000
    assert receipt["observed"] is None
    assert receipt["checks"]["results"]["status"] == "unavailable"


def test_outer_digest_fails_even_when_payloads_are_identical(tmp_path, capsys):
    asset = tmp_path / "repacked.zip"
    with ZipFile(_BENCHMARKS / "paired-photocopy-replay.zip") as original, ZipFile(asset, "w") as repacked:
        for name in original.namelist():
            repacked.writestr(name, original.read(name))
    receipt = replay(capsys, "paired-photocopy-v1", "--asset", str(asset), expect=2)
    assert receipt["checks"]["asset"]["status"] == "fail"
    assert receipt["checks"]["inventory"]["status"] == "unavailable"
    assert receipt["observed"] is None


def test_rehashed_decisions_must_still_match_the_frozen_scores(tmp_path, capsys):
    asset = tmp_path / "decisions.zip"
    member = "decisions/combined.jsonl"
    source = _BENCHMARKS / "paired-photocopy-replay.zip"
    with ZipFile(source) as original, ZipFile(asset, "w") as changed:
        lines = original.read(member).splitlines(keepends=True)
        record = json.loads(lines[0])
        record["predictions"][0]["value_text"] = "999"
        record["decisions"][0]["selected"]["value_text"] = "999"
        lines[0] = json.dumps(record).encode() + b"\n"
        decisions = b"".join(lines)
        old = hashlib.sha256(original.read(member)).hexdigest()
        new = hashlib.sha256(decisions).hexdigest()
        sums = original.read("SHA256SUMS").replace(f"{old}  {member}".encode(), f"{new}  {member}".encode())
        overrides = {member: decisions, "SHA256SUMS": sums}
        for name in original.namelist():
            changed.writestr(name, overrides[name] if name in overrides else original.read(name))

    registry = tmp_path / "baselines.json"
    config = json.loads((_BENCHMARKS / "baselines-v1.json").read_bytes())
    selected = next(row for row in config["baselines"] if row["baseline_id"] == "paired-photocopy-v1")
    selected["sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    selected["asset"]["inventory_sha256"] = hashlib.sha256(sums).hexdigest()
    registry.write_text(json.dumps(config), encoding="utf-8")
    receipt = replay(capsys, "paired-photocopy-v1", "--asset", str(asset), registry=registry, expect=2)
    assert receipt["checks"]["inventory"]["status"] == "pass"
    assert receipt["checks"]["results"]["status"] == "fail"
    assert "methods" in receipt["checks"]["results"]["reason"]
    assert receipt["observed"]["paired_rows"] == 280


@pytest.fixture
def poppler():
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftotext")):
        pytest.skip("This test needs the optional Poppler tools")


@pytest.fixture(scope="module")
def v2(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit-v2") / "run"
    assert generator.main(["--count", "16", "--seed", "42", "--workers", "1",
                           "--format", "both", "--coordinates", "--name-style", "catalog",
                           "--simulated-reference-ranges", "--tiers", "1,0,0,0,0",
                           "--dpi", "144", "--output", str(root)]) == 0
    return root


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit-v3") / "run"
    assert generator.main(["--schema-version", "3", "--count", "1", "--workers", "1",
                           "--format", "pdf", "--case-namespace", "independent-audit",
                           "--include-correction", "--output", str(root)]) == 0
    return root


def audit(root, count, capsys, *options, expect=0):
    assert main(["dataset", "--dataset", str(root), "--expected-count", str(count), *options]) == expect
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["audit_schema_version"] == 1
    assert report["passed"] is (expect == 0)
    return report


def manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def rewrite(root, records):
    (root / "reports.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def update(root, rec, key, value):
    data = json.dumps(value, ensure_ascii=False).encode("utf-8")
    (root / rec[key]).write_bytes(data)
    rec["sha256"][rec[key]] = hashlib.sha256(data).hexdigest()


def test_independent_media_and_cell_audit(poppler, v2, capsys):
    report = audit(v2, 16, capsys, "--pdf-oracle", "poppler")
    assert report["checks"]["pdf_cells"]["status"] == "pass"
    assert report["observed"]["reports"] == 16
    assert report["observed"]["pdf_pages"] > 16
    assert report["observed"]["jpeg_images"] == report["observed"]["pdf_pages"]
    # 288 since calculated CBC indices are omitted, not printed as independent draws, when a source is missing.
    assert report["observed"]["visible_rows"] == 288
    # 1344 (was 1407): the omitted rows also shift each report's later layout draws, such as its column count.
    assert report["observed"]["cells"] == report["declared"]["cells"] == 1344
    assert report["pdf_cell_mismatches"] == report["ambiguous_words"] == 0
    assert report["source"]["reports_sha256"] == hashlib.sha256((v2 / "reports.jsonl").read_bytes()).hexdigest()


def test_independent_v3_audit_counts_both_issues_and_distinct_observations(poppler, v3, capsys):
    report = audit(v3, 2, capsys, "--pdf-oracle", "poppler")
    assert report["observed"]["visible_rows"] == 4
    assert report["observed"]["unique_observations"] == 2
    assert report["observed"]["cases"] == 1
    assert report["observed"]["cells"] == 12


def test_rehashed_wrong_cell_fails_the_independent_oracle(tmp_path, poppler, v3, capsys):
    root = tmp_path / "run"
    shutil.copytree(v3, root)
    records = manifest(root)
    record = records[0]
    visible = json.loads((root / record["ground_truth"]).read_bytes())
    visible["results"][1]["value"] = "<0,050"
    update(root, record, "ground_truth", visible)
    coordinates = json.loads((root / record["coordinates"]).read_bytes())
    coordinates["ground_truth_sha256"] = record["sha256"][record["ground_truth"]]
    update(root, record, "coordinates", coordinates)
    rewrite(root, records)
    report = audit(root, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["media"]["status"] == "pass"
    assert report["checks"]["pdf_cells"]["status"] == "fail"
    assert report["pdf_cell_mismatches"] == 1
    assert [f["report_id"] for f in report["failures"] if f["check"] == "pdf_cells"] == [record["report_id"]]


def test_rehashed_missing_second_pdf_page_fails(tmp_path, poppler, v2, capsys):
    import pypdfium2 as pdfium

    root = tmp_path / "run"
    shutil.copytree(v2, root)
    records = manifest(root)
    record = next(record for record in records if record["pages"] > 1)
    pdf = root / record["pdf"]
    changed = tmp_path / "short.pdf"
    with closing(pdfium.PdfDocument(pdf)) as source, closing(pdfium.PdfDocument.new()) as short:
        short.import_pages(source, [0])
        short.save(changed)
    shutil.copyfile(changed, pdf)
    record["sha256"][record["pdf"]] = hashlib.sha256(pdf.read_bytes()).hexdigest()
    rewrite(root, records)
    report = audit(root, 16, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["media"]["status"] == "fail"
    assert any(f["report_id"] == record["report_id"] and "page count" in f["message"] for f in report["failures"])


def test_audit_fails_a_rehashed_wrong_coordinate_identity(tmp_path, poppler, v3, capsys):
    root = tmp_path / "run"
    shutil.copytree(v3, root)
    records = manifest(root)
    record = records[0]
    geometry = json.loads((root / record["coordinates"]).read_bytes())
    geometry["pages"][0]["rows"][0]["observation_id"] = "incorrect"
    update(root, record, "coordinates", geometry)
    rewrite(root, records)
    report = audit(root, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["geometry"]["status"] == "fail"


def test_audit_fails_rehashed_shift_between_two_cells(tmp_path, poppler, v3, capsys):
    root = tmp_path / "run"
    shutil.copytree(v3, root)
    records = manifest(root)
    record = records[0]
    geometry = json.loads((root / record["coordinates"]).read_bytes())
    cells = geometry["pages"][0]["rows"][0]["cells"]
    shifted = cells["test_name"][0] + 1
    cells["test_name"][2] = cells["value"][0] = shifted
    update(root, record, "coordinates", geometry)
    rewrite(root, records)
    report = audit(root, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["geometry"]["status"] == "pass"
    assert report["pdf_cell_mismatches"] == 2
    assert {f["field"] for f in report["failures"] if f["check"] == "pdf_cells"} == {"test_name", "value"}


def test_audit_flags_a_coalesced_word_even_when_its_text_matches():
    width, height = _A4
    page = ElementTree.fromstring(f"""
    <page xmlns="http://www.w3.org/1999/xhtml" width="{width}" height="{height}">
      <line><word xMin="41" yMin="94" xMax="72" yMax="102">A0,050</word></line>
    </page>""")
    fields = ("test_name", "value", "unit")
    boxes = ([40, 90, 47, 110], [47, 90, 120, 110], [120, 90, 200, 110])
    geometry = {"page": 1, "rows": [{"result_index": 0, "bbox": [40, 90, 200, 110],
                                    "cells": dict(zip(fields, boxes))}]}
    state = _Audit(1)
    _audit_page_cells(state, "RPT_000000", page, geometry,
                      [{"test_name": "", "value": "A0,050", "unit": ""}], fields)
    assert state.pdf_cell_mismatches == 0
    assert state.ambiguous_words == 1
    assert not state.receipt()["passed"]


def test_audit_flags_a_word_leaving_the_outer_edge_of_a_rehashed_row(tmp_path, poppler, v3, capsys):
    root = tmp_path / "run"
    shutil.copytree(v3, root)
    records = manifest(root)
    record = records[0]
    geometry = json.loads((root / record["coordinates"]).read_bytes())
    row = geometry["pages"][0]["rows"][0]
    # This edge is between the center and right edge of the printed mg/dL.
    row["bbox"][2] = row["cells"]["unit"][2] = 420.45115
    update(root, record, "coordinates", geometry)
    rewrite(root, records)
    report = audit(root, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["geometry"]["status"] == "pass"
    assert report["pdf_cell_mismatches"] == 0
    assert report["ambiguous_words"] == 1
    assert report["failures"][0]["field"] == "unit"


def test_audit_rejects_a_rehashed_jpeg_with_wrong_dimensions(tmp_path, v2, capsys):
    from PIL import Image

    root = tmp_path / "run"
    shutil.copytree(v2, root)
    records = manifest(root)
    record = records[0]
    path = record["images"][0]
    resized = BytesIO()
    Image.new("RGB", (200, 300), "white").save(resized, format="JPEG")
    data = resized.getvalue()
    (root / path).write_bytes(data)
    record["sha256"][path] = hashlib.sha256(data).hexdigest()
    rewrite(root, records)
    report = audit(root, 16, capsys, expect=2)
    assert report["checks"]["media"]["status"] == "fail"
    assert any(f["report_id"] == record["report_id"] and "dimensions" in f["message"] for f in report["failures"])


def test_audit_rejects_a_v3_correction_assigned_to_another_case(tmp_path, poppler, v3, capsys):
    root = tmp_path / "run"
    shutil.copytree(v3, root)
    records = manifest(root)
    records[-1]["case_id"] = "unrelated-case"
    rewrite(root, records)
    report = audit(root, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["labels"]["status"] == "fail"
    assert any("correction" in f["message"].lower() for f in report["failures"])


def test_audit_fails_an_external_pdf_even_when_its_digest_matches(tmp_path, poppler, v3, capsys):
    root = tmp_path / "run"
    shutil.copytree(v3, root)
    rec = manifest(root)[0]
    path = root / rec["pdf"]
    outside = tmp_path / "outside.pdf"
    path.rename(outside)
    symlink_or_skip(path, outside)
    report = audit(root, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert any("leaves the dataset" in f["message"] for f in report["failures"])


def test_audit_reports_missing_requested_poppler(monkeypatch, v3, capsys):
    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda tool: None if tool == "pdftotext" else real(tool))
    report = audit(v3, 2, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["pdf_cells"]["status"] == "unavailable"
    assert any("pdftotext" in f["message"] for f in report["failures"])


def test_audit_reports_unavailable_registration(v3, capsys):
    report = audit(v3, 2, capsys, "--require-registration", expect=2)
    assert report["checks"]["registration"]["status"] == "unavailable"


def test_audit_without_requested_cell_oracle_is_explicit(poppler, v3, capsys):
    report = audit(v3, 2, capsys)
    assert report["checks"]["media"]["status"] == "pass"
    assert report["checks"]["geometry"]["status"] == "pass"
    assert report["checks"]["pdf_cells"] == {"status": "unavailable", "reason": "not_requested"}


def test_wrong_expected_count_preserves_completed_checks(poppler, v3, capsys):
    report = audit(v3, 3, capsys, "--pdf-oracle", "poppler", expect=2)
    assert report["checks"]["manifest"]["status"] == "fail"
    assert all(report["checks"][check]["status"] == "pass"
               for check in ("labels", "media", "geometry", "pdf_cells"))
