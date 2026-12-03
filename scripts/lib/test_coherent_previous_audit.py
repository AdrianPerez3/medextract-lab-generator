"""Day 16b: the independent Poppler auditor re-derives coherent-previous-v1 datasets without the producer."""

import ast
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from scripts.audit_evaluation_artifacts import audit_dataset
from scripts.lib.observations import Absent, Quantity

PROFILES = ("es-ES", "es-MX", "en-US")
NAMESPACE = "d16b-audit"
DAR = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
COLUMNS = ("test_name", "value", "previous_value", "unit", "reference_range", "flag")
REPO = Path(__file__).resolve().parents[2]
AUDITOR = REPO / "scripts" / "audit_evaluation_artifacts.py"
# The producer modules the auditor must never load: it restates their contract instead.
PRODUCER = ("coherent_previous_v3", "coherent_reports_v3", "pdf_dataset_v3", "report_layout", "pdf_renderer",
            "panel_simulation")


@pytest.fixture(scope="module")
def poppler():
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftotext")):
        pytest.skip("This test needs the optional Poppler tools")


def _generate(root, profile="en-US", count=6):
    import generate_complete_synthetic as generator

    assert generator.main(["--schema-version", "3", "--format", "pdf", "--seed", "42", "--case-namespace", NAMESPACE,
                           "--workers", "1", "--scenario", "coherent-previous-v1", "--report-profile", profile,
                           "--count", str(count), "--output", str(root)]) == 0
    return root


def _audit(root, count=6):
    return audit_dataset(root, expected_count=count, pdf_oracle="poppler")


def _read(path):
    return json.loads(path.read_bytes())


def _failures(receipt):
    return json.dumps(receipt["failures"], ensure_ascii=False)


_COVERAGE = "Coverage report differs from the rows and pages counted in the dataset"


def _by_report(receipt):
    """Findings per report. Coverage counts only verified rows, so a failed report also leaves a run-level
    coverage finding (as in Day 16); any other run-level finding is unexpected."""
    others = [failure["message"] for failure in receipt["failures"] if "report_id" not in failure]
    assert set(others) <= {_COVERAGE}, others
    return [(failure["report_id"], failure["check"], failure["message"])
            for failure in receipt["failures"] if "report_id" in failure]


def _manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def _rewrite(root, relative, data):
    """Write one edited artifact and refresh every digest that names it, so the edit is the only defect."""
    (root / relative).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = sha256((root / relative).read_bytes()).hexdigest()
    records = _manifest(root)
    for record in records:
        if relative not in record["sha256"]:
            continue
        record["sha256"][relative] = digest
        if relative == record["ground_truth"]:  # the sidecar binds the visible labels' digest
            sidecar = _read(root / record["coordinates"])
            sidecar["ground_truth_sha256"] = digest
            (root / record["coordinates"]).write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
                                                      encoding="utf-8")
            record["sha256"][record["coordinates"]] = sha256((root / record["coordinates"]).read_bytes()).hexdigest()
    (root / "reports.jsonl").write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                                        encoding="utf-8")


def _edit(root, relative, change):
    data = _read(root / relative)
    change(data)
    _rewrite(root, relative, data)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    return {profile: _generate(tmp_path_factory.mktemp("previous-audit") / profile, profile) for profile in PROFILES}


@pytest.fixture
def copy(generated, tmp_path):
    def make(profile="en-US"):
        return Path(shutil.copytree(generated[profile], tmp_path / f"copy-{profile}"))

    return make


# --- Independence --------------------------------------------------------------------------------------------------

def test_auditor_does_not_import_the_producer():
    tree = ast.parse(AUDITOR.read_text(encoding="utf-8"))
    names = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    names |= {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
              for alias in node.names}
    loaded = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
              and getattr(node.func, "id", getattr(node.func, "attr", None)) in ("_lib", "import_module")
              for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
    assert loaded == {"panel_models", "panel_invariants", "observations"}
    for name in names | loaded:
        assert not any(re.search(rf"(^|\.){module}($|\.)", name) for module in PRODUCER), name


def test_auditing_a_previous_dataset_loads_no_producer_module(generated, poppler):
    # The AST test sees direct imports only; this run also sees what the allowed modules pull in.
    probe = ("import json, sys\nfrom pathlib import Path\n"
             "from scripts.audit_evaluation_artifacts import audit_dataset\n"
             "receipt = audit_dataset(Path(sys.argv[1]), expected_count=6, pdf_oracle='poppler')\n"
             "print(json.dumps({'passed': receipt['passed'], 'modules': sorted(sys.modules)}))\n")
    result = subprocess.run([sys.executable, "-B", "-c", probe, str(generated["es-MX"])], cwd=REPO,
                            capture_output=True, check=True)
    outcome = json.loads(result.stdout)
    assert outcome["passed"]
    assert not [name for name in outcome["modules"] if name.rsplit(".", 1)[-1] in PRODUCER]


# --- Passing datasets ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("profile", PROFILES)
def test_auditor_passes_each_profile(generated, poppler, profile):
    receipt = _audit(generated[profile])
    assert receipt["passed"], _failures(receipt)
    assert {name: check["status"] for name, check in receipt["checks"].items()} == {
        "manifest": "pass", "labels": "pass", "media": "pass", "geometry": "pass", "pdf_cells": "pass",
        "registration": "unavailable"}
    observed = receipt["observed"]
    assert (observed["reports"], observed["visible_rows"], observed["cells"]) == (6, 156, 936)
    assert observed["pdf_cells_checked"] == 936 and observed["previous_cells_checked"] == 156
    assert observed["d3_visits_checked"] == 12  # visits 1 and 0 of each report
    assert (observed["cases"], observed["unique_observations"]) == (6, 156)
    assert observed["pdf_profile_fields_checked"] > 0
    assert receipt["pdf_cell_mismatches"] == receipt["ambiguous_words"] == 0
    if profile == "en-US":  # "Not performed" wraps in the 0.12 current column: a wrapped cell is read for real
        (page,) = _read(generated[profile] / "coordinates" / "RPT_000004.json")["pages"]
        rbc = next(row for row in page["rows"] if row["loinc"] == "789-8")
        assert rbc["bbox"][3] - rbc["bbox"][1] > 15


def test_normalized_order_is_free_and_joined_by_id(copy, poppler):
    root = copy("es-ES")
    for index in (0, 5):
        def reverse(data):
            data["results"].reverse()
            data["previous_results"].reverse()

        _edit(root, f"normalized_ground_truth/RPT_{index:06d}.json", reverse)
    receipt = _audit(root)
    assert receipt["passed"], _failures(receipt)


# --- Tampering: the same list as the native validator's (Task 3) ----------------------------------------------------

def _row(data, code="718-7"):
    return next(row for row in data["results"] if row["loinc"] == code)


def _edit_previous_literal(root, tmp_path, monkeypatch):
    def change(data):
        row = _row(data)
        row["previous_value"] = row["previous_value"][:-1] + str((int(row["previous_value"][-1]) + 1) % 10)

    _edit(root, "ground_truth/RPT_000001.json", change)


def _swap_literals(root, tmp_path, monkeypatch):
    def change(data):
        row = _row(data)
        assert row["value"] != row["previous_value"]
        row["value"], row["previous_value"] = row["previous_value"], row["value"]

    _edit(root, "ground_truth/RPT_000001.json", change)


def _rewrite_previous_pdf_text(root, tmp_path, monkeypatch):
    """Regenerate with the previous literal changed for the PDF only, then put that PDF in the clean dataset."""
    from scripts.lib import coherent_previous_v3 as module

    original = module.visible_rows
    target = {row["observation_id"] for row in _read(root / "normalized_ground_truth/RPT_000001.json")["results"]}

    def printed(current, previous, profile):
        rows = original(current, previous, profile)
        if current[0].observation_id in target:
            row = next(row for row in rows if row["loinc"] == "718-7")
            row["previous_value"] = row["previous_value"][:-1] + str((int(row["previous_value"][-1]) + 1) % 10)
        return rows

    monkeypatch.setattr(module, "visible_rows", printed)
    other = _generate(tmp_path / "printed", count=2)
    assert _read(other / "coordinates/RPT_000001.json")["pages"] == _read(root / "coordinates/RPT_000001.json")["pages"]
    assert _read(other / "ground_truth/RPT_000001.json") != _read(root / "ground_truth/RPT_000001.json")
    pdf = "pdfs/RPT_000001.pdf"
    shutil.copyfile(other / pdf, root / pdf)
    records = _manifest(root)
    records[1]["sha256"][pdf] = sha256((root / pdf).read_bytes()).hexdigest()
    (root / "reports.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                        encoding="utf-8")


def _wrong_title_date(root, tmp_path, monkeypatch):
    from scripts.lib import coherent_previous_v3 as module

    monkeypatch.setattr(module, "previous_date", lambda previous: "2030-01-03")
    shutil.rmtree(root)
    _generate(root)


def _drop_previous_cell(root, tmp_path, monkeypatch):
    _edit(root, "coordinates/RPT_000001.json", lambda data: data["pages"][0]["rows"][3]["cells"].pop("previous_value"))


def _extra_previous_cell(root, tmp_path, monkeypatch):
    def change(data):
        cells = data["pages"][0]["rows"][3]["cells"]
        cells["previous_value_2"] = list(cells["previous_value"])

    _edit(root, "coordinates/RPT_000001.json", change)


def _remove_previous_result(root, tmp_path, monkeypatch):
    _edit(root, "normalized_ground_truth/RPT_000001.json", lambda data: data["previous_results"].pop(3))


def _duplicate_previous_result(root, tmp_path, monkeypatch):
    _edit(root, "normalized_ground_truth/RPT_000001.json",
          lambda data: data["previous_results"].append(dict(data["previous_results"][3])))


_TAMPERS = {
    "edited previous literal": (_edit_previous_literal, "labels", "Visible previous_value differs from the coherent"),
    "previous and current literals swapped": (_swap_literals, "labels", "Visible value differs from the coherent"),
    "previous cell PDF text rewritten": (_rewrite_previous_pdf_text, "pdf_cells",
                                         "Printed cell text differs from the visible label"),
    "wrong date in the title": (_wrong_title_date, "pdf_cells",
                                "Printed text or position differs from the trusted report profile"),
    "missing previous_value cell": (_drop_previous_cell, "geometry", "Coordinate cells differ from the declared"),
    "extra previous_value cell": (_extra_previous_cell, "geometry", "Coordinate cells differ from the declared"),
    "previous_results row removed": (_remove_previous_result, "labels", "names no previous observation"),
    "previous_results row duplicated": (_duplicate_previous_result, "labels",
                                        "Invalid or repeated observation_id in previous_results"),
}


@pytest.mark.parametrize("tamper", sorted(_TAMPERS))
def test_auditor_rejects_previous_tampering(copy, tmp_path, monkeypatch, poppler, tamper):
    edit, check, message = _TAMPERS[tamper]
    root = copy()
    edit(root, tmp_path, monkeypatch)
    receipt = _audit(root)
    assert not receipt["passed"]
    assert any(failure["check"] == check and message in failure["message"] for failure in receipt["failures"]), (
        _failures(receipt))
    if check in ("pdf_cells",):  # the previous cell or its heading, nothing else
        assert {failure.get("field") for failure in receipt["failures"]} == {"previous_value"}, _failures(receipt)
    if tamper == "wrong date in the title":
        assert {failure["expected"] for failure in receipt["failures"]} == {"Previous (01/02/2030)"}


def _point_at_another_code(data):
    rows = data["results"]
    rows[3]["previous_observation_id"], rows[4]["previous_observation_id"] = (
        rows[4]["previous_observation_id"], rows[3]["previous_observation_id"])


def _reuse_previous_id(data):
    data["results"][3]["previous_observation_id"] = data["results"][4]["previous_observation_id"]


def _orphan_previous_observation(data):
    extra = dict(data["previous_results"][3])
    extra["observation_id"] = "00000000-0000-5000-8000-000000000000"
    data["previous_results"].append(extra)


_IDENTITY_TAMPERS = {
    "previous ID points at another code": ("ground_truth", _point_at_another_code,
                                           "names a previous observation of another code"),
    "previous ID reused": ("ground_truth", _reuse_previous_id, "is named by more than one printed row"),
    "orphan previous observation": ("normalized_ground_truth", _orphan_previous_observation,
                                    "is not named by any printed row"),
}


@pytest.mark.parametrize("tamper", sorted(_IDENTITY_TAMPERS))
def test_auditor_rejects_previous_identity_tampering(copy, poppler, tamper):
    directory, change, message = _IDENTITY_TAMPERS[tamper]
    root = copy("es-MX")
    _edit(root, f"{directory}/RPT_000002.json", change)
    receipt = _audit(root)
    assert not receipt["passed"]
    ((report, check, observed),) = _by_report(receipt)
    assert (report, check) == ("RPT_000002", "labels") and message in observed, _failures(receipt)


def _move_cell_boundary(data):  # the row is still partitioned, in order, but not by the registered widths
    cells = data["pages"][0]["rows"][3]["cells"]
    cells["value"][2] += 1.0
    cells["previous_value"][0] += 1.0


def _extra_normalized_list(data):
    data["earlier_results"] = []


def _drop_previous_literal(data):
    del data["results"][3]["previous_value"]


def _drop_previous_specimen(data):
    del data["previous_results"][3]["specimen_id"]


_STRUCTURE_TAMPERS = {
    "column widths": ("coordinates", _move_cell_boundary, "geometry",
                      "Coordinate cells differ from the registered cumulative-table column widths"),
    "normalized holds another list": (
        "normalized_ground_truth", _extra_normalized_list, "labels",
        "Coherent-previous normalized labels must hold exactly results and previous_results"),
    "visible row lacks its previous literal": ("ground_truth", _drop_previous_literal, "labels",
                                               "Visible row lacks its previous value or identity"),
    "previous observation lacks its specimen": ("normalized_ground_truth", _drop_previous_specimen, "labels",
                                                "Missing v3 code, specimen or observation time in previous_results"),
}


@pytest.mark.parametrize("tamper", sorted(_STRUCTURE_TAMPERS))
def test_auditor_rejects_previous_structure_tampering(copy, poppler, tamper):
    directory, change, check, message = _STRUCTURE_TAMPERS[tamper]
    root = copy("es-ES")
    _edit(root, f"{directory}/RPT_000001.json", change)
    receipt = _audit(root)
    ((report, observed_check, observed),) = _by_report(receipt)
    assert (report, observed_check) == ("RPT_000001", check) and observed.startswith(message), _failures(receipt)


def test_extended_layout_resource_is_read_and_validated(tmp_path, monkeypatch):
    import scripts.audit_evaluation_artifacts as auditor

    layout = auditor._named_layout("es-MX")
    assert (layout.layout_id, layout.layout_revision, layout.fields, layout.previous_label) == (
        "cumulative-table-standard", 1, COLUMNS, "Previo")
    assert layout.widths == (0.27, 0.12, 0.20, 0.11, 0.21, 0.09)
    original = _read(auditor._EXTENDED_LAYOUTS)
    broken = {
        "repeated field": lambda d: d["families"]["cumulative-table"]["columns"][1].update(field="test_name"),
        "unknown field": lambda d: d["families"]["cumulative-table"]["columns"][1].update(field="method_2"),
        "no previous column": lambda d: d["families"]["cumulative-table"]["columns"].pop(2),
        "widths above one": lambda d: d["families"]["cumulative-table"]["columns"][0].update(width_pct=0.5),
        "missing label": lambda d: d["families"]["cumulative-table"]["previous_labels"].pop("es-MX"),
        "schema version": lambda d: d.update(schema_version=2),
    }
    for name, change in broken.items():
        data = json.loads(json.dumps(original))
        change(data)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(auditor, "_EXTENDED_LAYOUTS", path)
        with pytest.raises(ValueError, match="Invalid extended layout resource"):
            auditor._named_layout("es-MX")


def test_auditor_reads_the_columns_from_the_resource_not_the_registry(tmp_path, monkeypatch, poppler):
    # A registry defect shared by the producer and report_profiles, which the auditor may import: the family read
    # from the unchanged resource loses its flag column. Only the auditor's own reading of the file can see it.
    from scripts.lib import report_profiles

    families, columns, labels, digest = report_profiles._extended_registry()
    narrowed = replace(families["cumulative-table"], columns=families["cumulative-table"].columns[:-1])
    monkeypatch.setattr(report_profiles, "_extended_registry", lambda: (
        {**families, "cumulative-table": narrowed}, {**columns, "cumulative-table": columns["cumulative-table"][:-1]},
        labels, digest))
    root = _generate(tmp_path / "run", count=1)
    assert _manifest(root)[0]["column_count"] == 5
    assert _read(root / "metadata.json")["extended_layouts_sha256"] == sha256(
        (REPO / "scripts/lib/resources/report_layouts_extended.json").read_bytes()).hexdigest()
    receipt = _audit(root, count=1)
    # A manifest-stage refusal leaves the report's files unread, so run-level "unmatched entries" findings follow.
    assert [(failure["check"], failure["message"]) for failure in receipt["failures"] if "report_id" in failure] == [
        ("manifest", "Manifest presentation differs from the trusted report profile and layout")], _failures(receipt)


def _day16(tmp_path, count=1):
    import generate_complete_synthetic as generator

    root = tmp_path / "day16"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--seed", "42", "--case-namespace", NAMESPACE,
                           "--workers", "1", "--scenario", "coherent-routine-v1", "--report-profile", "en-US",
                           "--count", str(count), "--output", str(root)]) == 0
    return root


# Recorded once from the 7e1269a auditor (`git archive 7e1269a` into the scratchpad, its own
# scripts/audit_evaluation_artifacts.py, no PDF oracle) on exactly these edits of a coherent-routine-v1 run (en-US,
# 3 reports, seed 42, namespace d16b-audit). RPT_000002 holds visits 0 and 1; the old auditor parses and checks one
# visit at a time, so visit 0 is counted, or fails its own hard rule, before the later visit's parse error.
_DAY16_OBSERVED = {"reports": 3, "pages": 2, "pdfs": 2, "pdf_pages": 2, "jpeg_images": 0, "visible_labels": 3,
                   "normalized_labels": 3, "visible_rows": 104, "normalized_rows": 104, "coordinate_files": 2,
                   "coordinate_pages": 2, "coordinate_rows": 52, "cells": 260, "pdf_cells_checked": 0, "cases": 3,
                   "unique_observations": 104, "pdf_profile_fields_checked": 0}
_DAY16_CHECKS = {"manifest": {"status": "fail"}, "labels": {"status": "fail"},
                 "media": {"status": "unavailable", "reason": "audit_incomplete"},
                 "geometry": {"status": "unavailable", "reason": "audit_incomplete"},
                 "pdf_cells": {"status": "unavailable", "reason": "not_requested"},
                 "registration": {"status": "unavailable", "reason": "no_supported_view_registration"}}


@pytest.mark.parametrize("break_visit_0, visits_checked, message", (
    (False, 3, "Unknown observation status: 'bogus-status'"),
    (True, 2, "D3 hard rule derived_formula fails for 785-6"),
), ids=("later visit fails to parse", "visit 0 breaks a rule and the later visit fails to parse"))
def test_day16_receipt_keeps_the_per_visit_parse_order(tmp_path, break_visit_0, visits_checked, message):
    root = _day16(tmp_path, count=3)
    normalized = _read(root / "normalized_ground_truth/RPT_000002.json")
    first, later = sorted({row["effective_at"] for row in normalized["results"]})
    next(row for row in normalized["results"] if row["effective_at"] == later)["status"] = "bogus-status"
    if break_visit_0:  # MCH off its inputs at visit 0, printed consistently: only the hard rule can see it
        mch = next(row for row in normalized["results"] if row["effective_at"] == first and row["loinc"] == "785-6")
        mch["result"]["decimal"] = str(Decimal(mch["result"]["decimal"]) + Decimal("2.0"))
        _edit(root, "ground_truth/RPT_000002.json", lambda data: next(
            row for row in data["results"] if row["observation_id"] == mch["observation_id"]).update(
            value=mch["result"]["decimal"]))
    _rewrite(root, "normalized_ground_truth/RPT_000002.json", normalized)
    receipt = audit_dataset(root, expected_count=3)
    assert receipt["observed"] == {**_DAY16_OBSERVED, "d3_visits_checked": visits_checked}
    assert receipt["checks"] == _DAY16_CHECKS
    assert receipt["failures"] == [
        {"check": "labels", "message": message, "report_id": "RPT_000002"},
        {"check": "manifest", "message": "Coverage report differs from the rows and pages counted in the dataset"}]


@pytest.mark.parametrize("tamper", ("extended digest changed", "extended digest removed", "policy digest changed",
                                    "coverage counts a previous row", "column count", "previous run claims sectioned",
                                    "Day 16 run binds the extended resource", "Day 16 run claims cumulative"))
def test_auditor_rejects_metadata_and_coverage_tampering(copy, tmp_path, poppler, tamper):
    root = _day16(tmp_path) if tamper.startswith("Day 16") else copy()
    meta = _read(root / "metadata.json")
    if tamper == "extended digest changed":
        meta["extended_layouts_sha256"] = "0" * 64
    elif tamper == "extended digest removed":
        meta.pop("extended_layouts_sha256")
    elif tamper == "policy digest changed":
        meta["panel_policy_sha256"] = "0" * 64
    elif tamper == "previous run claims sectioned":
        meta.update(template_family_id="sectioned-table", layout_id="sectioned-table-standard")
    elif tamper == "Day 16 run binds the extended resource":
        meta["extended_layouts_sha256"] = sha256((REPO / "scripts/lib/resources/report_layouts_extended.json")
                                                 .read_bytes()).hexdigest()
    elif tamper == "Day 16 run claims cumulative":
        meta.update(template_family_id="cumulative-table", layout_id="cumulative-table-standard")
    (root / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if tamper == "coverage counts a previous row":
        coverage = _read(root / "coverage_report.json")
        coverage["loinc_counts"]["2345-7"] += 1
        (root / "coverage_report.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    if tamper == "column count":
        records = _manifest(root)
        records[0]["column_count"] = 5
        (root / "reports.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                            encoding="utf-8")
    receipt = _audit(root, 1 if tamper.startswith("Day 16") else 6)
    expected = {"extended digest changed": "extended_layouts_sha256 differs from the trusted resource",
                "extended digest removed": "extended_layouts_sha256 differs from the trusted resource",
                "policy digest changed": "panel_policy_sha256 differs from the trusted resource",
                "coverage counts a previous row": "Coverage report differs",
                "column count": "Manifest presentation differs",
                "previous run claims sectioned": "coherent-previous-v1 requires the cumulative-table layout",
                "Day 16 run binds the extended resource": "Only coherent-previous-v1 binds the extended layout",
                "Day 16 run claims cumulative": "The cumulative-table family requires coherent-previous-v1"}[tamper]
    assert not receipt["passed"] and expected in _failures(receipt), _failures(receipt)


# --- Producer-patched runs: a defect shared by the producer and any checker that imports it -------------------------

def _patch_visits(monkeypatch, edit):
    """Inject a producer defect into the case draw: edit(index, current, previous) -> (current, previous)."""
    from scripts.lib import coherent_previous_v3 as module

    original = module.case_report

    def case_report(namespace, seed, index):
        case, case_id, episode_id, current, previous = original(namespace, seed, index)
        current, previous = edit(index, list(current), list(previous))
        return case, case_id, episode_id, tuple(current), tuple(previous)

    monkeypatch.setattr(module, "case_report", case_report)
    return module


def _absent(observation, reason):
    return replace(observation, result=Absent(reason, DAR), status="cancelled")


def _swap_the_visits(monkeypatch):
    module = _patch_visits(monkeypatch, lambda index, current, previous: (previous, current))
    original = module.visible_rows

    def visible_rows(current, previous, profile):  # the producer's own guard refuses a later "previous" visit
        rows = original(previous, current, profile)
        for row in rows:
            row["value"], row["previous_value"] = row["previous_value"], row["value"]
            row["observation_id"], row["previous_observation_id"] = (row["previous_observation_id"],
                                                                     row["observation_id"])
        return rows

    monkeypatch.setattr(module, "visible_rows", visible_rows)


def _move_the_glucose_absence(monkeypatch):
    from scripts.lib import coherent_previous_v3 as module

    monkeypatch.setattr(module, "ABSENCE_SCHEDULE", {4: (1, ("789-8",)), 5: (1, ("2345-7",))})


def _previous_from_another_case(monkeypatch):  # only the previous rows are wrong: visit 0 of the next case
    from scripts.lib import coherent_previous_v3 as module

    original = module.case_report
    monkeypatch.setattr(module, "case_report", lambda namespace, seed, index: (
        *original(namespace, seed, index)[:4], original(namespace, seed, index + 1)[4]))


def _unscheduled_previous_absence(monkeypatch):  # glucose not performed at visit 0 of report 0, off the schedule
    _patch_visits(monkeypatch, lambda index, current, previous: (current, [
        _absent(o, "not-performed") if index == 0 and o.loinc == "2345-7" else o for o in previous]))


@pytest.mark.parametrize("defect, report, message", (
    (_swap_the_visits, "RPT_000000", "Coherent-previous current rows do not follow visit 1 of the schedule"),
    (_move_the_glucose_absence, "RPT_000005",
     "Coherent-previous absences do not follow the absence schedule: 2345-7 on visit 1"),
    (_previous_from_another_case, "RPT_000000",
     "Coherent-previous previous observation or specimen identity differs from visit 0: "),
    (_unscheduled_previous_absence, "RPT_000000",
     "Coherent-previous absences do not follow the absence schedule: 2345-7 on visit 0"),
), ids=("visits swapped", "glucose absence moved to visit 1", "previous visit of another case",
        "unscheduled previous absence"))
def test_auditor_rederives_previous_identities_and_schedule(tmp_path, monkeypatch, poppler, defect, report, message):
    defect(monkeypatch)
    receipt = _audit(_generate(tmp_path / "run"))
    assert not receipt["passed"]
    failures = {report_id: (check, observed) for report_id, check, observed in _by_report(receipt)}
    assert failures[report][0] == "labels" and failures[report][1].startswith(message), _failures(receipt)
    assert {check for check, _ in failures.values()} == {"labels"}


def _shift_previous_mch(index, current, previous):
    return current, [replace(o, result=Quantity(o.result.decimal + Decimal("2.0"), o.result.ucum))
                     if index == 0 and o.loinc == "785-6" else o for o in previous]


def _unjustified_previous_absence(index, current, previous):
    return current, [_absent(o, "unknown") if index == 5 and o.loinc == "2345-7" else o for o in previous]


@pytest.mark.parametrize("edit, report, message", (
    (_shift_previous_mch, "RPT_000000", "D3 hard rule derived_formula fails for 785-6 on visit 0"),
    (_unjustified_previous_absence, "RPT_000005", "D3 hard rule unjustified_absence fails for 2345-7 on visit 0"),
), ids=("previous MCH off its inputs", "previous glucose absence with reason unknown"))
def test_auditor_reruns_hard_rules_and_absence_on_the_previous_visit(tmp_path, monkeypatch, poppler, edit, report,
                                                                     message):
    _patch_visits(monkeypatch, edit)
    receipt = _audit(_generate(tmp_path / "run"))
    failures = {report_id: (check, observed) for report_id, check, observed in _by_report(receipt)}
    assert not receipt["passed"] and failures == {report: ("labels", message)}, _failures(receipt)


def _swap_titles(columns):
    by_field = {column["field"]: column for column in columns}
    by_field["unit"]["title"], by_field["previous_value"]["title"] = (by_field["previous_value"]["title"],
                                                                      by_field["unit"]["title"])
    return columns


def _swap_columns(columns):
    order = [column["field"] for column in columns]
    unit, previous = order.index("unit"), order.index("previous_value")
    columns[unit], columns[previous] = columns[previous], columns[unit]
    return columns


@pytest.mark.parametrize("change, check, fields, message", (
    (_swap_titles, "pdf_cells", {"unit", "previous_value"},
     "Printed text or position differs from the trusted report profile"),
    (_swap_columns, "geometry", {None}, "Coordinate cells differ from the registered cumulative-table column order"),
    ("dated with the current visit", "pdf_cells", {"previous_value"},
     "Printed text or position differs from the trusted report profile"),
), ids=("titles printed unit then previous", "columns printed unit then previous", "title dated with visit 1"))
def test_auditor_checks_dated_title_and_column_order(tmp_path, monkeypatch, poppler, change, check, fields, message):
    from scripts.lib import coherent_previous_v3 as module
    from scripts.lib import pdf_dataset_v3

    if change == "dated with the current visit":
        monkeypatch.setattr(module, "previous_date", lambda previous: "2030-01-30")
    else:
        original = pdf_dataset_v3.family_template_columns
        monkeypatch.setattr(pdf_dataset_v3, "family_template_columns",
                            lambda family, profile, *, previous_date: change(
                                original(family, profile, previous_date=previous_date)))
    receipt = _audit(_generate(tmp_path / "run", count=1), count=1)
    assert not receipt["passed"]
    assert {failure["check"] for failure in receipt["failures"]} == {check}, _failures(receipt)
    assert {failure.get("field") for failure in receipt["failures"]} == fields, _failures(receipt)
    assert all(failure["message"] == message for failure in receipt["failures"]), _failures(receipt)
    if change == "dated with the current visit":
        (failure,) = receipt["failures"]
        assert failure["expected"] == "Previous (01/02/2030)" and "Previous (01/30/2030)" in failure["observed_lines"]


# --- Decision 12 and Review Focus 1 ---------------------------------------------------------------------------------

def _titles(profile_id):
    from scripts.lib.report_profiles import get_report_profile

    profile = get_report_profile(profile_id)
    label = {"es-ES": "Anterior", "es-MX": "Previo", "en-US": "Previous"}[profile_id]
    standard = dict(zip(("test_name", "value", "unit", "reference_range", "flag"), profile.column_titles, strict=True))
    return [standard.get(field) or f"{label} ({profile.format_date('2030-01-02')})" for field in COLUMNS]


@pytest.mark.parametrize("profile", ("es-MX", "en-US"))
def test_continuation_page_repeats_titles_and_validates(tmp_path, monkeypatch, poppler, profile):
    # Decision 12: both Letter profiles on a shorter page, so every report continues onto a second page.
    import scripts.audit_evaluation_artifacts as auditor
    from scripts.lib import report_profiles

    report_profiles._registry.cache_clear()
    monkeypatch.setitem(report_profiles._PAPER_POINTS, "Letter", (612, 560))
    try:
        root = _generate(tmp_path / "short", profile, count=2)
        assert all(record["pages"] == 2 for record in _manifest(root))
        assert _read(root / "metadata.json")["paper_points"] == [612, 560]
        checked = []
        original = auditor._profile_pdf_assert

        def spy(state, record, number, field, expected, observed, matches):
            checked.append((record["report_id"], number, field, expected, matches))
            return original(state, record, number, field, expected, observed, matches)

        monkeypatch.setattr(auditor, "_profile_pdf_assert", spy)
        receipt = _audit(root, count=2)
        assert receipt["passed"], _failures(receipt)
    finally:
        monkeypatch.undo()
        report_profiles._registry.cache_clear()
    titles = _titles(profile)
    assert titles[2] == {"es-MX": "Previo (02/01/2030)", "en-US": "Previous (01/02/2030)"}[profile]
    for report in ("RPT_000000", "RPT_000001"):
        for page in (1, 2):
            observed = [(field, expected, matches) for report_id, number, field, expected, matches in checked
                        if (report_id, number) == (report, page) and field in COLUMNS]
            assert observed == [(field, title, True) for field, title in zip(COLUMNS, titles)], (report, page)


def _edited_glossary(tmp_path, monkeypatch, profile, literal):
    """Point the producer and the auditor at one edited copy of the trusted resources, so both read the same
    glossary and the metadata digest binds it. Only the not-performed literal of `profile` changes."""
    import scripts.audit_evaluation_artifacts as auditor
    from scripts.lib import coherent_reports_v3 as coherent

    resources = tmp_path / "resources"
    resources.mkdir()
    for name in ("routine_panel_models.json", "routine_panel_calibration.json", "report_layouts_extended.json"):
        shutil.copyfile(auditor._COHERENT_RESOURCES / name, resources / name)
    glossary = _read(coherent.GLOSSARY_PATH)
    glossary["profiles"][profile]["absent_literals"]["not-performed"] = literal
    path = resources / "coherent_report_glossary.json"
    path.write_text(json.dumps(glossary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    coherent.load_glossary.cache_clear()
    monkeypatch.setattr(coherent, "GLOSSARY_PATH", path)
    monkeypatch.setattr(auditor, "_COHERENT_RESOURCES", resources)
    monkeypatch.setattr(auditor, "_COHERENT_GLOSSARY", path)
    monkeypatch.setattr(auditor, "_EXTENDED_LAYOUTS", resources / "report_layouts_extended.json")


@pytest.mark.parametrize("profile, error, long", (
    ("en-US", "Calculation error", "Not performed at this collection"),
    ("es-ES", "Error de cálculo", "No realizado en esta extracción"),
))
def test_longest_absent_literal_wraps_in_previous_cell(tmp_path, monkeypatch, poppler, profile, error, long):
    """Review Focus 1, as corrected by the controller.

    1. The brief's setup, the previous glucose of report 5 recorded as Absent("error"), must be rejected: glucose is
       measured, so D3 justifies only "not performed". At the registered widths its literal also fits one line
       (no glossary absent literal wraps in the 0.20 column: the widest is 68.5 pt of 93.1 pt on A4, 96.4 on Letter).
    2. A genuine wrap with a justified absence: the not-performed literal is lengthened in one glossary copy that
       the producer and the auditor both read. Report 5's previous glucose then wraps, and the audit passes.
    """
    from scripts.lib import coherent_reports_v3 as coherent

    def glucose(root):
        label = next(row for row in _read(root / "ground_truth/RPT_000005.json")["results"] if row["loinc"] == "2345-7")
        rows = [row for page in _read(root / "coordinates/RPT_000005.json")["pages"] for row in page["rows"]]
        box = next(row for row in rows if row["loinc"] == "2345-7")["bbox"]
        return label, box[3] - box[1]

    _patch_visits(monkeypatch, lambda index, current, previous: (current, [
        _absent(o, "error") if index == 5 and o.loinc == "2345-7" else o for o in previous]))
    root = _generate(tmp_path / "error", profile)
    label, height = glucose(root)
    assert label["previous_value"] == error and label["value"][0].isdigit() and height < 15  # one 14.4 pt line
    assert _by_report(_audit(root)) == [
        ("RPT_000005", "labels", "D3 hard rule unjustified_absence fails for 2345-7 on visit 0")]
    monkeypatch.undo()

    try:
        _edited_glossary(tmp_path, monkeypatch, profile, long)
        root = _generate(tmp_path / "long", profile)
        label, height = glucose(root)
        assert label["previous_value"] == long and height > 15  # the previous cell wraps onto a second line
        receipt = _audit(root)
        assert receipt["passed"], _failures(receipt)
        assert receipt["observed"]["previous_cells_checked"] == 156 and receipt["pdf_cell_mismatches"] == 0
    finally:
        monkeypatch.undo()
        coherent.load_glossary.cache_clear()
    # The same dataset against the real glossary: its digest no longer binds, so the run is refused.
    assert "coherent_glossary_sha256 differs from the trusted resource" in _failures(_audit(root))
