"""E2 grouping, holdout and audited PDF admission regressions."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import generate_complete_synthetic as generator
import scripts.build_evaluation_splits as planner
from scripts.audit_evaluation_artifacts import audit_dataset
from scripts.build_evaluation_splits import main, plan_dataset
from scripts.lib.evaluation_source import PdfSplitSource
from scripts.lib.evaluation_splits import SplitRecord, SplitRow, build_splits, content_sha256


def policy(*holdouts, train=80, val=10, test=10):
    return {"schema_version": 1, "fractions": {"train": train, "val": val, "test": test},
            "min_groups": {"train": int(train > 0), "val": int(val > 0), "test": int(test > 0)},
            "min_primary_groups": 1, "holdouts": list(holdouts)}


def record(name, *, namespace="a", alias="Glucosa", episode=None, **fields):
    rows = (SplitRow("obs-" + name, "specimen-" + name, "2345-7", alias, "mg/dL", "90"),)
    return SplitRecord(namespace, name, "case-" + name, episode or "episode-" + name,
                       fields.pop("rows", rows), fields.pop("visible_target_sha256", tag("visible" + name)),
                       fields.pop("normalized_target_sha256", tag("normalized" + name)), 1, **fields)


def tag(value):
    return sha256(value.encode()).hexdigest()


def build(records, settings=None, seed=173):
    return build_splits(records, split_policy=settings or policy(), seed=seed)


def index(result):
    return {row["report_id"]: row for row in result.assignments}


def test_connected_episode_observation_source_and_view_do_not_cross():
    a = record("a", episode="linked", source_document_id="doc")
    b = record("b", episode="linked", raster_sha256=(tag("linked raster"),))
    c = record("c", raster_sha256=(tag("linked raster"),))
    d = record("d", rows=a.rows)
    e = record("e", source_document_id="doc", pair_id="pair")
    f = record("f", pair_id="pair")
    g = record("g")
    h = record("h")
    result = build([a, b, c, d, e, f, g, h])
    assert result.receipt["eligible"] is True
    assignments = index(result)
    assert len({assignments[item]["group_id"] for item in "abcdef"}) == 1
    assert len({assignments[item]["group_id"] for item in "agh"}) == 3
    assert not any(result.receipt["hard_crossings"].values())


def test_policy_is_independent_of_manifest_order():
    records = [record(str(number)) for number in range(25)]
    assert build(records) == build(reversed(records))
    assert build(records).assignments != build(records, seed=42).assignments


def test_exact_target_shared_across_namespaces_groups_only_same_kind():
    a = record("a", visible_target_sha256=tag("same"))
    b = record("b", namespace="b", visible_target_sha256=tag("same"))
    c = record("c", normalized_target_sha256=tag("same"))
    d = replace(a, source_scope="unrelated")
    result = build([a, b, c, d, record("f"), record("g")])
    groups = {(r["source_scope"], r["report_id"]): r["group_id"] for r in result.assignments}
    assert groups["a", "a"] == groups["b", "b"]
    assert groups["a", "a"] != groups["a", "c"]
    # Removing the shared targets leaves two namespaces' local IDs independent.
    d = replace(d, visible_target_sha256=tag("different"), normalized_target_sha256=tag("also different"))
    result = build([a, d, record("f"), record("g")])
    assert len({r["group_id"] for r in result.assignments}) == 4


def test_holdout_alias_locale_and_layout_crossing_is_reported():
    a = record("a", alias="Ácido fólico", template_family_id="held", report_profile="es-ES")
    b = record("b", alias="acido-folico", template_family_id="base", report_profile="en-US")
    c = record("c", alias="Other 1", template_family_id="base", report_profile="es-ES")
    d = record("d", alias="Other 2", template_family_id="base", report_profile="en-US")
    e = record("e", alias="Other 3", template_family_id="base", report_profile="en-US")
    rules = policy({"split": "test", "by": "alias", "values": ["ÁCIDO  FÓLICO"]},
                   {"split": "test", "by": "family", "values": ["held"]},
                   {"split": "test", "by": "profile", "values": ["es-ES"]})
    rules["joint_holdout"] = True
    result = build([a, b, c, d, e], rules)
    assert result.receipt["eligible"] is True
    assert index(result)["a"]["split"] == index(result)["c"]["split"] == "test"
    assert index(result)["b"]["split"] == "quarantine"
    assert result.receipt["holdouts"]["test:alias:ácido fólico"]["primary_reports"] == 1


def test_conflicting_reservations_quarantine_component():
    a = record("a", episode="shared", alias="Held A")
    b = record("b", episode="shared", alias="Held B")
    rules = policy({"split": "test", "by": "alias", "values": ["Held A", "Other test"]},
                   {"split": "val", "by": "alias", "values": ["Held B", "Other val"]})
    c, d, e = record("c", alias="Other test"), record("d", alias="Other val"), record("e")
    result = build([a, b, c, d, e], rules)
    quarantined = result.receipt["quarantined"]
    assert {row["report_id"] for row in quarantined} == {"a", "b"}
    assert {row["reason"] for row in quarantined} == {"conflicting_holdouts"}
    assert not result.assignments
    assert any(item["reason"] == "undercovered_holdout" for item in result.receipt["diagnostics"])


def test_tiny_or_single_component_reports_unsatisfiable_coverage():
    records = [record(str(number), episode="same") for number in range(4)]
    result = build(records)
    assert result.receipt["eligible"] is False
    assert result.receipt["components"] == 1
    assert any(item["reason"] == "insufficient_components" for item in result.receipt["diagnostics"])


def test_large_component_keeps_small_partitions_nonempty():
    records = [record(str(number), episode="largest" if number < 95 else None)
               for number in range(100)]
    result = build(records)
    assert result.receipt["eligible"] is True
    assert result.receipt["largest_component_reports"] == 95
    assert all(result.receipt["partitions"][split]["reports"] for split in ("train", "val", "test"))
    assert result.receipt["partitions"]["train"]["reports"] >= 95


def test_opt_in_allocator_rebalances_after_a_large_holdout():
    records = [record(f"r{number}", alias="Held" if number < 40 else "Ordinary") for number in range(100)]
    settings = policy({"split": "test", "by": "alias", "values": ["Held"]})
    original = build(records, settings)
    revised = build(records, {**settings, "allocation": "largest-component-first-v2"})

    def report_counts(result):
        return {split: result.receipt["partitions"][split]["reports"] for split in ("train", "val", "test")}

    assert report_counts(original) == {"train": 59, "val": 1, "test": 40}
    assert report_counts(revised) == {"train": 53, "val": 7, "test": 40}
    assert revised.receipt["allocation"] == "largest-component-first-v2"
    assignments = index(revised)
    assert all(assignments[item.report_id]["split"] == "test" for item in records[:40])
    assert revised == build(reversed(records), {**settings, "allocation": "largest-component-first-v2"})


def test_opt_in_allocator_rechecks_each_holdout_against_its_adjusted_share():
    aliases = ["Held test"] * 50 + ["Held val"] * 9 + ["Ordinary"] * 41
    records = [record(f"r{number}", alias=alias) for number, alias in enumerate(aliases)]
    settings = policy({"split": "test", "by": "alias", "values": ["Held test"]},
                      {"split": "val", "by": "alias", "values": ["Held val"]})
    result = build(records, {**settings, "allocation": "largest-component-first-v2"})
    assert result.receipt["eligible"]
    assert [result.receipt["partitions"][split]["reports"] for split in ("train", "val", "test")] == [41, 9, 50]
    assert not any(result.receipt["holdout_crossings"].values())


def test_layout_only_holdout_requires_profile_coverage():
    records = [record("a", template_family_id="held"),
               record("b", template_family_id="dev"),
               record("c", template_family_id="dev")]
    result = build(records, policy({"split": "test", "by": "family", "values": ["held"]}))
    assert not result.assignments
    assert {"by": "profile", "reason": "unavailable_holdout_metadata"} in result.receipt["diagnostics"]


@pytest.fixture(scope="module")
def audited_v3(tmp_path_factory):
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("The independent PDF audit requires Poppler")
    root = tmp_path_factory.mktemp("e2") / "run"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--count", "54", "--workers", "1",
                           "--seed", "42", "--case-namespace", "example-cohort",
                           "--include-correction", "--output", str(root)]) == 0
    receipt = audit_dataset(root, expected_count=55, pdf_oracle="poppler")
    assert receipt["passed"]
    return root, receipt


def run_planner(root, audit, tmp_path, settings=None):
    audit_path = tmp_path / "audit.json"
    config = tmp_path / "policy.json"
    output = tmp_path / "out"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    config.write_text(json.dumps(settings or policy()), encoding="utf-8")
    code = main(["--dataset", str(root), "--policy", str(config), "--audit-receipt", str(audit_path),
                 "--output", str(output), "--seed", "173"])
    return code, output


def test_cli_keeps_corrected_issue_in_its_original_component(audited_v3, tmp_path):
    root, audit = audited_v3
    code, out = run_planner(root, audit, tmp_path)
    assert code == 0
    result = json.loads((out / "evaluation_splits.json").read_bytes())
    rows = {row["report_id"]: row for row in result["assignments"]}
    assert rows["RPT_000000"]["group_id"] == rows["RPT_000000_v2"]["group_id"]
    assert rows["RPT_000000"]["split"] == rows["RPT_000000_v2"]["split"]
    assert rows["RPT_000018"]["group_id"] == rows["RPT_000053"]["group_id"]
    receipt = json.loads((out / "split_receipt.json").read_bytes())
    assert receipt["source"]["reports_sha256"] == audit["source"]["reports_sha256"]
    assert receipt["assignment_sha256"] == tag((out / "evaluation_splits.json").read_text())


def test_direct_cli_invocation_from_another_directory(audited_v3, tmp_path):
    root, audit = audited_v3
    e1, settings, output = (tmp_path / name for name in ("audit.json", "policy.json", "splits"))
    e1.write_text(json.dumps(audit), encoding="utf-8")
    settings.write_text(json.dumps(policy()), encoding="utf-8")
    child = subprocess.run([sys.executable, "-B", str(Path(planner.__file__).resolve()), "--dataset", str(root),
                            "--policy", str(settings), "--output", str(output), "--audit-receipt", str(e1)],
                           cwd=tmp_path, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr
    assert (output / "evaluation_splits.json").is_file()


def test_cli_writes_diagnostic_only_for_a_real_infeasible_alias_holdout(audited_v3, tmp_path):
    root, audit = audited_v3
    settings = policy({"split": "test", "by": "alias", "values": ["Glucosa"]})
    code, out = run_planner(root, audit, tmp_path, settings)
    assert code == 2
    assert {path.name for path in out.iterdir()} == {"split_receipt.json"}
    receipt = json.loads((out / "split_receipt.json").read_bytes())
    assert receipt["holdouts"]["test:alias:glucosa"]["primary_reports"] == 55
    assert receipt["holdouts"]["test:alias:glucosa"]["primary_rows"] == 110


def test_cli_reports_unavailable_profile_metadata(audited_v3, tmp_path):
    root, audit = audited_v3
    code, out = run_planner(root, audit, tmp_path, policy({"split": "test", "by": "profile", "values": ["es-ES"]}))
    assert code == 2
    assert not (out / "evaluation_splits.json").exists()
    receipt = json.loads((out / "split_receipt.json").read_bytes())
    assert {"by": "profile", "reason": "unavailable_holdout_metadata"} in receipt["diagnostics"]


def test_profiled_source_namespaces_presentations_and_keeps_case_identity(audited_v3):
    root, _ = audited_v3
    source = PdfSplitSource.read(root)
    raw = list(source.records())[1]
    legacy = list(source.split_records())[1]
    scope_fields = [source.meta[key] for key in ("case_namespace", "seed", "scenario", "european")]
    assert legacy.source_scope == content_sha256(scope_fields)

    def project(profile, family, layout):
        record = {**raw, "report_profile": profile, "template_family_id": family,
                  "layout_id": layout, "layout_revision": 1}
        return next(replace(source, manifest=json.dumps(record).encode()).split_records())

    mexico = project("es-MX", "sectioned-table", "sectioned-table")
    us = project("en-US", "sectioned-table", "sectioned-table")
    stacked = project("en-US", "stacked-panel", "stacked-panel")
    assert (us.report_profile, us.template_family_id, us.layout_id, us.layout_revision) == (
        "en-US", "sectioned-table", "sectioned-table", "1")
    assert us.source_scope == content_sha256([*scope_fields, "en-US", "sectioned-table", "sectioned-table", 1])
    assert {item.report_id for item in (legacy, mexico, us, stacked)} == {raw["report_id"]}
    assert len({item.key for item in (legacy, mexico, us, stacked)}) == 4
    assert {item.population for item in (legacy, mexico, us, stacked)} == {source.meta["case_namespace"]}
    assert len({item.normalized_target_sha256 for item in (legacy, mexico, us, stacked)}) == 1


@pytest.mark.parametrize(("family", "columns"), [("sectioned-table", 5), ("stacked-panel", 3)])
def test_cli_binds_audited_profile_cells_and_reports_strict_holdout(tmp_path, family, columns):
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("The independent PDF audit requires Poppler")
    count = 8
    root = tmp_path / "run"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--count", str(count), "--workers", "1",
                           "--seed", "42", "--case-namespace", "profile-test", "--report-profile", "en-US",
                           "--template-family", family, "--output", str(root)]) == 0
    audit = audit_dataset(root, expected_count=count, pdf_oracle="poppler")
    assert audit["passed"], audit["failures"]
    observed = audit["observed"]
    assert observed["visible_rows"] == 2 * count
    assert observed["pdf_cells_checked"] == observed["cells"] == columns * observed["visible_rows"]

    code, out = run_planner(root, audit, tmp_path)
    assert code == 0
    receipt = json.loads((out / "split_receipt.json").read_bytes())
    assert {key: receipt["metadata_coverage"][key] for key in (
        "report_profile", "template_family_id", "layout_id")} == dict.fromkeys((
            "report_profile", "template_family_id", "layout_id"), count)
    manifest = next(PdfSplitSource.read(root).records())
    layout_key = json.dumps([manifest["layout_id"], "1"], separators=(",", ":"))
    assert all(partition["profiles"] == {"en-US": partition["reports"]}
               and partition["template_families"] == {family: partition["reports"]}
               and partition["layouts"] == {layout_key: partition["reports"]}
               for split, partition in receipt["partitions"].items() if split != "quarantine")

    holdout = tmp_path / "holdout"
    holdout.mkdir()
    code, out = run_planner(root, audit, holdout, policy({"split": "test", "by": "profile", "values": ["en-US"]}))
    assert code == 2
    assert {path.name for path in out.iterdir()} == {"split_receipt.json"}
    receipt = json.loads((out / "split_receipt.json").read_bytes())
    assert receipt["holdouts"]["test:profile:en-US"]["primary_reports"] == count
    assert all(finding["reason"] != "unavailable_holdout_metadata" for finding in receipt["diagnostics"])

    altered = tmp_path / "altered"
    altered.mkdir()
    inflated_count = observed["cells"] + 1
    bad_count = {**audit, "observed": {**observed, "cells": inflated_count, "pdf_cells_checked": inflated_count}}
    code, out = run_planner(root, bad_count, altered)
    assert code == 2
    assert not out.exists()


def test_cli_cannot_write_inside_managed_artifacts(audited_v3):
    root, _ = audited_v3
    # Exercise the same filesystem object through a case-only alias on macOS.
    directory = root / "PDFS" if (root / "PDFS").exists() else root / "pdfs"
    destination = directory / "splits"
    with pytest.raises(ValueError, match="artifact directory"):
        plan_dataset(root, policy(), destination, seed=173)
    assert not destination.exists()


@pytest.mark.parametrize(("field", "value"), [
    ("observed", []), ("failures", [{"check": "pdf_cells"}]), ("checks", {"manifest": "pass"}),
])
def test_cli_rejects_inconsistent_audit_receipt(audited_v3, tmp_path, field, value):
    root, audit = audited_v3
    code, out = run_planner(root, {**audit, field: value}, tmp_path)
    assert code == 2
    assert not out.exists()


@pytest.mark.parametrize("artifact", ("metadata.json", "reports.jsonl", "pdfs/RPT_000000.pdf"))
def test_cli_rejects_stale_audit_after_source_changes(audited_v3, tmp_path, artifact):
    source, audit = audited_v3
    copied = tmp_path / "run"
    shutil.copytree(source, copied)
    path = copied / artifact
    path.write_bytes(path.read_bytes() + b"\n")
    code, out = run_planner(copied, audit, tmp_path)
    assert code == 2
    assert not out.exists()


def test_cli_native_validation_rejects_rehashed_semantic_label(audited_v3, tmp_path):
    source, _ = audited_v3
    root = tmp_path / "run"
    shutil.copytree(source, root)
    manifest = root / "reports.jsonl"
    records = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    record = records[1]
    relative = record["normalized_ground_truth"]
    label = json.loads((root / relative).read_bytes())
    label["results"][0]["result"]["decimal"] = "999.99"
    changed = json.dumps(label).encode("utf-8")
    (root / relative).write_bytes(changed)
    record["sha256"][relative] = sha256(changed).hexdigest()
    manifest.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in records))
    audit = audit_dataset(root, expected_count=55, pdf_oracle="poppler")
    assert audit["passed"]
    code, out = run_planner(root, audit, tmp_path)
    assert code == 2
    assert not out.exists()


def test_cli_aborts_staged_output_when_a_pdf_changes_during_planning(audited_v3, tmp_path, monkeypatch):
    source, audit = audited_v3
    root = tmp_path / "run"
    shutil.copytree(source, root)

    def plan_and_change(*args, **kwargs):
        result = build_splits(*args, **kwargs)
        pdf = root / "pdfs" / "RPT_000000.pdf"
        pdf.write_bytes(pdf.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(planner, "build_splits", plan_and_change)
    code, out = run_planner(root, audit, tmp_path)
    assert code == 2
    assert not out.exists()
