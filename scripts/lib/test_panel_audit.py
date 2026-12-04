"""Day 14: the independent aggregate audit of coherent panel cohorts."""

import ast
from decimal import Decimal
import json
import math
from pathlib import Path

import pytest


def test_audit_does_not_import_the_sampler():
    tree = ast.parse(Path("scripts/lib/panel_audit.py").read_text())
    names = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any("panel_simulation" in name or "panel_calibration" in name for name in names)


# -- statistics against hand or table values -----------------------------------------------------------

def test_quantile_rank_and_exact_order_statistic_interval():
    from scripts.lib.panel_audit import quantile_ci_ranks, quantile_rank

    assert quantile_rank(100, 0.025) == 3 and quantile_rank(100, 0.975) == 98 and quantile_rank(1, 0.025) == 1
    assert quantile_ci_ranks(100, 0.5) == (40, 61)  # the classic order statistics for a median with n = 100
    low, high = quantile_ci_ranks(10000, 0.025)
    assert low < quantile_rank(10000, 0.025) < high and 200 < low and high < 300


def test_wilson_and_fisher_intervals():
    from scripts.lib.panel_audit import fisher_ci, wilson

    low, high = wilson(5, 100)
    assert (round(low, 4), round(high, 4)) == (0.0215, 0.1118)
    assert wilson(0, 50)[0] == 0
    low, high = fisher_ci(0.5, 103)
    assert round(low, 3) == 0.339 and round(high, 3) == 0.632


def test_quantile_status_uses_the_predeclared_tolerance_and_labels_known_deviations():
    from scripts.lib.panel_audit import quantile_check

    values = [Decimal(i) / 10 for i in range(1, 1001)]  # 0.1 .. 100.0
    check = quantile_check(values, 0.025, target=Decimal("2.5"), quantum=Decimal("0.1"),
                           width=Decimal("50"), known=False)
    assert check["estimate"] == "2.5" and check["status"] == "pass" and check["robustness"] == "robust"
    check = quantile_check(values, 0.975, target=Decimal("90.0"), quantum=Decimal("0.1"), width=Decimal("50"),
                           known=False)
    assert check["estimate"] == "97.5" and check["status"] == "fail" and check["robustness"] == "robust_fail"
    assert quantile_check(values, 0.975, target=Decimal("90.0"), quantum=Decimal("0.1"), width=Decimal("50"),
                          known=True)["status"] == "known_deviation"
    assert quantile_check(values, 0.025, target=Decimal("2.5"), quantum=Decimal("0.1"), width=Decimal("50"),
                          known=True)["status"] == "known_deviation_not_reproduced"
    assert quantile_check(values[:150], 0.025, target=Decimal("2.5"), quantum=Decimal("0.1"), width=Decimal("50"),
                          known=False)["status"] == "underpowered"


def test_correlation_is_estimated_within_strata_not_pooled():
    from scripts.lib.panel_audit import pearson

    # Two strata with shifted means and no association inside either: pooled r is high, within-stratum r is ~0.
    a = [(x, y) for x, y in zip(range(300), [((i * 7919) % 300) for i in range(300)])]
    b = [(x + 1000, y + 1000) for x, y in a]
    assert pearson(a + b) > 0.9
    assert abs(pearson(a)) < 0.15 and abs(pearson(b)) < 0.15


def test_repeat_variation_estimator_on_constructed_pairs():
    from scripts.lib.panel_audit import repeat_sd

    pairs = [(Decimal("100"), Decimal(str(round(100 * math.exp(0.04 * (1 if i % 2 else -1)), 6)))) for i in range(400)]
    estimate, n, excluded = repeat_sd(pairs + [(Decimal("0.0"), Decimal("1.0"))])
    assert n == 400 and excluded == 1 and abs(estimate - 0.04 / math.sqrt(2)) < 1e-6


# -- the audit on a real small cohort --------------------------------------------------------------------

@pytest.fixture(scope="module")
def small():
    from scripts.lib.panel_models import load_policy
    from scripts.lib.panel_simulation import simulate_cohort

    return load_policy(), simulate_cohort(count=800, seed=5, visits=2, edge_cases=True)


def test_audit_reports_every_predeclared_check_with_its_gate(small):
    from scripts.lib.panel_audit import audit_cohort

    policy, lines = small
    report = audit_cohort(policy, lines)
    assert report["hard"]["gate"] == "pass" and report["hard"]["violations"] == {}
    soft = report["soft"]
    assert set(soft) == {"reference_quantiles", "emergent_quantiles", "reference_redraw_rate", "scenario_redraw_rate",
                         "anion_gap_window", "latent_pairs", "repeat_variation"}
    assert report["external_targets"] == "untested: none licensed in revision 1"
    assert report["population"]["first_visit_reports"] == 800 and report["population"]["edge_cases"] == 7
    # 800 mixture cases give about 90 reference reports per stratum: every stratum is underpowered.
    assert {item["status"] for item in soft["reference_quantiles"]["results"]} == {"underpowered"}
    assert len(soft["reference_quantiles"]["results"]) == 21 * 6 * 2
    # About 280 reference cases per sex have a follow-up, so repeat variation is evaluated, not skipped.
    assert {item["status"] for item in soft["repeat_variation"]["results"]} <= {"pass", "fail"}
    assert report["conformance"]["status"] == "conforming" and report["conformance"]["matches_plan_size"] is False
    assert {"flags", "decision_categories", "glucose_triglyceride", "absences"} <= set(report["diagnostics"])


def test_a_hard_violation_blocks_the_gate(small):
    from scripts.lib.panel_audit import audit_cohort

    policy, lines = small
    broken = json.loads(json.dumps(lines))
    record = next(item for item in broken[0]["observations"] if item["loinc"] == "2951-2")
    record["result"]["decimal"] = "171"
    report = audit_cohort(policy, broken)
    assert report["hard"]["gate"] == "fail" and report["hard"]["violations"] == {"support": 1}


def test_audit_cli_writes_the_report_and_exits_by_the_hard_gate(tmp_path, small):
    from scripts.audit_simulation_model import main

    policy, lines = small
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    (cohort / "observations.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert main(["--cohort", str(cohort), "--output", str(tmp_path / "audit.json")]) == 0
    report = json.loads((tmp_path / "audit.json").read_text())
    assert report["hard"]["gate"] == "pass" and report["policy_sha256"] == policy.sha256
    assert main(["--cohort", str(cohort), "--output", str(tmp_path / "audit.json")]) == 2  # never overwrites


def _audit(policy, lines):
    from scripts.lib.panel_audit import audit_cohort

    return audit_cohort(policy, json.loads(json.dumps(lines)))


def test_edge_cases_must_be_present_with_their_designed_absences(small):
    policy, lines = small
    assert _audit(policy, lines)["conformance"]["edge_cases"]["status"] == "pass"
    without = [line for line in lines if not line["edge_case"]]
    report = _audit(policy, without)
    assert report["hard"]["gate"] == "pass" and report["conformance"]["status"] == "nonconforming"
    assert report["conformance"]["edge_cases"]["status"] == "fail"
    stripped = json.loads(json.dumps(lines))
    edge = next(line for line in stripped if line["edge_case"] == "glucose_not_performed")
    edge["observations"] = [o for o in edge["observations"] if o["loinc"] != "2345-7"]
    edge["causes"] = {}
    report = _audit(policy, stripped)
    assert report["hard"]["gate"] == "pass" and report["conformance"]["edge_cases"]["mismatches"] == [
        "glucose_not_performed"]


def test_a_cohort_of_the_wrong_shape_is_nonconforming_and_empty_strata_stay_visible(small):
    policy, lines = small
    report = _audit(policy, [line for line in lines if line["visit"] == 0])
    assert report["conformance"]["follow_up"]["status"] == "fail" and report["conformance"]["status"] == "nonconforming"
    no_old_men = [line for line in lines if not (line["sex"] == "male" and line["age_years"] >= 60
                                                 and line["scenario"] == "reference_population")]
    report = _audit(policy, no_old_men)
    assert report["conformance"]["strata"]["empty"] == ["male 60-79"]
    empty = [r for r in report["soft"]["reference_quantiles"]["results"] if r["stratum"] == "male 60-79"]
    assert empty and all(r["n"] == 0 and r["status"] == "underpowered" for r in empty)
    report = _audit(policy, [line for line in lines if line["scenario"] != "neutrophilia"])
    assert report["conformance"]["scenarios"]["missing"] == ["neutrophilia"]
    assert {r["scenario"] for r in report["soft"]["scenario_redraw_rate"]["results"]} >= {"neutrophilia"}


def test_redraws_count_set_point_and_visit_reasons_once_per_report(small):
    policy, lines = small
    edited = json.loads(json.dumps(lines))
    for line in edited:
        line["redraw_reasons"] = {}
    reference = [line for line in edited if line["scenario"] == "reference_population" and line["visit"] == 0
                 and not line["edge_case"]]
    reference[0]["redraw_reasons"] = {"setpoint:2571-8": {"support:2571-8": 3}, "2571-8": {"support:2571-8": 1}}
    reference[1]["redraw_reasons"] = {"lipids": {"ldl_hdl_le_total": 2, "support:2093-3": 1}}
    report = _audit(policy, edited)["soft"]["reference_redraw_rate"]
    counts = {item["analyte"]: item["redrawn"] for item in report["results"]}
    assert counts["2571-8"] == 1 and counts["2093-3"] == 1 and sum(counts.values()) == 2
    assert report["constraint_rejections_not_budgeted"]["ldl_hdl_le_total"]["redrawn"] == 1


def test_targets_pairs_and_known_deviations_follow_the_protocol(small):
    policy, lines = small
    report = _audit(policy, lines)
    total = [r for r in report["soft"]["emergent_quantiles"]["results"] if r["analyte"] == "2093-3"]
    assert {r["target"] for r in total} == {"130", "265"}
    hemoglobin = [r for r in report["soft"]["emergent_quantiles"]["results"] if r["analyte"] == "718-7"
                  and r["stratum"].startswith("female")]
    assert {r["target"] for r in hemoglobin} == {"10.4", "15.1"}
    pairs = {tuple(sorted(r["pair"])) for r in report["soft"]["latent_pairs"]["results"]}
    assert pairs == {("787-2", "789-8"), ("6690-2", "770-8"), ("2160-0", "3094-0"), ("2075-0", "2951-2"),
                     ("2028-9", "2075-0"), ("2085-9", "2571-8")}
    assert report["conformance"]["known_deviations"]["unmatched"] == []
    assert len(report["supplementary"]["latent_pairs_set_points"]["results"]) == 6 * 6
    assert report["supplementary"]["predeclared"] is False


def test_audit_cli_reports_a_crash_as_an_input_error(tmp_path, small):
    from scripts.audit_simulation_model import main

    _, lines = small
    broken = json.loads(json.dumps(lines))
    broken[0]["age_years"] = 85
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    (cohort / "observations.jsonl").write_text("".join(json.dumps(line) + "\n" for line in broken))
    assert main(["--cohort", str(cohort), "--output", str(tmp_path / "audit.json")]) == 2
    assert not (tmp_path / "audit.json").exists()


def test_audit_cli_flags_a_cohort_smaller_than_the_plan_when_required(tmp_path, small):
    from scripts.audit_simulation_model import main

    _, lines = small
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    (cohort / "observations.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert main(["--cohort", str(cohort), "--output", str(tmp_path / "a.json"), "--require-plan-size"]) == 3
