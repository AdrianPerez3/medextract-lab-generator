"""D3 day 12: the coherent adult routine-panel policy is declared, cited and validated before sampling."""

from copy import deepcopy
from decimal import Decimal
import json

import pytest


def policy_data():
    from scripts.lib.panel_models import POLICY_PATH

    return json.loads(POLICY_PATH.read_bytes())


def test_policy_loads_with_a_stable_fingerprint_and_declared_scope():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    again = load_policy()
    assert policy.sha256 == again.sha256 and len(policy.sha256) == 64
    assert policy.data["status"] == "draft-unreviewed"
    scope = policy.data["scope"]
    assert scope["age_years"] == [18, 79] and scope["sexes"] == ["female", "male"]
    assert {item["condition"] for item in scope["out_of_scope"]} >= {"age below 18 years", "pregnancy"}
    assert set(policy.data["panels"]) == {"cbc", "basic_chemistry", "lipids"}
    assert len(policy.analytes) == 26 and set(policy.data["latent_variables"]) == {"cell_hemoglobin_concentration",
                                                                          "remnant_cholesterol"}


def test_units_match_the_admitted_demo_inputs_and_supports_stay_inside_their_envelopes():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    envelopes = json.loads(policy.demo_ranges_path.read_bytes())
    for code, analyte in policy.analytes.items():
        envelope = envelopes[code]
        assert analyte["unit"] == envelope["unit"], code
        low, high = map(Decimal, analyte["support"])
        assert Decimal(str(envelope["min"])) <= low < high <= Decimal(str(envelope["max"])), code
        ranges = [*analyte["reference_intervals"], *analyte.get("marginal", {}).get("central_95", [])]
        for item in ranges:
            assert low <= Decimal(item["lower"]) < Decimal(item["upper"]) <= high, code


def test_every_number_carries_its_provenance_or_is_flagged_synthetic():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    sources = policy.data["sources"]
    statuses = {}
    for code, analyte in policy.analytes.items():
        statuses[code] = analyte["interval_status"]
        for interval in analyte["reference_intervals"]:
            assert interval["source"] in sources
            assert interval["verification"] in ("verbatim", "verbatim_converted", "secondary_unverified")
        if "marginal" in analyte:
            assert analyte["marginal"]["synthetic_assumption"] is True and analyte["marginal"]["basis"]
        variation = analyte["biological_variation"]
        assert variation.get("source") in sources or variation.get("synthetic_assumption") is True, code
    # Verified intervals: electrolytes, calcium, creatinine and urea nitrogen by sex and age band.
    assert {c for c, s in statuses.items() if s == "cited_verbatim"} == {
        "2951-2", "2823-3", "2075-0", "17861-6", "2160-0", "3094-0"}
    # Total CO2 is cited from a bicarbonate row, so it is a labeled proxy, not verbatim for its own measurand.
    assert statuses["2028-9"] == "cited_verbatim_proxy"
    assert policy.analytes["2028-9"]["reference_intervals"][0]["measurand_proxy"].startswith("bicarbonate")
    # Converted values keep their original number, unit and factor.
    creatinine = policy.analytes["2160-0"]["reference_intervals"][0]
    assert creatinine["verification"] == "verbatim_converted" and creatinine["original"] == {
        "lower": "60", "upper": "110", "unit": "umol/L", "operation": "divide", "factor": "88.4"}
    # The CBC source could not be opened; its values stay flagged until verified.
    assert all(statuses[c] == "cited_unverified" for c in policy.data["panels"]["cbc"])
    assert sources["lim2015"]["verification"] == "secondary_unverified"
    for factor in policy.data["latent_factors"].values():
        assert factor["synthetic_assumption"] is True and factor["rationale"]
    for scenario in policy.data["scenarios"].values():
        assert scenario["kind"] in ("reference_population", "authored_stress_scenario")


def test_glucose_and_lipids_keep_decision_limits_apart_from_authored_ranges():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    for code in ("2345-7", "2093-3", "2085-9", "2089-1", "2571-8"):
        analyte = policy.analytes[code]
        assert analyte["interval_status"] == "not_sourced" and analyte["reference_intervals"] == []
        assert analyte["decision_limits"] and all(limit["source"] in ("ada2020", "ncep2001")
                                                   for limit in analyte["decision_limits"])
        ranges = analyte["marginal"] if "marginal" in analyte else analyte["audit_expectation"]
        assert "authored" in ranges["basis"] and "not a decision limit" in ranges["basis"]
        limits = {limit[key] for limit in analyte["decision_limits"] for key in ("lower", "upper") if key in limit}
        assert not {item[key] for item in ranges["central_95"] for key in ("lower", "upper")} & limits


def test_total_cholesterol_is_constituted_so_ldl_plus_hdl_never_exceeds_it():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    total = policy.analytes["2093-3"]
    assert total["generation"]["kind"] == "constituted_sum" and "marginal" not in total
    assert total["generation"]["terms"] == ["2089-1", "2085-9", "remnant_cholesterol"]
    remnant = policy.data["latent_variables"]["remnant_cholesterol"]
    assert remnant["family"] == "lognormal" and Decimal(remnant["central_95"][0]["lower"]) > 0
    assert {c["id"]: c["enforcement"] for c in policy.data["constraints"]} == {
        "differential_sum": "hard", "hdl_le_total": "hard", "ldl_hdl_le_total": "hard",
        "anion_gap_window": "soft_audit"}


def test_the_differential_is_one_closed_composition():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    composition = policy.data["compositions"]["leukocyte_differential"]
    assert composition["codes"] == ["770-8", "736-9", "5905-5", "713-8", "706-2"] and composition["total"] == "100.0"
    for code in composition["codes"]:
        assert policy.analytes[code]["marginal"]["family"] == "composition_component"
    shifts = policy.data["scenarios"]["neutrophilia"]["shifts"]
    assert "log-ratio" in composition["model"] and set(shifts) >= {"770-8", "736-9"}


def test_hemoglobin_is_constituted_from_cell_count_size_and_concentration():
    from scripts.lib.panel_models import formula_factor, load_policy

    policy = load_policy()
    generation = policy.analytes["718-7"]["generation"]
    assert generation["numerator"] == ["789-8", "787-2", "cell_hemoglobin_concentration"]
    units = {"789-8": "10*6/uL", "787-2": "fL", "cell_hemoglobin_concentration": "g/dL"}
    assert formula_factor(units, generation["numerator"], [], "g/dL") == Decimal("0.001") == Decimal(generation["factor"])
    assert "marginal" not in policy.analytes["718-7"]


def test_derived_indices_are_dimensionally_consistent():
    from scripts.lib.panel_models import formula_factor, load_policy

    policy = load_policy()
    for name, formula in policy.data["formulas"].items():
        units = {code: policy.analytes[code]["unit"] for code in (*formula["numerator"], *formula["denominator"])}
        expected = formula_factor(units, formula["numerator"], formula["denominator"],
                                  policy.analytes[formula["target"]]["unit"])
        assert Decimal(formula["factor"]) == expected, name
        assert policy.analytes[formula["target"]]["role"] == "derived"
    # Independent expectations for the classic red-cell indices.
    assert formula_factor({"718-7": "g/dL", "789-8": "10*6/uL"}, ["718-7"], ["789-8"], "pg") == Decimal("10")
    assert formula_factor({"718-7": "g/dL", "4544-3": "%"}, ["718-7"], ["4544-3"], "g/dL") == Decimal("100")
    assert formula_factor({"787-2": "fL", "789-8": "10*6/uL"}, ["787-2", "789-8"], [], "%") == Decimal("0.1")


def test_latent_structure_implies_a_valid_correlation_matrix():
    from scripts.lib.panel_models import implied_correlation, load_policy

    matrix, codes = implied_correlation(load_policy())
    import numpy as np

    values = np.asarray(matrix, dtype=float)
    assert np.allclose(np.diag(values), 1.0) and np.allclose(values, values.T)
    assert np.linalg.eigvalsh(values).min() >= -1e-12
    assert len(codes) == len(set(codes))


def test_method_unspecified_ldl_is_not_declared_as_a_calculated_result():
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    assert policy.analytes["2089-1"]["role"] == "measured"
    assert all(formula["target"] != "2089-1" for formula in policy.data["formulas"].values())


def test_audit_plan_is_predeclared_before_sampling():
    from scripts.lib.panel_models import load_policy

    plan = load_policy().data["audit_plan"]
    assert plan["seeds"] == [42, 84] and plan["reports_per_seed"] == 10000
    assert plan["min_evaluable_per_stratum"] >= 100
    assert {item["id"] for item in plan["hard"]} >= {"support", "quantum", "derived_formula", "differential_sum",
                                                     "component_le_total", "determinism"}
    assert all("tolerance" in item and "target" in item for item in plan["soft"])


def _mutated(*changes):
    data = deepcopy(policy_data())
    for path, value in changes:
        target = data
        for key in path[:-1]:
            target = target[key]
        if value is KeyError:
            del target[path[-1]]
        else:
            target[path[-1]] = value
    return data


HGB, NA, CREA, BUN, GLU, HDL, LDL, TC = "718-7", "2951-2", "2160-0", "3094-0", "2345-7", "2085-9", "2089-1", "2093-3"
UNVERIFIED_GLUCOSE = [{"sex": "all", "lower": "100", "upper": "125", "source": "ada2020",
                       "verification": "secondary_unverified"}]


@pytest.mark.parametrize("changes, message", (
    ([(("analytes", HGB, "unit"), "g/L")], "unit"),
    ([(("analytes", HGB, "support"), ["5.0", "22.0"])], "envelope"),
    ([(("analytes", HGB, "reference_intervals", 0, "upper"), "30.0")], "support"),
    ([(("analytes", HGB, "reference_intervals", 0, "source"), "missing-source")], "does not provide"),
    ([(("analytes", HGB, "quantum"), "0.15")], "quantum"),
    ([(("formulas", "mch", "factor"), "100")], "factor"),
    ([(("latent_factors", "count_size_tradeoff", "loadings", "789-8"), 1.5)], "loading"),
    ([(("latent_factors", "count_size_tradeoff", "loadings", HGB), 0.2)], "no sampled marginal"),
    ([(("analytes", LDL, "role"), "derived")], "LDL"),
    ([(("analytes", LDL, "generation"), {"kind": "constituted_sum", "terms": [TC],
                                         "source": "cholesterol_partition"})], "LDL"),
    ([(("scenarios", "iron_deficiency", "shifts", "9999-9"), {"z": -1})], "unknown code"),
    ([(("audit_plan",), KeyError)], "audit_plan"),
    ([(("analytes", CREA, "reference_intervals", 0, "verification"), "guess")], "verification"),
    ([(("analytes", GLU, "marginal", "basis"), "cited interval")], "authored"),
    ([(("analytes", HGB, "generation", "factor"), "0.01")], "factor"),
    ([(("analytes", NA, "marginal", "central_95", 0, "upper"), "175")], "support"),
    # Provenance relabeling and conversions.
    ([(("analytes", HGB, "interval_status"), "cited_verbatim"),
      (("analytes", HGB, "reference_intervals", 0, "verification"), "verbatim"),
      (("analytes", HGB, "reference_intervals", 1, "verification"), "verbatim")], "disagrees with its source"),
    ([(("sources", "aacb2016", "verification"), "secondary_unverified")], "disagrees with its source"),
    ([(("analytes", CREA, "reference_intervals", 0, "lower"), "0.75")], "recomputed conversion"),
    ([(("analytes", "2028-9", "interval_status"), "cited_verbatim")], "proxy measurand"),
    ([(("analytes", GLU, "interval_status"), "cited_unverified"),
      (("analytes", GLU, "reference_intervals"), UNVERIFIED_GLUCOSE)], "does not provide reference intervals"),
    # Marginals, coverage and decision limits.
    ([(("analytes", HDL, "marginal", "central_95", 0, "lower"), "39")], "decision limit"),
    ([(("analytes", NA, "marginal", "central_95"), [{"sex": "male", "lower": "135", "upper": "145"}])],
     "both sexes"),
    ([(("analytes", BUN, "marginal", "central_95"), policy_data()["analytes"][BUN]["marginal"]["central_95"][1:])],
     "age band"),
    ([(("analytes", NA, "marginal", "central_95", 0), {"sex": "all", "lower": "125", "upper": "155"})],
     "cited basis"),
    ([(("analytes", "706-2", "marginal", "family"), "lognormal")], "strictly positive"),
    ([(("analytes", TC, "decision_limits", 1, "lower"), "250")], "ordered bounds"),
    ([(("analytes", NA, "support"), ["105.5", "170"])], "grid"),
    ([(("analytes", TC, "generation", "terms"), [LDL, HDL, "6690-2"])], "share its unit"),
    # Scenarios, constraints, mixture and status.
    ([(("audit_plan", "mixture_weights", "reference_population"), "-0.10"),
      (("audit_plan", "mixture_weights", "iron_deficiency"), "0.86")], "nonnegative"),
    ([(("scenarios", "iron_deficiency", "shifts", "787-2", "z"), "abc")], "finite number"),
    ([(("scenarios", "iron_deficiency", "shifts", "787-2", "z"), 1e9)], "finite number"),
    ([(("scenarios", "iron_deficiency", "shifts", "4544-3"), {"z": 1})], "derived or constituted"),
    ([(("constraints", 0, "total"), "90.0")], "composition total"),
    ([(("constraints", 1, "codes"), [HDL, "6690-2"])], "different units"),
    ([(("status",), "approved")], "status"),
))
def test_policy_mutations_are_rejected(changes, message):
    from scripts.lib.panel_models import validate_policy

    with pytest.raises(ValueError, match=message):
        validate_policy(_mutated(*changes))
