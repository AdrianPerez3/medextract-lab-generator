"""Day 13: coherent sampler, derived observations and typed absence (D3)."""

from decimal import Decimal
from fractions import Fraction
import math

import pytest

from scripts.lib.observations import (
    Absent, Censored, Coded, Observation, Quantity, observation_to_json, parse_observation_v3,
)

DIFFERENTIAL = ("770-8", "736-9", "5905-5", "713-8", "706-2")
DAR = "http://terminology.hl7.org/CodeSystem/data-absent-reason"


@pytest.fixture(scope="module")
def sim():
    from scripts.lib.panel_simulation import PanelSimulator

    return PanelSimulator(seed=42)


def _case(index, sex="female", age=45, scenario="reference_population"):
    from scripts.lib.panel_simulation import CaseContext

    return CaseContext(f"case-{index:04d}", sex, age, scenario)


def _full(sim, visit=0, not_performed=()):
    from scripts.lib.panel_simulation import PanelOrder

    return PanelOrder.for_panels(sim.policy, "cbc", "basic_chemistry", "lipids", visit=visit,
                                 not_performed=not_performed)


def _cohort(sim, count, scenarios=None):
    from scripts.lib.panel_simulation import cohort_case

    for index in range(count):
        case = cohort_case(sim.policy, 42, index)
        if scenarios:
            case = type(case)(case.case_id, case.sex, case.age_years, scenarios[index % len(scenarios)])
        yield case


def _values(visit):
    return {o.loinc: o.result for o in visit.observations}


def _obs(code, result, specimen="specimen-1", method="measured"):
    return Observation(f"obs-{code}", specimen, code, "2.82", "fixture", "2030-01-02", "final",
                       f"coherent-adult-routine-r1/{code}/{method}", result)


# -- rounding and closure, against hand-computed values ----------------------------------------------

def test_round_half_up_matches_hand_values():
    from scripts.lib.panel_simulation import round_half_up

    assert round_half_up(Fraction(405, 10), Decimal("0.1")) == Decimal("40.5")
    assert round_half_up(Decimal("31.15"), Decimal("0.1")) == Decimal("31.2")
    assert round_half_up(Decimal("31.149999"), Decimal("0.1")) == Decimal("31.1")
    assert round_half_up(2.5, Decimal("1")) == Decimal("3")
    assert round_half_up(0.6800000001, Decimal("0.01")) == Decimal("0.68")


def test_largest_remainder_closure_matches_hand_values():
    from scripts.lib.panel_simulation import close_composition

    parts = [Decimal("55.55"), Decimal("30.25"), Decimal("8.05"), Decimal("4.10"), Decimal("2.05")]
    # 555.5 302.5 80.5 41.0 20.5 tenths: floors sum to 998, two tenths go to the first two tied remainders.
    assert close_composition(parts, Decimal("100.0"), Decimal("0.1")) == tuple(
        map(Decimal, ("55.6", "30.3", "8.0", "4.1", "2.0")))
    # Unnormalized parts are scaled to the total before rounding.
    assert close_composition([1, 1, 2], Decimal("100.0"), Decimal("0.1")) == tuple(
        map(Decimal, ("25.0", "25.0", "50.0")))
    assert close_composition([1, 1, 1], Decimal("100.0"), Decimal("0.1")) == tuple(
        map(Decimal, ("33.4", "33.3", "33.3")))


# -- derived observations ------------------------------------------------------------------------------

def test_cbc_indices_match_hand_computed_values():
    from scripts.lib.panel_simulation import derive, policy_formulas, load_policy

    formulas = policy_formulas(load_policy())
    rbc, mcv, hgb = (_obs("789-8", Quantity(Decimal("4.50"), "10*6/uL")), _obs("787-2", Quantity(Decimal("90.0"), "fL")),
                     _obs("718-7", Quantity(Decimal("14.0"), "g/dL")))
    hct, cause = derive(formulas["4544-3"], {"787-2": mcv, "789-8": rbc})
    assert (hct, cause) == (Quantity(Decimal("40.5"), "%"), None)  # 90.0 × 4.50 / 10
    assert derive(formulas["785-6"], {"718-7": hgb, "789-8": rbc}) == (Quantity(Decimal("31.1"), "pg"), None)  # 31.11
    hct_obs = _obs("4544-3", hct, method="calculated")
    assert derive(formulas["786-4"], {"718-7": hgb, "4544-3": hct_obs}) == (Quantity(Decimal("34.6"), "g/dL"), None)
    # Exact unrounded inputs, as an analyzer uses them, take precedence over the printed decimals.
    exact = {"718-7": 14.04, "789-8": 4.504}
    assert derive(formulas["785-6"], {"718-7": hgb, "789-8": rbc}, exact=exact) == (Quantity(Decimal("31.2"), "pg"), None)


@pytest.mark.parametrize("sources, cause, reason", (
    ({"718-7": "HGB"}, "source_not_ordered", "not-performed"),
    ({"718-7": "HGB", "789-8": Absent("not-performed", DAR)}, "source_absent", "not-performed"),
    ({"718-7": "HGB", "789-8": Censored("<", Decimal("2.00"), "10*6/uL", "fixture-limit")}, "source_censored", "unknown"),
    ({"718-7": "HGB", "789-8": Coded("LA1", "LL1", "http://loinc.org", "2.82")}, "source_not_quantity", "unsupported"),
    ({"718-7": Quantity(Decimal("140"), "g/L"), "789-8": "RBC"}, "source_unit_mismatch", "error"),
    ({"718-7": "HGB", "789-8": ("RBC", "specimen-2")}, "source_specimen_mismatch", "error"),
    ({"718-7": "HGB", "789-8": Quantity(Decimal("0.00"), "10*6/uL")}, "zero_denominator", "not-a-number"),
    ({"718-7": "HGB", "789-8": Quantity(Decimal("1.00"), "10*6/uL")}, "source_out_of_domain", "not-applicable"),
    ({"718-7": Quantity(Decimal("21.9"), "g/dL"), "789-8": Quantity(Decimal("2.10"), "10*6/uL")},
     "result_out_of_support", "error"),  # 21.9 × 10 / 2.10 = 104.3 pg, support 16.0-48.0
))
def test_derived_target_abstains_with_missing_or_incompatible_source(sources, cause, reason):
    from scripts.lib.panel_simulation import derive, policy_formulas, load_policy

    defaults = {"HGB": Quantity(Decimal("14.0"), "g/dL"), "RBC": Quantity(Decimal("4.50"), "10*6/uL")}
    built = {}
    for code, value in sources.items():
        specimen = "specimen-1"
        if isinstance(value, tuple):
            value, specimen = value
        built[code] = _obs(code, defaults.get(value, value), specimen)
    result, got = derive(policy_formulas(load_policy())["785-6"], built)
    assert (result, got) == (Absent(reason, DAR), cause)


def test_calculated_codes_follow_their_inputs_regardless_of_listing_order():
    from scripts.lib.panel_simulation import _dependency_order, load_policy, policy_formulas

    formulas = policy_formulas(load_policy())
    reversed_listing = dict(reversed(list(formulas.items())))
    order = _dependency_order(reversed_listing)
    assert order.index("4544-3") < order.index("786-4") and set(order) == set(formulas)


def test_the_cause_table_maps_every_fallback_to_a_data_absent_reason():
    from scripts.lib.panel_simulation import CAUSES

    assert set(CAUSES.values()) <= {"not-performed", "unknown", "unsupported", "error", "not-a-number",
                                    "not-applicable"}
    assert {"not_performed", "source_not_ordered", "source_absent", "source_censored", "source_not_quantity",
            "source_unit_mismatch", "source_specimen_mismatch", "zero_denominator", "source_out_of_domain",
            "result_out_of_support"} == set(CAUSES)


# -- the sampler -------------------------------------------------------------------------------------

def test_complete_differential_totals_100_at_print_precision(sim):
    redraws = 0
    for case in _cohort(sim, 300, ["reference_population", "neutrophilia"]):
        visit = sim.simulate(case, _full(sim))
        values = _values(visit)
        parts = [values[code].decimal for code in DIFFERENTIAL]
        assert sum(parts) == Decimal("100.0")
        assert all(part.as_tuple().exponent == -1 for part in parts)
        redraws += visit.redraws["leukocyte_differential"]
    # Closure by largest remainder reaches the total by construction, not by rejecting draws.
    assert redraws <= 3


def test_partial_differential_leaves_valid_residual(sim):
    from scripts.lib.panel_simulation import PanelOrder

    for case in _cohort(sim, 100):
        full = _values(sim.simulate(case, _full(sim)))
        partial = _values(sim.simulate(case, PanelOrder(("6690-2", "770-8", "736-9"))))
        assert set(partial) == {"6690-2", "770-8", "736-9"}
        residual = Decimal("100.0") - partial["770-8"].decimal - partial["736-9"].decimal
        assert residual >= 0 and residual == sum(full[code].decimal for code in ("5905-5", "713-8", "706-2"))


def test_printed_values_use_the_policy_unit_quantum_and_support(sim):
    for case in _cohort(sim, 200, list(sim.policy.data["scenarios"])):
        for observation in sim.simulate(case, _full(sim)).observations:
            analyte = sim.policy.analytes[observation.loinc]
            low, high = map(Decimal, analyte["support"])
            assert observation.status == "final"
            assert observation.result.ucum == analyte["unit"]
            assert observation.result.decimal.as_tuple().exponent == Decimal(analyte["quantum"]).as_tuple().exponent
            assert low <= observation.result.decimal <= high


def _bound(value, quantum):
    half = Fraction(Decimal(quantum)) / 2
    return Fraction(value.decimal) - half, Fraction(value.decimal) + half


def test_cbc_indices_agree_with_printed_inputs_within_the_propagated_rounding_bound(sim):
    # An independent recomputation: interval arithmetic over the printed inputs' rounding half-widths.
    for case in _cohort(sim, 300, ["reference_population", "iron_deficiency", "ckd_moderate"]):
        v = _values(sim.simulate(case, _full(sim)))
        rbc, mcv, hgb, hct = (_bound(v[c], q) for c, q in (("789-8", "0.01"), ("787-2", "0.1"), ("718-7", "0.1"),
                                                            ("4544-3", "0.1")))
        checks = (("4544-3", (mcv[0] * rbc[0] / 10, mcv[1] * rbc[1] / 10)),
                  ("785-6", (hgb[0] * 10 / rbc[1], hgb[1] * 10 / rbc[0])),
                  ("786-4", (hgb[0] * 100 / hct[1], hgb[1] * 100 / hct[0])))
        for code, (low, high) in checks:
            printed = Fraction(v[code].decimal)
            assert low - Fraction(1, 20) <= printed <= high + Fraction(1, 20), (case, code)


def test_lipid_parts_never_exceed_the_printed_total(sim):
    for case in _cohort(sim, 400, ["reference_population", "dyslipidemia", "type2_diabetes"]):
        v = _values(sim.simulate(case, _full(sim)))
        total = v["2093-3"].decimal
        assert v["2085-9"].decimal <= total and v["2089-1"].decimal + v["2085-9"].decimal <= total


def test_the_sampler_never_prints_a_backup_value_for_a_calculated_code(sim):
    visit = sim.simulate(_case(1), _full(sim, not_performed=("789-8",)))
    values = {o.loinc: o for o in visit.observations}
    assert values["789-8"].result == Absent("not-performed", DAR) and values["789-8"].status == "cancelled"
    assert visit.causes == {"789-8": "not_performed", "4544-3": "source_absent", "785-6": "source_absent",
                            "786-4": "source_absent"}
    for code in ("4544-3", "785-6", "786-4"):
        assert values[code].result == Absent("not-performed", DAR) and values[code].status == "cancelled"
        assert values[code].measurement_policy_id.endswith(f"/{code}/calculated")
    assert isinstance(values["718-7"].result, Quantity) and values["718-7"].measurement_policy_id.endswith("/measured")


def test_a_calculated_code_ordered_without_its_sources_is_typed_absent(sim):
    from scripts.lib.panel_simulation import PanelOrder

    visit = sim.simulate(_case(2), PanelOrder(("786-4", "718-7")))
    assert visit.causes == {"786-4": "source_not_ordered"}
    assert [o.loinc for o in visit.observations] == ["718-7", "786-4"]


def test_conditional_generation_does_not_depend_on_what_else_was_ordered(sim):
    from scripts.lib.panel_simulation import PanelOrder

    case = _case(3, "male", 61, "dyslipidemia")
    full = {o.loinc: o for o in sim.simulate(case, _full(sim)).observations}
    lipids = sim.simulate(case, PanelOrder.for_panels(sim.policy, "lipids")).observations
    shuffled = sim.simulate(case, PanelOrder(("2571-8", "2093-3", "2089-1", "2085-9"))).observations
    assert lipids == shuffled == tuple(full[o.loinc] for o in lipids)


def test_single_measurements_follow_the_declared_marginal_spread(sim):
    # Set-point spread plus within-person and analytical variation must add up to the declared spread.
    from scripts.lib.panel_simulation import PanelOrder

    order = PanelOrder(("3094-0", "2571-8"))
    logs = {"3094-0": [], "2571-8": []}
    for index in range(3000):
        values = _values(sim.simulate(_case(index, "female", 30), order))
        for code in logs:
            logs[code].append(math.log(float(values[code].decimal)))
    for code, (low, high) in (("3094-0", ("6.4", "17.6")), ("2571-8", ("40", "260"))):
        declared = (math.log(float(high)) - math.log(float(low))) / 3.92
        values = logs[code]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
        assert abs(sd / declared - 1) < 0.05, (code, sd, declared)
        assert abs(mean - (math.log(float(high)) + math.log(float(low))) / 2) < 0.03, code


def test_case_set_point_persists_across_repeat_draws(sim):
    case = _case(4, "female", 33)
    visits = [sim.simulate(case, _full(sim, visit=n)) for n in range(400)]
    assert all(v.set_points == visits[0].set_points for v in visits)
    glucose = [math.log(float(_values(v)["2345-7"].decimal)) for v in visits]
    assert len(set(glucose)) > 20
    mean = sum(glucose) / len(glucose)
    sd = math.sqrt(sum((g - mean) ** 2 for g in glucose) / (len(glucose) - 1))
    expected = math.sqrt(math.log(1 + 0.047 ** 2) + math.log(1 + 0.0235 ** 2))  # CV_I 4.7 %, CV_A = 0.5 × CV_I
    assert abs(sd / expected - 1) < 0.15
    assert abs(mean - math.log(visits[0].set_points["2345-7"])) < 3 * expected / math.sqrt(len(glucose)) + 0.01


def test_other_cases_and_visits_draw_from_independent_streams(sim):
    first, second = sim.simulate(_case(5), _full(sim)), sim.simulate(_case(5), _full(sim, visit=1))
    assert first.set_points == second.set_points and first.observations != second.observations
    assert sim.simulate(_case(6), _full(sim)).set_points != first.set_points
    from scripts.lib.panel_simulation import PanelSimulator

    assert PanelSimulator(seed=43).simulate(_case(5), _full(sim)).set_points != first.set_points
    assert PanelSimulator(seed=42).simulate(_case(5), _full(sim)) == first


def test_observations_round_trip_through_the_d2_parser(sim):
    visit = sim.simulate(_case(7), _full(sim, not_performed=("2345-7",)))
    for observation in visit.observations:
        assert parse_observation_v3(observation_to_json(observation)) == observation
    ids = [o.observation_id for o in visit.observations]
    assert len(set(ids)) == len(ids)
    repeat = sim.simulate(_case(7), _full(sim, visit=1)).observations
    assert not set(ids) & {o.observation_id for o in repeat}
    assert not {o.specimen_id for o in visit.observations} & {o.specimen_id for o in repeat}
    specimens = {o.panel_id: set() for o in visit.observations}
    for observation in visit.observations:
        specimens[observation.panel_id].add(observation.specimen_id)
    assert all(len(ids) == 1 for ids in specimens.values()) and len(specimens) == 3


def test_out_of_scope_cases_and_unadmitted_codes_are_refused(sim):
    from scripts.lib.panel_simulation import CaseContext, PanelOrder

    for sex, age, scenario in (("female", 17, "reference_population"), ("male", 80, "reference_population"),
                               ("unknown", 40, "reference_population"), ("female", 40, "pregnancy")):
        with pytest.raises(ValueError):
            sim.simulate(CaseContext("case-x", sex, age, scenario), _full(sim))
    # Calculated LDL (13457-7) is a different code from method-unspecified LDL (2089-1) and is not admitted.
    with pytest.raises(ValueError, match="13457-7"):
        sim.simulate(_case(8), PanelOrder(("13457-7",)))
    with pytest.raises(ValueError, match="not ordered"):
        sim.simulate(_case(8), PanelOrder(("718-7",), not_performed=frozenset({"789-8"})))


def test_an_unreportable_group_set_point_is_redrawn_not_left_to_fail_every_visit(sim):
    # Regression: this reference case first drew a basophil set point of 11.0 % (support 0.0-4.0), and every
    # visit realization then failed. Group set points are now redrawn until their noise-free values are reportable.
    visit = sim.simulate(_case(764, "female", 30), _full(sim))
    assert visit.redraws["setpoint:leukocyte_differential"] >= 1
    assert Decimal("0.0") <= _values(visit)["706-2"].decimal <= Decimal("4.0")


def test_a_high_latent_factor_case_does_not_abort_the_run():
    # Review finding: redrawing only the unique part under a high shared factor could never bring this
    # dyslipidemia triglyceride set point under 500 mg/dL, so the whole cohort aborted. Rejection is now joint.
    from scripts.lib.panel_simulation import PanelOrder, PanelSimulator, cohort_case

    simulator = PanelSimulator(seed=40)
    case = cohort_case(simulator.policy, 40, 4126)
    assert case.scenario == "dyslipidemia"
    visit = simulator.simulate(case, PanelOrder.for_panels(simulator.policy, "cbc", "basic_chemistry", "lipids"))
    assert Decimal("10") <= _values(visit)["2571-8"].decimal <= Decimal("500")
    assert max(count for key, count in visit.redraws.items() if key.startswith("setpoint:")) < 20


def test_set_point_rejection_never_piles_cases_up_near_a_limit(sim):
    attempts = []
    for case in _cohort(sim, 1500, ["dyslipidemia", "type2_diabetes", "iron_deficiency"]):
        redraws = sim.simulate(case, _full(sim)).redraws
        attempts.append(max(count for key, count in redraws.items() if key.startswith("setpoint:")))
    assert max(attempts) < 20


def test_redraw_reasons_separate_support_bounds_from_constraints(sim):
    reasons = {}
    for case in _cohort(sim, 400, ["dyslipidemia", "reference_population"]):
        for key, counts in sim.simulate(case, _full(sim)).redraw_reasons.items():
            for reason, count in counts.items():
                reasons.setdefault(key, {}).setdefault(reason, 0)
                reasons[key][reason] += count
    assert "ldl_hdl_le_total" in reasons.get("lipids", {})
    assert all(reason.startswith("support:") or reason in {"hdl_le_total", "ldl_hdl_le_total", "differential_sum"}
               or reason.startswith("nonpositive:") for counts in reasons.values() for reason in counts)


def test_printed_differential_tails_meet_their_targets_after_truncation(sim):
    # Review finding: the fit ignored the sampler's truncation, so male basophils printed 2.4 at the 97.5th
    # percentile against a target of 2.7. Tolerance is the predeclared one quantum plus 5% of the width.
    from scripts.lib.panel_simulation import PanelOrder

    order = PanelOrder(("770-8", "736-9", "5905-5", "713-8", "706-2"))
    printed = {code: [] for code in DIFFERENTIAL}
    for index in range(4000):
        values = _values(sim.simulate(_case(index, "male", 50), order))
        for code in DIFFERENTIAL:
            printed[code].append(values[code].decimal)
    for code in ("706-2", "713-8", "5905-5"):
        low, high = (Decimal(sim.policy.analytes[code]["marginal"]["central_95"][0][key]) for key in ("lower", "upper"))
        ordered = sorted(printed[code])
        tolerance = Decimal("0.1") + (high - low) / 20
        upper = ordered[int(0.975 * len(ordered))]
        assert abs(upper - high) <= tolerance, (code, upper, high)


def test_redraws_are_counted_and_every_group_is_reported(sim):
    redraws = {}
    for case in _cohort(sim, 200, ["iron_deficiency", "ckd_moderate", "dyslipidemia"]):
        for key, count in sim.simulate(case, _full(sim)).redraws.items():
            redraws[key] = redraws.get(key, 0) + count
    assert {"red_cells", "lipids", "leukocyte_differential"} <= {key.split(":")[0] for key in redraws}
    assert all(type(count) is int and count >= 0 for count in redraws.values())


def test_coherent_cohort_is_identical_across_worker_counts():
    from scripts.lib.panel_simulation import simulate_cohort

    runtime = {}
    one = simulate_cohort(count=24, seed=42, visits=2, workers=1)
    three = simulate_cohort(count=24, seed=42, visits=2, workers=3, runtime=runtime)
    assert one == three and len(one) == 48
    assert runtime["tasks"] > 1 and runtime["processes"] > 1
    assert {line["edge_case"] for line in one} >= {None}


def test_designed_edge_cases_are_labeled_apart_from_the_mixture():
    from scripts.lib.panel_simulation import EDGE_CASES, simulate_cohort

    lines = simulate_cohort(count=4, seed=42, visits=1, edge_cases=True)
    labels = [line["edge_case"] for line in lines if line["edge_case"]]
    assert labels == [case["id"] for case in EDGE_CASES] and len(lines) == 4 + len(EDGE_CASES)
    assert all(line["scenario"] for line in lines)


# -- composition calibration ---------------------------------------------------------------------------

def test_calibration_is_bound_to_the_frozen_policy():
    from scripts.lib.panel_calibration import load_calibration
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    calibration = load_calibration(policy)
    assert calibration["policy_sha256"] == policy.sha256
    parameters = calibration["compositions"]["leukocyte_differential"]["parameters"]
    assert set(parameters) == {"female", "male"} and all(set(p) == set(DIFFERENTIAL) for p in parameters.values())
    forged = type(policy)(policy.data, "0" * 64, policy.analytes)
    with pytest.raises(ValueError, match="policy"):
        load_calibration(forged)


def test_calibration_fit_reproduces_the_stored_parameters():
    from scripts.lib.panel_calibration import fit_compositions, load_calibration
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    stored = load_calibration(policy)
    refit = fit_compositions(policy, **stored["fit"])
    for sex, parameters in stored["compositions"]["leukocyte_differential"]["parameters"].items():
        for code, values in parameters.items():
            again = refit["leukocyte_differential"]["parameters"][sex][code]
            assert abs(values["mu"] - again["mu"]) < 1e-4 and abs(values["sigma"] - again["sigma"]) < 1e-4
