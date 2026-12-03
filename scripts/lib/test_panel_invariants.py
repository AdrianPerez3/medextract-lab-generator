"""Day 13: the independent hard-invariant checker for coherent panel observations."""

import ast
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from scripts.lib.observations import Absent, Quantity

DAR = "http://terminology.hl7.org/CodeSystem/data-absent-reason"


@pytest.fixture(scope="module")
def visits():
    from scripts.lib.panel_simulation import PanelOrder, PanelSimulator, cohort_case

    simulator = PanelSimulator(seed=84)
    order = PanelOrder.for_panels(simulator.policy, "cbc", "basic_chemistry", "lipids")
    return simulator.policy, [simulator.simulate(cohort_case(simulator.policy, 84, i), order) for i in range(150)]


def _mutate(observations, code, **changes):
    result = []
    for item in observations:
        if item.loinc == code:
            if "decimal" in changes:
                item = replace(item, result=Quantity(Decimal(changes["decimal"]), item.result.ucum))
            if "ucum" in changes:
                item = replace(item, result=Quantity(item.result.decimal, changes["ucum"]))
            if "result" in changes:
                item = replace(item, result=changes["result"])
            if "method" in changes:
                item = replace(item, measurement_policy_id=item.measurement_policy_id.rsplit("/", 1)[0]
                               + "/" + changes["method"])
            if "specimen" in changes:
                item = replace(item, specimen_id=changes["specimen"])
        result.append(item)
    return result


def _value(observations, code):
    return next(item.result.decimal for item in observations if item.loinc == code)


def test_checker_does_not_import_the_sampler():
    tree = ast.parse(Path("scripts/lib/panel_invariants.py").read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any("panel_simulation" in name or "panel_calibration" in name for name in imported)


def test_simulated_visits_have_no_hard_violations(visits):
    from scripts.lib.panel_invariants import check_visit

    policy, simulated = visits
    for visit in simulated:
        assert check_visit(policy, visit.observations) == []


def _shift(observations, code, quanta):
    value = _value(observations, code)
    step = Decimal(1).scaleb(value.as_tuple().exponent)
    return str(value + quanta * step)


@pytest.mark.parametrize("label, mutation, rule", (
    # A full unit is beyond twice the propagated half-width for every in-support MCH and MCHC input.
    ("MCH one pg off its inputs", lambda o: _mutate(o, "785-6", decimal=_shift(o, "785-6", 10)), "derived_formula"),
    ("MCHC one g/dL off its inputs", lambda o: _mutate(o, "786-4", decimal=_shift(o, "786-4", -10)), "derived_formula"),
    ("HCT one point off its inputs", lambda o: _mutate(o, "4544-3", decimal=_shift(o, "4544-3", 10)), "derived_formula"),
    ("differential sums to 99.9", lambda o: _mutate(o, "770-8", decimal=_shift(o, "770-8", -1)), "differential_sum"),
    ("HDL above total cholesterol", lambda o: _mutate(o, "2085-9", decimal=str(_value(o, "2093-3") + 1)),
     "hdl_le_total"),
    ("LDL + HDL above total", lambda o: _mutate(o, "2089-1", decimal=str(_value(o, "2093-3") - _value(o, "2085-9") + 1)),
     "ldl_hdl_le_total"),
    ("value outside its support", lambda o: _mutate(o, "2951-2", decimal="171"), "support"),
    ("printed at the wrong precision", lambda o: _mutate(o, "718-7", decimal=str(_value(o, "718-7")) + "0"), "quantum"),
    ("wrong unit", lambda o: _mutate(o, "2345-7", ucum="mmol/L"), "unit"),
    ("calculated code labeled measured", lambda o: _mutate(o, "4544-3", method="measured"), "method"),
    ("calculated value printed without its source", lambda o: _mutate(o, "789-8", result=Absent("not-performed", DAR)),
     "derived_without_sources"),
    ("calculated value across specimens", lambda o: _mutate(o, "789-8", specimen="other-specimen"), "derived_specimen"),
    ("duplicate code", lambda o: [*o, o[0]], "duplicate"),
    ("unknown code", lambda o: [*o, replace(o[0], loinc="13457-7")], "unknown_code"),
))
def test_independent_model_audit_detects_formula_and_bound_mutations(visits, label, mutation, rule):
    from scripts.lib.panel_invariants import check_visit

    policy, simulated = visits
    caught = sum(any(v.rule == rule for v in check_visit(policy, mutation(list(visit.observations))))
                 for visit in simulated)
    assert caught == len(simulated), label


def test_partial_differential_may_not_exceed_the_total(visits):
    from scripts.lib.panel_invariants import check_visit

    policy, simulated = visits
    observations = [item for item in simulated[0].observations if item.loinc not in ("5905-5", "713-8", "706-2")]
    assert check_visit(policy, observations) == []
    bumped = _mutate(observations, "770-8", decimal=str(Decimal("100.0") - _value(observations, "736-9") + 1))
    assert "differential_sum" in {v.rule for v in check_visit(policy, bumped)}


def test_soft_anion_gap_is_reported_not_enforced(visits):
    from scripts.lib.panel_invariants import anion_gap

    policy, simulated = visits
    gaps = [anion_gap(visit.observations) for visit in simulated]
    assert all(isinstance(gap, Decimal) for gap in gaps)
    assert anion_gap([o for o in simulated[0].observations if o.loinc != "2028-9"]) is None


def test_every_absence_has_exactly_one_recorded_cause():
    from scripts.lib.panel_invariants import check_line
    from scripts.lib.panel_models import load_policy
    from scripts.lib.panel_simulation import simulate_cohort

    policy = load_policy()
    lines = simulate_cohort(count=6, seed=84, edge_cases=True)
    assert all(check_line(policy, line) == [] for line in lines)
    edge = next(line for line in lines if line["edge_case"] == "rbc_not_performed")
    orphan = {**edge, "causes": {**edge["causes"], "718-7": "not_performed"}}
    assert {v.rule for v in check_line(policy, orphan)} == {"orphan_cause"}
    hidden = {**edge, "causes": {k: v for k, v in edge["causes"].items() if k != "785-6"}}
    assert {v.rule for v in check_line(policy, hidden)} == {"unaccounted_absence"}


@pytest.fixture(scope="module")
def lines():
    from scripts.lib.panel_simulation import simulate_cohort

    return simulate_cohort(count=30, seed=84, edge_cases=True)


def _edit(line, code, **fields):
    records = []
    for record in line["observations"]:
        if record["loinc"] == code:
            record = {**record, **{k: v for k, v in fields.items() if k != "result"}}
            if "result" in fields:
                record["result"] = fields["result"]
        records.append(record)
    return {**line, "observations": records}


def _absent(reason="not-performed"):
    return {"kind": "absent", "reason": reason, "reason_system": DAR}


ROOT = "coherent-adult-routine-r1"


@pytest.mark.parametrize("label, mutation, rule", (
    ("MCH absent although HGB and RBC are printed",
     lambda l: {**_edit(l, "785-6", status="cancelled", result=_absent()), "causes": {"785-6": "source_absent"}},
     "absence_cause"),
    ("indices absent as zero denominator with nonzero inputs",
     lambda l: {**_edit(_edit(l, "785-6", status="cancelled", result=_absent("not-a-number")), "786-4",
                        status="cancelled", result=_absent("not-a-number")),
                "causes": {"785-6": "zero_denominator", "786-4": "zero_denominator"}}, "absence_cause"),
    ("unknown cause and reason",
     lambda l: {**_edit(l, "2345-7", status="cancelled", result=_absent("banana")),
                "causes": {"2345-7": "no-such-cause"}}, "absence_cause"),
    ("measured code absent with a calculation cause",
     lambda l: {**_edit(l, "2345-7", status="cancelled", result=_absent()), "causes": {"2345-7": "source_absent"}},
     "absence_cause"),
    ("printed value entered in error", lambda l: _edit(l, "2951-2", status="entered-in-error"), "status"),
    ("glucose on another specimen", lambda l: _edit(l, "2345-7", specimen_id="another-specimen"), "specimen"),
    ("shared observation id", lambda l: _edit(l, "2345-7", observation_id=l["observations"][0]["observation_id"]),
     "duplicate_id"),
    ("calculated value from another model", lambda l: _edit(l, "785-6",
                                                            measurement_policy_id="other-model-r9/785-6/calculated"),
     "method"),
    ("wrong panel", lambda l: _edit(l, "2345-7", panel_id="lipids"), "panel"),
    ("wrong catalog name", lambda l: _edit(l, "2345-7", catalog_name="Glucose in urine"), "catalog_name"),
    ("one result on another day", lambda l: _edit(l, "2345-7", effective_at="2031-01-01T08:00:00Z"), "effective_at"),
))
def test_the_checker_catches_bad_absences_and_metadata(lines, label, mutation, rule):
    from scripts.lib.panel_invariants import check_line
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    mixture = [line for line in lines if not line["edge_case"]]
    caught = sum(any(v.rule == rule for v in check_line(policy, mutation(line))) for line in mixture)
    assert caught == len(mixture), label
