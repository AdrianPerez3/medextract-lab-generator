"""D3 Day 13: coherent sampling of the frozen adult routine-panel policy into typed observations.

Model (all parameters come from the frozen policy and its bound composition calibration):

* Per case, a set point per sampled variable: shared latent factors plus a unique part, moved by
  the case's authored scenario in units of the reference stratum's total spread. The set-point
  spread is the declared total spread minus the within-person and analytical parts, so a single
  measurement still follows the declared marginal. Set points outside the support are redrawn.
* Per visit, within-person variation (CV_I) on every sampled variable; per measurement,
  analytical variation (CV_A = 0.5 × CV_I). Both are multiplicative lognormal errors.
* Hemoglobin is RBC × MCV × cellular hemoglobin concentration / 1000 and total cholesterol is
  LDL + HDL + remnant cholesterol, before their own analytical error. The leukocyte differential
  is a logistic-normal composition closed to 100.0 by largest remainder. HCT, MCH and MCHC are
  calculated from the unrounded measured inputs, as an analyzer does.
* A case's set points are drawn jointly (shared factors included) and the whole case is redrawn until
  every coupled group's noise-free values are reportable; then each group's visit realization is
  redrawn until every printed value lies in its support and the hard constraints hold. Both kinds of
  redraw are counted per group and per reason (support:<code> or a constraint id).
* Independent random streams are derived by SHA-256 from the seed, case, visit and group, so the
  numbers do not depend on what else was ordered, on worker counts or on presentation.

A calculated code is printed only from reported source observations. Otherwise it is a typed
absence with an explicit cause, never an independently sampled backup value.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from random import Random
from typing import Mapping
from uuid import NAMESPACE_URL, uuid5

from .observations import Absent, Censored, Observation, Quantity, observation_to_json
from .panel_calibration import by_sex, component_noise, load_calibration, noise_sigma
from .panel_models import load_policy

__all__ = ["ABSENT_REASON_SYSTEM", "CAUSES", "EDGE_CASES", "CaseContext", "Formula", "PanelOrder", "PanelSimulator",
           "SimulatedVisit", "close_composition", "cohort_case", "derive", "load_policy", "measurement_policy_id",
           "policy_formulas", "round_half_up", "simulate_cohort"]

ABSENT_REASON_SYSTEM = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
# Fallback cause -> HL7 data-absent-reason code printed in the typed absence.
CAUSES = {
    "not_performed": "not-performed",            # the ordered measurement was not performed (designed case)
    "source_not_ordered": "not-performed",       # a calculation input is not on the report
    "source_absent": "not-performed",            # a calculation input is itself absent
    "source_censored": "unknown",                # an input is only a bound, so the value is unknown
    "source_not_quantity": "unsupported",        # an input is coded or a titre
    "source_unit_mismatch": "error",             # an input is not in the formula's unit
    "source_specimen_mismatch": "error",         # inputs come from different specimens
    "zero_denominator": "not-a-number",          # a divisor is zero
    "source_out_of_domain": "not-applicable",    # an input lies outside the formula's validated domain
    "result_out_of_support": "error",            # the calculated value is outside the reportable support
}
LOINC_VERSION = "2.82"
ROUNDING = "half up (away from zero) at the declared quantum; compositions by largest remainder"
SEXES = ("female", "male")
_PROJECT_URL = "https://github.com/AdrianPerez3/medextract-lab-generator/"
_CATALOG_PATH = Path(__file__).with_name("resources") / "loinc_2_82.json"
_GROUP_NAMES = {"718-7": "red_cells", "2093-3": "lipids"}
_FIRST_DAY, _VISIT_DAYS = date(2030, 1, 2), 28
_MAX_ATTEMPTS = 10_000


# -- exact rounding --------------------------------------------------------------------------------

def round_half_up(value, quantum) -> Decimal:
    """Round exactly (no binary or 28-digit intermediate) to a positive power-of-ten quantum."""
    quantum = Decimal(quantum)
    units = Fraction(value) / Fraction(quantum)
    magnitude = abs(units)
    whole = math.floor(magnitude)
    if magnitude - whole >= Fraction(1, 2):
        whole += 1
    return Decimal(whole if units >= 0 else -whole) * quantum


def close_composition(parts, total, quantum) -> tuple[Decimal, ...]:
    """Scale nonnegative parts to the total and round by largest remainder (ties: earlier part first)."""
    quantum, total = Decimal(quantum), Decimal(total)
    exact = [Fraction(part) for part in parts]
    if not exact or any(part < 0 for part in exact) or sum(exact) <= 0:
        raise ValueError("A composition needs nonnegative parts with a positive sum")
    units = Fraction(total) / Fraction(quantum)
    if units.denominator != 1:
        raise ValueError("The composition total must be a whole number of quanta")
    scaled = [part * units / sum(exact) for part in exact]
    floors = [math.floor(value) for value in scaled]
    for index in sorted(range(len(scaled)), key=lambda i: (-(scaled[i] - floors[i]), i))[:int(units) - sum(floors)]:
        floors[index] += 1
    return tuple(Decimal(value) * quantum for value in floors)


# -- calculated observations -------------------------------------------------------------------------

@dataclass(frozen=True)
class Formula:
    target: str
    numerator: tuple[str, ...]
    denominator: tuple[str, ...]
    factor: Decimal
    units: Mapping[str, str]
    target_unit: str
    quantum: Decimal
    support: tuple[Decimal, Decimal]
    domains: Mapping[str, tuple[Decimal, Decimal]]

    @property
    def inputs(self):
        return (*self.numerator, *self.denominator)

    def evaluate(self, values) -> Fraction:
        result = Fraction(self.factor)
        for code in self.numerator:
            result *= Fraction(values[code])
        for code in self.denominator:
            result /= Fraction(values[code])
        return result


def policy_formulas(policy) -> dict[str, Formula]:
    analytes = policy.analytes

    def support(code):
        return tuple(map(Decimal, analytes[code]["support"]))

    formulas = {}
    for item in policy.data["formulas"].values():
        inputs = (*item["numerator"], *item["denominator"])
        target = item["target"]
        formulas[target] = Formula(
            target, tuple(item["numerator"]), tuple(item["denominator"]), Decimal(item["factor"]),
            {code: analytes[code]["unit"] for code in inputs}, analytes[target]["unit"],
            Decimal(analytes[target]["quantum"]), support(target), {code: support(code) for code in inputs})
    return formulas


def _absent(cause):
    return Absent(CAUSES[cause], ABSENT_REASON_SYSTEM), cause


def derive(formula: Formula, sources: Mapping[str, Observation | None], *, exact: Mapping | None = None):
    """Return (Quantity, None) or (Absent, cause) for a calculated target from its source observations."""
    observations = [sources.get(code) for code in formula.inputs]
    if any(item is None for item in observations):
        return _absent("source_not_ordered")
    results = [item.result for item in observations]
    if any(isinstance(result, Absent) for result in results):
        return _absent("source_absent")
    if any(isinstance(result, Censored) for result in results):
        return _absent("source_censored")
    if not all(isinstance(result, Quantity) for result in results):
        return _absent("source_not_quantity")
    if any(result.ucum != formula.units[code] for code, result in zip(formula.inputs, results)):
        return _absent("source_unit_mismatch")
    if len({item.specimen_id for item in observations}) != 1:
        return _absent("source_specimen_mismatch")
    printed = {code: result.decimal for code, result in zip(formula.inputs, results)}
    if any(printed[code] == 0 for code in formula.denominator):
        return _absent("zero_denominator")
    if any(not low <= printed[code] <= high for code, (low, high) in formula.domains.items()):
        return _absent("source_out_of_domain")
    values = {code: exact[code] if exact is not None and code in exact else printed[code] for code in formula.inputs}
    value = round_half_up(formula.evaluate(values), formula.quantum)
    if not formula.support[0] <= value <= formula.support[1]:
        return _absent("result_out_of_support")
    return Quantity(value, formula.target_unit), None


# -- cases, orders and visits -----------------------------------------------------------------------

@dataclass(frozen=True)
class CaseContext:
    case_id: str
    sex: str
    age_years: int
    scenario: str


@dataclass(frozen=True)
class PanelOrder:
    codes: tuple[str, ...]
    visit: int = 0
    not_performed: frozenset = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "codes", tuple(self.codes))
        object.__setattr__(self, "not_performed", frozenset(self.not_performed))
        if not self.codes or len(set(self.codes)) != len(self.codes) or not all(
                isinstance(code, str) for code in self.codes):
            raise ValueError("An order lists one or more distinct codes")
        if type(self.visit) is not int or self.visit < 0:
            raise ValueError("visit must be a nonnegative integer")
        if not self.not_performed <= set(self.codes):
            raise ValueError(f"Not-performed codes are not ordered: {', '.join(sorted(self.not_performed - set(self.codes)))}")

    @classmethod
    def for_panels(cls, policy, *panels, visit=0, not_performed=()):
        return cls(tuple(code for panel in panels for code in policy.data["panels"][panel]), visit,
                   frozenset(not_performed))


@dataclass(frozen=True)
class SimulatedVisit:
    case: CaseContext
    order: PanelOrder
    observations: tuple[Observation, ...]
    causes: dict = field(default_factory=dict)
    set_points: dict = field(default_factory=dict)
    redraws: dict = field(default_factory=dict)
    redraw_reasons: dict = field(default_factory=dict)


def model_root(policy) -> str:
    return f"{policy.data['model_id']}-r{policy.data['model_revision']}"


def measurement_policy_id(policy, code) -> str:
    method = "calculated" if policy.analytes[code]["role"] == "derived" else "measured"
    return f"{model_root(policy)}/{code}/{method}"


def _namespace(policy):
    return uuid5(NAMESPACE_URL, _PROJECT_URL + model_root(policy))


def _identity(policy, *parts):
    return str(uuid5(_namespace(policy), json.dumps(parts, separators=(",", ":"))))


def _hash_int(*parts):
    return int.from_bytes(sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()[:16], "big")


@dataclass(frozen=True)
class _Group:
    name: str
    members: tuple[str, ...]


class PanelSimulator:
    """Sample the frozen policy for one case and visit at a time."""

    def __init__(self, policy=None, calibration=None, *, seed: int):
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.policy = policy if policy is not None else load_policy()
        self.calibration = calibration if calibration is not None else load_calibration(self.policy)
        self.seed = seed
        data, analytes = self.policy.data, self.policy.analytes
        self._root = model_root(self.policy)
        self._codes = [code for codes in data["panels"].values() for code in codes]
        self._panel = {code: panel for panel, codes in data["panels"].items() for code in codes}
        self._formulas = policy_formulas(self.policy)
        self._latent = data["latent_variables"]
        self._factors = sorted(data["latent_factors"])
        self._loadings = {}
        for index, name in enumerate(self._factors):
            for code, loading in data["latent_factors"][name]["loadings"].items():
                self._loadings.setdefault(code, []).append((index, loading))
        self._composition = {code: name for name, item in data["compositions"].items() for code in item["codes"]}
        self._sampled = [code for code in self._codes
                         if "marginal" in analytes[code] and code not in self._composition] + sorted(self._latent)
        self._constituted = [code for code in self._codes if "generation" in analytes[code]]
        self._derived_order = _dependency_order(self._formulas)
        self._groups = self._build_groups()
        catalog = json.loads(_CATALOG_PATH.read_bytes())["terms"]
        self._names = {code: catalog[code]["names"]["en"][1] for code in self._codes}
        self._spread_cache = {}

    # Grouping: everything joined by a generation rule, formula, composition or hard constraint.
    def _build_groups(self):
        parent = {code: code for code in (*self._codes, *sorted(self._latent))}

        def find(code):
            while parent[code] != code:
                code = parent[code]
            return code

        def join(codes):
            roots = [find(code) for code in codes]
            for root in roots[1:]:
                parent[root] = roots[0]

        data = self.policy.data
        for code in self._constituted:
            generation = self.policy.analytes[code]["generation"]
            join([code, *generation.get("numerator", []), *generation.get("denominator", []),
                  *generation.get("terms", [])])
        for formula in self._formulas.values():
            join([formula.target, *formula.inputs])
        for item in data["compositions"].values():
            join(item["codes"])
        for constraint in data["constraints"]:
            if constraint["enforcement"] == "hard":
                join(constraint["codes"])
        members = {}
        for code in parent:
            members.setdefault(find(code), []).append(code)
        groups = []
        for codes in sorted(members.values(), key=lambda codes: self._order_key(codes[0])):
            codes = sorted(codes, key=self._order_key)
            name = next((self._composition[c] for c in codes if c in self._composition), None)
            name = name or next((_GROUP_NAMES[c] for c in codes if c in _GROUP_NAMES), codes[0])
            groups.append(_Group(name, tuple(codes)))
        return tuple(groups)

    def _order_key(self, code):
        return (0, self._codes.index(code), "") if code in self._panel else (1, 0, code)

    # -- distributions ---------------------------------------------------------------------------

    def _definition(self, code):
        return self._latent[code] if code in self._latent else self.policy.analytes[code]["marginal"]

    def _stratum(self, code, case):
        matches = [item for item in self._definition(code)["central_95"] if item["sex"] in (case.sex, "all")
                   and (not item.get("age_band") or item["age_band"][0] <= case.age_years <= item["age_band"][1])]
        if len(matches) != 1:
            raise ValueError(f"{code} has no single stratum for {case.sex}, age {case.age_years}")
        return matches[0]

    def _noise(self, code, sex):
        if code in self._latent:
            return 0.0, 0.0
        variation = self.policy.analytes[code]["biological_variation"]
        within = Decimal(by_sex(variation["cv_within_percent"], sex))
        return noise_sigma(within), noise_sigma(within / 2)

    def _spread(self, code, case):
        stratum = self._stratum(code, case)
        key = (code, case.sex, tuple(stratum.get("age_band") or ()))
        if key not in self._spread_cache:
            family = self._definition(code)["family"]
            low, high = float(Decimal(stratum["lower"])), float(Decimal(stratum["upper"]))
            within, analytical = self._noise(code, case.sex)
            if family == "lognormal":
                center, total = (math.log(low) + math.log(high)) / 2, (math.log(high) - math.log(low)) / 3.92
                remaining = total * total - within * within - analytical * analytical
            else:
                center, total = (low + high) / 2, (high - low) / 3.92
                relative = math.exp(within * within + analytical * analytical) - 1
                remaining = (total * total - center * center * relative) / (1 + relative)
            if remaining <= 0:
                raise ValueError(f"{code}: declared variation exceeds its marginal spread for {key[1:]}")
            self._spread_cache[key] = (family, center, total, math.sqrt(remaining))
        return self._spread_cache[key]

    def _shift(self, case, code):
        return self.policy.data["scenarios"][case.scenario]["shifts"].get(code, {}).get("z", 0)

    # -- set points (case stream) ----------------------------------------------------------------

    def _set_points(self, case):
        """Draw all of a case's set points jointly; redraw the whole case until every group is reportable.

        Rejection is joint (shared latent factors included), which samples the truncated joint distribution
        exactly. Redrawing only a unique part under a fixed high factor can loop and piles mass at the limits.
        """
        factors = Random(_hash_int(self._root, self.seed, "factors", case.case_id))
        streams = {code: Random(_hash_int(self._root, self.seed, "set-point", case.case_id, code))
                   for group in self._groups for code in group.members
                   if code in self._latent or code in self._composition or code in self._sampled}
        fitted = self.calibration["compositions"]
        redraws = {f"setpoint:{group.name}": 0 for group in self._groups}
        reasons = {}
        for _ in range(_MAX_ATTEMPTS):
            common = [factors.gauss(0.0, 1.0) for _ in self._factors]
            values, ratios = {}, {}
            for group in self._groups:
                for code in group.members:
                    if code not in streams:
                        continue
                    loadings = self._loadings.get(code, [])
                    shared = sum(loading * common[index] for index, loading in loadings)
                    z = shared + math.sqrt(1 - sum(loading * loading for _, loading in loadings)) * streams[code].gauss(0, 1)
                    if code in self._composition:
                        parameters = fitted[self._composition[code]]["parameters"][case.sex][code]
                        within, analytical = component_noise(self.policy.analytes[code], case.sex)
                        total = math.sqrt(parameters["sigma"] ** 2 + within * within + analytical * analytical)
                        ratios[code] = parameters["mu"] + total * self._shift(case, code) + parameters["sigma"] * z
                    else:
                        family, center, total, spread = self._spread(code, case)
                        value = center + total * self._shift(case, code) + spread * z
                        values[code] = math.exp(value) if family == "lognormal" else value
            failed = False
            for group in self._groups:
                members = {code: values[code] for code in group.members if code in values}
                reason = next((f"nonpositive:{code}" for code, value in members.items() if not value > 0), None)
                reason = reason or self._failure(self._evaluate(case, group, members, ratios, {})[1])
                if reason:
                    failed = True
                    redraws[f"setpoint:{group.name}"] += 1
                    counts = reasons.setdefault(f"setpoint:{group.name}", {})
                    counts[reason] = counts.get(reason, 0) + 1
            if not failed:
                break
        else:
            raise RuntimeError("No set point of this case was reportable")
        for name, item in self.policy.data["compositions"].items():
            values.update(zip(item["codes"], _softmax([ratios[code] for code in item["codes"]], item["total"])))
        return values, ratios, redraws, reasons

    # -- one visit of one coupled group (visit and measurement streams) ----------------------------

    def _evaluate(self, case, group, biological, ratios, errors):
        """Measured, constituted, composition and calculated values of one group from its biological state."""
        analytes, members = self.policy.analytes, set(group.members)
        biological = dict(biological)
        for code in self._constituted:
            if code in members:
                generation = analytes[code]["generation"]
                if generation["kind"] == "constituted_sum":
                    biological[code] = sum(biological[term] for term in generation["terms"])
                else:
                    value = float(Decimal(generation["factor"]))
                    for term in generation["numerator"]:
                        value *= biological[term]
                    for term in generation["denominator"]:
                        value /= biological[term]
                    biological[code] = value
        exact, printed = {}, {}
        for code in group.members:
            if code in self._panel and analytes[code]["role"] == "measured" and code not in self._composition:
                exact[code] = biological[code] * math.exp(self._noise(code, case.sex)[1] * errors.get(code, 0.0))
        components = [code for code in group.members if code in self._composition]
        if components:
            item = self.policy.data["compositions"][self._composition[components[0]]]
            logs = [ratios[code] + component_noise(analytes[code], case.sex)[1] * errors.get(code, 0.0)
                    for code in item["codes"]]
            parts = _softmax(logs, item["total"])
            exact.update(zip(item["codes"], parts))
            printed.update(zip(item["codes"], close_composition(parts, item["total"], item["quantum"])))
        for target in self._derived_order:
            if target in members:
                exact[target] = self._formulas[target].evaluate(exact)
        for code in exact:
            if code not in printed:
                printed[code] = round_half_up(exact[code], analytes[code]["quantum"])
        return exact, printed

    def _realize(self, case, visit, group, set_points, log_ratio):
        streams = {kind: Random(_hash_int(self._root, self.seed, kind, case.case_id, visit, group.name))
                   for kind in ("visit", "measurement")}
        analytes = self.policy.analytes
        sampled = [code for code in self._sampled if code in group.members]
        components = [code for code in group.members if code in self._composition]
        measured = [code for code in group.members if code in self._panel and analytes[code]["role"] == "measured"]
        reasons = {}
        for attempt in range(_MAX_ATTEMPTS):
            biological = {code: set_points[code] * math.exp(self._noise(code, case.sex)[0] * streams["visit"].gauss(0, 1))
                          for code in sampled}
            ratios = {code: log_ratio[code] + component_noise(analytes[code], case.sex)[0] * streams["visit"].gauss(0, 1)
                      for code in components}
            errors = {code: streams["measurement"].gauss(0, 1) for code in measured}
            exact, printed = self._evaluate(case, group, biological, ratios, errors)
            reason = self._failure(printed)
            if reason is None:
                return exact, printed, attempt, reasons
            reasons[reason] = reasons.get(reason, 0) + 1
        raise RuntimeError(f"{group.name}: no visit realization satisfied the support and hard constraints")

    def _failure(self, printed):
        """None when every printed value is reportable, else the first reason: support:<code> or a constraint id."""
        for code in sorted(printed, key=self._order_key):
            low, high = (Decimal(limit) for limit in self.policy.analytes[code]["support"])
            if not low <= printed[code] <= high:
                return f"support:{code}"
        for constraint in self.policy.data["constraints"]:
            codes = constraint["codes"]
            if constraint["enforcement"] != "hard" or not set(codes) <= printed.keys():
                continue
            if constraint["kind"] in ("component_le_total", "sum_le_total"):
                if sum(printed[code] for code in codes[:-1]) > printed[codes[-1]]:
                    return constraint["id"]
            elif constraint["kind"] == "sum_equals" and sum(printed[code] for code in codes) != Decimal(
                    constraint["total"]):
                return constraint["id"]
        return None

    # -- public entry point ----------------------------------------------------------------------

    def _check(self, case, order):
        scope = self.policy.data["scope"]
        if not isinstance(case.case_id, str) or not case.case_id.strip():
            raise ValueError("case_id must be a nonblank string")
        if case.sex not in scope["sexes"]:
            raise ValueError(f"Sex {case.sex!r} is outside the policy scope")
        low, high = scope["age_years"]
        if type(case.age_years) is not int or not low <= case.age_years <= high:
            raise ValueError(f"Age {case.age_years!r} is outside the policy scope {low}-{high}")
        if case.scenario not in self.policy.data["scenarios"]:
            raise ValueError(f"Scenario {case.scenario!r} is not declared by the policy")
        unknown = [code for code in order.codes if code not in self.policy.analytes]
        if unknown:
            raise ValueError(f"Codes not admitted by the panel policy: {', '.join(unknown)}")
        derived = [code for code in order.not_performed if self.policy.analytes[code]["role"] == "derived"]
        if derived:
            raise ValueError(f"Calculated codes cannot be marked not performed: {', '.join(sorted(derived))}")

    def simulate(self, case: CaseContext, order: PanelOrder) -> SimulatedVisit:
        self._check(case, order)
        set_points, log_ratio, redraws, reasons = self._set_points(case)
        exact, printed = {}, {}
        for group in self._groups:
            group_exact, group_printed, attempts, why = self._realize(case, order.visit, group, set_points, log_ratio)
            exact.update(group_exact)
            printed.update(group_printed)
            redraws[group.name] = attempts
            if why:
                reasons[group.name] = why
        ordered = set(order.codes)
        effective_at = f"{(_FIRST_DAY + timedelta(days=_VISIT_DAYS * order.visit)).isoformat()}T08:00:00Z"
        observations, causes = {}, {}

        def observation(code, result):
            panel = self._panel[code]
            return Observation(
                observation_id=_identity(self.policy, "observation", case.case_id, order.visit, code),
                specimen_id=_identity(self.policy, "specimen", case.case_id, order.visit, panel),
                loinc=code, loinc_version=LOINC_VERSION, catalog_name=self._names[code], effective_at=effective_at,
                status="cancelled" if isinstance(result, Absent) else "final",
                measurement_policy_id=measurement_policy_id(self.policy, code), result=result, panel_id=panel)

        for code in self._codes:
            if code in ordered and code not in self._formulas:
                if code in order.not_performed:
                    result, causes[code] = _absent("not_performed")[0], "not_performed"
                else:
                    result = Quantity(printed[code], self.policy.analytes[code]["unit"])
                observations[code] = observation(code, result)
        for target in self._derived_order:
            if target in ordered:
                formula = self._formulas[target]
                result, cause = derive(formula, {code: observations.get(code) for code in formula.inputs}, exact=exact)
                if cause is None and result.decimal != printed[target]:
                    raise AssertionError(f"{target}: calculated value differs from the realized value")
                if cause is not None:
                    causes[target] = cause
                observations[target] = observation(target, result)
        return SimulatedVisit(case, order, tuple(observations[code] for code in self._codes if code in observations),
                              causes, set_points, redraws, reasons)


def _dependency_order(formulas):
    """Calculated targets after every calculated input they use (independent of the policy's listing order)."""
    order, pending = [], dict(formulas)
    while pending:
        ready = [target for target, formula in pending.items()
                 if not any(code in pending for code in formula.inputs)]
        if not ready:
            raise ValueError("Calculated formulas form a cycle")
        for target in sorted(ready):
            order.append(target)
            del pending[target]
    return order


def _softmax(values, total):
    top = max(values)
    weights = [math.exp(value - top) for value in values]
    scale = float(Decimal(total)) / sum(weights)
    return [weight * scale for weight in weights]


# -- cohorts and designed edge cases -----------------------------------------------------------------

def cohort_case(policy, seed: int, index: int) -> CaseContext:
    """Draw sex, age and scenario for a cohort case from its own stream (authored coverage mixture)."""
    stream = Random(_hash_int(model_root(policy), seed, "cohort", index))
    sex = SEXES[stream.randrange(len(SEXES))]
    low, high = policy.data["scope"]["age_years"]
    age = stream.randint(low, high)
    point = Fraction(stream.getrandbits(53), 1 << 53)
    cumulative, scenario = Fraction(0), None
    for name, weight in policy.data["audit_plan"]["mixture_weights"].items():
        cumulative += Fraction(Decimal(weight))
        if point < cumulative:
            scenario = name
            break
    return CaseContext(_identity(policy, "case", seed, index), sex, age, scenario)


EDGE_CASES = (
    {"id": "rbc_not_performed", "case": "edge-red-cells", "sex": "female", "age_years": 52, "visit": 0,
     "panels": ("cbc",), "not_performed": ("789-8",),
     "description": "RBC count not performed: HCT, MCH and MCHC become typed absences, never backup values"},
    {"id": "rejected_cbc_specimen", "case": "edge-recollection", "sex": "male", "age_years": 67, "visit": 0,
     "panels": ("cbc",), "not_performed": ("6690-2", "789-8", "718-7", "787-2", "788-0", "777-3", "770-8", "736-9",
                                           "5905-5", "713-8", "706-2"),
     "description": "clotted specimen: every measured CBC result not performed"},
    {"id": "recollected_cbc_specimen", "case": "edge-recollection", "sex": "male", "age_years": 67, "visit": 1,
     "panels": ("cbc",), "not_performed": (), "description": "recollection on the next visit, same case set points"},
    {"id": "partial_differential", "case": "edge-partial-differential", "sex": "female", "age_years": 29, "visit": 0,
     "codes": ("6690-2", "770-8", "736-9"), "not_performed": (),
     "description": "only two differential parts reported; the residual stays nonnegative"},
    {"id": "calculated_index_without_sources", "case": "edge-mchc-alone", "sex": "male", "age_years": 41, "visit": 0,
     "codes": ("786-4",), "not_performed": (), "description": "MCHC ordered without HGB or HCT on the report"},
    {"id": "lipids_without_hdl", "case": "edge-lipids", "sex": "female", "age_years": 58, "visit": 0,
     "codes": ("2093-3", "2089-1", "2571-8"), "not_performed": (),
     "description": "lipid order without HDL: no component check applies to an unreported part"},
    {"id": "glucose_not_performed", "case": "edge-glucose", "sex": "male", "age_years": 35, "visit": 0,
     "panels": ("basic_chemistry",), "not_performed": ("2345-7",),
     "description": "glucose not performed inside a complete chemistry order"},
)


def _edge_visit(simulator, seed, item):
    policy = simulator.policy
    case = CaseContext(_identity(policy, "edge-case", seed, item["case"]), item["sex"], item["age_years"],
                       "reference_population")
    if "panels" in item:
        order = PanelOrder.for_panels(policy, *item["panels"], visit=item["visit"], not_performed=item["not_performed"])
    else:
        order = PanelOrder(item["codes"], item["visit"], frozenset(item["not_performed"]))
    return simulator.simulate(case, order)


def _line(visit: SimulatedVisit, edge_case=None) -> dict:
    case = visit.case
    return {"case_id": case.case_id, "visit": visit.order.visit, "sex": case.sex, "age_years": case.age_years,
            "scenario": case.scenario, "edge_case": edge_case,
            "observations": [observation_to_json(item) for item in visit.observations],
            "causes": dict(sorted(visit.causes.items())), "redraws": dict(sorted(visit.redraws.items())),
            "redraw_reasons": {key: dict(sorted(value.items())) for key, value in sorted(visit.redraw_reasons.items())},
            "set_points": dict(sorted(visit.set_points.items()))}


_WORKER = {}


def _start_worker(policy, calibration, seed):
    _WORKER["simulator"] = PanelSimulator(policy, calibration, seed=seed)


def _simulate_cases(task):
    seed, indices, visits = task
    simulator = _WORKER["simulator"]
    lines = []
    for index in indices:
        case = cohort_case(simulator.policy, seed, index)
        for visit in range(visits):
            order = PanelOrder.for_panels(simulator.policy, *simulator.policy.data["panels"], visit=visit)
            lines.append(_line(simulator.simulate(case, order)))
    return os.getpid(), lines


def simulate_cohort(count: int, seed: int, *, visits: int = 1, workers: int = 1, edge_cases: bool = False,
                    policy=None, calibration=None, chunk: int | None = None, runtime: dict | None = None) -> list[dict]:
    """Full-panel visits for `count` mixture cases (then the labeled edge cases), identical for any worker count.

    `runtime`, when given, receives the task count and how many distinct processes did the work.
    """
    if type(count) is not int or count < 0 or type(visits) is not int or visits < 1:
        raise ValueError("count must be nonnegative and visits positive")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    policy = policy if policy is not None else load_policy()
    calibration = calibration if calibration is not None else load_calibration(policy)
    chunk = chunk or max(1, min(64, -(-count // (workers * 4))))
    tasks = [(seed, range(start, min(start + chunk, count)), visits) for start in range(0, count, chunk)]
    lines, processes = [], set()
    if workers == 1 or len(tasks) <= 1:
        _start_worker(policy, calibration, seed)
        parts = map(_simulate_cases, tasks)
        for pid, part in parts:
            processes.add(pid)
            lines.extend(part)
    else:
        with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(policy, calibration, seed)) as pool:
            for pid, part in pool.map(_simulate_cases, tasks):
                processes.add(pid)
                lines.extend(part)
    if runtime is not None:
        runtime.update({"workers": workers, "tasks": len(tasks), "processes": len(processes)})
    if edge_cases:
        simulator = PanelSimulator(policy, calibration, seed=seed)
        lines.extend(_line(_edge_visit(simulator, seed, item), item["id"]) for item in EDGE_CASES)
    return lines
