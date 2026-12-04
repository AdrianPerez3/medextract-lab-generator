"""D3 hard invariants for coherent panel observations, checked independently of the sampler.

Only the frozen policy and the typed observations are read; nothing is imported from the sampler
or its calibration. Calculated results are checked by exact interval arithmetic over the printed
inputs: every true input lies within half a declared quantum of its printed value, so a correct
calculated result lies within the formula's range over those intervals plus half its own quantum.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

from .observations import Absent, Censored, Quantity, parse_observation_v3

DATA_ABSENT_REASON = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
_CATALOG_PATH = Path(__file__).with_name("resources") / "loinc_2_82.json"
# The documented absence contract, restated here on purpose rather than imported from the sampler:
# cause -> HL7 data-absent-reason, in the order the causes take precedence for a calculated code.
EXPECTED_REASONS = {
    "not_performed": "not-performed", "source_not_ordered": "not-performed", "source_absent": "not-performed",
    "source_censored": "unknown", "source_not_quantity": "unsupported", "source_unit_mismatch": "error",
    "source_specimen_mismatch": "error", "zero_denominator": "not-a-number", "source_out_of_domain": "not-applicable",
    "result_out_of_support": "error",
}


@lru_cache(maxsize=1)
def _catalog():
    data = json.loads(_CATALOG_PATH.read_bytes())
    return data["version"], {code: term["names"]["en"][1] for code, term in data["terms"].items()}


@dataclass(frozen=True)
class Violation:
    rule: str
    code: str
    detail: str


def _half(quantum) -> Fraction:
    return Fraction(Decimal(quantum)) / 2


def _quantity(observation):
    return observation is not None and isinstance(observation.result, Quantity)


def check_visit(policy, observations) -> list[Violation]:
    analytes, data = policy.analytes, policy.data
    violations, by_code = [], {}

    def flag(rule, code, detail):
        violations.append(Violation(rule, code, detail))

    identifiers = set()
    for item in observations:
        if item.observation_id in identifiers:
            flag("duplicate_id", item.loinc, f"observation_id {item.observation_id} is reused")
        identifiers.add(item.observation_id)
        if item.loinc not in analytes:
            flag("unknown_code", item.loinc, "code is not in the panel policy")
        elif item.loinc in by_code:
            flag("duplicate", item.loinc, "code reported twice in one visit")
        else:
            by_code[item.loinc] = item
    root = f"{data['model_id']}-r{data['model_revision']}"
    version, names = _catalog()
    panel_of = {code: panel for panel, codes in data["panels"].items() for code in codes}
    specimens, times = {}, {item.effective_at for item in by_code.values()}
    if len(times) > 1:
        flag("effective_at", ",".join(sorted(by_code)), f"one visit carries {len(times)} effective times")
    for code, item in by_code.items():
        analyte = analytes[code]
        method = "calculated" if analyte["role"] == "derived" else "measured"
        if item.measurement_policy_id != f"{root}/{code}/{method}":
            flag("method", code, f"expected {root}/{code}/{method}, got {item.measurement_policy_id}")
        if item.panel_id != panel_of[code]:
            flag("panel", code, f"panel {item.panel_id!r} instead of {panel_of[code]!r}")
        specimens.setdefault(item.panel_id, set()).add(item.specimen_id)
        if item.loinc_version != version or item.catalog_name != names.get(code):
            flag("catalog_name", code, "catalog name or LOINC version differs from the bundled catalog")
        result = item.result
        if isinstance(result, Quantity) and item.status != "final":
            flag("status", code, f"a printed value has status {item.status!r}")
        if isinstance(result, Quantity):
            if result.ucum != analyte["unit"]:
                flag("unit", code, f"{result.ucum} instead of {analyte['unit']}")
            if result.decimal.as_tuple().exponent != Decimal(analyte["quantum"]).as_tuple().exponent:
                flag("quantum", code, f"{result.decimal} is not printed at {analyte['quantum']}")
            low, high = (Decimal(value) for value in analyte["support"])
            if not low <= result.decimal <= high:
                flag("support", code, f"{result.decimal} outside {low}-{high}")
        elif isinstance(result, Absent):
            if item.status != "cancelled" or result.reason_system != DATA_ABSENT_REASON:
                flag("absence", code, "absent results are cancelled and carry an HL7 data-absent-reason")
        else:
            flag("result_kind", code, f"{result.kind} results are not produced by this policy")
    for panel, ids in specimens.items():
        if len(ids) > 1:
            flag("specimen", panel, f"one panel order uses {len(ids)} specimens")
    for formula in data["formulas"].values():
        target = by_code.get(formula["target"])
        if not _quantity(target):
            continue
        code = formula["target"]
        inputs = [*formula["numerator"], *formula["denominator"]]
        sources = [by_code.get(name) for name in inputs]
        if not all(_quantity(source) for source in sources):
            flag("derived_without_sources", code, "a calculated value is printed without all its sources")
            continue
        if len({source.specimen_id for source in sources} | {target.specimen_id}) != 1:
            flag("derived_specimen", code, "calculated from a different specimen")
            continue
        if any(source.result.ucum != analytes[name]["unit"] for name, source in zip(inputs, sources)):
            continue  # already reported as a unit violation
        intervals = {name: (Fraction(source.result.decimal) - _half(analytes[name]["quantum"]),
                            Fraction(source.result.decimal) + _half(analytes[name]["quantum"]))
                     for name, source in zip(inputs, sources)}
        if any(low <= 0 for low, _ in intervals.values()):
            flag("derived_formula", code, "an input interval reaches zero, so the formula is unbounded")
            continue
        low = high = Fraction(Decimal(formula["factor"]))
        for name in formula["numerator"]:
            low, high = low * intervals[name][0], high * intervals[name][1]
        for name in formula["denominator"]:
            low, high = low / intervals[name][1], high / intervals[name][0]
        half, printed = _half(analytes[code]["quantum"]), Fraction(target.result.decimal)
        if not low - half <= printed <= high + half:
            flag("derived_formula", code, f"{target.result.decimal} outside [{float(low - half):.4f}, "
                                          f"{float(high + half):.4f}] from the printed inputs")
    for constraint in data["constraints"]:
        if constraint["enforcement"] != "hard":
            continue
        codes = constraint["codes"]
        present = {name: by_code[name].result.decimal for name in codes if _quantity(by_code.get(name))}
        if constraint["kind"] == "sum_equals":
            total = Decimal(constraint["total"])
            if present and (sum(present.values()) != total if len(present) == len(codes)
                            else sum(present.values()) > total):
                flag(constraint["id"], ",".join(codes), f"parts sum to {sum(present.values())} against {total}")
        elif constraint["kind"] in ("component_le_total", "sum_le_total") and len(present) == len(codes):
            if sum(present[name] for name in codes[:-1]) > present[codes[-1]]:
                flag(constraint["id"], ",".join(codes), "parts exceed the printed total")
    return violations


def _calculation_causes(policy, by_code, formula):
    """The causes that justify a calculated code's absence given the printed sources (empty: none does)."""
    analytes = policy.analytes
    inputs = [*formula["numerator"], *formula["denominator"]]
    sources = [by_code.get(code) for code in inputs]
    results = [source.result if source is not None else None for source in sources]
    checks = (
        ("source_not_ordered", any(source is None for source in sources)),
        ("source_absent", any(isinstance(result, Absent) for result in results)),
        ("source_censored", any(isinstance(result, Censored) for result in results)),
        ("source_not_quantity", not all(isinstance(result, Quantity) for result in results)),
    )
    for cause, applies in checks:
        if applies:
            return {cause}
    if any(result.ucum != analytes[code]["unit"] for code, result in zip(inputs, results)):
        return {"source_unit_mismatch"}
    if len({source.specimen_id for source in sources}) != 1:
        return {"source_specimen_mismatch"}
    printed = {code: result.decimal for code, result in zip(inputs, results)}
    if any(printed[code] == 0 for code in formula["denominator"]):
        return {"zero_denominator"}
    if any(not Decimal(analytes[code]["support"][0]) <= printed[code] <= Decimal(analytes[code]["support"][1])
           for code in inputs):
        return {"source_out_of_domain"}
    low = high = Fraction(Decimal(formula["factor"]))
    for code in formula["numerator"]:
        low, high = low * (Fraction(printed[code]) - _half(analytes[code]["quantum"])), \
            high * (Fraction(printed[code]) + _half(analytes[code]["quantum"]))
    for code in formula["denominator"]:
        low, high = low / (Fraction(printed[code]) + _half(analytes[code]["quantum"])), \
            high / (Fraction(printed[code]) - _half(analytes[code]["quantum"]))
    target = analytes[formula["target"]]
    half = _half(target["quantum"])
    support = [Fraction(Decimal(limit)) for limit in target["support"]]
    return {"result_out_of_support"} if low - half < support[0] or high + half > support[1] else set()


def check_printed_absences(policy, observations) -> list[Violation]:
    """Justify every absence in one printed visit from the printed sources alone (no recorded causes needed).

    A measured code may only be absent as not performed. A calculated code may be absent only when its printed
    sources leave it uncalculable, and its reason must be the one the documented contract gives for that cause.
    """
    by_code = {item.loinc: item for item in observations}
    formulas = {formula["target"]: formula for formula in policy.data["formulas"].values()}
    violations = []
    for code, item in by_code.items():
        if not isinstance(item.result, Absent) or code not in policy.analytes:
            continue
        allowed = _calculation_causes(policy, by_code, formulas[code]) if code in formulas else {"not_performed"}
        if not any(EXPECTED_REASONS[cause] == item.result.reason for cause in allowed):
            violations.append(Violation("unjustified_absence", code, f"reason {item.result.reason!r} is not justified "
                                                                     f"by the printed sources ({sorted(allowed)})"))
    return violations


def check_line(policy, line: dict) -> list[Violation]:
    """Check one cohort line: typed parsing, hard invariants and one justified, recorded cause per absence."""
    observations = [parse_observation_v3(record) for record in line["observations"]]
    violations = check_visit(policy, observations)
    by_code = {item.loinc: item for item in observations}
    absent = {item.loinc for item in observations if isinstance(item.result, Absent)}
    causes = line.get("causes", {})
    for code in sorted(absent - causes.keys()):
        violations.append(Violation("unaccounted_absence", code, "absent result without a recorded cause"))
    for code in sorted(causes.keys() - absent):
        violations.append(Violation("orphan_cause", code, "recorded cause without an absent result"))
    formulas = {formula["target"]: formula for formula in policy.data["formulas"].values()}
    for code in sorted(absent & causes.keys()):
        if code not in policy.analytes:
            continue
        cause, reason = causes[code], by_code[code].result.reason
        allowed = _calculation_causes(policy, by_code, formulas[code]) if code in formulas else {"not_performed"}
        if cause not in allowed or EXPECTED_REASONS.get(cause) != reason:
            violations.append(Violation("absence_cause", code, f"cause {cause!r} with reason {reason!r} is not "
                                                               f"justified (expected one of {sorted(allowed)})"))
    return violations


def anion_gap(observations):
    """Na - (Cl + total CO2) in mmol/L when all three are printed quantities, else None (soft audit only)."""
    values = {item.loinc: item.result for item in observations}
    parts = [values.get(code) for code in ("2951-2", "2075-0", "2028-9")]
    if not all(isinstance(part, Quantity) and part.ucum == "mmol/L" for part in parts):
        return None
    return parts[0].decimal - parts[1].decimal - parts[2].decimal
