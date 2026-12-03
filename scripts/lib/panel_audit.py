"""D3 Day 14: aggregate audit of coherent panel cohorts against the policy's predeclared audit plan.

Reads only the frozen policy and cohort lines (typed observations plus the sampler's recorded causes
and redraw reasons); nothing is imported from the sampler or its calibration. Hard rules come from
the independent checker; soft checks follow the frozen audit protocol (Day 14 evidence folder):
exact order-statistic intervals for quantiles, Wilson intervals for shares, Fisher-z intervals for
within-stratum correlations and a log-scale interval for repeat variation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
import math

from .observations import Quantity, parse_observation_v3
from .panel_invariants import anion_gap, check_line
from .panel_models import implied_correlation

Z = 1.959963984540054
HARD_PLAN = {"support": ["support"], "quantum": ["quantum"],
             "derived_formula": ["derived_formula", "derived_without_sources"],
             "differential_sum": ["differential_sum"], "component_le_total": ["hdl_le_total", "ldl_hdl_le_total"]}
_CBC_MEASURED = ("6690-2", "789-8", "718-7", "787-2", "788-0", "777-3", "770-8", "736-9", "5905-5", "713-8", "706-2")
_INDICES_ABSENT = {"4544-3": "source_absent", "785-6": "source_absent", "786-4": "source_absent"}
# The designed edge cases' expected absences, restated here rather than imported from the sampler.
EXPECTED_EDGE_CAUSES = {
    "rbc_not_performed": {"789-8": "not_performed", **_INDICES_ABSENT},
    "rejected_cbc_specimen": {**{code: "not_performed" for code in _CBC_MEASURED}, **_INDICES_ABSENT},
    "recollected_cbc_specimen": {},
    "partial_differential": {},
    "calculated_index_without_sources": {"786-4": "source_not_ordered"},
    "lipids_without_hdl": {},
    "glucose_not_performed": {"2345-7": "not_performed"},
}
LEGACY_BASELINE = {"source": "MedExtract-generator-implementation-plan-2026-11-27/evidence/BASELINE-AND-SOURCES.md",
                   "normal_adult_reports_with_a_flag": [2767, 3109],
                   "glucose_triglyceride_pearson": {"pooled": [0.5164, 4632], "diabetes_t2": [0.0344, 804],
                                                    "normal_adult": [-0.0251, 1471]},
                   "complete_differentials_summing_to_100": [1415, 1415]}


# -- statistics --------------------------------------------------------------------------------------

def quantile_rank(n: int, p) -> int:
    """1-based rank of the empirical p-quantile: ceil(p·n), computed exactly."""
    return max(1, math.ceil(Fraction(str(p)) * n))


def _binomial_cdf(n, p):
    p = float(Fraction(str(p)))
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p)
            + (n - k) * math.log1p(-p) for k in range(n + 1)]
    top = max(logs)
    weights = [math.exp(value - top) for value in logs]
    total, running, cdf = sum(weights), 0.0, []
    for weight in weights:
        running += weight
        cdf.append(running / total)
    return cdf


def quantile_ci_ranks(n: int, p, level=0.95) -> tuple[int, int]:
    """Distribution-free interval for the p-quantile: order statistics from binomial(n, p) quantiles."""
    alpha = (1 - level) / 2
    cdf = _binomial_cdf(n, p)
    low = next(k for k, value in enumerate(cdf) if value >= alpha)
    high = next(k for k, value in enumerate(cdf) if value >= 1 - alpha) + 1
    return max(1, low), min(n, high)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    share = k / n
    centre = (share + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(share * (1 - share) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def fisher_ci(r: float, n: int) -> tuple[float, float]:
    if n <= 3 or abs(r) >= 1:
        return -1.0, 1.0
    centre, half = math.atanh(r), Z / math.sqrt(n - 3)
    return math.tanh(centre - half), math.tanh(centre + half)


def pearson(pairs) -> float:
    pairs = list(pairs)
    n = len(pairs)
    if n < 3:
        return float("nan")
    mx, my = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    syy = sum((y - my) ** 2 for _, y in pairs)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def repeat_sd(pairs):
    """Within-case log-scale SD from first and repeat visit: sqrt(mean(d²)/2); zero values are excluded."""
    differences, excluded = [], 0
    for first, second in pairs:
        if first <= 0 or second <= 0:
            excluded += 1
            continue
        differences.append(math.log(float(second)) - math.log(float(first)))
    n = len(differences)
    return (math.sqrt(sum(d * d for d in differences) / n / 2) if n else float("nan")), n, excluded


def quantile_check(values, p, *, target, quantum, width, known, min_n=200) -> dict:
    n = len(values)
    tolerance = Decimal(quantum) + Decimal(width) / 20
    result = {"n": n, "target": str(target), "tolerance": str(tolerance)}
    if n < min_n:
        return {**result, "status": "underpowered"}
    ordered = sorted(values)
    estimate = ordered[quantile_rank(n, p) - 1]
    low_rank, high_rank = quantile_ci_ranks(n, p)
    low, high = ordered[low_rank - 1], ordered[high_rank - 1]
    within = abs(estimate - Decimal(target)) <= tolerance
    if Decimal(target) - tolerance <= low and high <= Decimal(target) + tolerance:
        robustness = "robust"
    elif high < Decimal(target) - tolerance or low > Decimal(target) + tolerance:
        robustness = "robust_fail"
    else:
        robustness = "inconclusive"
    if known:
        status = "known_deviation_not_reproduced" if within else "known_deviation"
    else:
        status = "pass" if within else "fail"
    return {**result, "estimate": str(estimate), "ci95": [str(low), str(high)], "status": status,
            "robustness": robustness}


def _share(k, n, budget, min_n):
    low, high = wilson(k, n)
    if budget is None:
        status = "reported"
    else:
        status = "underpowered" if n < min_n else ("pass" if k <= budget * n else "fail")
    return {"redrawn": k, "n": n, "share": round(k / n, 6) if n else None, "wilson95": [round(low, 6), round(high, 6)],
            "budget": budget, "status": status}


def _summary(results):
    return dict(sorted(Counter(item["status"] for item in results).items()))


def _robustness(results):
    return dict(sorted(Counter(item.get("robustness", "not_evaluated") for item in results).items()))


# -- cohort reading ----------------------------------------------------------------------------------

def _compact(line, set_point_codes=()):
    values = {}
    for record in line["observations"]:
        observation = parse_observation_v3(record)
        if isinstance(observation.result, Quantity):
            values[observation.loinc] = observation.result.decimal
    reasons = set()
    for counts in line.get("redraw_reasons", {}).values():
        reasons.update(counts)
    return {"case": line["case_id"], "visit": line["visit"], "sex": line["sex"], "age": line["age_years"],
            "scenario": line["scenario"], "edge": line["edge_case"], "values": values, "reasons": reasons,
            "causes": dict(line.get("causes", {})),
            "set_points": {code: line["set_points"][code] for code in set_point_codes
                           if code in line.get("set_points", {})},
            "anion_gap": anion_gap([parse_observation_v3(r) for r in line["observations"]
                                    if r["loinc"] in ("2951-2", "2075-0", "2028-9")])}


def _band(policy, age):
    for band in policy.data["scope"]["age_bands"]:
        if band[0] <= age <= band[1]:
            return tuple(band)
    raise ValueError(f"Age {age!r} is outside the policy's age bands")


def _range(entries, sex, age):
    matches = [e for e in entries if e["sex"] in (sex, "all")
               and (not e.get("age_band") or e["age_band"][0] <= age <= e["age_band"][1])]
    return (Decimal(matches[0]["lower"]), Decimal(matches[0]["upper"])) if len(matches) == 1 else None


# -- the audit ---------------------------------------------------------------------------------------

def audit_cohort(policy, lines) -> dict:
    data, analytes = policy.data, policy.analytes
    plan = data["audit_plan"]
    min_n = plan["min_evaluable_per_stratum"]
    codes = [code for panel in data["panels"].values() for code in panel]
    matrix, loaded = implied_correlation(policy)
    printable = [code for code in loaded if code in analytes and "marginal" in analytes[code]]
    pairs = [(a, b, matrix[loaded.index(a)][loaded.index(b)]) for i, a in enumerate(printable)
             for b in printable[i + 1:] if abs(matrix[loaded.index(a)][loaded.index(b)]) > 1e-12]
    pair_codes = sorted({code for a, b, _ in pairs for code in (a, b)})
    violations, rows, checked = Counter(), [], 0
    for line in lines:
        checked += 1
        for violation in check_line(policy, line):
            violations[violation.rule] += 1
        rows.append(_compact(line, pair_codes))
    hard = {"gate": "pass" if not violations else "fail", "violations": dict(sorted(violations.items())),
            "lines_checked": checked,
            "plan_rules": {rule: sum(violations[name] for name in names) for rule, names in HARD_PLAN.items()}}

    mixture = [row for row in rows if not row["edge"]]
    first = [row for row in mixture if row["visit"] == 0]
    repeat = {row["case"]: row for row in mixture if row["visit"] == 1}
    reference = [row for row in first if row["scenario"] == "reference_population"]
    stratum_keys = [(sex, tuple(band)) for sex in sorted(data["scope"]["sexes"]) for band in data["scope"]["age_bands"]]
    strata = {key: [] for key in stratum_keys}
    for row in reference:
        strata[(row["sex"], _band(policy, row["age"]))].append(row)

    def label(key):
        return f"{key[0]} {key[1][0]}-{key[1][1]}"

    known = {(item["analyte"], item["stratum"], item["quantile"]) for item in plan["known_development_deviations"]}
    matched_known = set()

    def quantiles(code, entries):
        results = []
        for key in stratum_keys:
            sex, band = key
            values = [row["values"][code] for row in strata[key] if code in row["values"]]
            bounds = _range(entries, sex, band[0])
            for p, name, target in (("0.025", "2.5", bounds[0]), ("0.975", "97.5", bounds[1])):
                is_known = (code, sex, name) in known
                if is_known:
                    matched_known.add((code, sex, name))
                check = quantile_check(values, p, target=target, quantum=analytes[code]["quantum"],
                                       width=bounds[1] - bounds[0], known=is_known, min_n=min_n)
                results.append({"analyte": code, "stratum": label(key), "quantile": name, **check})
        return results

    reference_quantiles = [r for code in codes if "marginal" in analytes[code]
                           for r in quantiles(code, analytes[code]["marginal"]["central_95"])]
    emergent = []
    for code in codes:
        analyte = analytes[code]
        if analyte["role"] == "derived" or "generation" in analyte:
            entries = analyte.get("audit_expectation", {}).get("central_95") or analyte["reference_intervals"]
            emergent.extend(quantiles(code, entries))

    def redraw_rates(rows_, budget):
        results = []
        for code in codes:
            k = sum(f"support:{code}" in row["reasons"] for row in rows_)
            results.append({"analyte": code, **_share(k, len(rows_), budget, min_n)})
        return results

    def constraint_rates(rows_):
        reasons = sorted({reason for row in rows_ for reason in row["reasons"] if not reason.startswith("support:")})
        return {reason: _share(sum(reason in row["reasons"] for row in rows_), len(rows_), None, 0)
                | {"budget": "none declared"} for reason in reasons}

    stress = sorted(name for name, item in data["scenarios"].items() if item["kind"] != "reference_population")
    scenario_results = []
    for scenario in stress:
        members = [row for row in first if row["scenario"] == scenario]
        scenario_results.extend({"scenario": scenario, **item} for item in redraw_rates(members, 0.05))
    gaps = [row["anion_gap"] for row in reference if row["anion_gap"] is not None]
    outside = sum(gap < 3 or gap > 20 for gap in gaps)

    def scale(code, value):
        family = analytes[code]["marginal"]["family"]
        if family == "normal":
            return float(value)
        return math.log(float(value)) if value > 0 else None

    def correlations(source):
        results = []
        for a, b, implied in pairs:
            for key in stratum_keys:
                points = []
                for row in strata[key]:
                    if a in row[source] and b in row[source]:
                        x, y = scale(a, Decimal(str(row[source][a]))), scale(b, Decimal(str(row[source][b])))
                        if x is not None and y is not None:
                            points.append((x, y))
                n = len(points)
                item = {"pair": [a, b], "stratum": label(key), "implied": round(implied, 6), "n": n}
                if n < min_n:
                    results.append({**item, "status": "underpowered"})
                    continue
                r = pearson(points)
                low, high = fisher_ci(r, n)
                results.append({**item, "r": round(r, 4), "fisher95": [round(low, 4), round(high, 4)],
                                "status": "pass" if abs(r - implied) <= 0.10 else "fail"})
        return results

    latent_results = correlations("values")

    repeat_results = []
    for code in codes:
        variation = analytes[code]["biological_variation"]
        for sex in data["scope"]["sexes"]:
            within = variation["cv_within_percent"]
            cv = float(Decimal(within[sex] if isinstance(within, dict) else within)) / 100
            target = math.sqrt(math.log1p(cv * cv) + math.log1p(cv * cv / 4))
            couples = [(row["values"][code], repeat[row["case"]]["values"][code]) for row in reference
                       if row["sex"] == sex and row["case"] in repeat and code in row["values"]
                       and code in repeat[row["case"]]["values"]]
            estimate, n, excluded = repeat_sd(couples)
            item = {"analyte": code, "sex": sex, "n": n, "excluded_zero": excluded, "target_log_sd": round(target, 6)}
            if n < min_n:
                repeat_results.append({**item, "status": "underpowered"})
                continue
            ratio = estimate / target
            spread = Z / math.sqrt(2 * n)
            repeat_results.append({**item, "log_sd": round(estimate, 6), "ratio": round(ratio, 4),
                                   "ratio95": [round(ratio * math.exp(-spread), 4), round(ratio * math.exp(spread), 4)],
                                   "status": "pass" if 0.85 <= ratio <= 1.15 else "fail"})

    soft = {
        "reference_quantiles": {"summary": _summary(reference_quantiles), "robustness": _robustness(reference_quantiles),
                                "results": reference_quantiles},
        "emergent_quantiles": {"summary": _summary(emergent), "robustness": _robustness(emergent), "results": emergent},
        "reference_redraw_rate": {"summary": _summary(results := redraw_rates(reference, 0.01)), "results": results,
                                  "constraint_rejections_not_budgeted": constraint_rates(reference)},
        "scenario_redraw_rate": {"summary": _summary(scenario_results), "results": scenario_results,
                                 "constraint_rejections_not_budgeted": {
                                     scenario: constraint_rates([row for row in first if row["scenario"] == scenario])
                                     for scenario in stress}},
        "anion_gap_window": {"outside": outside, **_share(outside, len(gaps), 0.03, min_n)},
        "latent_pairs": {"summary": _summary(latent_results), "results": latent_results},
        "repeat_variation": {"summary": _summary(repeat_results), "results": repeat_results},
    }
    edge_rows = [row for row in rows if row["edge"]]
    found = Counter(row["edge"] for row in edge_rows)
    mismatches = sorted({row["edge"] for row in edge_rows
                         if EXPECTED_EDGE_CAUSES.get(row["edge"]) != row["causes"]} | {
        name for name in EXPECTED_EDGE_CAUSES if found[name] != 1} | set(found) - set(EXPECTED_EDGE_CAUSES))
    by_edge = {row["edge"]: row for row in edge_rows}
    if {"rejected_cbc_specimen", "recollected_cbc_specimen"} <= set(by_edge) and not (
            by_edge["rejected_cbc_specimen"]["case"] == by_edge["recollected_cbc_specimen"]["case"]
            and (by_edge["rejected_cbc_specimen"]["visit"], by_edge["recollected_cbc_specimen"]["visit"]) == (0, 1)):
        mismatches = sorted(set(mismatches) | {"recollected_cbc_specimen"})
    missing_follow_up = sum(row["case"] not in repeat for row in first)
    empty = [label(key) for key in stratum_keys if not strata[key]]
    missing_scenarios = [name for name in data["scenarios"] if not any(row["scenario"] == name for row in first)]
    unmatched = sorted(f"{a} {s} {q}" for a, s, q in known - matched_known)
    conformance = {
        "plan_reports_per_seed": plan["reports_per_seed"], "first_visit_reports": len(first),
        "matches_plan_size": len(first) == plan["reports_per_seed"],
        "follow_up": {"cases_without_follow_up": missing_follow_up, "status": "fail" if missing_follow_up else "pass"},
        "strata": {"declared": [label(key) for key in stratum_keys], "empty": empty,
                   "status": "fail" if empty else "pass"},
        "scenarios": {"missing": missing_scenarios, "status": "fail" if missing_scenarios else "pass"},
        "edge_cases": {"expected": sorted(EXPECTED_EDGE_CAUSES), "found": dict(sorted(found.items())),
                       "mismatches": mismatches, "status": "fail" if mismatches else "pass"},
        "known_deviations": {"unmatched": unmatched, "status": "fail" if unmatched else "pass"},
    }
    conformance["status"] = "conforming" if all(
        item["status"] == "pass" for item in conformance.values() if isinstance(item, dict)) else "nonconforming"
    set_point_results = correlations("set_points")
    supplementary = {
        "predeclared": False,
        "note": "added after the independent audit-code review and before the formal run (AUDIT-PROTOCOL-ADDENDUM.md); "
                "it does not change any predeclared check or its pass or fail rule",
        "latent_pairs_set_points": {
            "description": "the same pairs and strata on the sampler-recorded set points (before within-person and "
                           "analytical variation and, for the differential, closure to 100); the implied correlation "
                           "refers to this level",
            "summary": _summary(set_point_results), "results": set_point_results},
    }
    return {
        "policy_sha256": policy.sha256,
        "conformance": conformance,
        "supplementary": supplementary,
        "population": {"lines": len(rows), "first_visit_reports": len(first), "follow_up_pairs": sum(
                           row["case"] in repeat for row in first),
                       "edge_cases": sum(1 for row in rows if row["edge"]),
                       "scenarios": dict(sorted(Counter(row["scenario"] for row in first).items())),
                       "reference_strata": {label(key): len(strata[key]) for key in stratum_keys},
                       "min_evaluable_per_stratum": min_n},
        "hard": hard, "soft": soft, "external_targets": "untested: none licensed in revision 1",
        "diagnostics": _diagnostics(policy, codes, first, reference, rows),
        "expert_review_gate": "pending: no laboratory-medicine review recorded; no clinical plausibility is claimed",
    }


def _display_range(policy, code, sex, age):
    analyte = policy.analytes[code]
    if "marginal" in analyte:
        return _range(analyte["marginal"]["central_95"], sex, age)
    return _range(analyte["reference_intervals"] or analyte["audit_expectation"]["central_95"], sex, age)


def _diagnostics(policy, codes, first, reference, rows):
    analytes = policy.analytes
    per_code, any_flag = Counter(), 0
    for row in reference:
        flagged = False
        for code, value in row["values"].items():
            low, high = _display_range(policy, code, row["sex"], row["age"])
            if value < low or value > high:
                per_code[code] += 1
                flagged = True
        any_flag += flagged
    n = len(reference)
    rates = {code: round(per_code[code] / n, 5) if n else None for code in codes}
    independent = 1 - math.prod(1 - (rate or 0) for rate in rates.values())
    categories = {}
    for code in codes:
        limits = analytes[code].get("decision_limits")
        if not limits:
            continue
        table = defaultdict(Counter)
        for row in first:
            value = row["values"].get(code)
            if value is None:
                continue
            labels = [limit["label"] for limit in limits
                      if ("lower" not in limit or value >= Decimal(limit["lower"]))
                      and ("upper" not in limit or value <= Decimal(limit["upper"]))]
            table[row["scenario"]][labels[0] if labels else "none"] += 1
        categories[code] = {scenario: dict(sorted(counter.items())) for scenario, counter in sorted(table.items())}

    def association(rows_):
        points = [(math.log(float(r["values"]["2345-7"])), math.log(float(r["values"]["2571-8"]))) for r in rows_
                  if "2345-7" in r["values"] and "2571-8" in r["values"]]
        r = pearson(points)
        low, high = fisher_ci(r, len(points))
        return {"r": round(r, 4), "n": len(points), "fisher95": [round(low, 4), round(high, 4)]}

    absences = {"mixture": Counter(), "edge_cases": Counter()}
    for row in rows:
        absences["edge_cases" if row["edge"] else "mixture"].update(row["causes"].values())
    return {
        "flags": {"reference_reports": n, "reports_with_a_flag": any_flag,
                  "share_with_a_flag": round(any_flag / n, 4) if n else None,
                  "expected_if_independent": round(independent, 4), "per_analyte_outside_share": rates,
                  "expected_per_analyte": 0.05, "legacy_baseline": LEGACY_BASELINE["normal_adult_reports_with_a_flag"]},
        "decision_categories": categories,
        "glucose_triglyceride": {"pooled": association(first),
                                 "type2_diabetes": association([r for r in first if r["scenario"] == "type2_diabetes"]),
                                 "reference_population": association(reference),
                                 "legacy_baseline": LEGACY_BASELINE["glucose_triglyceride_pearson"]},
        "absences": {key: dict(sorted(value.items())) for key, value in absences.items()},
        "legacy_baseline_source": LEGACY_BASELINE["source"],
    }
