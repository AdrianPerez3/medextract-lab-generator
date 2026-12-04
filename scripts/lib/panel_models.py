"""D3: the versioned coherent adult routine-panel policy (CBC, basic chemistry, lipids).

Day 12 declares and validates the policy before any sampling: scope and strata, units and
reporting quanta inside the admitted demo envelopes, reference intervals with explicit
verification labels (verbatim, verbatim after a recomputed unit conversion, proxy measurand,
unverified secondary, not sourced), synthetic marginals, a closed leukocyte composition,
constituted quantities (hemoglobin, total cholesterol), dimensionally checked formulas,
hard and soft constraints, latent factors, authored scenarios and the predeclared audit plan.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

POLICY_PATH = Path(__file__).with_name("resources") / "routine_panel_models.json"
DEMO_RANGES_PATH = (Path(__file__).resolve().parents[2] / "src" / "paddle_ocr" / "dictionaries" / "data"
                    / "reference_ranges.json")
POLICY_SCHEMA_VERSION = 1
_TOP = {"policy_schema_version", "model_id", "model_revision", "status", "scope", "panels", "analytes",
        "compositions", "latent_variables", "formulas", "constraints", "latent_factors", "analytical_variation",
        "scenarios", "infeasible", "audit_plan", "sources", "notes"}
_PANELS = {"cbc", "basic_chemistry", "lipids"}
_ROLES = {"measured", "derived"}
_FAMILIES = {"normal", "lognormal", "composition_component"}
_SCENARIO_KINDS = {"reference_population", "authored_stress_scenario"}
_CONSTRAINT_KINDS = {"sum_equals", "component_le_total", "sum_le_total", "difference_window"}
_SOURCE_KINDS = {"article", "guideline", "book", "definition"}
_PROVIDES = {"reference_intervals", "decision_limits", "biological_variation", "analytical_rule", "formulas"}
_INTERVAL_STATUS = {"cited_verbatim", "cited_verbatim_proxy", "cited_unverified", "not_sourced"}
_VERIFICATION = {"verbatim", "verbatim_converted", "secondary_unverified"}
_SEXES = {"female", "male", "all"}
_MAX_SHIFT = 5

# Unit algebra: dimension exponents and the scale to a base unit (g, L, mol, dimensionless count/fraction).
_UNITS = {
    "g/dL": ({"mass": 1, "volume": -1}, Fraction(10)),
    "mg/dL": ({"mass": 1, "volume": -1}, Fraction(1, 100)),
    "pg": ({"mass": 1}, Fraction(1, 10**12)),
    "fL": ({"volume": 1}, Fraction(1, 10**15)),
    "%": ({}, Fraction(1, 100)),
    "10*6/uL": ({"volume": -1}, Fraction(10**12)),
    "10*3/uL": ({"volume": -1}, Fraction(10**9)),
    "mmol/L": ({"amount": 1, "volume": -1}, Fraction(1, 1000)),
}


def formula_factor(units: dict, numerator, denominator, target_unit: str) -> Decimal:
    """Return the constant so that target = factor × Π numerator / Π denominator in the declared units."""
    dimension, scale = Counter(), Fraction(1)
    for codes, sign in ((numerator, 1), (denominator, -1)):
        for code in codes:
            unit = units[code]
            if unit not in _UNITS:
                raise ValueError(f"Unsupported unit {unit!r} in a formula")
            exponents, unit_scale = _UNITS[unit]
            for name, power in exponents.items():
                dimension[name] += sign * power
            scale = scale * unit_scale if sign > 0 else scale / unit_scale
    target_dimension, target_scale = _UNITS[target_unit]
    if {k: v for k, v in dimension.items() if v} != target_dimension:
        raise ValueError(f"Formula dimension {dict(dimension)} does not give {target_unit}")
    factor = scale / target_scale
    return Decimal(factor.numerator) / Decimal(factor.denominator)


def _decimal(value, label):
    try:
        number = Decimal(value) if isinstance(value, str) else None
    except InvalidOperation:
        number = None
    if number is None or not number.is_finite():
        raise ValueError(f"{label} must be a finite decimal string")
    return number


def _quantum(value, code):
    number = _decimal(value, f"{code} quantum")
    if number <= 0 or number != Decimal(1).scaleb(number.adjusted()):
        raise ValueError(f"{code} quantum must be a positive power of ten")
    return number


def implied_correlation(policy):
    """Correlation implied by the latent factors among loaded variables (identity elsewhere)."""
    data = policy.data if hasattr(policy, "data") else policy
    factors = data["latent_factors"]
    codes = sorted({code for factor in factors.values() for code in factor["loadings"]})
    index = {code: i for i, code in enumerate(codes)}
    matrix = [[1.0 if i == j else 0.0 for j in range(len(codes))] for i in range(len(codes))]
    for factor in factors.values():
        loadings = factor["loadings"]
        for first, a in loadings.items():
            for second, b in loadings.items():
                if first != second:
                    matrix[index[first]][index[second]] += a * b
    return matrix, codes


def _check_sources(data):
    sources = data["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Policy needs a source registry")
    for key, source in sources.items():
        if (not isinstance(source, dict) or source.get("kind") not in _SOURCE_KINDS or not source.get("citation")
                or not source.get("verification") or not isinstance(source.get("provides"), list)
                or not set(source["provides"]) <= _PROVIDES or not source["provides"]):
            raise ValueError(f"Source {key} needs a kind, what it provides, a citation and a verification status")
        if source["kind"] in ("article", "guideline") and not (source.get("doi") or source.get("url")):
            raise ValueError(f"Source {key} needs a DOI or URL")
    return sources


def _require_source(sources, key, provides, label):
    if key not in sources or provides not in sources[key]["provides"]:
        raise ValueError(f"{label} cites a source that does not provide {provides.replace('_', ' ')}")


def _cv(value, label):
    values = value.values() if isinstance(value, dict) else [value]
    if isinstance(value, dict) and not set(value) <= _SEXES:
        raise ValueError(f"{label} partitions must be female, male or all")
    for item in values:
        if _decimal(item, label) <= 0:
            raise ValueError(f"{label} must be positive")


def _ranges(ranges, low, high, code, label, age_bands):
    """Bounds, partitions and coverage: both sexes, and every age band once a sex is age-partitioned."""
    if not isinstance(ranges, list) or not ranges:
        raise ValueError(f"{code} {label} needs at least one range")
    seen = Counter()
    for item in ranges:
        sex = item.get("sex")
        if sex not in _SEXES:
            raise ValueError(f"{code} {label} needs a sex partition")
        band = item.get("age_band")
        if band is not None and band not in age_bands:
            raise ValueError(f"{code} {label} uses an undeclared age band")
        key = (sex, tuple(band) if band else None)
        if seen[key]:
            raise ValueError(f"{code} {label} repeats a sex and age band")
        seen[key] += 1
        lower, upper = _decimal(item["lower"], code), _decimal(item["upper"], code)
        if not lower < upper or (low is not None and lower < low) or (high is not None and upper > high):
            raise ValueError(f"{code} {label} must lie inside the sampling support")
    sexes = {sex for sex, _ in seen}
    if sexes != {"all"} and sexes != {"female", "male"}:
        raise ValueError(f"{code} {label} must cover both sexes, or use one range for all")
    for sex in sexes:
        bands = {band for item_sex, band in seen if item_sex == sex}
        if bands != {None} and bands != {tuple(band) for band in age_bands}:
            raise ValueError(f"{code} {label} must cover every age band for the {sex} stratum")


def _partition(item):
    return item["sex"], tuple(item["age_band"]) if item.get("age_band") else (), item["lower"], item["upper"]


def _check_interval(code, interval, status, sources):
    source = interval.get("source")
    _require_source(sources, source, "reference_intervals", f"{code} reference interval")
    label = interval.get("verification")
    if label not in _VERIFICATION:
        raise ValueError(f"{code} reference interval needs a verification label")
    source_verified = sources[source]["verification"] == "verbatim"
    if source_verified != (label in ("verbatim", "verbatim_converted")):
        raise ValueError(f"{code} reference interval verification {label!r} disagrees with its source")
    original = interval.get("original")
    if label == "verbatim_converted":
        if (not isinstance(original, dict) or original.get("operation") not in ("multiply", "divide")
                or not original.get("unit")):
            raise ValueError(f"{code} converted interval needs its original value, unit and operation")
        factor = _decimal(original["factor"], f"{code} conversion factor")
        for key in ("lower", "upper"):
            raw = _decimal(original[key], f"{code} original {key}")
            value = raw * factor if original["operation"] == "multiply" else raw / factor
            stored = _decimal(interval[key], f"{code} {key}")
            if value.quantize(Decimal(1).scaleb(stored.as_tuple().exponent), rounding=ROUND_HALF_UP) != stored:
                raise ValueError(f"{code} converted {key} {stored} is not the recomputed conversion of {raw}")
    elif original is not None:
        raise ValueError(f"{code} interval with an original value must be labeled verbatim_converted")
    if status == "cited_verbatim_proxy" and not interval.get("measurand_proxy"):
        raise ValueError(f"{code} proxy interval must name the cited measurand")
    if status != "cited_verbatim_proxy" and interval.get("measurand_proxy"):
        raise ValueError(f"{code} interval names a proxy measurand, so its status must be cited_verbatim_proxy")


def _decision_endpoints(analyte):
    return {_decimal(limit[key], "decision limit") for limit in analyte.get("decision_limits", [])
            for key in ("lower", "upper") if key in limit}


def _check_analyte(code, analyte, context):
    envelopes, panels, sources, latent_variables, age_bands, compositions = context
    if code not in envelopes:
        raise ValueError(f"{code} is not an admitted demo code")
    envelope = envelopes[code]
    if analyte.get("unit") != envelope["unit"]:
        raise ValueError(f"{code} unit {analyte.get('unit')!r} differs from the admitted demo unit {envelope['unit']!r}")
    quantum = _quantum(analyte.get("quantum"), code)
    role = analyte.get("role")
    if role not in _ROLES:
        raise ValueError(f"{code} role must be measured or derived")
    if analyte.get("panel") not in panels or code not in panels[analyte["panel"]]:
        raise ValueError(f"{code} panel differs from the panel registry")
    low, high = (_decimal(value, f"{code} support") for value in analyte["support"])
    if not Decimal(str(envelope["min"])) <= low < high <= Decimal(str(envelope["max"])):
        raise ValueError(f"{code} support must lie inside the admitted demo envelope")
    if low % quantum or high % quantum:
        raise ValueError(f"{code} support limits must lie on the quantum grid")
    status, intervals = analyte.get("interval_status"), analyte.get("reference_intervals")
    if status not in _INTERVAL_STATUS or not isinstance(intervals, list):
        raise ValueError(f"{code} needs an interval status and a reference interval list")
    if (status == "not_sourced") != (not intervals):
        raise ValueError(f"{code} interval status disagrees with its reference intervals")
    if intervals:
        _ranges(intervals, low, high, code, "reference interval", age_bands)
        for interval in intervals:
            _check_interval(code, interval, status, sources)
        labels = {interval["verification"] for interval in intervals}
        if status in ("cited_verbatim", "cited_verbatim_proxy") and "secondary_unverified" in labels:
            raise ValueError(f"{code} is declared verbatim but cites an unverified interval")
        if status == "cited_unverified" and "secondary_unverified" not in labels:
            raise ValueError(f"{code} is declared unverified but every interval is verified")
    for limit in analyte.get("decision_limits", []):
        _require_source(sources, limit.get("source"), "decision_limits", f"{code} decision limit")
        bounds = [_decimal(limit[key], f"{code} decision limit") for key in ("lower", "upper") if key in limit]
        if not limit.get("label") or not bounds or (len(bounds) == 2 and bounds[0] > bounds[1]):
            raise ValueError(f"{code} decision limit needs a label and ordered bounds")
    marginal, generation = analyte.get("marginal"), analyte.get("generation")
    if role == "derived":
        if marginal is not None or generation is not None:
            raise ValueError(f"Derived analyte {code} is computed by its formula, not sampled")
    elif generation is not None:
        if marginal is not None:
            raise ValueError(f"Constituted analyte {code} cannot also have its own marginal")
        _require_source(sources, generation.get("source"), "formulas", f"{code} generation")
        units = {**{name: variable["unit"] for name, variable in latent_variables.items()},
                 **{name: envelopes[name]["unit"] for name in envelopes}}
        if generation.get("kind") == "constituted_product":
            names = [*generation["numerator"], *generation["denominator"]]
            if any(name not in units for name in names):
                raise ValueError(f"{code} generation uses an unknown input")
            expected = formula_factor(units, generation["numerator"], generation["denominator"], analyte["unit"])
            if _decimal(generation["factor"], f"{code} generation factor") != expected:
                raise ValueError(f"{code} generation factor must be {expected} for its units")
        elif generation.get("kind") == "constituted_sum":
            if not generation.get("terms") or any(units.get(name) != analyte["unit"] for name in generation["terms"]):
                raise ValueError(f"{code} sum terms must be known and share its unit")
        else:
            raise ValueError(f"{code} generation kind must be constituted_product or constituted_sum")
    else:
        family = marginal.get("family") if isinstance(marginal, dict) else None
        if family not in _FAMILIES or marginal.get("synthetic_assumption") is not True or not marginal.get("basis"):
            raise ValueError(f"{code} marginal must declare a family, a basis and its synthetic assumption")
        _ranges(marginal["central_95"], low, high, code, "marginal range", age_bands)
        if family == "lognormal" and any(_decimal(item["lower"], code) <= 0 for item in marginal["central_95"]):
            raise ValueError(f"{code} lognormal marginal needs strictly positive limits")
        if (family == "composition_component") != (code in compositions):
            raise ValueError(f"{code} composition_component family must match membership in a composition")
        basis = marginal["basis"]
        if status == "not_sourced":
            if "authored" not in basis:
                raise ValueError(f"{code} has no sourced interval, so its marginal must be declared as authored")
            endpoints = {_decimal(item[key], code) for item in marginal["central_95"] for key in ("lower", "upper")}
            if endpoints & _decision_endpoints(analyte):
                raise ValueError(f"{code} authored marginal shares an endpoint with a decision limit")
        elif basis.startswith("cited") and sorted(map(_partition, marginal["central_95"])) != sorted(
                map(_partition, intervals)):
            raise ValueError(f"{code} marginal claims a cited basis but differs from its cited intervals")
    expectation = analyte.get("audit_expectation")
    if expectation is not None:
        _ranges(expectation["central_95"], low, high, code, "audit expectation", age_bands)
    variation = analyte.get("biological_variation")
    if variation is not None:
        _cv(variation["cv_within_percent"], f"{code} cv_within_percent")
        _cv(variation["cv_between_percent"], f"{code} cv_between_percent")
        if variation.get("synthetic_assumption") is not True:
            _require_source(sources, variation.get("source"), "biological_variation", f"{code} biological variation")


def _check_shift(name, code, shift, analytes, latent_variables):
    target = analytes.get(code) or latent_variables.get(code)
    if target is None:
        raise ValueError(f"Scenario {name} shifts an unknown code {code}")
    if code in analytes and "marginal" not in target:
        raise ValueError(f"Scenario {name} shifts {code}, which is derived or constituted rather than sampled")
    z = shift.get("z") if isinstance(shift, dict) else None
    if type(z) not in (int, float) or not isfinite(z) or abs(z) > _MAX_SHIFT or set(shift) != {"z"}:
        raise ValueError(f"Scenario {name} shift z for {code} must be a finite number within ±{_MAX_SHIFT}")


def validate_policy(data: dict) -> dict:
    """Validate a policy document and return its analytes keyed by LOINC."""
    if not isinstance(data, dict) or data.keys() != _TOP:
        missing = sorted(_TOP - data.keys()) if isinstance(data, dict) else []
        raise ValueError(f"Policy fields differ from schema v1 (missing: {', '.join(missing) or 'none'})")
    if data["policy_schema_version"] != POLICY_SCHEMA_VERSION or type(data["model_revision"]) is not int:
        raise ValueError("Unsupported policy schema or revision")
    if data["status"] != "draft-unreviewed":
        raise ValueError("Policy status can only be draft-unreviewed until a recorded laboratory review exists")
    sources = _check_sources(data)
    envelopes = json.loads(DEMO_RANGES_PATH.read_bytes())
    panels = data["panels"]
    if set(panels) != _PANELS:
        raise ValueError("Policy panels must be cbc, basic_chemistry and lipids")
    analytes = data["analytes"]
    panel_codes = [code for codes in panels.values() for code in codes]
    if len(panel_codes) != len(set(panel_codes)) or set(panel_codes) != set(analytes):
        raise ValueError("Every analyte belongs to exactly one declared panel")
    ldl = analytes.get("2089-1", {})
    if ldl.get("role") != "measured" or "generation" in ldl or "marginal" not in ldl:
        raise ValueError("LDL 2089-1 is method-unspecified; it must be sampled, never calculated or constituted")
    age_bands = data["scope"]["age_bands"]
    latent_variables = data["latent_variables"]
    for name, variable in latent_variables.items():
        if (variable.get("unit") not in _UNITS or variable.get("family") not in ("normal", "lognormal")
                or variable.get("synthetic_assumption") is not True or not variable.get("basis")):
            raise ValueError(f"Latent variable {name} needs a unit, a family, a basis and its synthetic assumption")
        _ranges(variable["central_95"], None, None, name, "latent range", age_bands)
        if variable["family"] == "lognormal" and any(_decimal(i["lower"], name) <= 0 for i in variable["central_95"]):
            raise ValueError(f"Latent variable {name} lognormal range needs strictly positive limits")
    members = {}
    for name, composition in data["compositions"].items():
        if (composition.get("synthetic_assumption") is not True or _decimal(composition.get("total"), name) <= 0
                or not composition.get("codes")):
            raise ValueError(f"Composition {name} needs codes, a positive total and its synthetic assumption")
        _quantum(composition.get("quantum"), name)
        for code in composition["codes"]:
            if code in members or code not in analytes or analytes[code]["unit"] != composition.get("unit"):
                raise ValueError(f"Composition {name} member {code} is unknown, repeated or in another unit")
            members[code] = name
    context = (envelopes, panels, sources, latent_variables, age_bands, members)
    for code, analyte in analytes.items():
        _check_analyte(code, analyte, context)
    formulas = data["formulas"]
    targets = Counter()
    for name, formula in formulas.items():
        target = formula.get("target")
        inputs = [*formula["numerator"], *formula["denominator"]]
        if target not in analytes or any(code not in analytes for code in inputs):
            raise ValueError(f"Formula {name} references an unknown code")
        if analytes[target]["role"] != "derived":
            raise ValueError(f"Formula {name} must target a derived analyte")
        units = {code: analytes[code]["unit"] for code in inputs}
        expected = formula_factor(units, formula["numerator"], formula["denominator"], analytes[target]["unit"])
        if _decimal(formula["factor"], f"{name} factor") != expected:
            raise ValueError(f"Formula {name} factor must be {expected} for its units")
        _require_source(sources, formula.get("source"), "formulas", f"Formula {name}")
        targets[target] += 1
    for code, analyte in analytes.items():
        if analyte["role"] == "derived" and targets[code] != 1:
            raise ValueError(f"Derived analyte {code} needs exactly one formula")
    for constraint in data["constraints"]:
        codes = constraint.get("codes", [])
        if (constraint.get("kind") not in _CONSTRAINT_KINDS
                or constraint.get("enforcement") not in ("hard", "soft_audit")
                or not codes or any(code not in analytes for code in codes)):
            raise ValueError(f"Constraint {constraint.get('id')} has an unknown kind, enforcement or code")
        if len({analytes[code]["unit"] for code in codes}) != 1:
            raise ValueError(f"Constraint {constraint['id']} combines codes with different units")
        if constraint["kind"] == "sum_equals":
            matching = [c for c in data["compositions"].values() if set(c["codes"]) == set(codes)]
            if (len(matching) != 1 or _decimal(constraint.get("total"), constraint["id"])
                    != _decimal(matching[0]["total"], constraint["id"])):
                raise ValueError(f"Constraint {constraint['id']} total must equal its composition total")
        if constraint["kind"] == "difference_window":
            lower, upper = (_decimal(value, constraint["id"]) for value in constraint.get("window", []))
            if not lower < upper:
                raise ValueError(f"Constraint {constraint['id']} window must be ordered")
    communality = Counter()
    for name, factor in data["latent_factors"].items():
        if factor.get("synthetic_assumption") is not True or not factor.get("rationale"):
            raise ValueError(f"Latent factor {name} must be a documented synthetic assumption")
        for code, loading in factor["loadings"].items():
            if code not in latent_variables and "marginal" not in analytes.get(code, {}):
                raise ValueError(f"Latent factor {name} loads {code}, which has no sampled marginal")
            if type(loading) not in (int, float) or not isfinite(loading) or not -1 < loading < 1:
                raise ValueError(f"Latent factor {name} loading for {code} must lie strictly between -1 and 1")
            communality[code] += loading * loading
    if any(value >= 1 for value in communality.values()):
        raise ValueError("Latent loading communality must stay below 1 for every variable")
    for name, scenario in data["scenarios"].items():
        if scenario.get("kind") not in _SCENARIO_KINDS:
            raise ValueError(f"Scenario {name} must be a reference population or an authored stress scenario")
        if scenario["kind"] == "reference_population" and scenario.get("shifts"):
            raise ValueError(f"Reference scenario {name} cannot shift values")
        for code, shift in scenario.get("shifts", {}).items():
            _check_shift(name, code, shift, analytes, latent_variables)
    for item in data["infeasible"]:
        if any(name not in data["scenarios"] for name in item.get("scenarios", [])) or not item.get("reason"):
            raise ValueError("Infeasible declarations name known scenarios and give a reason")
    analytical = data["analytical_variation"]
    _require_source(sources, analytical.get("source"), "analytical_rule", "Analytical variation")
    if analytical.get("synthetic_assumption") is not True:
        raise ValueError("Analytical variation must be marked as a synthetic application of its rule")
    plan = data["audit_plan"]
    if not {"seeds", "reports_per_seed", "min_evaluable_per_stratum", "hard", "soft"} <= plan.keys():
        raise ValueError("audit_plan lacks seeds, size, minimum counts or hard and soft checks")
    weights = {name: _decimal(value, "mixture weight") for name, value in plan.get("mixture_weights", {}).items()}
    if (set(weights) != set(data["scenarios"]) or any(value < 0 for value in weights.values())
            or sum(weights.values()) != 1):
        raise ValueError("audit_plan mixture weights must be nonnegative, cover every scenario and sum to 1")
    if any(not item.get("target") or not item.get("tolerance") for item in (*plan["hard"], *plan["soft"])):
        raise ValueError("audit_plan checks need a target and a tolerance")
    return analytes


@dataclass(frozen=True)
class PanelPolicy:
    data: dict
    sha256: str
    analytes: dict
    demo_ranges_path: Path = DEMO_RANGES_PATH


def load_policy(path: Path = POLICY_PATH) -> PanelPolicy:
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    analytes = validate_policy(data)
    return PanelPolicy(data, sha256(raw).hexdigest(), analytes)
