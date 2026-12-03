"""D3 composition calibration bound to the frozen panel policy.

The policy declares each leukocyte differential component's central 95% as a target and a
logistic-normal composition closed to 100.0. This module fits the per-component log-ratio
location and spread (set-point level, with the declared within-person and analytical noise
included) so that each closed component's 2.5th and 97.5th percentiles meet those targets,
and records what was achieved. A zero lower target means "prints 0.0 at the 2.5th percentile",
so it is fitted at half a reporting quantum.

The fit reproduces the sampler's truncation: set points whose closed parts print outside a
component's support are rejected, and each visit takes the first of a few independent noise
replicates whose printed parts are all reportable (the sampler redraws until one is). Coupling
with other groups through shared latent factors is not modelled here.
"""

from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path

CALIBRATION_PATH = Path(__file__).with_name("resources") / "routine_panel_calibration.json"
CALIBRATION_SCHEMA_VERSION = 1
SEXES = ("female", "male")
FIT = {"draws": 200_000, "seed": 13, "iterations": 120, "visit_replicates": 4}


def noise_sigma(cv_percent) -> float:
    """Log-scale spread of a multiplicative lognormal error with the given coefficient of variation."""
    cv = float(Decimal(cv_percent)) / 100
    return math.sqrt(math.log1p(cv * cv))


def by_sex(value, sex):
    return value[sex] if isinstance(value, dict) else value


def component_noise(analyte, sex):
    within = by_sex(analyte["biological_variation"]["cv_within_percent"], sex)
    return noise_sigma(within), noise_sigma(Decimal(within) / 2)


def _target(analyte, sex, half_quantum):
    ranges = [item for item in analyte["marginal"]["central_95"] if item["sex"] in (sex, "all")]
    if len(ranges) != 1:
        raise ValueError("Composition targets must have one range per sex")
    lower, upper = (float(Decimal(ranges[0][key])) for key in ("lower", "upper"))
    return max(lower, half_quantum), upper


def fit_compositions(policy, *, draws=FIT["draws"], seed=FIT["seed"], iterations=FIT["iterations"],
                     visit_replicates=FIT["visit_replicates"]) -> dict:
    import numpy as np

    result = {}
    for name, composition in sorted(policy.data["compositions"].items()):
        codes = composition["codes"]
        total, quantum = float(Decimal(composition["total"])), Decimal(composition["quantum"])
        parameters, achieved = {}, {}
        for index, sex in enumerate(SEXES):
            analytes = [policy.analytes[code] for code in codes]
            targets = np.array([_target(a, sex, float(quantum) / 2) for a in analytes])
            noise = np.array([component_noise(a, sex) for a in analytes])
            supports = np.array([[float(Decimal(limit)) for limit in a["support"]] for a in analytes])
            generator = np.random.Generator(np.random.PCG64([seed, index]))
            z = generator.standard_normal((draws, len(codes)))
            visit, measurement = (generator.standard_normal((visit_replicates, draws, len(codes))) for _ in range(2))
            log_low, log_high = np.log(targets[:, 0]), np.log(targets[:, 1])
            mu, sigma = (log_low + log_high) / 2, (log_high - log_low) / 3.92
            step = float(quantum)

            def close(y):
                y = y - y.max(axis=-1, keepdims=True)
                parts = np.exp(y)
                return parts * (total / parts.sum(axis=-1, keepdims=True))

            def reportable(parts):
                printed = np.floor(parts / step + 0.5) * step
                return ((printed >= supports[:, 0] - 1e-9) & (printed <= supports[:, 1] + 1e-9)).all(axis=-1)

            def quantiles(mu, sigma):
                point = mu + sigma * z
                keep = reportable(close(point))
                parts = close(point + noise[:, 0] * visit + noise[:, 1] * measurement)
                ok = reportable(parts)
                first = ok.argmax(axis=0)
                keep &= ok.any(axis=0)
                chosen = parts[first, np.arange(draws)][keep]
                return np.percentile(chosen, [2.5, 97.5], axis=0)

            for _ in range(iterations):
                low, high = np.log(quantiles(mu, sigma))
                sigma = sigma * np.sqrt((log_high - log_low) / (high - low))
                mu = mu + 0.5 * ((log_low + log_high) - (low + high)) / 2
                mu -= mu.mean()
            mu, sigma = np.round(mu, 6), np.round(sigma, 6)
            low, high = quantiles(mu, sigma)
            parameters[sex] = {code: {"mu": float(m), "sigma": float(s)} for code, m, s in zip(codes, mu, sigma)}
            achieved[sex] = {code: {"target": [float(t[0]), float(t[1])], "achieved": [round(float(a), 4),
                                                                                    round(float(b), 4)]}
                             for code, t, a, b in zip(codes, targets, low, high)}
        result[name] = {"parameters": parameters, "achieved_exact_percentiles": achieved}
    return result


def build_calibration(policy, **fit) -> dict:
    settings = {**FIT, **fit}
    return {
        "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
        "policy_sha256": policy.sha256,
        "model_id": policy.data["model_id"], "model_revision": policy.data["model_revision"],
        "method": "per-sex fixed-point fit of log-ratio location and spread on common random numbers "
                  "(numpy PCG64), damped location step, spread scaled by the log-width ratio; zero lower "
                  "targets fitted at half a reporting quantum; set points outside the supports rejected and "
                  "each visit takes its first reportable noise replicate, as the sampler does",
        "fit": settings,
        "compositions": fit_compositions(policy, **settings),
        "synthetic_assumption": True,
    }


def load_calibration(policy, path: Path = CALIBRATION_PATH) -> dict:
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data.get("calibration_schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError("Unsupported calibration schema")
    if data.get("policy_sha256") != policy.sha256:
        raise ValueError("Calibration was fitted to a different panel policy")
    for name, composition in policy.data["compositions"].items():
        parameters = data["compositions"].get(name, {}).get("parameters", {})
        for sex in SEXES:
            entry = parameters.get(sex, {})
            if set(entry) != set(composition["codes"]) or any(
                    not math.isfinite(item["mu"]) or not item["sigma"] > 0 for item in entry.values()):
                raise ValueError(f"Calibration for {name} ({sex}) does not cover its components")
    data["sha256"] = sha256(raw).hexdigest()
    return data


if __name__ == "__main__":  # pragma: no cover - regeneration entry point
    import sys

    from scripts.lib.panel_models import load_policy

    sys.stdout.write(json.dumps(build_calibration(load_policy()), indent=2, sort_keys=True) + "\n")
