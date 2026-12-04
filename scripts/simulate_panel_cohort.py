#!/usr/bin/env python3
"""Simulate a coherent adult routine-panel cohort into typed observations with an independently checked receipt.

Every case gets full CBC, basic chemistry and lipid orders on each visit; --edge-cases appends the
labeled designed cases (not-performed sources, rejected and recollected specimens, partial orders).
The output is published only when the independent checker finds no hard violation.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCHEMA = "coherent-panel-cohort-v1"
_SOURCES = ("scripts/simulate_panel_cohort.py", "scripts/lib/panel_simulation.py", "scripts/lib/panel_calibration.py",
            "scripts/lib/panel_models.py", "scripts/lib/panel_invariants.py", "scripts/lib/observations.py",
            "scripts/lib/resources/routine_panel_models.json", "scripts/lib/resources/routine_panel_calibration.json",
            "scripts/lib/resources/loinc_2_82.json", "src/paddle_ocr/dictionaries/data/reference_ranges.json")


def write_cohort(output: Path, *, count, seed, visits, workers, edge_cases):
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists")
    root = Path(__file__).resolve().parents[1]
    sources = {path: sha256((root / path).read_bytes()).hexdigest() for path in _SOURCES}
    partial = output.parent / f".{output.name}.partial"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        partial.mkdir()  # claims the output: a concurrent or interrupted run leaves this in place
    except FileExistsError:
        raise ValueError(f"{partial} exists: another run is writing this output, or an earlier run stopped; "
                         "remove it after checking") from None
    try:
        return _write(output, partial, sources, count=count, seed=seed, visits=visits, workers=workers,
                      edge_cases=edge_cases)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def _write(output, partial, sources, *, count, seed, visits, workers, edge_cases):
    from scripts.lib.panel_calibration import load_calibration
    from scripts.lib.panel_invariants import check_line
    from scripts.lib.panel_models import load_policy
    from scripts.lib import panel_simulation
    from scripts.lib.panel_simulation import CAUSES, EDGE_CASES, ROUNDING

    policy = load_policy()
    calibration = load_calibration(policy)
    runtime = {}
    lines = panel_simulation.simulate_cohort(count, seed, visits=visits, workers=workers, edge_cases=edge_cases,
                                             policy=policy, calibration=calibration, runtime=runtime)
    violations, causes, redraws = Counter(), Counter(), Counter()
    reasons = {}
    by_scenario = {}
    for line in lines:
        for violation in check_line(policy, line):
            violations[violation.rule] += 1
        causes.update(line["causes"].values())
        for key, value in line["redraws"].items():
            redraws[key] += value
            by_scenario.setdefault(line["scenario"], Counter())[key] += value
        for key, counts in line["redraw_reasons"].items():
            reasons.setdefault(key, Counter()).update(counts)
    payload = "".join(json.dumps(line, separators=(",", ":"), ensure_ascii=False) + "\n" for line in lines).encode()
    receipt = {
        "schema": SCHEMA,
        "settings": {"count": count, "seed": seed, "visits": visits, "edge_cases": edge_cases},
        "policy_sha256": policy.sha256, "calibration_sha256": calibration["sha256"],
        "model": f"{policy.data['model_id']} revision {policy.data['model_revision']} ({policy.data['status']})",
        "sources": sources,
        "rounding": ROUNDING, "absence_causes": CAUSES,
        "lines": len(lines), "edge_cases": len(EDGE_CASES) if edge_cases else 0,
        "observations": sum(len(line["observations"]) for line in lines),
        "observations_sha256": sha256(payload).hexdigest(),
        "absences_by_cause": dict(sorted(causes.items())),
        "redraws": dict(sorted(redraws.items())),
        "redraws_by_scenario": {name: dict(sorted(counter.items())) for name, counter in sorted(by_scenario.items())},
        "redraw_reasons": {key: dict(sorted(counter.items())) for key, counter in sorted(reasons.items())},
        "hard_violations": dict(sorted(violations.items())),
        "passed": not violations,
        "runtime": runtime,
    }
    if violations:
        raise RuntimeError(f"Independent check found hard violations: {dict(violations)}")
    (partial / "observations.jsonl").write_bytes(payload)
    (partial / "receipt.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    if output.exists():  # os.rename would silently replace an empty directory created during the run
        raise ValueError(f"{output} appeared while the cohort was being written; nothing was published")
    os.rename(partial, output)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New cohort directory")
    parser.add_argument("--count", type=int, required=True, help="Mixture cases")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--visits", type=int, default=1, help="Visits per mixture case (default 1)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--edge-cases", action="store_true", help="Append the labeled designed edge cases")
    args = parser.parse_args(argv)
    try:
        if args.count < 0 or args.seed < 0 or args.visits < 1 or args.workers < 1:
            raise ValueError("count and seed must be nonnegative; visits and workers positive")
        receipt = write_cohort(args.output, count=args.count, seed=args.seed, visits=args.visits,
                               workers=args.workers, edge_cases=args.edge_cases)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Cohort error: {exc}", file=sys.stderr)
        return 2 if not isinstance(exc, RuntimeError) else 1
    print(f"Wrote {receipt['lines']} visits ({receipt['observations']} observations); "
          f"observations {receipt['observations_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
