#!/usr/bin/env python3
"""Audit a coherent panel cohort against the policy's predeclared hard and soft checks.

Exit 0 when every hard rule passes and the cohort conforms to the plan's shape, 1 when a hard rule
fails, 3 when the cohort does not conform (missing follow-ups, strata, scenarios or designed edge
cases, or with --require-plan-size a different report count), and 2 for usage, input or internal
errors. Soft results are reported in every written audit. The output file is never overwritten.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="Cohort directory with observations.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="New audit JSON file")
    parser.add_argument("--require-plan-size", action="store_true",
                        help="Treat a first-visit report count other than the plan's reports_per_seed as nonconforming")
    args = parser.parse_args(argv)
    from scripts.lib.panel_audit import audit_cohort
    from scripts.lib.panel_models import load_policy

    source = args.cohort / "observations.jsonl"
    try:
        if args.output.exists():
            raise ValueError(f"{args.output} already exists")
        digest = sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        policy = load_policy()

        def lines():
            with source.open(encoding="utf-8") as stream:
                for raw in stream:
                    yield json.loads(raw)

        report = audit_cohort(policy, lines())
    except Exception as exc:  # any failure to audit is an input or internal error, never a hard-rule result
        print(f"Audit error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.require_plan_size and not report["conformance"]["matches_plan_size"]:
        report["conformance"]["status"] = "nonconforming"
    report["conformance"]["plan_size_required"] = args.require_plan_size
    report["cohort"] = {"observations_sha256": digest.hexdigest()}
    receipt = args.cohort / "receipt.json"
    if receipt.exists():
        report["cohort"]["receipt_sha256"] = sha256(receipt.read_bytes()).hexdigest()
        report["cohort"]["settings"] = json.loads(receipt.read_bytes()).get("settings")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:  # LF on every platform
        stream.write(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"Hard gate {report['hard']['gate']}; cohort {report['conformance']['status']}; soft: " + "; ".join(
        f"{name} {value.get('summary', value.get('status'))}" for name, value in report["soft"].items()))
    if report["hard"]["gate"] != "pass":
        return 1
    return 0 if report["conformance"]["status"] == "conforming" else 3


if __name__ == "__main__":
    sys.exit(main())
