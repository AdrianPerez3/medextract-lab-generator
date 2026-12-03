#!/usr/bin/env python3
"""Independently verify an evaluation split plan and write its crossing receipt.

The verifier re-derives every hard relation from the dataset files, computes its own components and checks that no
component, relation key or declared holdout crosses partitions. With --package it also checks that every SFT, DPO and
GRPO record references only images of reports assigned to its own split. It never imports the split builder.

Exit status: 0 when every check passes, 1 when the receipt records any crossing or failed check, and 2 when the inputs
cannot be verified (no receipt is written then).
"""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.split_verifier import verify_plan, write_receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, action="append", required=True,
                        help="Schema-v3 PDF dataset of the plan; repeat it in the plan's source order")
    parser.add_argument("--splits", type=Path, required=True, help="The plan's evaluation_splits.json")
    parser.add_argument("--policy", type=Path, required=True, help="The split policy the plan was built with")
    parser.add_argument("--package", type=Path, help="A v3 training package built from this single-dataset plan")
    parser.add_argument("--output", type=Path, required=True, help="Where to write crossing_receipt.json")
    args = parser.parse_args(argv)
    try:
        receipt = verify_plan(args.dataset, args.splits, args.policy, args.package)
        protected = [*args.dataset, args.splits, args.policy, *([args.package] if args.package else []),
                     *(args.splits.with_name(name) for name in ("split_receipt.json", "split_strata.json"))]
        write_receipt(args.output, receipt, protected=protected)
    except Exception as error:  # noqa: BLE001
        # Anything that stops verification exits 2, never 1, which is reserved for a recorded crossing.
        detail = error if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        print(f"Split verifier: {detail}", file=sys.stderr)
        return 2
    crossings = sum(receipt["crossings_by_relation"].values())
    print(f"Verified {receipt['reports']} reports in {receipt['components']['count']} components: "
          f"{crossings} hard crossings, {'passed' if receipt['passed'] else 'FAILED'}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
