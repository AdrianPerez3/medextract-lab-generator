#!/usr/bin/env python3
"""Render one shard of a generation plan in private staging; resume an interrupted shard with --resume."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Plan directory from plan_synthetic_dataset.py")
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New shard directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted render or reuse an identical published shard")
    args = parser.parse_args(argv)
    from scripts.lib.shard_output import render_shard

    try:
        receipt = render_shard(args.plan, args.shard_id, args.output, workers=args.workers, resume=args.resume)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Shard error: {exc}", file=sys.stderr)
        return 2
    print(f"Shard {receipt['shard_id']}: reports {receipt['start']}–{receipt['stop'] - 1} published")
    return 0


if __name__ == "__main__":
    sys.exit(main())
