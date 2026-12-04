#!/usr/bin/env python3
"""Merge every verified shard of a generation plan into one validated schema-v2 dataset."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True, help="Published shard directories")
    parser.add_argument("--output", type=Path, required=True, help="New or empty dataset directory")
    args = parser.parse_args(argv)
    from scripts.lib.shard_output import merge_shards

    try:
        metadata = merge_shards(args.plan, args.shards, args.output)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Merge error: {exc}", file=sys.stderr)
        return 2
    print(f"Merged {metadata['count']} reports from {len(metadata['generation_plan']['shards'])} shards into "
          f"{args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
