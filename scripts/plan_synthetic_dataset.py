#!/usr/bin/env python3
"""Compose a schema-v2 run once into a canonical, sharded generation plan (no media is rendered)."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_RENDER_OPTIONS = ("--output", "--workers")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Other options are the generator's own generation settings, for example "
                                    "--count, --seed, --format, --dpi, --tiers or --min-loinc-coverage.")
    parser.add_argument("--plan", type=Path, required=True, help="New or empty plan directory")
    parser.add_argument("--shard-size", type=int, required=True, help="Reports per shard")
    args, rest = parser.parse_known_args(argv)
    for option in _RENDER_OPTIONS:
        if any(item == option or item.startswith(option + "=") for item in rest):
            print(f"Plan error: {option} belongs to rendering and merging, not to the plan", file=sys.stderr)
            return 2
    import generate_complete_synthetic as generator
    from scripts.lib.generation_plan import create_plan

    try:
        settings = generator.parse_args(["--output", "unused", "--workers", "1", *rest])
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        header = create_plan(settings, args.plan, shard_size=args.shard_size)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Plan error: {exc}", file=sys.stderr)
        return 2
    print(f"Planned {header['count']} reports in {len(header['shards'])} shards; plan {header['plan_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
