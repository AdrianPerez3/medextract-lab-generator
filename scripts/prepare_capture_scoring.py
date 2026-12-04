#!/usr/bin/env python3
"""Build E3 protocol-v1 scoring inputs from verified capture projections, with a page crosswalk."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.capture_scoring import prepare_capture_scoring


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Schema-v3 PDF source directory")
    parser.add_argument("--view", nargs=3, action="append", required=True,
                        metavar=("LABEL", "CAPTURES", "PROJECTION"),
                        help="Condition label, capture bundle and its projection; give one or two")
    parser.add_argument("--output", type=Path, required=True, help="New or empty scoring directory")
    parser.add_argument("--verify-raster", action="store_true", help="Require exact replay of every view first")
    parser.add_argument("--status-contract", action="store_true",
                        help="Opt into the E3 status contract: row result kinds, absent-result status codes and the "
                             "profiles' status lexicon")
    args = parser.parse_args(argv)
    views = [(label, Path(captures), Path(projection)) for label, captures, projection in args.view]
    try:
        meta = prepare_capture_scoring(args.dataset, views, args.output, verify_raster=args.verify_raster,
                                       status_contract=args.status_contract)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Scoring preparation error: {exc}", file=sys.stderr)
        return 2
    print(f"Prepared {meta['pages']} scored pages from {len(meta['views'])} view condition(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
