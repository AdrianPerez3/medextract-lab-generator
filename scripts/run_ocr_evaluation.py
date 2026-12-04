#!/usr/bin/env python3
"""Run an OCR adapter on input-only pages or replay saved scoring decisions."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.fresh_ocr_evaluation import run_fresh
from scripts.lib.ocr_evaluation_adapters import run_replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    fresh = commands.add_parser("fresh", help="Recognize hashed image pages from an input-only manifest")
    replay = commands.add_parser("replay", help="Score saved decisions without media or engines")
    for command in (fresh, replay):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    fresh.add_argument("--adapter-config", type=Path, required=True)
    replay.add_argument("--predictions", type=Path, required=True)
    replay.add_argument("--protocol", type=Path, required=True)
    replay.add_argument("--producer-receipt", type=Path,
                        help="Receipt of the fresh run that wrote the predictions, to attribute them to it")
    args = parser.parse_args(argv)
    try:
        if args.mode == "fresh":
            run_fresh(args.manifest, args.adapter_config, args.output)
        else:
            run_replay(args.manifest, args.predictions, args.protocol, args.output,
                       producer_receipt=args.producer_receipt)
    except (OSError, ValueError, ImportError, RuntimeError, OverflowError) as exc:
        print(f"OCR evaluation: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
