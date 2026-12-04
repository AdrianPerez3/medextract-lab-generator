#!/usr/bin/env python3
"""Score the E3a registered-page row and decision protocol."""

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.lab_row_scoring import score_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Ordered reference page JSONL")
    parser.add_argument("--predictions", type=Path, required=True, help="Ordered decision page JSONL")
    parser.add_argument("--protocol", type=Path, required=True, help="Versioned scoring protocol JSON")
    parser.add_argument("--baseline", type=Path, help="Optional baseline decisions on the same pages")
    parser.add_argument("--summary", action="store_true", help="Omit per-page row and proposal evidence")
    args = parser.parse_args(argv)
    try:
        result = score_evaluation(args.manifest, args.predictions, protocol=args.protocol, baseline=args.baseline)
        if args.summary:
            del result["pages"]
        payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Row scoring: {exc}", file=sys.stderr)
        return 2
    sys.stdout.buffer.write(payload.encode("utf-8") + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
