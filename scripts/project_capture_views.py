#!/usr/bin/env python3
"""Publish versioned page, row and cell polygons for a validated capture-v1 bundle."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.capture_bundle import project_capture_views


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Validated schema-v3 PDF source directory")
    parser.add_argument("--captures", type=Path, required=True, help="Capture-v1 bundle made from that dataset")
    parser.add_argument("--output", type=Path, required=True, help="New or empty projection directory")
    parser.add_argument("--verify-raster", action="store_true",
                        help="Require exact PDFium/JPEG replay on the pinned runtime before publishing")
    args = parser.parse_args(argv)
    try:
        meta = project_capture_views(args.dataset, args.captures, args.output, verify_raster=args.verify_raster)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Projection error: {exc}", file=sys.stderr)
        return 2
    counts = meta["counts"]
    print(f"Projected {meta['views']} views from {meta['reports']} reports: {counts['rows']} rows, "
          f"{counts['rows_eligible']} tuple-eligible, {counts['cells_partial']} partial and "
          f"{counts['cells_outside'] + counts['cells_degenerate']} empty cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
