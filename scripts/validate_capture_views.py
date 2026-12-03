#!/usr/bin/env python3
"""Read back a capture-v1 bundle, optionally its projection, and optionally replay its rasters exactly."""

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.capture_bundle import exit_status, validate_capture_views


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Schema-v3 PDF source directory")
    parser.add_argument("--captures", type=Path, required=True, help="Capture-v1 bundle")
    parser.add_argument("--projection", type=Path, help="Projection bundle to recompute and compare")
    parser.add_argument("--verify-raster", action="store_true",
                        help="Rerender the retained PDF and require identical JPEG bytes and traces")
    parser.add_argument("--json-receipt", action="store_true", help="Write the machine-readable receipt to stdout")
    args = parser.parse_args(argv)
    for label, path in (("--dataset", args.dataset), ("--captures", args.captures), ("--projection", args.projection)):
        if path is not None and not path.is_dir():
            print(f"Capture validation: {label} must name an existing directory", file=sys.stderr)
            return 2
    receipt = validate_capture_views(args.dataset, args.captures, projection=args.projection,
                                     verify_raster=args.verify_raster)
    if args.json_receipt:  # LF UTF-8 bytes on every platform, as score_lab_rows.py writes its result
        sys.stdout.flush()
        text = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        sys.stdout.buffer.write(text.encode("utf-8"))
    else:
        for name, check in receipt["checks"].items():
            reason = f" ({check['reason']})" if "reason" in check else ""
            print(f"{name}: {check['status']}{reason}")
        print("PASSED" if receipt["passed"] else "NOT PASSED")
    return exit_status(receipt)


if __name__ == "__main__":
    sys.exit(main())
