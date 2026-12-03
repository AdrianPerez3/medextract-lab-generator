#!/usr/bin/env python3
"""Gate a source candidate with the portable recipient workflow and write platform_receipt.json.

Exit status: 0 when the receipt passed, 1 when a required step failed, 2 on a usage or environment error.
Run it with ``python -B`` (or with PYTHONDONTWRITEBYTECODE set): otherwise it refuses, because the bytecode Python
writes while the gate imports itself would land in the source before the gate records the tree.
"""

import sys

if __name__ == "__main__" and not sys.dont_write_bytecode:  # Checked before anything is imported from the source.
    import os
    import time

    # `python -m` has already cached this module's own bytecode before any of its code ran. Remove that one file
    # (and its __pycache__ folder, if this run created it and left it empty), so that a refused run leaves nothing.
    cached = getattr(globals().get("__spec__"), "cached", None)
    for leftover in (cached, os.path.dirname(cached)) if cached else ():
        try:
            if time.time() - os.stat(leftover).st_mtime < 10:
                (os.rmdir if os.path.isdir(leftover) else os.remove)(leftover)
        except OSError:
            pass
    print("platform gate: run with python -B, or set PYTHONDONTWRITEBYTECODE, so that Python writes no bytecode "
          "into the source", file=sys.stderr)
    sys.exit(2)

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.platform_gate import GateError, RECEIPT_NAME, run_gate  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True,
                        help="Checkout or extracted source archive to gate (its root holds SHA256SUMS)")
    parser.add_argument("--output", type=Path, required=True,
                        help="New, empty or previous gate output directory outside the source, "
                             "for the receipt and logs")
    parser.add_argument("--archive", type=Path,
                        help="Source ZIP the tree was extracted from; it is release-audited against the tree")
    parser.add_argument("--no-suite", action="store_true",
                        help="Skip the full test suite; the receipt's scope then says suite not run")
    args = parser.parse_args(argv)
    try:
        receipt = run_gate(args.source, args.output, suite=not args.no_suite, archive=args.archive)
    except (GateError, OSError) as exc:  # Setting up the source, output or scratch directory failed.
        print(f"platform gate: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    counts = receipt["counts"]
    print(f"platform gate: {'passed' if receipt['passed'] else 'FAILED'} ({counts['passed']} of {counts['steps']} "
          f"steps passed, {counts['failed']} failed); receipt: {args.output / RECEIPT_NAME}", file=sys.stderr)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
