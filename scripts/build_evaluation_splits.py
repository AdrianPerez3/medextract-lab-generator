#!/usr/bin/env python3
"""Plan group-aware evaluation splits for one or several audited v3 PDF datasets."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_evaluation_artifacts import _object, audit_dataset
from scripts.lib.dataset_output import staged_output
from scripts.lib.evaluation_source import PdfSplitSource, combined_split_records, output_destination
from scripts.lib.evaluation_splits import assignment_bytes, build_splits, canonical_bytes, coheld_components
from scripts.lib.split_strata import DEFAULT_MIN_STRATUM_GROUPS, source_strata, stratum_report


def _audit_binding(audit, source, count):
    counters = ("expected_reports", "failure_count", "pdf_cell_mismatches", "ambiguous_words")
    if (type(audit.get("audit_schema_version")) is not int or audit["audit_schema_version"] != 1
            or type(audit.get("dataset_schema_version")) is not int or audit["dataset_schema_version"] != 3
            or any(type(audit.get(key)) is not int for key in counters)
            or audit.get("passed") is not True or audit.get("expected_reports") != count
            or audit.get("failures") != []
            or audit.get("failure_count") != 0 or audit.get("pdf_cell_mismatches") != 0
            or audit.get("ambiguous_words") != 0):
        raise ValueError("A passing E1 schema-v3 PDF audit is required")
    if audit.get("source") != source:
        raise ValueError("Audit metadata or manifest digest differs from the current input")
    observed, checks = audit.get("observed"), audit.get("checks")
    oracle = audit.get("pdf_oracle")
    fields = ("reports", "pdfs", "pdf_pages", "pages", "visible_rows", "coordinate_files", "pdf_cells_checked", "cells")
    if (not isinstance(observed, dict) or not isinstance(checks, dict)
            or not isinstance(oracle, dict) or oracle.get("name") != "poppler"
            or any(type(observed.get(key)) is not int or observed[key] < 1 for key in fields)
            or any(not isinstance(checks.get(name), dict) or checks[name].get("status") != "pass"
                   for name in ("manifest", "labels", "media", "geometry", "pdf_cells"))
            or observed["reports"] != count or observed["pdfs"] != count
            or observed["pdf_pages"] != observed["pages"] or observed["coordinate_files"] != count
            or observed["pdf_cells_checked"] != observed["cells"] or observed["cells"] < 1):
        raise ValueError("The E1 receipt must cover every PDF page and Poppler result cell")
    return observed


def _verified_audit(pdf, audit_receipt):
    """Bind one dataset to a passing E1 audit and its native v3 validation; return the audit bytes and native report."""
    source, count = pdf.source, pdf.meta["count"]
    if audit_receipt is None:
        audit = audit_dataset(pdf.root, expected_count=count, pdf_oracle="poppler")
        if audit["failures"]:
            raise ValueError(f"Independent PDF audit failed: {audit['failures'][0]['message']}")
        audit_bytes = canonical_bytes(audit)
    else:
        audit_bytes = audit_receipt.read_bytes()
        audit = _object(audit_bytes)
    observed = _audit_binding(audit, source, count)
    native = pdf.verify_native()
    native_cells = native.get("cells", 3 * native["results"])
    if (native["pages"] != observed["pages"] or native["results"] != observed["visible_rows"]
            or native_cells != observed["cells"]):
        raise ValueError("Native v3 validation disagrees with the independently audited manifest")
    return audit_bytes, native


def _write_json(path, document):
    data = (json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    return data


def _write_strata(path, pdfs, records, owners, assignments, receipt, receipt_bytes, **binding):
    """Write split_strata.json beside an eligible plan, bound to its assignment and receipt bytes.

    It is a separate file: the split receipt and the packager's frozen-replay check do not include it. The policy's
    optional ``min_stratum_groups`` sets the availability minimum, by default 10.
    """
    row_kinds, scenarios = source_strata(pdfs, records, owners)
    minimum = receipt["policy"].get("min_stratum_groups", DEFAULT_MIN_STRATUM_GROUPS)
    report = stratum_report(assignments, records, row_kinds, minimum=minimum, scenarios=scenarios)
    _write_json(path, {**report, **binding, "seed": receipt["seed"], "input_sha256": receipt["input_sha256"],
                       "policy_sha256": receipt["policy_sha256"], "assignment_sha256": receipt["assignment_sha256"],
                       "split_receipt_sha256": sha256(receipt_bytes).hexdigest()})


def plan_dataset(dataset: Path, policy: dict, output: Path, *, seed: int,
                 audit_receipt: Path | None = None) -> dict:
    pdf = PdfSplitSource.read(dataset)
    destination = output_destination(pdf.root, output)
    source = pdf.source
    audit_bytes, native = _verified_audit(pdf, audit_receipt)

    records = list(pdf.split_records())
    result = build_splits(records, split_policy=policy, seed=seed)
    receipt = {**result.receipt, "source": source, "e1_audit_sha256": sha256(audit_bytes).hexdigest(),
               "native_checks": native["checks"], "assignment_sha256": None}

    with staged_output(destination) as staging:
        if receipt["eligible"]:
            serialized = assignment_bytes(result, source)
            (staging / "evaluation_splits.json").write_bytes(serialized)
            receipt["assignment_sha256"] = sha256(serialized).hexdigest()
        written = _write_json(staging / "split_receipt.json", receipt)
        if receipt["eligible"]:
            owners = dict.fromkeys((record.key for record in records), 0)
            _write_strata(staging / "split_strata.json", [pdf], records, owners, result.assignments, receipt, written,
                          source=source)
        pdf.verify_snapshot()
    return receipt


def _with_datasets(assignments, owners):
    return [{**row, "dataset": owners[row["source_scope"], row["report_id"]]} for row in assignments]


def _coheld_findings(coheld):
    """Name, per holdout, the components it reserves together with linked renderings outside its slice."""
    by_rule = defaultdict(list)
    for item in coheld:
        by_rule[tuple(item["holdout"])].append(item)
    return [{"reason": "coheld_linked_components", "holdout": list(rule),
             "components": [item["group_id"] for item in items],
             "coheld_reports": sum(item["coheld_reports"] for item in items)}
            for rule, items in sorted(by_rule.items())]


def plan_datasets(datasets: list[Path], policy: dict, output: Path, *, seed: int,
                  audit_receipts: list[Path] | None = None) -> dict:
    """Plan one split over several audited datasets, such as one cohort rendered in several locales and layouts.

    Each dataset keeps its own source scope and is bound to its own E1 audit; ``audit_receipts`` align with
    ``datasets`` by position, and without them every dataset is audited. Linked renderings share lineage keys through
    their case namespace, so a case never crosses partitions in any rendering. The schema-2 assignment lists every
    source in order and tags each row with its dataset index.
    """
    if len(datasets) < 2:
        raise ValueError("A multi-dataset plan needs at least two datasets")
    if audit_receipts is not None and len(audit_receipts) != len(datasets):
        raise ValueError("Give one --audit-receipt per --dataset, in the same order")
    pdfs = [PdfSplitSource.read(dataset) for dataset in datasets]
    if len({pdf.root for pdf in pdfs}) != len(pdfs):
        raise ValueError("Each dataset can be listed only once")
    for pdf in pdfs:  # the output may not replace a dataset, sit in its artifact directories or take a reserved name
        destination = output_destination(pdf.root, output)
    checks = []
    for index, pdf in enumerate(pdfs):
        audit_bytes, native = _verified_audit(pdf, None if audit_receipts is None else audit_receipts[index])
        checks.append({"dataset": index, "e1_audit_sha256": sha256(audit_bytes).hexdigest(),
                       "native_checks": native["checks"]})

    records, owners = combined_split_records(pdfs)
    result = build_splits(records, split_policy=policy, seed=seed)
    sources = [{"dataset": index, **pdf.source} for index, pdf in enumerate(pdfs)]
    coheld = coheld_components(records, result)
    receipt = {**result.receipt, "split_receipt_schema_version": 2, "sources": sources, "dataset_checks": checks,
               "coheld_components": coheld, "quarantined": _with_datasets(result.receipt["quarantined"], owners),
               "assignment_sha256": None}
    if any(finding["reason"] == "insufficient_components" for finding in receipt["diagnostics"]):
        receipt["diagnostics"] = [*receipt["diagnostics"], *_coheld_findings(coheld)]

    with staged_output(destination) as staging:
        if receipt["eligible"]:
            serialized = canonical_bytes({
                "split_assignment_schema_version": 2, "dataset_schema_version": 3, "sources": sources,
                "input_sha256": receipt["input_sha256"], "policy_sha256": receipt["policy_sha256"],
                "seed": receipt["seed"], "assignments": _with_datasets(result.assignments, owners),
            }) + b"\n"
            (staging / "evaluation_splits.json").write_bytes(serialized)
            receipt["assignment_sha256"] = sha256(serialized).hexdigest()
        written = _write_json(staging / "split_receipt.json", receipt)
        if receipt["eligible"]:
            _write_strata(staging / "split_strata.json", pdfs, records, owners, result.assignments, receipt, written,
                          sources=sources)
        for pdf in pdfs:
            pdf.verify_snapshot()
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", required=True,
                        help="Audited schema-v3 PDF dataset; repeat it to plan several datasets together")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--audit-receipt", type=Path, action="append",
                        help="Previously accepted Poppler E1 audit JSON; one per --dataset, in the same order")
    args = parser.parse_args(argv)
    try:
        settings = _object(args.policy.read_bytes())
        if len(args.dataset) > 1:
            receipt = plan_datasets(args.dataset, settings, args.output, seed=args.seed,
                                    audit_receipts=args.audit_receipt)
        elif args.audit_receipt is not None and len(args.audit_receipt) != 1:
            raise ValueError("Give one --audit-receipt per --dataset, in the same order")
        else:
            receipt = plan_dataset(args.dataset[0], settings, args.output, seed=args.seed,
                                   audit_receipt=args.audit_receipt[0] if args.audit_receipt else None)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as exc:
        print(f"Split planner: {exc}", file=sys.stderr)
        return 2
    if not receipt["eligible"]:
        for finding in receipt["diagnostics"]:
            print(f"Split planner: {finding}", file=sys.stderr)
        return 2
    datasets = f" from {len(receipt['sources'])} datasets" if "sources" in receipt else ""
    print(f"Assigned {sum(partition['reports'] for partition in receipt['partitions'].values())} reports"
          f"{datasets} across {receipt['components']} components")
    return 0


if __name__ == "__main__":
    sys.exit(main())
