#!/usr/bin/env python3
"""Generate synthetic Spanish-language laboratory documents and matched training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import random
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

from scripts.lib.report_composer import ReportComposer, ReportContent, ReportTest, CoverageTracker
from scripts.lib.pdf_renderer import render_simple_pdf as render_simple_pdf
from scripts.lib.report_layout import (
    _bold_font as _bold_font,
    _check_glyphs as _check_glyphs,
    _printed_row as _printed_row,
    _table_columns as _table_columns,
    _wrap_cell as _wrap_cell,
    visible_ground_truth as visible_ground_truth,
)
from scripts.lib.template_engine import ROUTINE_ES_COLUMN_TITLES, TemplateEngine, printed_panel_name
from scripts.lib.ground_truth_writer import GroundTruthWriter
from scripts.lib.dataset_output import PDF_HEADINGS_NAME, file_sha256, staged_output
from scripts.lib.value_generator import SIMULATION_REVISION
from scripts.lib.input_pack import PACK_SIMULATION_REVISION, RECEIPT_NAME, resolve_input_pack


# ---------------------------------------------------------------------------
# Data directory (contains reference_ranges.json, loinc_metadata.json, etc.)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
_DATA_DIR = _PROJECT_ROOT / "src" / "paddle_ocr" / "dictionaries" / "data"


GENERATOR_SOURCES = {
    "generate_complete_synthetic.py": Path(__file__),
    **{f"scripts/lib/{name}.py": _PROJECT_ROOT / "scripts" / "lib" / f"{name}.py"
       for name in ("report_composer", "template_engine", "value_generator",
                    "correlation_engine", "synonym_engine", "degradation_engine",
                    "ground_truth_writer", "dataset_output", "terminology",
                    "report_layout", "pdf_renderer")},
}
PACK_GENERATOR_SOURCES = {
    **GENERATOR_SOURCES,
    **{f"scripts/lib/{name}.py": _PROJECT_ROOT / "scripts" / "lib" / f"{name}.py"
       for name in ("input_pack", "build_terminology", "routine_pack")},
}


# ---------------------------------------------------------------------------
# PDF to degraded image conversion
# ---------------------------------------------------------------------------

class _PageDegrader(Protocol):
    """Raster backends receive one BGR page and the seeded report RNG."""
    def degrade(self, image: Any, tier: int, rng: random.Random) -> Any: ...


def _pdf_to_degraded_image(
    pdf_path: Path,
    img_dir: Path,
    report_id: str,
    tier: int,
    rng: random.Random,
    degradation_engine: _PageDegrader,
    dpi: int = 300,
    *,
    coordinate_pages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rasterize all pages in reading order, keeping the original first-page filename."""
    import cv2
    import pypdfium2 as pdfium

    if coordinate_pages is not None and tier != 0:
        raise ValueError("Coordinate annotations for page images require tier 0")
    image_paths = []
    with closing(pdfium.PdfDocument(str(pdf_path))) as pdf_doc:
        if coordinate_pages is not None and len(coordinate_pages) != len(pdf_doc):
            raise ValueError("Rendered PDF and coordinate page counts differ")
        for page_idx in range(len(pdf_doc)):
            with closing(pdf_doc[page_idx]) as page, closing(
                page.render(scale=dpi / 72, force_bitmap_format=pdfium.raw.FPDFBitmap_BGR)
            ) as bitmap:
                # Keep PDFium's buffer alive through encoding, even for a no-op engine.
                degraded = degradation_engine.degrade(bitmap.to_numpy(), tier, rng)
                suffix = "" if page_idx == 0 else f"_p{page_idx + 1:03d}"
                filename = f"{report_id}{suffix}.jpg"
                if not cv2.imwrite(str(img_dir / filename), degraded, [int(cv2.IMWRITE_JPEG_QUALITY), 85]):
                    raise OSError(f"Could not write generated JPEG: {img_dir / filename}")
                relative = f"images/{filename}"
                image_paths.append(relative)
                if coordinate_pages is not None:
                    height, width = degraded.shape[:2]
                    if (width, height) != (bitmap.width, bitmap.height):
                        raise ValueError("Clean page coordinates require unchanged raster dimensions")
                    coordinate_pages[page_idx]["image"] = {"path": relative, "width": width, "height": height}
    if not image_paths:
        raise ValueError("Cannot generate training images from a PDF with no pages")
    return {"image_path": image_paths[0], "image_paths": image_paths, "tier": tier}


# ---------------------------------------------------------------------------
# Single-report generator (called per worker)
# ---------------------------------------------------------------------------

@dataclass
class RenderJob:
    report: ReportContent
    template: dict[str, Any]
    seed: int
    tier: int | None
    output: Path
    output_format: str
    dpi: int = 300
    coordinates: bool = False


def _write_json_artifact(path: Path, payload: dict, *, newline: str, **options) -> str:
    """Write one report artifact exclusively and hash the exact bytes written.

    `newline` is os.linesep for the schema-2 artifacts published at cedb3969, which match the text-mode newlines of
    datasets generated on this platform, and "\\n" for every later format, whose bytes and digests must not depend on
    the platform.
    """
    text = json.dumps(payload, ensure_ascii=False, **options)
    if newline != "\n":
        text = text.replace("\n", newline)
    data = text.encode("utf-8")
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def generate_one(job: RenderJob) -> dict[str, Any]:
    """Render a single composed report into the private staging directory."""
    report = job.report
    report_id = report.report_id
    keep_pdf = job.output_format in ("pdf", "both")
    pdf_path = job.output / ("pdfs" if keep_pdf else ".render") / f"{report_id}.pdf"
    try:
        coordinate_pages = [] if job.coordinates else None
        heading_pages = [] if keep_pdf else None
        pages = render_simple_pdf(report, job.template, pdf_path, coordinate_pages=coordinate_pages,
                                  heading_pages=heading_pages)
        if pages < 1 or not pdf_path.is_file() or not pdf_path.stat().st_size:
            raise ValueError("PDF renderer produced no pages")
        image_paths: list[str] = []
        if job.tier is not None:
            from scripts.lib.degradation_engine import DegradationEngine

            exported = _pdf_to_degraded_image(
                pdf_path, job.output / "images", report_id, job.tier,
                random.Random(job.seed), DegradationEngine(), dpi=job.dpi, coordinate_pages=coordinate_pages,
            )
            image_paths = exported["image_paths"]
            if len(image_paths) != pages or len(set(image_paths)) != pages:
                raise ValueError(f"Expected one distinct image per page ({pages})")
            for image in image_paths:
                path = job.output / image
                if not path.is_file() or not path.stat().st_size:
                    raise OSError(f"Missing or empty page image: {image}")
        if not keep_pdf:
            pdf_path.unlink()

        visible = visible_ground_truth(report, job.template)
        if not visible["results"]:
            raise ValueError("Report has no visible lab results")
        labels = f"ground_truth/{report_id}.json"
        normalized = f"normalized_ground_truth/{report_id}.json"
        # Schema-2 labels and sidecars were published at cedb3969 with this platform's native newlines.
        digests = {
            labels: _write_json_artifact(job.output / labels, visible, newline=os.linesep, indent=2),
            normalized: _write_json_artifact(job.output / normalized, report.ground_truth, newline=os.linesep,
                                             indent=2),
        }
        for name in image_paths:
            digests[name] = file_sha256(job.output / name)
        pdf_name = pdf_path.relative_to(job.output).as_posix() if keep_pdf else None
        if pdf_name:
            digests[pdf_name] = file_sha256(pdf_path)
        record = {
            "sha256": digests,
            "report_id": report_id,
            "seed": job.seed,
            "pages": pages,
            "tier": job.tier,
            "reference_policy": job.template["reference_policy"],
            "column_count": len(_table_columns(job.template)),
            "show_sections": bool(job.template.get("show_sections", True)),
            "images": image_paths,
            "pdf": pdf_name,
            "ground_truth": labels,
            "normalized_ground_truth": normalized,
            "profile": report.profile_name,
            "region": report.region,
            "result_count": len(visible["results"]),
        }
        if coordinate_pages is not None:
            name = f"coordinates/{report_id}.json"
            sidecar = {
                "schema_version": 1, "report_id": report_id, "coordinate_space": "pdf_points_top_left",
                "ground_truth_sha256": digests[labels], "pages": coordinate_pages,
            }
            digests[name] = _write_json_artifact(job.output / name, sidecar, newline=os.linesep, separators=(",", ":"),
                                                 allow_nan=False)
            record["coordinates"] = name
        if heading_pages is not None:
            record["pdf_heading_pages"] = heading_pages
        return record
    except Exception as exc:
        raise RuntimeError(f"{report_id}: {exc}") from exc


def _work_items(args, output, composer, template_engine, template_text_revision):
    coverage = CoverageTracker()
    # A unique seed per report within this run, regardless of corpus size or worker count.
    # Keep JSON seeds exactly representable by common JSON/JavaScript consumers.
    first_seed = random.Random(str(args.seed)).getrandbits(53)
    for index in range(args.count):
        seed = (first_seed + index) % 2**53
        rng = random.Random(seed)
        report = composer.compose(
            f"RPT_{index:06d}", rng, coverage,
            european_format=args.european,
            gap_filling=index >= int(args.count * 0.7),
            simulated_reference_ranges=args.simulated_reference_ranges,
        )
        template = template_engine.select_template_config(rng, region=report.region)
        template["reference_policy"] = "simulated" if args.simulated_reference_ranges else "omitted"
        template["template_text_revision"] = template_text_revision
        tier = None if args.format == "pdf" else rng.choices(range(5), weights=args.tiers, k=1)[0]
        yield RenderJob(report, template, seed, tier, output, args.format, args.dpi, args.coordinates)


def _configure_image_worker():
    import cv2

    cv2.setNumThreads(1)


def _rendered_reports(jobs, workers, *, render_images, render=None):
    if render is None:
        render = generate_one
    if workers == 1:
        if not render_images:
            yield from map(render, jobs)
            return
        import cv2

        previous = cv2.getNumThreads()
        _configure_image_worker()
        try:
            yield from map(render, jobs)
        finally:
            cv2.setNumThreads(previous)
        return
    # Bound queued reports and yield in report order. Composition owns one coverage
    # tracker for the entire run; workers can render documents in any order.
    # Spawn starts fresh native-library state and also works without Unix sockets.
    with ProcessPoolExecutor(max_workers=workers, initializer=_configure_image_worker if render_images else None,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = iter(jobs)
        pending = deque(pool.submit(render, job) for job in islice(jobs, 2 * workers))
        while pending:
            item = pending.popleft().result()
            job = next(jobs, None)
            if job is not None:
                pending.append(pool.submit(render, job))
            yield item


def _generate(args: argparse.Namespace, output: Path, *, rendered=None, provenance=None) -> None:
    """Compose, render and publish a schema-v2 run.

    ``rendered`` supplies already verified report records in report order, with their files
    already in ``output``; the merge of planned shards uses it so aggregation stays identical.
    ``provenance`` is recorded as ``metadata["generation_plan"]``.
    """
    pack = resolve_input_pack(args.terminology_pack) if args.terminology_pack is not None else None
    if pack is not None and args.include_heuristic_numerics and not pack.extended:
        raise ValueError("--include-heuristic-numerics conflicts with the compiled pack policy")
    composer = ReportComposer(str(args.data_dir), include_heuristic_numerics=args.include_heuristic_numerics,
                              name_style=args.name_style, strict_input_ranges=True, input_pack=pack)
    eligible = composer.eligible_loincs
    if not eligible:
        raise ValueError("The input catalog contains no eligible LOINCs")
    workers = min(args.count, args.workers)
    directories = ["ground_truth", "normalized_ground_truth"]
    if args.coordinates:
        directories.append("coordinates")
    directories.append(".render" if args.format == "jpg" else "pdfs")
    if args.format != "pdf":
        directories.append("images")
    for name in directories:
        (output / name).mkdir()

    data_hashes = {name: file_sha256(path) for name, path in composer.input_paths.items()}
    if pack is not None:
        data_hashes["terminology_pack_manifest"] = pack.manifest_sha256
    sources = PACK_GENERATOR_SOURCES if pack is not None else GENERATOR_SOURCES
    source_hashes = {name: file_sha256(path) for name, path in sources.items()}
    loincs: Counter[str] = Counter()
    synonyms: set[str] = set()
    profiles: Counter[str] = Counter()
    regions: Counter[str] = Counter()
    n_pages = n_images = 0
    started = time.monotonic()
    template_text_revision = 2 if args.name_style == "routine-es" else 1
    jobs = _work_items(args, output, composer, TemplateEngine(), template_text_revision)
    with ExitStack() as stack:
        manifest = stack.enter_context((output / "reports.jsonl").open("x", encoding="utf-8"))
        # The heading layout was added after cedb3969, so it is LF on every platform; reports.jsonl stays native.
        heading_stream = (stack.enter_context((output / PDF_HEADINGS_NAME).open("x", encoding="utf-8", newline="\n"))
                          if args.format != "jpg" else None)
        writer = None
        if args.sft or args.dpo or args.grpo:
            writer = stack.enter_context(GroundTruthWriter(output, routine_spanish=template_text_revision == 2))
        if rendered is None:
            rendered = _rendered_reports(jobs, workers, render_images=args.format != "pdf")
        for index, item in enumerate(rendered, 1):
            with (output / item["ground_truth"]).open(encoding="utf-8") as stream:
                gt = json.load(stream)
            for row in gt["results"]:
                loincs[row["loinc"]] += 1
                synonyms.add(row["test_name"])
            profiles[item["profile"]] += 1
            regions[item["region"]] += 1
            n_pages += item["pages"]
            n_images += len(item["images"])
            if writer is not None:
                seed = item["seed"]
                negative = writer.generate_dpo_rejected(gt, random.Random(seed)) if args.dpo else None
                writer.write_examples(item["images"], gt, seed, sft=args.sft, dpo_rejected=negative, grpo=args.grpo)
            if heading_stream is not None:
                heading_stream.write(json.dumps({"report_id": item["report_id"], "pages": item.pop("pdf_heading_pages")},
                                                separators=(",", ":"), allow_nan=False) + "\n")
            manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
            if index % max(1, args.count // 20) == 0 or index == args.count:
                print(f"  [{index}/{args.count}]")
    if args.format == "jpg":
        (output / ".render").rmdir()

    unexpected = sorted(loincs.keys() - eligible)
    if unexpected:
        raise ValueError(f"Generated {len(unexpected)} codes outside the eligible registry: {unexpected[:5]}")
    under = sorted(code for code in eligible if loincs[code] < args.min_loinc_coverage)
    if under:
        raise ValueError(
            f"{len(under)} of {len(eligible)} eligible LOINCs appeared fewer than "
            f"{args.min_loinc_coverage} times (examples: {', '.join(under[:5])}). "
            "Increase --count or lower --min-loinc-coverage."
        )
    elapsed = time.monotonic() - started
    coverage = {
        "total_reports": sum(profiles.values()), "failures": 0,
        "total_pages": n_pages, "total_images": n_images,
        "total_loincs_in_dict": len(eligible), "unique_loincs_covered": len(loincs),
        "loinc_coverage_pct": round(len(loincs) * 100 / len(eligible), 2),
        "min_loinc_count": min(loincs[code] for code in eligible),
        "max_loinc_count": max(loincs.values(), default=0),
        "mean_loinc_count": round(sum(loincs.values()) / len(eligible), 2),
        "loinc_counts": {code: loincs[code] for code in sorted(eligible)},
        "unique_synonyms_used": len(synonyms),
        "profiles": dict(profiles), "regions": dict(regions),
        "elapsed_seconds": round(elapsed, 2),
        "reports_per_second": round(args.count / elapsed, 2) if elapsed else 0,
    }
    runtime_versions = {"reportlab": version("reportlab"), "numpy": version("numpy")}
    if args.format != "pdf":
        import cv2
        import pypdfium2 as pdfium

        runtime_versions.update({
            "opencv": cv2.__version__, "Pillow": version("Pillow"),
            "pypdfium2": version("pypdfium2"), "PDFium": str(pdfium.PDFIUM_INFO),
        })
    metadata = {
        "schema_version": 2, "simulation_revision": SIMULATION_REVISION, "count": args.count, "seed": args.seed,
        "format": args.format, "tiers": args.tiers, "dpi": args.dpi, "name_style": args.name_style,
        "template_text_revision": template_text_revision,
        "reference_policy": "simulated" if args.simulated_reference_ranges else "omitted",
        "profile_kind": "synthetic_generation_scenario",
        "numeric_vocabulary": "extended_simulation" if args.include_heuristic_numerics else "guarded",
        "workers": workers, "requested_workers": args.workers, "european": args.european,
        "sft": args.sft, "dpo": args.dpo, "grpo": args.grpo,
        "min_loinc_coverage": args.min_loinc_coverage, "python_version": sys.version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_sha256": data_hashes, "source_sha256": source_hashes,
        "runtime_versions": runtime_versions,
        "eligible_loincs_sha256": hashlib.sha256(
            "\n".join(sorted(eligible)).encode("utf-8")
        ).hexdigest(),
    }
    if args.coordinates:
        metadata["coordinates"] = True
    if args.format != "jpg":
        metadata["pdf_heading_revision"] = 1
    if provenance is not None:
        metadata["generation_plan"] = provenance
    if pack is not None:
        metadata["simulation_revision"] = PACK_SIMULATION_REVISION
        metadata["numeric_vocabulary"] = pack.receipt["numeric_vocabulary"]
        metadata["terminology_pack"] = pack.run_receipt
        (output / RECEIPT_NAME).write_bytes(pack.receipt_bytes)
    for filename, payload in (("coverage_report.json", coverage), ("metadata.json", metadata)):
        with (output / filename).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
    print(f"  {args.count} reports, {n_pages} pages, {n_images} JPEGs; "
          f"{len(loincs)}/{len(eligible)} eligible LOINCs covered")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from scripts.lib.report_profiles import (
        ALL_TEMPLATE_FAMILY_IDS, EXTENDED_FAMILY_IDS, REPORT_PROFILE_IDS, get_report_profile,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--schema-version", type=int, choices=(2, 3), default=2,
                        help="Output schema (default: 2). Schema 3 previews synthetic PDF scenarios.")
    parser.add_argument("--case-namespace", help="Stable population name, required for schema 3")
    parser.add_argument("--scenario", help="Opt into glucose-absent-repeat-v1, coherent-routine-v1 (D3 CBC, "
                                           "chemistry and lipid reports) or coherent-previous-v1 (D3 visit 1 "
                                           "with visit 0 in a previous-result column) for schema 3. "
                                           "--count counts cases.")
    parser.add_argument("--report-profile", choices=REPORT_PROFILE_IDS,
                        help="Opt into a schema-3 PDF locale with its paper, date and number formats")
    parser.add_argument("--template-family", choices=ALL_TEMPLATE_FAMILY_IDS,
                        help="Opt into a schema-3 PDF layout family (locale defaults to es-ES; "
                             "cumulative-table is coherent-previous-v1's family and its default)")
    parser.add_argument("--include-correction", action="store_true",
                        help="Append a corrected PDF for the first case in a schema-3 run")
    parser.add_argument("--count", type=int, default=1000, help="Number of reports (default: 1000)")
    parser.add_argument("--output", type=Path, default=Path("analitiques/complete_synthetic"),
                        help="New or empty destination directory")
    input_source = parser.add_mutually_exclusive_group()
    input_source.add_argument("--data-dir", type=Path, default=_DATA_DIR,
                              help="Directory containing generator dictionary inputs")
    input_source.add_argument("--terminology-pack", type=Path, help="Verified compiled terminology pack directory")
    parser.add_argument("--workers", type=int, help="Parallel render processes. By default use up to 4, or 1 for images above 300 DPI.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=300,
                        help="Page-image rasterization resolution in DPI (72–600, default 300)")
    parser.add_argument("--include-heuristic-numerics", action="store_true",
                        help="Include historical heuristic numeric envelopes for synthetic stress testing")
    parser.add_argument("--simulated-reference-ranges", action="store_true",
                        help="Print and export explicitly simulated reference intervals and flags")
    parser.add_argument("--name-style", choices=("routine-es", "catalog"),
                        help="Print short Spanish lab names for mapped codes (default), "
                             "or rotate same-code terminology labels with catalog")
    parser.add_argument("--format", choices=["pdf", "jpg", "both"], default="both")
    parser.add_argument("--coordinates", action="store_true",
                        help="Write PDF-point row and cell boxes (page images require --tiers 1,0,0,0,0)")
    parser.add_argument("--tiers", default="0.05,0.20,0.35,0.25,0.15",
                        help="Five comma-separated degradation probabilities totaling 1")
    parser.add_argument("--min-loinc-coverage", type=int, default=0,
                        help="Required observations per eligible code; 0 reports coverage only")
    parser.add_argument("--european", action=argparse.BooleanOptionalAction,
                        help="Use a decimal comma when rendering numbers")
    for mode in ("sft", "dpo", "grpo"):
        parser.add_argument(f"--{mode}", action=argparse.BooleanOptionalAction,
                            help=f"Emit {mode.upper()} JSONL (default: enabled for JPEG output)")
    args = parser.parse_args(argv)
    previous_scenario = args.schema_version == 3 and args.scenario == "coherent-previous-v1"
    if (args.schema_version == 3 and args.scenario in ("coherent-routine-v1", "coherent-previous-v1")
            and args.report_profile is None and args.template_family is None):
        args.report_profile = "es-ES"  # the coherent scenarios are always printed through a locale profile
    if args.report_profile is not None or args.template_family is not None:
        if args.schema_version != 3:
            parser.error("--report-profile and --template-family require --schema-version 3")
        if args.name_style is not None or args.european is not None:
            parser.error("--name-style and --european/--no-european conflict with an explicit report profile or template family")
        args.report_profile = args.report_profile or "es-ES"
        # The previous-result scenario prints through its own family; every other scenario keeps the old default.
        args.template_family = args.template_family or ("cumulative-table" if previous_scenario else "sectioned-table")
        args.european = get_report_profile(args.report_profile).decimal_separator == ","
    args.name_style = args.name_style or "routine-es"
    if args.european is None:
        args.european = True
    if args.schema_version == 3:
        from scripts.lib.coherent_previous_v3 import FAMILY as PREVIOUS_FAMILY, SCENARIO as PREVIOUS_SCENARIO
        from scripts.lib.coherent_reports_v3 import SCENARIO as COHERENT_SCENARIO
        from scripts.lib.pdf_dataset_v3 import ABSENT_REPEAT_SCENARIO, check_case_namespace

        if args.format != "pdf":
            parser.error("--schema-version 3 requires --format pdf")
        if args.scenario not in (None, ABSENT_REPEAT_SCENARIO, COHERENT_SCENARIO, PREVIOUS_SCENARIO):
            parser.error(f"--scenario must be {ABSENT_REPEAT_SCENARIO}, {COHERENT_SCENARIO} or {PREVIOUS_SCENARIO}")
        if args.scenario in (COHERENT_SCENARIO, PREVIOUS_SCENARIO) and args.include_correction:
            parser.error(f"--scenario {args.scenario} cannot be combined with --include-correction")
        if args.scenario == PREVIOUS_SCENARIO and args.template_family != PREVIOUS_FAMILY:
            parser.error(f"--scenario {PREVIOUS_SCENARIO} requires --template-family {PREVIOUS_FAMILY}")
        if args.template_family in EXTENDED_FAMILY_IDS and args.scenario != PREVIOUS_SCENARIO:
            parser.error(f"--template-family {args.template_family} requires --scenario {PREVIOUS_SCENARIO}")
        if args.scenario == ABSENT_REPEAT_SCENARIO:
            if args.include_correction:
                parser.error("--scenario glucose-absent-repeat-v1 cannot be combined with --include-correction")
            if args.count > 2**52:
                parser.error("--count leaves no room for two reports per case")
        try:
            check_case_namespace(args.case_namespace)
        except ValueError as exc:
            parser.error(str(exc))
        if (args.data_dir != _DATA_DIR or args.terminology_pack is not None or args.include_heuristic_numerics
                or args.simulated_reference_ranges or args.name_style != "routine-es"):
            parser.error("Schema 3 uses a fixed synthetic PDF scenario without custom inputs or reference ranges")
    elif args.case_namespace is not None:
        parser.error("--case-namespace requires --schema-version 3")
    if args.scenario is not None and args.schema_version != 3:
        parser.error("--scenario requires --schema-version 3")
    if args.include_correction and args.schema_version != 3:
        parser.error("--include-correction requires --schema-version 3")
    if args.workers is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        limit = 1 if args.format != "pdf" and args.dpi > 300 else 4
        args.workers = max(1, min(available - 2, limit))
    if args.count < 1 or args.workers < 1 or args.min_loinc_coverage < 0:
        parser.error("--count and --workers must be positive; --min-loinc-coverage must be nonnegative")
    if not 72 <= args.dpi <= 600:
        parser.error("--dpi must be between 72 and 600")
    if args.count > 2**53:
        parser.error("--count exceeds the number of distinct 53-bit report seeds")
    if args.include_correction and args.count == 2**53:
        parser.error("--count leaves no room for the corrected report")
    try:
        args.tiers = [float(x) for x in args.tiers.split(",")]
    except ValueError:
        parser.error("--tiers must contain five numeric probabilities")
    if (len(args.tiers) != 5 or any(not math.isfinite(v) or v < 0 for v in args.tiers)
            or not math.isclose(sum(args.tiers), 1.0, abs_tol=1e-8)):
        parser.error("--tiers must contain five finite nonnegative probabilities totaling 1")
    if args.coordinates and args.format != "pdf" and any(weight > 0 for weight in args.tiers[1:]):
        parser.error("--coordinates for JPEG images requires --tiers 1,0,0,0,0")
    for mode in ("sft", "dpo", "grpo"):
        value = getattr(args, mode)
        if value and args.format == "pdf":
            parser.error(f"--{mode} requires --format jpg or both")
        if value is None:
            setattr(args, mode, args.format != "pdf")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output.absolute()
    try:
        with staged_output(output_dir) as staged:
            if args.schema_version == 3:
                from scripts.lib.pdf_dataset_v3 import generate_pdf_run

                generate_pdf_run(args, staged)
            else:
                _generate(args, staged)
        print(f"Saved dataset to {output_dir}")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
