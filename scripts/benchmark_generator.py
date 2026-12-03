#!/usr/bin/env python3
"""Benchmark the generator CLI in isolated, disposable dataset directories."""

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.dataset_output import PDF_HEADINGS_NAME, file_sha256, staged_output


_ROOT = Path(__file__).resolve().parents[1]
_GENERATOR = _ROOT / "generate_complete_synthetic.py"
_WORKERS = (1, 2, 4)
_CLEAN = "1,0,0,0,0"
_MIXED = "0.05,0.20,0.35,0.25,0.15"
_SAMPLE_SECONDS = 0.025
_AUXILIARY_ARTIFACTS = (PDF_HEADINGS_NAME, "sft_train.jsonl", "dpo_train.jsonl", "grpo_train.jsonl")


@dataclass(frozen=True)
class Recipe:
    name: str
    format: str
    dpi: int
    tiers: str
    coordinates: bool = False
    name_style: str = "routine-es"
    count_limit: int | None = None

    def generator_args(self, seed: int, count: int, workers: int) -> list[str]:
        if self.count_limit is not None:
            count = min(count, self.count_limit)
        argv = ["--schema-version", "2", "--seed", str(seed), "--count", str(count),
                "--workers", str(workers), "--format", self.format, "--dpi", str(self.dpi),
                "--tiers", self.tiers, "--name-style", self.name_style]
        if self.coordinates:
            argv.append("--coordinates")
        if self.format != "pdf":
            argv.extend(("--sft", "--dpo", "--grpo"))
        return argv


def _matrix(name: str) -> tuple[Recipe, ...]:
    quick = (
        Recipe("pdf-coordinates", "pdf", 300, _CLEAN, coordinates=True),
        Recipe("clean-144", "both", 144, _CLEAN, coordinates=True),
        Recipe("mixed-144", "both", 144, _MIXED),
    )
    if name == "quick":
        return quick
    dpi = quick + (Recipe("clean-300", "both", 300, _CLEAN, coordinates=True),
                   Recipe("mixed-300", "both", 300, _MIXED))
    if name == "dpi":
        return dpi
    return dpi + (
        Recipe("catalog-pdf-coordinates", "pdf", 300, _CLEAN, coordinates=True, name_style="catalog"),
        Recipe("catalog-clean-144", "both", 144, _CLEAN, coordinates=True, name_style="catalog"),
        Recipe("tier4-600", "jpg", 600, "0,0,0,0,1", count_limit=12),
    )


def _order(recipes: tuple[Recipe, ...], round_index: int) -> tuple[tuple[Recipe, int], ...]:
    cells = tuple((recipe, workers) for recipe in recipes for workers in _WORKERS)
    offset = round_index % len(cells)
    rotated = cells[offset:] + cells[:offset]
    return rotated[::-1] if round_index % 2 else rotated


def _read_counts(dataset: Path, recipe: Recipe, count: int) -> dict[str, int]:
    if recipe.format != "jpg":
        from pypdfium2 import PdfDocument

    reports = set()
    images = set()
    pdfs = set()
    pages = jpeg_bytes = 0
    with (dataset / "reports.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            report = json.loads(line)
            report_id, page_count, paths = report["report_id"], report["pages"], report["images"]
            if report_id in reports or type(page_count) is not int or page_count < 1:
                raise ValueError(f"Duplicate report or invalid page count for {report_id}")
            reports.add(report_id)
            if recipe.format != "pdf":
                if len(paths) != page_count or images.intersection(paths) or len(set(paths)) != len(paths):
                    raise ValueError(f"JPEG page count or inventory differs for {report_id}")
                images.update(paths)
                jpeg_bytes += sum((dataset / path).stat().st_size for path in paths)
            elif paths:
                raise ValueError(f"Unexpected JPEG paths for PDF-only report {report_id}")
            if recipe.format != "jpg":
                path = report["pdf"]
                with closing(PdfDocument(dataset / path)) as pdf:
                    if path in pdfs or len(pdf) != page_count:
                        raise ValueError(f"PDF page count or inventory differs for {report_id}")
                pdfs.add(path)
            pages += page_count
    if len(reports) != count:
        raise ValueError(f"Generated {len(reports)} unique reports, expected {count}")
    if images != {p.relative_to(dataset).as_posix() for p in (dataset / "images").glob("*.jpg")}:
        raise ValueError("JPEG files differ from the report manifest")
    if pdfs != {p.relative_to(dataset).as_posix() for p in (dataset / "pdfs").glob("*.pdf")}:
        raise ValueError("PDF files differ from the report manifest")
    return {"reports": len(reports), "pages": pages, "jpeg_images": len(images), "jpeg_bytes": jpeg_bytes}


def _reap(process, blocking):
    """Reap the generator so its rusage covers it and every descendant it waited for.

    Returns None while it runs, False when reaped without rusage, or the wait4 rusage.
    """
    if not hasattr(os, "wait4"):
        if blocking:
            process.wait()
            return False
        return None if process.poll() is None else False
    pid, status, usage = os.wait4(process.pid, 0 if blocking else os.WNOHANG)
    if pid == 0:
        return None
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage


def _process_peak(usage):
    if not usage:
        return {"value": None, "reason": "wait4_unavailable"}
    darwin = sys.platform == "darwin"
    return {"value": usage.ru_maxrss * (1 if darwin else 1024), "reason": None,
            "scope": "largest single process in the generator tree (wait4 ru_maxrss)",
            "source_units": "bytes" if darwin else "KiB"}


def _wait_for_trial(process, psutil, reap=_reap):
    reason = "psutil_unavailable"
    peak = None
    samples = 0
    if psutil is None:
        usage = reap(process, True)
    else:
        reason = "no_complete_process_tree_sample"
        usage = None
        try:
            coordinator = psutil.Process(process.pid)
            while (usage := reap(process, False)) is None:
                try:
                    tree = [coordinator, *coordinator.children(recursive=True)]
                    rss = sum(member.memory_info().rss for member in tree)
                except psutil.Error:
                    pass
                else:
                    peak = rss if peak is None else max(peak, rss)
                    samples += 1
                sleep(_SAMPLE_SECONDS)
        except psutil.Error:
            usage = reap(process, True)
    return {
        "peak_process_rss_bytes": _process_peak(usage),
        "peak_per_worker_rss_bytes": {"value": None, "reason": "worker_high_water_mark_not_instrumented"},
        "sampled_process_tree_rss_bytes": {
            "value": peak, "reason": reason if peak is None else None,
            "samples": samples, "poll_seconds": _SAMPLE_SECONDS if psutil is not None else None,
        },
    }


def _trial(staging: Path, recipe: Recipe, workers: int, seed: int, count: int, psutil) -> dict:
    with TemporaryDirectory(prefix="trial-", dir=staging) as directory:
        root = Path(directory)
        dataset = root / "dataset"
        argv = recipe.generator_args(seed, count, workers)
        command = [sys.executable, "-B", str(_GENERATOR), *argv, "--output", str(dataset)]
        with (root / "stdout").open("wb") as stdout, (root / "stderr").open("w+b") as stderr:
            started = perf_counter()
            with subprocess.Popen(command, cwd=_ROOT, stdout=stdout, stderr=stderr) as process:
                try:
                    memory = _wait_for_trial(process, psutil)
                except BaseException:
                    process.terminate()
                    raise
                elapsed = perf_counter() - started
                if process.returncode:
                    stderr.seek(0, os.SEEK_END)
                    stderr.seek(max(0, stderr.tell() - 4096))
                    diagnostic = stderr.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"{recipe.name}/{workers} generator exited {process.returncode}. {diagnostic}"
                    )
        expected = min(count, recipe.count_limit) if recipe.count_limit is not None else count
        counts = _read_counts(dataset, recipe, expected)
        metadata = json.loads((dataset / "metadata.json").read_bytes())
        if (metadata["requested_workers"], metadata["workers"]) != (workers, min(workers, expected)):
            raise ValueError("Generator worker metadata differs from the requested workload")
        required = ("reports.jsonl",)
        if recipe.format != "jpg":
            required += (_AUXILIARY_ARTIFACTS[0],)
        if recipe.format != "pdf":
            required += _AUXILIARY_ARTIFACTS[1:]
        artifacts = {name: file_sha256(dataset / name) for name in required}
        source = {"sources": metadata["source_sha256"], "inputs": metadata["input_sha256"]}
        return {
            "recipe": recipe.name, "workers": workers, "effective_workers": metadata["workers"],
            "generator_args": argv, "counts": counts, "artifacts_sha256": artifacts,
            "seconds": elapsed, "reports_per_second": counts["reports"] / elapsed,
            "pages_per_second": counts["pages"] / elapsed, "memory": memory,
            "runtime_versions": metadata["runtime_versions"], "generator_fingerprints": source,
        }


def _determinism(trials: list[dict]) -> dict:
    groups = {}
    for trial in trials:
        recipe = trial["recipe"]
        artifacts = trial["artifacts_sha256"]
        group = groups.setdefault(recipe, {
            "reference_artifacts_sha256": artifacts, "identical": True, "different_trials": [],
        })
        if artifacts != group["reference_artifacts_sha256"]:
            group["identical"] = False
            group["different_trials"].append({
                "workers": trial["workers"], "round": trial.get("round"), "artifacts_sha256": artifacts,
            })
    return groups


def _warming_summary(trials: list[dict], recipes: tuple[Recipe, ...]) -> list[dict]:
    summary = []
    for recipe in recipes:
        for workers in _WORKERS:
            warm = [t for t in trials if t["recipe"] == recipe.name and t["workers"] == workers and t["round"]]
            peaks = [t["memory"]["peak_process_rss_bytes"]["value"] for t in warm]
            missing = sum(value is None for value in peaks)
            summary.append({
                "recipe": recipe.name, "workers": workers, "samples": len(warm),
                **{f"median_{field}": median(t[field] for t in warm)
                   for field in ("seconds", "reports_per_second", "pages_per_second")},
                "max_peak_process_rss_bytes": None if missing or not peaks else max(peaks),
                "peak_process_rss_unavailable_trials": missing,
            })
    return summary


def _benchmark(args, destination: Path) -> dict:
    try:
        import psutil
    except ImportError:
        psutil = None
    environment = {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "psutil": psutil.__version__ if psutil is not None else None,
    }
    recipes = _matrix(args.matrix)
    trials = []
    for round_index in range(args.repetitions + 1):
        for recipe, workers in _order(recipes, round_index):
            trial = _trial(destination, recipe, workers, args.seed, args.count, psutil)
            trial.update({"round": round_index, "phase": "warmed" if round_index else "initial"})
            trials.append(trial)
    fingerprints = trials[0]["generator_fingerprints"]
    if any(trial["generator_fingerprints"] != fingerprints for trial in trials):
        raise ValueError("Generator source or input fingerprints changed during the benchmark")
    checks = _determinism(trials)
    return {
        "benchmark_schema_version": 1, "passed": all(c["identical"] for c in checks.values()),
        "settings": {"matrix": args.matrix, "seed": args.seed, "count": args.count,
                     "warmed_repetitions": args.repetitions, "workers": list(_WORKERS)},
        "recipes": [asdict(recipe) for recipe in recipes], "trials": trials,
        "generator_fingerprints": fingerprints, "benchmark_source_sha256": file_sha256(Path(__file__)),
        "environment": environment,
        "environment_sha256": sha256(json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "determinism": checks, "warmed_summary": _warming_summary(trials, recipes),
        "measurement_scope": {
            "timing": "subprocess wall time including startup and output writes, excluding receipt inspection",
            "initial_round": "first execution per cell; OS caches are not reset",
            "page_count": "PDF decoder page count reconciled with JPEG inventory where applicable",
            "process_tree_rss": "optional psutil sample sum; includes shared pages and auxiliary processes",
            "peak_process_rss": "wait4 ru_maxrss of the reaped generator: the largest single process high-water "
                                "mark among it and the descendants it waited for; not concurrent aggregate memory",
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or empty benchmark receipt directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=80, help="Requested reports per trial (600 DPI capped at 12)")
    parser.add_argument("--matrix", choices=("quick", "dpi", "stress"), default="quick")
    parser.add_argument("--repetitions", type=int, default=5, help="Measured repeats after each initial trial")
    args = parser.parse_args(argv)
    if args.count < 1 or args.repetitions < 1:
        parser.error("--count and --repetitions must be positive")
    try:
        with staged_output(args.output) as destination:
            receipt = _benchmark(args, destination)
            (destination / "benchmark.json").write_bytes(  # LF on every platform
                (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
            )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Generator benchmark: {exc}", file=sys.stderr)
        return 2
    print(f"{len(receipt['trials'])} generator trials. Receipt: {args.output / 'benchmark.json'}")
    return 0 if receipt["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
