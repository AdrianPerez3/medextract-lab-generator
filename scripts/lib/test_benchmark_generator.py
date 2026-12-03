"""Tests for the explicit benchmark matrix and its measurements."""

import json
import os
from types import SimpleNamespace

import pytest

from scripts.benchmark_generator import (
    _determinism, _matrix, _order, _read_counts, _wait_for_trial, main,
)


def test_stress_matrix_keeps_the_600_dpi_trial_bounded():
    matrix = {recipe.name: recipe for recipe in _matrix("stress")}
    assert set(matrix) == {
        "pdf-coordinates", "clean-144", "mixed-144", "clean-300", "mixed-300",
        "catalog-pdf-coordinates", "catalog-clean-144", "tier4-600",
    }
    assert (matrix["tier4-600"].dpi, matrix["tier4-600"].count_limit) == (600, 12)
    assert matrix["tier4-600"].tiers == "0,0,0,0,1"
    assert matrix["catalog-pdf-coordinates"].coordinates
    assert matrix["catalog-clean-144"].name_style == "catalog"


def test_each_round_runs_every_cell_with_a_different_order():
    recipes = _matrix("quick")
    rounds = [_order(recipes, index) for index in range(6)]
    expected = {(recipe, workers) for recipe in recipes for workers in (1, 2, 4)}
    assert all(len(order) == len(expected) and set(order) == expected for order in rounds)
    assert len(set(rounds)) == 6
    assert rounds[0][:3] == tuple((recipes[0], workers) for workers in (1, 2, 4))


def test_manifest_drift_between_workers_or_repeats_is_failure():
    trials = [
        {"recipe": "clean", "workers": 1, "artifacts_sha256": {"reports.jsonl": "a", "sft_train.jsonl": "b"}},
        {"recipe": "clean", "workers": 2, "artifacts_sha256": {"reports.jsonl": "a", "sft_train.jsonl": "x"}},
        {"recipe": "mixed", "workers": 1, "artifacts_sha256": {"reports.jsonl": "b"}},
        {"recipe": "mixed", "workers": 1, "artifacts_sha256": {"reports.jsonl": "b"}},
    ]
    groups = _determinism(trials)
    assert not groups["clean"]["identical"]
    assert groups["mixed"]["identical"]


def test_jpeg_volume_is_measured_and_page_counts_are_reconciled(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "p.jpg").write_bytes(b"test jpeg size")
    manifest = tmp_path / "reports.jsonl"
    row = {"report_id": "r1", "pages": 1, "images": ["images/p.jpg"]}
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert _read_counts(tmp_path, _matrix("stress")[-1], 1) == {
        "reports": 1, "pages": 1, "jpeg_images": 1, "jpeg_bytes": 14,
    }
    row["pages"] = 2
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JPEG page count"):
        _read_counts(tmp_path, _matrix("stress")[-1], 1)


def test_repetitions_must_be_positive(tmp_path, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["--output", str(tmp_path / "out"), "--repetitions", "0"])
    assert "positive" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_sampled_tree_rss_keeps_shared_memory_and_worker_peak_separate():
    process = SimpleNamespace(pid=343, returncode=None)
    process.poll = lambda: process.returncode
    process.wait = lambda timeout=None: setattr(process, "returncode", 0)
    child = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=30))
    coordinator = SimpleNamespace(
        children=lambda recursive: [child], memory_info=lambda: SimpleNamespace(rss=80),
    )
    psutil = SimpleNamespace(Process=lambda pid: coordinator, Error=RuntimeError)
    states = iter((None, SimpleNamespace(ru_maxrss=4096)))
    measured = _wait_for_trial(process, psutil, reap=lambda process, blocking: next(states))
    assert measured["sampled_process_tree_rss_bytes"]["value"] == 110
    assert measured["sampled_process_tree_rss_bytes"]["samples"] == 1
    assert measured["peak_per_worker_rss_bytes"] == {
        "value": None, "reason": "worker_high_water_mark_not_instrumented",
    }


def test_missing_optional_sampler_is_reported(tmp_path):
    process = SimpleNamespace(wait=lambda: None)
    measured = _wait_for_trial(process, None, reap=lambda process, blocking: False)
    result = measured["sampled_process_tree_rss_bytes"]
    assert result == {"value": None, "reason": "psutil_unavailable", "samples": 0, "poll_seconds": None}
    assert measured["peak_process_rss_bytes"] == {"value": None, "reason": "wait4_unavailable"}


@pytest.mark.skipif(not hasattr(os, "wait4"), reason="wait4 is POSIX-only")
def test_wait4_reports_the_largest_single_process_peak_including_a_waited_grandchild():
    import subprocess
    import sys

    grandchild = "b = bytearray(96 * 2**20); [b.__setitem__(i, 1) for i in range(0, len(b), 4096)]"
    script = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {grandchild!r}], check=True)"
    with subprocess.Popen([sys.executable, "-c", script]) as process:
        measured = _wait_for_trial(process, None)
    assert process.returncode == 0
    peak = measured["peak_process_rss_bytes"]
    assert peak["reason"] is None and peak["value"] >= 96 * 2**20
    assert peak["scope"] == "largest single process in the generator tree (wait4 ru_maxrss)"
    assert peak["source_units"] == ("bytes" if sys.platform == "darwin" else "KiB")


def test_warmed_summary_reports_the_largest_measured_process_peak():
    from scripts.benchmark_generator import Recipe, _warming_summary

    recipe = Recipe("pdf-coordinates", "pdf", 300, "1,0,0,0,0", coordinates=True)
    def trial(workers, round_index, peak):
        memory = {"peak_process_rss_bytes": {"value": peak, "reason": None if peak else "wait4_unavailable"}}
        return {"recipe": recipe.name, "workers": workers, "round": round_index, "seconds": 1.0,
                "reports_per_second": 1.0, "pages_per_second": 1.0, "memory": memory}
    trials = [trial(workers, r, 10 * r + workers) for workers in (1, 2, 4) for r in (0, 1, 2)]
    trials[-1]["memory"]["peak_process_rss_bytes"] = {"value": None, "reason": "wait4_unavailable"}
    summary = {row["workers"]: row for row in _warming_summary(trials, (recipe,))}
    assert summary[1]["max_peak_process_rss_bytes"] == 21
    assert summary[4]["max_peak_process_rss_bytes"] is None
    assert summary[4]["peak_process_rss_unavailable_trials"] == 1
