"""Day 19 E4: every artifact of an unreleased format is byte-identical on Windows and POSIX.

Formats added after the published commit cedb3969 are written with LF on every platform, so their bytes, digests and
the identifiers derived from them (reports.jsonl digest -> source_report_group_id -> view IDs) do not depend on the
platform. The routes published at cedb3969 keep this platform's text-mode newlines: the v2 generator labels,
reports.jsonl, coverage and metadata, and the v2 JSONL split. Across platforms they are equal after CRLF-to-LF
conversion.

windows_newlines() reproduces Windows newline translation in this process. Each test runs a writer normally and under
it, and compares the bytes. The assertions hold on Windows as well, where the normal run is the Windows one.
"""

from contextlib import nullcontext
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

import generate_complete_synthetic as generator
from scripts.lib.dataset_output import PDF_HEADINGS_NAME
from scripts.lib.newline_simulation import normalize_newlines, windows_newlines
from scripts.lib.test_pack_release import _allowlist, release  # noqa: F401  (fictional LOINC release fixture)


def _tree(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _differing(native, windows):
    """Names whose bytes differ between the two runs, or that only one run wrote."""
    return sorted(name for name in native.keys() | windows.keys() if native.get(name) != windows.get(name))


def test_windows_newlines_translates_text_writes_only_inside_the_context(tmp_path):
    native = os.linesep
    with windows_newlines():
        assert os.linesep == "\r\n"
        (tmp_path / "write_text").write_text("a\nb\n", encoding="utf-8")
        with open(tmp_path / "open", "x", encoding="utf-8") as stream:
            stream.write("a\n")
        (tmp_path / "explicit_lf").write_text("a\n", encoding="utf-8", newline="\n")
        (tmp_path / "bytes").write_bytes(b"a\n")
    assert os.linesep == native
    (tmp_path / "after").write_text("a\n", encoding="utf-8")
    files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert files == {"write_text": b"a\r\nb\r\n", "open": b"a\r\n", "explicit_lf": b"a\n", "bytes": b"a\n",
                     "after": ("a" + native).encode()}
    assert normalize_newlines(files["write_text"]) == b"a\nb\n"


# -- unreleased formats: LF everywhere ---------------------------------------------------------------------------


def test_routine_pack_bytes_do_not_depend_on_platform_newlines(tmp_path, release):
    """The routine terminology pack's digest is pinned across machines, so every member is LF on every platform."""
    from scripts.lib.input_pack import resolve_input_pack
    from scripts.lib.routine_pack import build_routine_pack

    allowlist = tmp_path / "allowlist.json"
    allowlist.write_bytes(json.dumps(_allowlist(), indent=1).encode("utf-8"))
    build_routine_pack(release, allowlist, tmp_path / "native")
    with windows_newlines():
        build_routine_pack(release, allowlist, tmp_path / "windows")
    native, windows = _tree(tmp_path / "native"), _tree(tmp_path / "windows")
    assert native["reference_ranges.json"].count(b"\n") > 2 and b"\r" not in native["reference_ranges.json"]
    assert _differing(native, windows) == []
    resolve_input_pack(tmp_path / "windows")


def _v3(root, *flags):
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--seed", "42", "--case-namespace",
                           "d19-newlines", "--workers", "1", *flags, "--output", str(root)]) == 0
    return _tree(root)


def _group_ids(tree):
    from scripts.lib.capture_geometry import source_report_group_id

    reports = tree["reports.jsonl"]
    digest = sha256(reports).hexdigest()
    return [source_report_group_id(digest, record["report_id"], record["sha256"][record["pdf"]])
            for record in map(json.loads, reports.splitlines())]


V3_RUNS = {
    "glucose-preview": ("--count", "2"),
    "coherent-previous-es-ES": ("--scenario", "coherent-previous-v1", "--report-profile", "es-ES", "--count", "2"),
}


@pytest.mark.parametrize("flags", V3_RUNS.values(), ids=V3_RUNS)
def test_v3_dataset_bytes_and_ids_do_not_depend_on_platform_newlines(tmp_path, flags):
    """Schema-3 labels, coverage and metadata are LF, so reports.jsonl and the source report group IDs that capture
    bundles, projections and scoring packages derive from its digest are the same on every platform."""
    native = _v3(tmp_path / "native", *flags)
    with windows_newlines():
        windows = _v3(tmp_path / "windows", *flags)
    text = [name for name in native if name.startswith(("ground_truth/", "normalized_ground_truth/"))]
    assert text and all(b"\n" in native[name] and b"\r" not in native[name] for name in text)
    assert _differing(native, windows) == []
    assert _group_ids(windows) == _group_ids(native)


# -- the v2 generator: published labels keep native newlines; the later heading layout is LF ------------------------


@pytest.fixture(scope="module")
def v2_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2-newlines")
    argv = ["--count", "3", "--seed", "42", "--workers", "1", "--format", "pdf", "--coordinates"]
    assert generator.main([*argv, "--output", str(root / "native")]) == 0
    with windows_newlines():
        assert generator.main([*argv, "--output", str(root / "windows")]) == 0
    return root / "native", root / "windows"


def test_v2_labels_keep_native_newlines(v2_runs):
    """Compatibility ruling: the v2 labels, published at cedb3969 with native newlines, are CRLF on Windows and equal
    the POSIX bytes after CRLF-to-LF conversion; the run's reports.jsonl, coverage and metadata stay native too."""
    native, windows = v2_runs
    labels = sorted(path.relative_to(native).as_posix() for folder in ("ground_truth", "normalized_ground_truth")
                    for path in (native / folder).iterdir())
    assert len(labels) == 6
    for name in labels:
        posix = normalize_newlines((native / name).read_bytes())
        assert b"\n" in posix and b"\r" not in posix, name
        assert (native / name).read_bytes() == posix.replace(b"\n", os.linesep.encode()), name
        assert (windows / name).read_bytes() == posix.replace(b"\n", b"\r\n"), name
        assert normalize_newlines((windows / name).read_bytes()) == posix, name
    for name in ("reports.jsonl", "coverage_report.json", "metadata.json"):
        data = (windows / name).read_bytes()
        assert data.count(b"\r\n") == data.count(b"\n") > 0, name


def test_v2_heading_layout_bytes_do_not_depend_on_platform_newlines(v2_runs):
    """pdf_headings.jsonl was added after cedb3969, so it is LF on every platform."""
    native, windows = v2_runs
    data = (native / PDF_HEADINGS_NAME).read_bytes()
    assert data.count(b"\n") == 3 and b"\r" not in data
    assert (windows / PDF_HEADINGS_NAME).read_bytes() == data


# -- cohort fixtures and benchmark receipts --------------------------------------------------------------------------


def _cohort(output):
    from scripts.simulate_panel_cohort import main

    assert main(["--output", str(output), "--count", "2", "--seed", "42", "--visits", "2"]) == 0
    return output


def test_cohort_receipt_bytes_do_not_depend_on_platform_newlines(tmp_path):
    native = _tree(_cohort(tmp_path / "native"))
    with windows_newlines():
        windows = _tree(_cohort(tmp_path / "windows"))
    assert native["receipt.json"].count(b"\n") > 2 and b"\r" not in native["receipt.json"]
    assert _differing(native, windows) == []


def test_cohort_audit_bytes_do_not_depend_on_platform_newlines(tmp_path):
    from scripts.audit_simulation_model import main

    cohort = _cohort(tmp_path / "cohort")
    native = main(["--cohort", str(cohort), "--output", str(tmp_path / "native.json")])
    with windows_newlines():
        windows = main(["--cohort", str(cohort), "--output", str(tmp_path / "windows.json")])
    assert native == windows != 2
    data = (tmp_path / "native.json").read_bytes()
    assert data.count(b"\n") > 2 and b"\r" not in data
    assert (tmp_path / "windows.json").read_bytes() == data


def test_benchmark_receipt_bytes_do_not_depend_on_platform_newlines(tmp_path, monkeypatch):
    from scripts import benchmark_generator

    receipt = {"passed": True, "matrix": "quick", "trials": [{"recipe": "fixture", "seconds": 1.5}]}
    monkeypatch.setattr(benchmark_generator, "_benchmark", lambda args, destination: receipt)
    assert benchmark_generator.main(["--output", str(tmp_path / "native")]) == 0
    with windows_newlines():
        assert benchmark_generator.main(["--output", str(tmp_path / "windows")]) == 0
    data = (tmp_path / "native" / "benchmark.json").read_bytes()
    assert data.count(b"\n") > 2 and b"\r" not in data
    assert (tmp_path / "windows" / "benchmark.json").read_bytes() == data


# -- end to end: v3 generation -> capture -> projection -> scoring package -> split plan ------------------------------
# One small pipeline (3 coherent-routine reports, clean-v2 at 72 dpi, workers 1), run twice in this process: normally
# and under windows_newlines(). Every step writes in this process, so the simulation reaches every writer compared;
# the only children are the Poppler tools the split planner's E1 audit reads (pdfinfo, pdftotext), whose output is
# parsed, not written. About 2 s on an M-series Mac, most of it the split plan's audit.

E2E_RUN = ("--scenario", "coherent-routine-v1", "--report-profile", "es-ES", "--template-family", "sectioned-table",
           "--count", "3")
E2E_POLICY = {"schema_version": 1, "fractions": {"train": 34, "val": 33, "test": 33},
              "min_groups": {"train": 1, "val": 1, "test": 1}, "min_primary_groups": 1, "holdouts": []}
# Text artifacts whose bytes are LF by contract (each must contain a newline and no carriage return).
E2E_LF = ("pdfs/reports.jsonl", "pdfs/coverage_report.json", "pdfs/metadata.json", "captures/captures.jsonl",
          "captures/metadata.json", "projection/projection.jsonl", "projection/metadata.json",
          "scoring/manifest.jsonl", "scoring/protocol.json", "scoring/crosswalk.jsonl", "scoring/inputs/inputs.jsonl",
          "scoring/metadata.json")


def _pipeline(root):
    from scripts.capture_report_views import main as capture
    from scripts.prepare_capture_scoring import main as prepare
    from scripts.project_capture_views import main as project

    dataset, captures, projection, scoring = (root / name for name in ("pdfs", "captures", "projection", "scoring"))
    _v3(dataset, *E2E_RUN)
    assert capture(["--dataset", str(dataset), "--output", str(captures), "--capture-recipe", "clean-v2",
                    "--dpi", "72"]) == 0
    assert project(["--dataset", str(dataset), "--captures", str(captures), "--output", str(projection)]) == 0
    assert prepare(["--dataset", str(dataset), "--view", "clean", str(captures), str(projection),
                    "--output", str(scoring)]) == 0
    if all(shutil.which(tool) for tool in ("pdfinfo", "pdftotext")):
        from scripts.build_evaluation_splits import main as plan

        policy = root / "split-policy.json"
        policy.write_bytes(json.dumps(E2E_POLICY).encode("utf-8"))
        assert plan(["--dataset", str(dataset), "--policy", str(policy), "--output", str(root / "splits"),
                     "--seed", "173"]) == 0
    return root


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e-newlines")
    native = _pipeline(root / "native")
    with windows_newlines():
        windows = _pipeline(root / "windows")
    return native, windows


def test_v3_pipeline_bytes_and_ids_do_not_depend_on_platform_newlines(e2e):
    """Labels, reports.jsonl, capture manifests, projection and scoring package: identical bytes, hence identical
    source report groups, view IDs and scoring pages, with and without Windows newline translation."""
    native, windows = (_tree(root) for root in e2e)
    for name in E2E_LF:
        assert b"\n" in native[name] and b"\r" not in native[name], name
    labels = [name for name in native if name.startswith(("pdfs/ground_truth/", "pdfs/normalized_ground_truth/"))]
    assert len(labels) == 6 and all(b"\r" not in native[name] for name in labels)
    assert _differing(native, windows) == []


def test_v3_split_plan_bytes_do_not_depend_on_platform_newlines(e2e):
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftotext")):
        pytest.skip("The split planner's independent PDF audit requires Poppler (pdfinfo, pdftotext)")
    native, windows = (_tree(root / "splits") for root in e2e)
    assert {"evaluation_splits.json", "split_receipt.json"} <= set(native)
    assert all(b"\r" not in data for data in native.values())
    assert _differing(native, windows) == []


# -- JSON receipts printed to stdout (formats added after cedb3969) -----------------------------------------------
# windows_newlines() does not reach sys.stdout, so each run gets its own UTF-8 stdout: LF as on POSIX, or translating
# "\n" to "\r\n" as CPython's Windows stdout does. In-process runs need no simulated child and hold on every platform.


def _stdout_bytes(call, *, windows):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\r\n" if windows else "\n",
                              write_through=True)
    saved, sys.stdout = sys.stdout, stream
    try:
        with windows_newlines() if windows else nullcontext():
            code = call()
        stream.flush()
        return code, stream.buffer.getvalue()
    finally:
        sys.stdout = saved


def _assert_lf_receipt(call):
    native = _stdout_bytes(call, windows=False)
    windows = _stdout_bytes(call, windows=True)
    code, data = native
    assert data.count(b"\n") > 2 and b"\r" not in data and json.loads(data)
    assert windows == native
    return code


def test_capture_validation_receipt_is_lf_on_every_platform(e2e):
    from scripts.validate_capture_views import main

    root = e2e[0]
    argv = ["--dataset", str(root / "pdfs"), "--captures", str(root / "captures"),
            "--projection", str(root / "projection"), "--json-receipt"]
    assert _assert_lf_receipt(lambda: main(argv)) == 0


def test_dataset_validation_receipt_is_lf_on_every_platform(e2e):
    from scripts.validate_synthetic_dataset import main

    argv = ["--dataset", str(e2e[0] / "pdfs"), "--expected-count", "3", "--json-receipt"]
    assert _assert_lf_receipt(lambda: main(argv)) == 0


def test_artifact_audit_receipts_are_lf_on_every_platform(e2e):
    from scripts.audit_evaluation_artifacts import main

    dataset = ["dataset", "--dataset", str(e2e[0] / "pdfs"), "--expected-count", "3"]
    assert _assert_lf_receipt(lambda: main(dataset)) == 0
    baselines = Path(__file__).resolve().parents[2] / "docs" / "benchmarks" / "baselines-v1.json"
    replay = ["replay", "--baselines", str(baselines), "--baseline", "ocr-punctuation-v1"]
    assert _assert_lf_receipt(lambda: main(replay)) == 2  # a registered baseline without a score replay
