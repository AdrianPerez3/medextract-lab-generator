"""Verify detached R3.1 captures through the public v3 source and capture CLIs."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

import generate_complete_synthetic as generator


_CAPTURE = Path(__file__).resolve().parents[1] / "capture_report_views.py"


def generate(root):
    assert generator.main(["--schema-version", "3", "--format", "pdf",
                           "--scenario", "glucose-absent-repeat-v1",
                           "--report-profile", "en-US", "--template-family", "stacked-panel",
                           "--case-namespace", "capture-cli-test", "--count", "1", "--workers", "1",
                           "--output", str(root)]) == 0


def run(source, destination, recipe, *options):
    return subprocess.run([sys.executable, "-B", str(_CAPTURE), "--dataset", str(source),
                           "--output", str(destination), "--capture-recipe", recipe, "--dpi", "137", *options],
                          cwd=destination.parent, capture_output=True, text=True, timeout=45)


def records(root, name="captures.jsonl"):
    return [json.loads(line) for line in (root / name).read_bytes().splitlines()]


def test_clean_and_photocopy_bind_same_pdf_raster_and_repeat_bytes(tmp_path):
    source, clean, copy, repeat = (tmp_path / name for name in ("pdfs", "clean", "copy", "again"))
    generate(source)
    for destination, recipe in ((clean, "clean-v2"), (copy, "photocopy-v1"), (repeat, "photocopy-v1")):
        result = run(source, destination, recipe)
        assert result.returncode == 0, result.stderr
        meta = json.loads((destination / "metadata.json").read_bytes())
        assert meta["captures_manifest_sha256"] == sha256((destination / "captures.jsonl").read_bytes()).hexdigest()
    assert {file.relative_to(copy): file.read_bytes() for file in copy.rglob("*") if file.is_file()} == {
        file.relative_to(repeat): file.read_bytes() for file in repeat.rglob("*") if file.is_file()}
    for original, a, b in zip(records(source, "reports.jsonl"), records(clean), records(copy), strict=True):
        assert a["source_raster_sha256"] == b["source_raster_sha256"]
        assert a["view_id"] != b["view_id"] and a["sha256"] != b["sha256"]
        assert a["source_pdf"]["sha256"] == b["source_pdf"]["sha256"] == original["sha256"][original["pdf"]]
        assert a["report_profile"] == b["report_profile"] == "en-US"
        assert a["geometry_stages"] == b["geometry_stages"] == []
        scale = np.diag([a["width"] / 612, a["height"] / 792, 1]).tolist()
        assert a["pdf_to_image"] == b["pdf_to_image"] == scale
        assert a["width"] == 1165 and a["height"] == 1507
        for path, record, mode in ((clean, a, "RGB"), (copy, b, "L")):
            media = path / record["path"]
            assert sha256(media.read_bytes()).hexdigest() == record["sha256"]
            with Image.open(media) as image:
                assert image.format == "JPEG" and image.mode == mode and image.size == (1165, 1507)


def test_camera_trace_preserves_stage_order_and_resolved_tier(tmp_path):
    source, destination = tmp_path / "pdfs", tmp_path / "camera"
    generate(source)
    result = run(source, destination, "camera-v1", "--capture-tier", "3")
    assert result.returncode == 0, result.stderr
    for page in records(destination):
        assert page["resolved_tier"] == 3
        stages = page["geometry_stages"]
        assert [s["name"] for s in stages] in (["perspective"], ["perspective", "rotation"])
        transform = np.diag([page["width"] / 612, page["height"] / 792, 1])
        for stage in stages:
            assert stage["clip"] == [0, 0, page["width"], page["height"]]
            transform = np.array(stage["matrix"]) @ transform
        assert np.array(page["pdf_to_image"]) == pytest.approx(transform)


def test_source_media_drift_and_incompatible_options_leave_no_bundle(tmp_path):
    source = tmp_path / "pdfs"
    generate(source)
    invalid = tmp_path / "invalid"
    result = run(source, invalid, "clean-v2", "--capture-tier", "0")
    assert result.returncode == 2 and not invalid.exists()
    report = records(source, "reports.jsonl")[0]
    with (source / report["pdf"]).open("ab") as handle:
        handle.write(b"\n% Extra PDF bytes\n")
    result = run(source, invalid, "clean-v2")
    assert result.returncode == 2 and "digest" in result.stderr and not invalid.exists()


def test_multipage_pdf_emits_a_distinct_capture_for_each_validated_page(tmp_path, monkeypatch):
    original = generator.render_simple_pdf

    def tall_rows(report, config, output, **options):
        return original(report, {**config, "row_height_factor": 19}, output, **options)

    monkeypatch.setattr(generator, "render_simple_pdf", tall_rows)
    source, destination = tmp_path / "multipage", tmp_path / "captures"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--report-profile", "en-US",
                           "--case-namespace", "capture-multipage-test", "--count", "1", "--workers", "1",
                           "--output", str(source)]) == 0
    result = run(source, destination, "clean-v2")
    assert result.returncode == 0, result.stderr
    a, b = records(destination)
    assert [a["page"], b["page"]] == [1, 2] and a["source_pdf"] == b["source_pdf"]
    assert a["view_id"] != b["view_id"] and a["source_raster_sha256"] != b["source_raster_sha256"]
