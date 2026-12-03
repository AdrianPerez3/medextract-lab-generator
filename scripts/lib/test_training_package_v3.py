"""V3 split admission and payload regressions through the public packaging CLI."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import generate_complete_synthetic as generator
from scripts.build_evaluation_splits import plan_dataset
from scripts.lib.dataset_output import staged_output
from scripts.lib.evaluation_source import PdfSplitSource
from scripts.lib.evaluation_splits import canonical_bytes
from scripts.lib.training_package_v3 import _render_pdf_pages, _training_rows, _write_streams


_CLI = Path(__file__).resolve().parents[1] / "package_training_data.py"
_FORMATS = ("sft", "dpo", "grpo")
_SPLITS = ("train", "val", "test")
_FIELDS = {"test_name", "value", "unit", "reference_range", "flag", "panel"}


@pytest.fixture(scope="module")
def e2_pdf_sources(tmp_path_factory):
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("Building the audited v3 PDF fixture requires Poppler")
    path = tmp_path_factory.mktemp("package-v3")
    dataset, assignments = path / "dataset", path / "splits"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--count", "5", "--workers", "1",
                           "--case-namespace", "package-v3-test", "--include-correction", "--output", str(dataset)]) == 0
    policy = {"schema_version": 1, "min_groups": {"train": 1, "val": 1, "test": 1}}
    assert plan_dataset(dataset, policy, assignments, seed=173)["eligible"]
    return dataset, assignments


def run(dataset, assignment, output, *options):
    return subprocess.run([sys.executable, "-B", str(_CLI), "--dataset", str(dataset),
                           "--evaluation-splits", str(assignment), "--output", str(output), *options],
                          cwd=output.parent, capture_output=True, text=True, timeout=15)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def answer(kind, row):
    return json.loads(row["solution"] if kind == "grpo" else row["messages"][-1]["content"])


def test_absent_only_target_keeps_the_printed_answer_without_a_dpo_mutation():
    target = {"results": [{"test_name": "Glucosa", "value": "No realizado", "unit": "",
                          "reference_range": "", "flag": None, "panel": "Muestra 1"}]}
    streams, error = _training_rows(target, ["page.png"], "extraction", include_dpo=False)
    assert streams.keys() == {"sft", "grpo"} and error is None
    assert all(answer(kind, row) == target for kind, row in streams.items())


@pytest.mark.parametrize("task", ("extraction", "normalization"))
def test_absent_repeat_packages_both_episodes_and_reports_the_skipped_dpo_lines(tmp_path, task):
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("The v3 packaging handoff requires an independent Poppler audit")
    dataset = tmp_path / "dataset"
    assert generator.main(["--schema-version", "3", "--format", "pdf",
                           "--scenario", "glucose-absent-repeat-v1", "--case-namespace", "package-repeat",
                           "--count", "3", "--workers", "1", "--output", str(dataset)]) == 0
    policy = {"schema_version": 1, "min_groups": {split: 1 for split in _SPLITS}}
    frozen = plan_dataset(dataset, policy, tmp_path / "strict", seed=173)
    assert frozen["components"] == 1 and not frozen["eligible"]
    assert not (tmp_path / "strict" / "evaluation_splits.json").exists()

    policy = {"schema_version": 1, "fractions": {"train": 100, "val": 0, "test": 0}}
    splits = tmp_path / "train-only"
    assert plan_dataset(dataset, policy, splits, seed=173)["eligible"]
    package = tmp_path / "package"
    result = run(dataset, splits / "evaluation_splits.json", package, "--task", task)
    assert result.returncode == 0, result.stderr
    receipt = read(package / "packaging_report.json")
    assert receipt["dpo_skips"] == {"absent_only": {"train": 3, "val": 0, "test": 0}}
    assert receipt["dpo_errors"] == {"lost_decimal_mark": 3}
    assert receipt["total_lines"] == 15
    streams = {kind: rows(package / f"{kind}_train.jsonl") for kind in _FORMATS}
    assert {kind: len(stream) for kind, stream in streams.items()} == {"sft": 6, "dpo": 3, "grpo": 6}
    for kind, stream in streams.items():
        assert receipt["formats"][kind]["split_details"]["train"]["lines"] == len(stream)
    entries = rows(package / "example_index.jsonl")
    assert len(entries) == 6
    for entry in entries:
        visible = read(dataset / "ground_truth" / f"{entry['report_id']}.json")["results"][0]
        fields = _FIELDS | ({"loinc"} if task == "normalization" else set())
        expected = {"results": [{field: visible[field] for field in fields}]}
        for kind in ("sft", "grpo"):
            assert answer(kind, streams[kind][entry["line"] - 1]) == expected
        if visible["value"] == "No realizado":
            assert visible["unit"] == "" and entry["dpo_line"] is None and entry["dpo_error"] is None
        else:
            dpo = streams["dpo"][entry["dpo_line"] - 1]
            assert answer("dpo", dpo) == expected
            wrong = json.loads(dpo["rejected_response"])["results"][0]
            assert wrong == {**expected["results"][0], "value": visible["value"].replace(",", "")}


def test_training_targets_omit_opaque_lineage_ids(e2_pdf_sources, tmp_path):
    from PIL import Image

    dataset, splits = e2_pdf_sources
    assignment = splits / "evaluation_splits.json"
    output = tmp_path / "package"
    result = run(dataset, assignment, output)
    assert result.returncode == 0, result.stderr
    receipt = read(output / "packaging_report.json")
    assert receipt["assignment_sha256"] == sha256(assignment.read_bytes()).hexdigest()
    assert receipt["total_lines"] == 18
    index = rows(output / "example_index.jsonl")
    accepted = {row["report_id"]: row["split"] for row in read(assignment)["assignments"]}
    assert len(index) == len({row["report_id"] for row in index}) == len(accepted)
    assert {row["report_id"]: row["split"] for row in index} == accepted
    assert accepted["RPT_000000"] == accepted["RPT_000000_v2"]
    for split in _SPLITS:
        selected = [row for row in index if row["split"] == split]
        data = {kind: rows(output / f"{kind}_{split}.jsonl") for kind in _FORMATS}
        assert {len(stream) for stream in data.values()} == {len(selected)}
        for position, item in enumerate(selected):
            visible = read(dataset / "ground_truth" / (item["report_id"] + ".json"))
            expected = {"results": [{field: row[field] for field in _FIELDS} for row in visible["results"]]}
            images = [page["path"] for page in item["pages"]]
            for kind, stream in data.items():
                sample = stream[position]
                assert sample["images"] == images
                assert sample["messages"][1]["content"].count("<image>") == len(images)
                assert [turn["role"] for turn in sample["messages"]] == (
                    ["system", "user"] if kind == "grpo" else ["system", "user", "assistant"])
                assert answer(kind, sample) == expected
                assert all(result.keys() == _FIELDS for result in answer(kind, sample)["results"])
            negative = json.loads(data["dpo"][position]["rejected_response"])
            assert negative != expected
            assert all(result.keys() == _FIELDS for result in negative["results"])
            changes = [key for actual, wrong in zip(expected["results"], negative["results"], strict=True)
                       for key in actual if actual[key] != wrong[key]]
            assert changes == ["value"]
            for page in item["pages"]:
                with Image.open(output / page["path"]) as raster:
                    assert raster.format == "PNG" and raster.size == (page["width"], page["height"])
                assert sha256((output / page["path"]).read_bytes()).hexdigest() == page["sha256"]


@pytest.mark.parametrize("mutation", ("digest", "refreshed_move", "source_label", "manifest", "policy", "receipt"))
def test_packaging_rejects_stale_assignments_without_output(e2_pdf_sources, tmp_path, mutation):
    source, assignment_root = e2_pdf_sources
    dataset, splits = tmp_path / "dataset", tmp_path / "splits"
    shutil.copytree(source, dataset)
    shutil.copytree(assignment_root, splits)
    assignment = splits / "evaluation_splits.json"
    receipt = splits / "split_receipt.json"
    if mutation in ("source_label", "manifest"):
        path = dataset / ("ground_truth/RPT_000000.json" if mutation == "source_label" else "reports.jsonl")
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "receipt":
        receipt.unlink()
    elif mutation == "policy":
        changed = read(receipt)
        changed["policy"]["fractions"] = {"train": 60, "val": 20, "test": 20}
        receipt.write_bytes(canonical_bytes(changed))
    elif mutation == "digest":
        assignment.write_bytes(assignment.read_bytes() + b"\n")
    else:
        changed = read(assignment)
        first = changed["assignments"][0]
        new_partition = "val" if first["split"] == "train" else "train"
        for row in changed["assignments"]:
            if row["group_id"] == first["group_id"]:
                row["split"] = new_partition
        data = canonical_bytes(changed) + b"\n"
        assignment.write_bytes(data)
        changed = read(receipt)
        changed["assignment_sha256"] = sha256(data).hexdigest()
        receipt.write_bytes(canonical_bytes(changed))
    output = tmp_path / "output"
    result = run(dataset, assignment, output)
    assert result.returncode == 1, result.stderr
    assert not output.exists()


def test_explicit_normalization_and_legacy_options(e2_pdf_sources, tmp_path):
    dataset, splits = e2_pdf_sources
    assignment = splits / "evaluation_splits.json"
    output = tmp_path / "normalized"
    completed = run(dataset, assignment, output, "--task", "normalization")
    assert completed.returncode == 0, completed.stderr
    for index in rows(output / "example_index.jsonl"):
        sample = rows(output / f"sft_{index['split']}.jsonl")[index["line"] - 1]
        assert all(result.keys() == _FIELDS | {"loinc"} and result["loinc"] == "2345-7"
                   for result in answer("sft", sample)["results"])
    for options in (("--split", "80,10,10"), ("--seed", "173")):
        rejected = run(dataset, assignment, tmp_path / "excluded", *options)
        assert rejected.returncode == 1 and not (tmp_path / "excluded").exists()


def test_replays_nonempty_holdout_and_leaves_development_empty(e2_pdf_sources, tmp_path):
    dataset, _ = e2_pdf_sources
    split_output = tmp_path / "test-only"
    policy = {"schema_version": 1, "fractions": {"train": 0, "val": 0, "test": 100},
              "min_groups": {"train": 0, "val": 0, "test": 1}, "min_primary_groups": 1,
              "holdouts": [{"split": "test", "by": "alias", "values": ["Glucosa"]}]}
    assert plan_dataset(dataset, policy, split_output, seed=173)["eligible"]
    output = tmp_path / "only-test-package"
    result = run(dataset, split_output / "evaluation_splits.json", output)
    assert result.returncode == 0, result.stderr
    assert len(list((output / "images" / "test").glob("*.png"))) == 6
    assert read(output / "packaging_report.json")["formats"]["sft"]["splits"] == {"train": 0, "val": 0, "test": 6}


def test_writer_excludes_quarantine_from_every_stream_and_image_directory(e2_pdf_sources, tmp_path):
    dataset, split_output = e2_pdf_sources
    assignments = read(split_output / "evaluation_splits.json")["assignments"]
    excluded = [row for row in assignments if row["report_id"].startswith("RPT_000000")]
    for row in excluded:
        row["split"] = "quarantine"
    _write_streams(PdfSplitSource.read(dataset), assignments, tmp_path, "extraction")
    index = rows(tmp_path / "example_index.jsonl")
    assert len(index) == len(assignments) - len(excluded)
    assert not list((tmp_path / "images").rglob("RPT_000000*.png"))
    for kind in _FORMATS:
        emitted = sum(len(rows(tmp_path / f"{kind}_{split}.jsonl")) for split in _SPLITS)
        assert emitted == len(index)


def _two_pages(title):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import A4

    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=A4, invariant=1)
    canvas.setTitle(title)
    for color in ((1, 0, 0), (0, 0, 1)):
        canvas.setFillColorRGB(*color)
        canvas.rect(0, 0, *A4, stroke=0, fill=1)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def test_two_page_raster_order_and_collision_aborts_publication(tmp_path):
    from PIL import Image

    data = _two_pages("one")
    other = _two_pages("two")
    assert sha256(data).hexdigest() != sha256(other).hexdigest()
    destination = tmp_path / "package"
    with pytest.raises(ValueError, match="Exact raster crosses frozen partitions"), staged_output(destination) as stage:
        for split in ("train", "test"):
            (stage / "images" / split).mkdir(parents=True)
        raster_owners = {}
        pages = _render_pdf_pages(data, 2, stage, "train", "RPT_000001", raster_owners)
        assert [page["page"] for page in pages] == [1, 2]
        for page, color in zip(pages, ((255, 0, 0), (0, 0, 255)), strict=True):
            with Image.open(stage / page["path"]) as image:
                assert image.getpixel((20, 20)) == color
        _render_pdf_pages(other, 2, stage, "test", "RPT_000002", raster_owners)
    assert not destination.exists()


def test_v3_destinations_cannot_invalidate_the_bound_pdf_source(e2_pdf_sources, tmp_path):
    original, splits = e2_pdf_sources
    dataset = tmp_path / "dataset"
    shutil.copytree(original, dataset)
    forbidden = dataset / "images"
    result = run(dataset, splits / "evaluation_splits.json", forbidden)
    assert result.returncode == 1 and "reserved" in result.stderr
    assert not forbidden.exists()
    with pytest.raises(ValueError, match="reserved"):
        plan_dataset(dataset, {"schema_version": 1}, forbidden / "deep", seed=173)
    assert not forbidden.exists()


@pytest.mark.parametrize("name", ("evaluation_splits.json", "split_receipt.json"))
def test_v3_packaging_rejects_nonregular_split_inputs(e2_pdf_sources, tmp_path, name):
    if not hasattr(os, "mkfifo"):
        pytest.skip("Named pipes require a POSIX filesystem")
    dataset, original = e2_pdf_sources
    splits = tmp_path / "split"
    shutil.copytree(original, splits)
    (splits / name).unlink()
    os.mkfifo(splits / name)
    output = tmp_path / "package"
    result = run(dataset, splits / "evaluation_splits.json", output)
    assert result.returncode == 1 and "regular split file" in result.stderr
    assert not output.exists()
