"""R4.2 day 9: one canonical, count-specific generation plan composed once in report order."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

import generate_complete_synthetic as generator


def settings(*options):
    return generator.parse_args(["--output", "unused", "--workers", "1", *options])


def plan(tmp_path, name, *options, shard_size=8):
    from scripts.lib.generation_plan import create_plan

    return create_plan(settings(*options), tmp_path / name, shard_size=shard_size)


def composed(args):
    from scripts.lib.report_composer import ReportComposer
    from scripts.lib.template_engine import TemplateEngine

    composer = ReportComposer(str(args.data_dir), include_heuristic_numerics=args.include_heuristic_numerics,
                              name_style=args.name_style, strict_input_ranges=True, input_pack=None)
    return list(generator._work_items(args, Path("unused"), composer, TemplateEngine(), 2))


def test_every_planned_job_round_trips_exactly(tmp_path):
    from scripts.lib.generation_plan import load_plan

    args = settings("--count", "24", "--seed", "42", "--format", "both")
    header = plan(tmp_path, "plan", "--count", "24", "--seed", "42", "--format", "both")
    loaded = load_plan(tmp_path / "plan")
    assert loaded.header == header and header["count"] == 24
    jobs = list(loaded.jobs(0, 24, Path("elsewhere")))
    for (index, line_sha, job), original in zip(jobs, composed(args), strict=True):
        assert (job.report, job.template, job.seed, job.tier) == (
            original.report, original.template, original.seed, original.tier)
        assert type(job.template["variation"]).__name__ == "StochasticVariation"
        assert job.output == Path("elsewhere") and len(line_sha) == 64
    assert [shard["stop"] - shard["start"] for shard in header["shards"]] == [8, 8, 8]


def test_report_plan_is_count_specific_and_stable_on_resume(tmp_path):
    from scripts.lib.generation_plan import load_plan

    plan(tmp_path, "one", "--count", "1", "--format", "pdf")
    plan(tmp_path, "sixteen", "--count", "16", "--format", "pdf")
    one, sixteen = load_plan(tmp_path / "one"), load_plan(tmp_path / "sixteen")
    (_, _, first), = one.jobs(0, 1, Path("x"))
    (_, _, same), *_ = sixteen.jobs(0, 16, Path("x"))
    assert first.report.report_id == same.report.report_id == "RPT_000000"
    assert first.seed == same.seed == 4105531207827056
    rows = lambda job: sum(len(tests) for _, tests in job.report.panels)
    # The one-report run caps 25 selected rows; MCH and MCHC then lack RBC and HCT and are omitted.
    assert (rows(first), rows(same)) == (23, 17)
    assert one.header["plan_sha256"] != sixteen.header["plan_sha256"]
    again = plan(tmp_path, "again", "--count", "16", "--format", "pdf")
    assert again["plan_sha256"] == sixteen.header["plan_sha256"]
    for name in ("plan.json", "plan.jsonl"):
        assert (tmp_path / "again" / name).read_bytes() == (tmp_path / "sixteen" / name).read_bytes()


@pytest.mark.parametrize("options, message", (
    (("--count", "4", "--min-loinc-coverage", "5"), "exceeds the report count"),
    (("--count", "2", "--min-loinc-coverage", "2"), "25 rows per report"),
    (("--count", "6", "--min-loinc-coverage", "2"), "fewer than 2 times"),
))
def test_impossible_coverage_rejected_before_render(tmp_path, options, message):
    from scripts.lib.generation_plan import create_plan

    with pytest.raises(ValueError, match=message):
        create_plan(settings("--format", "both", *options), tmp_path / "plan", shard_size=4)
    assert not (tmp_path / "plan").exists()


def test_plan_refuses_schema_v3_and_invalid_shards(tmp_path):
    from scripts.lib.generation_plan import create_plan

    v3 = generator.parse_args(["--output", "unused", "--workers", "1", "--schema-version", "3", "--format", "pdf",
                               "--case-namespace", "plan-test"])
    with pytest.raises(ValueError, match="schema-v2"):
        create_plan(v3, tmp_path / "v3", shard_size=4)
    with pytest.raises(ValueError, match="shard size"):
        create_plan(settings("--count", "4"), tmp_path / "zero", shard_size=0)


@pytest.mark.parametrize("target", ("line", "header", "extra"))
def test_load_plan_rejects_tampering(tmp_path, target):
    from scripts.lib.generation_plan import load_plan

    plan(tmp_path, "plan", "--count", "6", "--format", "pdf", shard_size=3)
    root = tmp_path / "plan"
    if target == "line":
        lines = (root / "plan.jsonl").read_bytes().splitlines(keepends=True)
        lines[4] = lines[4].replace(b'"seed":', b'"seed": ', 1)
        (root / "plan.jsonl").write_bytes(b"".join(lines))
    elif target == "header":
        header = json.loads((root / "plan.json").read_bytes())
        header["settings"]["dpi"] = 144
        (root / "plan.json").write_text(json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n")
    else:
        (root / "notes.txt").write_text("x")
    with pytest.raises(ValueError):
        load_plan(root)


def test_plan_cli_writes_plan_and_rejects_render_options(tmp_path, capsys):
    from scripts.plan_synthetic_dataset import main

    assert main(["--plan", str(tmp_path / "plan"), "--shard-size", "5", "--count", "12", "--format", "pdf"]) == 0
    header = json.loads((tmp_path / "plan" / "plan.json").read_bytes())
    assert header["lines_sha256"] == sha256((tmp_path / "plan" / "plan.jsonl").read_bytes()).hexdigest()
    assert [shard["start"] for shard in header["shards"]] == [0, 5, 10]
    assert main(["--plan", str(tmp_path / "other"), "--shard-size", "5", "--workers", "2"]) == 2
    assert "--workers" in capsys.readouterr().err and not (tmp_path / "other").exists()
