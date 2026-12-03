"""R4.2 days 10–11: render planned shards privately, resume after interruption, merge verified shards."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import generate_complete_synthetic as generator
from scripts.lib.shard_output import WINDOWS_REFUSAL

_SETTINGS = ("--count", "9", "--seed", "7", "--format", "both", "--dpi", "72", "--coordinates",
             "--tiers", "1,0,0,0,0")
_RUN_FIELDS = {"generated_at", "workers", "requested_workers", "generation_plan"}
_TIMING_FIELDS = {"elapsed_seconds", "reports_per_second"}
# Sharded rendering refuses on Windows; tests that take a real lock or render a shard need a POSIX host.
posix_shards = pytest.mark.skipif(os.name == "nt", reason=WINDOWS_REFUSAL)


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    from scripts.lib.generation_plan import create_plan, load_plan

    root = tmp_path_factory.mktemp("plan")
    create_plan(generator.parse_args(["--output", "unused", "--workers", "1", *_SETTINGS]), root / "plan",
                shard_size=4)
    return load_plan(root / "plan")


def files(root, *, skip=()):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*"))
            if path.is_file() and path.name not in skip}


def render(planned, shard_id, output, **options):
    from scripts.lib.shard_output import render_shard

    return render_shard(planned, shard_id, output, **options)


def inventory(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
            for path in sorted(root.rglob("*"))}


class PlatformOs:
    """One module's view of another platform. A global os.name would switch pathlib to that platform's paths."""

    def __init__(self, name):
        self.name = name

    @staticmethod
    def kill(*args):
        pytest.fail("A PID probe was attempted; on Windows os.kill terminates the process")

    def __getattr__(self, attribute):
        return getattr(os, attribute)


def interrupted_render(target):
    """An interrupted render whose informational lock names a same-host writer that no longer exists."""
    import platform

    partial = target.parent / f".{target.name}.partial"
    partial.mkdir()
    (partial / "lock").write_text(json.dumps({"pid": 4194311, "host": platform.node()}))  # No such PID anywhere
    (partial / "state.json").write_bytes(b"{}\n")


def unread_shards(root):
    """Shard directories that a refused merge must never open."""
    shards = [root / f"shard-{shard_id}" for shard_id in range(3)]
    for shard in shards:
        shard.mkdir()
    return shards


def refused_render(tmp_path, planned, monkeypatch, platform_name, resume):
    """Render on a platform without advisory locks; return the refusal after checking nothing was touched."""
    from scripts.lib import shard_output

    target = tmp_path / "shard"
    if resume:
        interrupted_render(target)
    before = inventory(tmp_path)
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setattr(shard_output, "os", PlatformOs(platform_name))
    with pytest.raises(ValueError) as refused:
        render(planned, 2, target, resume=resume)
    assert inventory(tmp_path) == before
    assert "\n" not in str(refused.value)
    return str(refused.value)


@pytest.mark.parametrize("resume", (False, True))
def test_sharded_rendering_refuses_on_windows_before_touching_the_output(tmp_path, planned, monkeypatch, resume):
    from scripts.lib import shard_output

    assert refused_render(tmp_path, planned, monkeypatch, "nt", resume) == shard_output.WINDOWS_REFUSAL
    assert "Windows" in shard_output.WINDOWS_REFUSAL and "R4.3" in shard_output.WINDOWS_REFUSAL


@pytest.mark.parametrize("resume", (False, True))
def test_sharded_rendering_refuses_without_advisory_locks_before_touching_the_output(tmp_path, planned, monkeypatch,
                                                                                    resume):
    from scripts.lib import shard_output

    # A POSIX Python built without fcntl.
    assert refused_render(tmp_path, planned, monkeypatch, "posix", resume) == shard_output.NO_LOCK_REFUSAL
    assert "advisory lock" in shard_output.NO_LOCK_REFUSAL and "fcntl" in shard_output.NO_LOCK_REFUSAL


def test_merging_refuses_on_windows_before_touching_the_output(tmp_path, planned, monkeypatch):
    from scripts.lib import shard_output

    shards = unread_shards(tmp_path)
    before = inventory(tmp_path)
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setattr(shard_output, "os", PlatformOs("nt"))
    with pytest.raises(ValueError) as refused:
        shard_output.merge_shards(planned, shards, tmp_path / "merged")
    assert str(refused.value) == shard_output.WINDOWS_REFUSAL
    # The one message serves both refusals, so it names merging as well as rendering.
    assert all(word in shard_output.WINDOWS_REFUSAL for word in ("rendering", "merging", "Windows", "R4.3"))
    assert inventory(tmp_path) == before


# The real CLI runs in a child whose shard module sees the given platform, as in the unit tests above.
_REFUSING_CHILD = (
    "import os, sys\n"
    "root, scripts, platform_name, module = sys.argv[1:5]\n"
    "sys.modules['fcntl'] = None\n"
    "sys.path[:0] = [root, scripts]\n"
    "def signalled(*args):\n"
    "    raise SystemExit('A PID probe was attempted')\n"
    "os.kill = signalled\n"
    "from scripts.lib import shard_output\n"
    "class PlatformOs:\n"
    "    name = platform_name\n"
    "    def __getattr__(self, attribute):\n"
    "        return getattr(os, attribute)\n"
    "shard_output.os = PlatformOs()\n"
    "sys.exit(__import__(module).main(sys.argv[5:]))\n")


@pytest.mark.parametrize(("platform_name", "cli"), (("nt", "render"), ("posix", "render"), ("nt", "merge")))
def test_shard_clis_exit_2_with_one_line_where_sharding_is_refused(tmp_path, planned, platform_name, cli):
    from scripts.lib import shard_output

    root = Path(__file__).resolve().parents[2]
    message = shard_output.WINDOWS_REFUSAL if platform_name == "nt" else shard_output.NO_LOCK_REFUSAL
    target = tmp_path / "out"
    if cli == "render":
        module, prefix = "render_synthetic_shard", "Shard error"
        runs = (["--shard-id", "0", "--output", str(target)], ["--shard-id", "0", "--output", str(target), "--resume"])
    else:
        module, prefix = "merge_synthetic_shards", "Merge error"
        runs = (["--shards", *map(str, unread_shards(tmp_path)), "--output", str(target)],)
    for args in runs:
        if "--resume" in args:
            interrupted_render(target)
        before = inventory(tmp_path)
        result = subprocess.run([sys.executable, "-B", "-c", _REFUSING_CHILD, str(root), str(root / "scripts"),
                                 platform_name, module, "--plan", str(planned.root), *args],
                                capture_output=True, text=True, timeout=120)
        assert (result.returncode, result.stdout) == (2, ""), result.stderr
        assert result.stderr == f"{prefix}: {message}\n"
        assert inventory(tmp_path) == before


@posix_shards
def test_shards_match_single_run_with_distinct_worker_counts(tmp_path, planned):
    from scripts.lib.shard_output import merge_shards

    shards = []
    for shard_id, workers in ((0, 1), (1, 2), (2, 1)):
        shards.append(tmp_path / f"shard-{shard_id}")
        receipt = render(planned, shard_id, shards[-1], workers=workers)
        assert receipt["workers"] == workers and receipt["plan_sha256"] == planned.plan_sha256
    merged = tmp_path / "merged"
    merge_shards(planned, shards, merged)
    single = tmp_path / "single"
    assert generator.main(["--output", str(single), "--workers", "2", *_SETTINGS]) == 0
    skip = {"metadata.json", "coverage_report.json"}
    assert files(merged, skip=skip) == files(single, skip=skip)
    one, other = (json.loads((root / "coverage_report.json").read_bytes()) for root in (merged, single))
    assert {k: v for k, v in one.items() if k not in _TIMING_FIELDS} == \
        {k: v for k, v in other.items() if k not in _TIMING_FIELDS}
    one, other = (json.loads((root / "metadata.json").read_bytes()) for root in (merged, single))
    assert {k: v for k, v in one.items() if k not in _RUN_FIELDS} == \
        {k: v for k, v in other.items() if k not in _RUN_FIELDS}
    assert one["generation_plan"]["plan_sha256"] == planned.plan_sha256
    assert [s["shard_id"] for s in one["generation_plan"]["shards"]] == [0, 1, 2]


@posix_shards
@pytest.mark.parametrize("stage", ("inside_report", "before_receipt_commit", "before_publish"))
def test_interrupted_report_is_rebuilt_without_duplicate_records(tmp_path, planned, monkeypatch, stage):
    from scripts.lib import shard_output

    clean = tmp_path / "clean"
    render(planned, 1, clean)

    class Interrupted(Exception):
        pass

    if stage == "inside_report":
        original = shard_output.generate_one

        def half_written(job):
            if job.report.report_id == "RPT_000006":
                (job.output / "ground_truth" / "RPT_000006.json").write_text("{partial")
                raise Interrupted
            return original(job)
        monkeypatch.setattr(shard_output, "generate_one", half_written)
        hook = None
    else:
        def hook(point, index):
            if point == stage and (index == 6 or point == "before_publish"):
                raise Interrupted
    target = tmp_path / "shard"
    with pytest.raises((Interrupted, RuntimeError)):
        render(planned, 1, target, _interrupt=hook)
    assert not target.exists()
    partial = target.parent / f".{target.name}.partial"
    assert partial.is_dir()
    monkeypatch.undo()
    with pytest.raises(ValueError, match="--resume"):
        render(planned, 1, target)
    receipt = render(planned, 1, target, resume=True)
    assert not partial.exists() and [r["index"] for r in receipt["reports"]] == [4, 5, 6, 7]
    assert files(target) == files(clean)


@posix_shards
def test_resume_rejects_changed_plan_or_artifact(tmp_path, planned):
    from scripts.lib.generation_plan import create_plan, load_plan

    target = tmp_path / "shard"

    def stop_after_first(point, index):
        if point == "committed" and index == 0:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        render(planned, 0, target, _interrupt=stop_after_first)
    partial = target.parent / f".{target.name}.partial"
    done = partial / "reports" / "000000"
    label = done / "ground_truth" / "RPT_000000.json"
    original = label.read_bytes()
    label.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="shard 0 report 0"):
        render(planned, 0, target, resume=True)
    label.write_bytes(original)
    other = generator.parse_args(["--output", "unused", "--workers", "1", *_SETTINGS[:-2], "--tiers", "1,0,0,0,0",
                                  "--seed", "8"])
    create_plan(other, tmp_path / "other", shard_size=4)
    with pytest.raises(ValueError, match="another plan"):
        render(load_plan(tmp_path / "other"), 0, target, resume=True)
    assert render(planned, 0, target, resume=True)["stop"] == 4


@posix_shards
def test_merge_rejects_gaps_overlaps_and_missing_shards(tmp_path, planned):
    from scripts.lib.shard_output import merge_shards

    shards = [tmp_path / f"shard-{i}" for i in range(3)]
    for shard_id, path in enumerate(shards):
        render(planned, shard_id, path)
    for chosen, message in (([shards[0], shards[2]], "missing shard 1"),
                            ([shards[0], shards[1], shards[1], shards[2]], "duplicate shard 1")):
        with pytest.raises(ValueError, match=message):
            merge_shards(planned, chosen, tmp_path / "out")
        assert not (tmp_path / "out").exists()
    image = next((shards[1] / "reports").glob("*/images/*.jpg"))
    image.write_bytes(image.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="shard 1"):
        merge_shards(planned, shards, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@posix_shards
def test_two_publishers_one_shard_has_one_complete_result(tmp_path, planned):
    target = tmp_path / "shard"
    partial = target.parent / f".{target.name}.partial"
    partial.mkdir()
    # A real second process holds the kernel lock; the lock file content is only informational.
    holder = subprocess.Popen([sys.executable, "-c", (
        "import fcntl, os, sys, time; fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR); "
        "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(60)"), str(partial / "lock")],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(ValueError, match="another writer"):
            render(planned, 2, target, resume=True)
    finally:
        holder.kill()
        holder.wait()
    # The kernel released the dead holder's lock, whatever its PID is reused for.
    receipt = render(planned, 2, target, resume=True)
    snapshot = files(target)
    with pytest.raises(ValueError, match="already published"):
        render(planned, 2, target)
    assert render(planned, 2, target, resume=True) == receipt and files(target) == snapshot


@posix_shards
def test_shard_and_merge_clis(tmp_path, planned):
    root = Path(__file__).resolve().parents[2]
    for shard_id in range(3):
        result = subprocess.run([sys.executable, "-B", str(root / "scripts" / "render_synthetic_shard.py"),
                                 "--plan", str(planned.root), "--shard-id", str(shard_id),
                                 "--output", str(tmp_path / f"s{shard_id}"), "--workers", "1"],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
    result = subprocess.run([sys.executable, "-B", str(root / "scripts" / "merge_synthetic_shards.py"),
                             "--plan", str(planned.root), "--shards", *(str(tmp_path / f"s{i}") for i in range(3)),
                             "--output", str(tmp_path / "merged")], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    check = subprocess.run([sys.executable, "-B", str(root / "scripts" / "validate_synthetic_dataset.py"),
                            "--dataset", str(tmp_path / "merged"), "--expected-count", "9", "--verify-source"],
                           capture_output=True, text=True, timeout=120)
    assert check.returncode == 0, check.stdout + check.stderr


@posix_shards
def test_a_bare_work_directory_from_a_racing_writer_is_not_an_interrupted_render(tmp_path, planned):
    # A concurrent fresh writer may create the work directory and lose the lock race before writing state.
    target = tmp_path / "shard"
    partial = target.parent / f".{target.name}.partial"
    partial.mkdir()
    (partial / "lock").write_bytes(b"")
    receipt = render(planned, 2, target)
    assert receipt["shard_id"] == 2 and not partial.exists()
