"""R4.2: render planned shards in private staging, resume them safely and merge verified shards.

A report is committed by one atomic directory rename after its files and receipt are complete.
Resume deletes uncommitted report directories and re-verifies committed ones. A published shard
is immutable and idempotent; the merge re-hashes every byte it copies and validates the dataset
before publishing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import stat

from generate_complete_synthetic import generate_one  # Module global so tests can interrupt a report.
from .dataset_output import file_sha256, staged_output
from .generation_plan import Plan, canonical_header, canonical_line, load_plan

SHARD_SCHEMA_VERSION = 1
# Publishing renames the work directory while its lock is open and then deletes the held lock; Windows forbids
# both, and no Windows lock design is qualified yet.
WINDOWS_REFUSAL = ("Sharded rendering and shard merging are refused on Windows until their platform qualification "
                   "(R4.3) is done; render and merge shards on Linux or macOS, or generate the dataset without shards")
NO_LOCK_REFUSAL = ("Sharded rendering needs kernel advisory locks (fcntl.flock), which this Python lacks; "
                   "generate the dataset without shards")


def _plan(plan) -> Plan:
    return plan if isinstance(plan, Plan) else load_plan(plan)


def runtime_fingerprint() -> dict:
    """Everything that can change rendered bytes and is outside the plan."""
    import cv2
    import pypdfium2

    return {"python": platform.python_version(), "machine": platform.machine(),
            "packages": {name: version(name) for name in ("reportlab", "numpy", "Pillow", "opencv-python-headless",
                                                          "pypdfium2")},
            "pdfium": str(pypdfium2.PDFIUM_INFO),
            "opencv_build_sha256": sha256(cv2.getBuildInformation().encode()).hexdigest()}


def _write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _holder(lock: Path) -> str:
    try:
        holder = json.loads(lock.read_bytes())
        return f"{holder['host']}, pid {holder['pid']}"
    except (OSError, ValueError, KeyError, TypeError):
        return "lock being acquired"


class _ShardLock:
    """A held writer lock. Kernel advisory locks vanish with their process, so no PID guessing is needed."""

    def __init__(self, descriptor):
        self.descriptor = descriptor

    def release(self, unlink: Path | None = None) -> None:
        if unlink is not None:
            unlink.unlink(missing_ok=True)  # Still held, so no other writer can lock a fresh file meanwhile.
        if self.descriptor is not None:
            os.close(self.descriptor)
            self.descriptor = None


def _acquire(work: Path) -> _ShardLock:
    """One live writer per shard. render_shard refuses first wherever fcntl is missing, Windows included."""
    import fcntl  # Imported here so that verification still loads on Windows.

    lock = work / "lock"
    claim = canonical_header({"pid": os.getpid(), "host": platform.node()})
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise ValueError(f"another writer holds this shard ({_holder(lock)})") from None
    os.ftruncate(descriptor, 0)
    os.write(descriptor, claim)
    os.fsync(descriptor)
    return _ShardLock(descriptor)


def _report_files(directory: Path) -> dict:
    found = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"Unexpected link in report directory: {relative}")
        if stat.S_ISREG(info.st_mode) and relative != "receipt.json":
            found[relative] = file_sha256(path)
    return found


def _verify_report(directory: Path, plan: Plan, shard_id: int, index: int, line_sha256: str) -> dict:
    where = f"shard {shard_id} report {index}"
    try:
        raw = (directory / "receipt.json").read_bytes()
        receipt = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{where}: unreadable completion receipt") from exc
    # Report receipts keep the generator's record key order, which reports.jsonl reproduces exactly.
    if (canonical_line(receipt) + b"\n" != raw or receipt.get("plan_sha256") != plan.plan_sha256
            or receipt.get("shard_id") != shard_id or receipt.get("index") != index
            or receipt.get("plan_line_sha256") != line_sha256):
        raise ValueError(f"{where}: completion receipt belongs to another plan, shard or report")
    files = _report_files(directory)
    if files != receipt["files"] or files != receipt["record"]["sha256"]:
        raise ValueError(f"{where}: artifact bytes or inventory differ from the completion receipt")
    return receipt


def _published(output: Path, plan: Plan, shard_id: int):
    if not output.exists():
        return None
    if output.is_dir() and not any(output.iterdir()):
        return None
    return load_shard(output, plan)


def _work_state(work: Path, plan: Plan, shard: dict, resume: bool) -> None:
    state = canonical_header({"plan_sha256": plan.plan_sha256, "shard_id": shard["shard_id"],
                              "start": shard["start"], "stop": shard["stop"]}) + b"\n"
    path = work / "state.json"
    if path.exists():
        if path.read_bytes() != state:
            raise ValueError("The interrupted render in this location belongs to another plan or shard")
    else:
        _write_atomic(path, state)


def render_shard(plan, shard_id: int, output: Path, *, workers: int = 1, resume: bool = False,
                 _interrupt=None) -> dict:
    """Render one planned shard. Returns the published shard receipt."""
    if os.name == "nt":  # Before anything is read or created.
        raise ValueError(WINDOWS_REFUSAL)
    try:
        import fcntl  # noqa: F401  Checked here so that _acquire cannot fail after the work directory exists.
    except ImportError:
        raise ValueError(NO_LOCK_REFUSAL) from None
    from generate_complete_synthetic import _rendered_reports

    plan = _plan(plan)
    plan.verify_environment()
    shard = plan.shard(shard_id)
    output = Path(output).absolute()
    if type(workers) is not int or workers < 1:
        raise ValueError("Workers must be a positive integer")
    existing = _published(output, plan, shard_id)
    if existing is not None:
        if existing.receipt["shard_id"] != shard_id:
            raise ValueError(f"A different shard is published at {output}")
        if not resume:
            raise ValueError(f"Shard {shard_id} is already published at {output}; pass --resume to reuse it")
        return existing.receipt
    work = output.parent / f".{output.name}.partial"
    work.mkdir(parents=True, exist_ok=True)
    lock = _acquire(work)  # Reports a live writer before anything else.
    # Only a previous lock holder writes state, so a racing writer's bare directory is not an interruption.
    interrupted = (work / "state.json").exists()
    if interrupted and not resume:
        lock.release()
        lock = None
        raise ValueError(f"An interrupted render exists at {work}; pass --resume to continue it")
    hook = _interrupt or (lambda point, index: None)
    try:
        _work_state(work, plan, shard, resume)
        reports = work / "reports"
        reports.mkdir(exist_ok=True)
        lines = {index: line for index, line, _ in plan.jobs(shard["start"], shard["stop"], Path("."))}
        committed = {}
        for entry in sorted(reports.iterdir()):
            if entry.name.endswith(".tmp"):
                shutil.rmtree(entry)  # Uncommitted: render again from the plan.
                continue
            if not entry.name.isdigit() or int(entry.name) not in lines or entry.name != f"{int(entry.name):06d}":
                raise ValueError(f"Unexpected entry in shard {shard_id} work directory: {entry.name}")
            index = int(entry.name)
            committed[index] = _verify_report(entry, plan, shard_id, index, lines[index])
        settings = plan.header["settings"]
        # A per-session name keeps orphaned workers of a killed writer out of this session's directories.
        session = f"{os.getpid()}-{secrets.token_hex(4)}"

        def pending():
            for index, line, job in plan.jobs(shard["start"], shard["stop"], Path(".")):
                if index in committed:
                    continue
                temporary = reports / f"{index:06d}.{session}.tmp"
                temporary.mkdir()
                for name in _report_dirs(settings):
                    (temporary / name).mkdir()
                job.output = temporary
                yield index, line, job

        queue = list(pending())
        rendered = _rendered_reports((job for _, _, job in queue), workers, render_images=settings["format"] != "pdf",
                                     render=generate_one)
        for (index, line, job), record in zip(queue, rendered, strict=True):
            hook("rendered", index)
            if (job.output / ".render").is_dir():
                (job.output / ".render").rmdir()
            files = _report_files(job.output)
            if files != record["sha256"]:
                raise ValueError(f"shard {shard_id} report {index}: rendered files differ from the report record")
            receipt = {"receipt_schema_version": 1, "plan_sha256": plan.plan_sha256, "shard_id": shard_id,
                       "index": index, "report_id": record["report_id"], "plan_line_sha256": line,
                       "record": record, "files": files}
            _write_atomic(job.output / "receipt.json", canonical_line(receipt) + b"\n")
            hook("before_receipt_commit", index)
            os.rename(job.output, reports / f"{index:06d}")  # The commit point.
            committed[index] = receipt
            hook("committed", index)
        if sorted(committed) != list(range(shard["start"], shard["stop"])):
            raise ValueError(f"Shard {shard_id} is incomplete after rendering")
        for index in committed:
            _verify_report(reports / f"{index:06d}", plan, shard_id, index, lines[index])
        receipt = {
            "shard_schema_version": SHARD_SCHEMA_VERSION, "plan_sha256": plan.plan_sha256, "shard_id": shard_id,
            "start": shard["start"], "stop": shard["stop"], "line_digests_sha256": shard["line_digests_sha256"],
            "reports": [{"index": index, "report_id": committed[index]["report_id"],
                         "receipt_sha256": file_sha256(reports / f"{index:06d}" / "receipt.json")}
                        for index in sorted(committed)],
            "runtime": runtime_fingerprint(), "workers": workers,
            "input_sha256": plan.header["input_sha256"], "source_sha256": plan.header["source_sha256"],
        }
        hook("before_publish", None)
        plan.verify_environment()
        _write_atomic(work / "shard.json", canonical_header(receipt) + b"\n")
        if output.exists():
            output.rmdir()  # Only an empty directory can be here; a populated one was rejected above.
        os.rename(work, output)
        lock.release(unlink=output / "lock")
        lock = None
        return receipt
    finally:
        if lock is not None:
            lock.release()


def _report_dirs(settings):
    names = ["ground_truth", "normalized_ground_truth"]
    if settings["coordinates"]:
        names.append("coordinates")
    names.append(".render" if settings["format"] == "jpg" else "pdfs")
    if settings["format"] != "pdf":
        names.append("images")
    return names


@dataclass(frozen=True)
class Shard:
    root: Path
    receipt: dict
    reports: tuple


def load_shard(path: Path, plan) -> Shard:
    """Verify a published shard against its plan, including every artifact byte."""
    plan = _plan(plan)
    root = Path(path).resolve(strict=True)
    if {entry.name for entry in root.iterdir()} != {"shard.json", "state.json", "reports"}:
        raise ValueError(f"{root.name} is not a published shard")
    raw = (root / "shard.json").read_bytes()
    receipt = json.loads(raw)
    shard_id = receipt.get("shard_id")
    where = f"shard {shard_id}"
    if canonical_header(receipt) + b"\n" != raw or receipt.get("shard_schema_version") != SHARD_SCHEMA_VERSION:
        raise ValueError(f"{where}: shard.json is not a canonical shard-v1 receipt")
    if receipt.get("plan_sha256") != plan.plan_sha256:
        raise ValueError(f"{where} belongs to another plan")
    expected = plan.shard(shard_id)
    if ((receipt["start"], receipt["stop"], receipt["line_digests_sha256"])
            != (expected["start"], expected["stop"], expected["line_digests_sha256"])):
        raise ValueError(f"{where}: range or plan lines differ from the plan")
    lines = {index: line for index, line, _ in plan.jobs(expected["start"], expected["stop"], Path("."))}
    names = {f"{index:06d}" for index in lines}
    if {entry.name for entry in (root / "reports").iterdir()} != names:
        raise ValueError(f"{where}: report inventory differs from its range")
    reports = []
    for entry, summary in zip(sorted(lines), receipt["reports"], strict=True):
        directory = root / "reports" / f"{entry:06d}"
        report = _verify_report(directory, plan, shard_id, entry, lines[entry])
        if summary != {"index": entry, "report_id": report["report_id"],
                       "receipt_sha256": file_sha256(directory / "receipt.json")}:
            raise ValueError(f"{where}: shard receipt disagrees with report {entry}")
        reports.append(report)
    return Shard(root, receipt, tuple(reports))


def merge_shards(plan, shard_paths, output: Path) -> dict:
    """Merge every shard of a plan, in report order, into one validated schema-v2 dataset."""
    if os.name == "nt":  # Publishing is a directory rename that R4.3 has not qualified on Windows either.
        raise ValueError(WINDOWS_REFUSAL)
    from generate_complete_synthetic import _generate
    from .dataset_integrity import check_run

    plan = _plan(plan)
    plan.verify_environment()
    shards = {}
    for path in shard_paths:
        shard = load_shard(path, plan)
        shard_id = shard.receipt["shard_id"]
        if shard_id in shards:
            raise ValueError(f"duplicate shard {shard_id}")
        shards[shard_id] = shard
    expected = [item["shard_id"] for item in plan.header["shards"]]
    missing = [shard_id for shard_id in expected if shard_id not in shards]
    if missing:
        raise ValueError(f"missing shard {missing[0]}" + (f" and {len(missing) - 1} more" if len(missing) > 1 else ""))
    runtimes = {canonical_header(shard.receipt["runtime"]) for shard in shards.values()}
    if len(runtimes) != 1:
        raise ValueError("Shards were rendered on different runtimes; byte-exact merge requires one runtime")
    args = plan.generator_args(Path(output), max(shard.receipt["workers"] for shard in shards.values()))
    provenance = {"plan_schema_version": plan.header["plan_schema_version"], "plan_sha256": plan.plan_sha256,
                  "shards": [{"shard_id": shard_id, "start": shards[shard_id].receipt["start"],
                              "stop": shards[shard_id].receipt["stop"], "workers": shards[shard_id].receipt["workers"],
                              "shard_receipt_sha256": file_sha256(shards[shard_id].root / "shard.json")}
                             for shard_id in expected]}

    def rendered(stage):
        for shard_id in expected:
            shard = shards[shard_id]
            for report in shard.reports:
                source = shard.root / "reports" / f"{report['index']:06d}"
                for relative, digest in report["files"].items():
                    data = (source / relative).read_bytes()
                    if sha256(data).hexdigest() != digest:
                        raise ValueError(f"shard {shard_id} report {report['index']}: {relative} changed during merge")
                    with (stage / relative).open("xb") as stream:
                        stream.write(data)
                yield json.loads(json.dumps(report["record"]))

    destination = Path(output).absolute()
    with staged_output(destination) as stage:
        _generate(args, stage, rendered=rendered(stage), provenance=provenance)
        check_run(stage, Path(args.data_dir), args.min_loinc_coverage, False,
                  terminology_pack=args.terminology_pack)
        for shard in shards.values():
            load_shard(shard.root, plan)  # Inputs unchanged until publication.
        metadata = json.loads((stage / "metadata.json").read_bytes())
    return metadata
