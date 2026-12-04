"""Independent release audits check both the reviewed inventory and its bytes."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import warnings
from zipfile import ZipFile, ZipInfo

import pytest

from standalone_release import build_source_release as builder


_ROOT = Path(__file__).resolve().parents[2]
_CATALOG = "scripts/lib/resources/loinc_2_82.json"
_POLICY = "scripts/lib/resources/simulation_policy.json"


def _ledger(payloads):
    return "".join(f"{sha256(blob).hexdigest()}  {name}\n" for name, blob in sorted(payloads.items())).encode()


@pytest.fixture
def release_source(tmp_path):
    source = tmp_path / "source"
    pinned = {_CATALOG, _POLICY, builder.LICENSE_FILE, *(f"{builder.DATA_DIR}/{name}" for name in builder.DEMO_SHA256)}
    names = {*builder.SOURCE_FILES, *builder.RELEASE_FILES, *pinned, "scripts/lib/test_release_demo.py"}
    payloads = {name: (_ROOT / name).read_bytes() if name in pinned else f"Reviewed content for {name}\n".encode()
                for name in names}
    for name, data in payloads.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (source / "SHA256SUMS").write_bytes(_ledger(payloads))
    return source, payloads


def _zip(path, payloads, *, ledger=None, extra=None, mode=stat.S_IFREG | 0o644):
    with ZipFile(path, "w") as archive:
        for name, data in (*sorted(payloads.items()), ("SHA256SUMS", _ledger(payloads) if ledger is None else ledger)):
            entry = ZipInfo(f"{builder.PREFIX}/{name}")
            entry.create_system = 3
            entry.external_attr = mode << 16
            archive.writestr(entry, data)
        if extra is not None:
            entry = ZipInfo(extra)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Duplicate name: .*", category=UserWarning)
                archive.writestr(entry, b"extra")
    return path


def _git(tmp_path, cwd, *args, check=True):
    # Fixture repositories ignore this machine's Git configuration (signing, hooks, line-ending conversion).
    config = tmp_path / "empty.gitconfig"
    config.touch()
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=str(config))
    command = ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
               "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args]
    return subprocess.run(command, cwd=cwd, env=environment, check=check, capture_output=True,
                          text=True, timeout=60).stdout.strip()


def _git_or_skip(monkeypatch, tmp_path, *, shell_programs=False):
    if shutil.which("git") is None:
        pytest.skip("git is not on PATH")
    if shell_programs and os.name == "nt":
        pytest.skip("the fixture's hook, filter and ssh programs are POSIX shell commands")
    version = re.search(r"(\d+)\.(\d+)", subprocess.run(["git", "--version"], capture_output=True, text=True,
                                                         timeout=60).stdout)
    if version is None or tuple(map(int, version.groups())) < (2, 44):
        pytest.skip("git before 2.44 cannot refuse lazy fetches, so the audit records no Git identity")
    # The audit's own git reads user configuration (status.renames=false, say, would hide a lazy fetch).
    home = tmp_path / "isolated-home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))


def _trust(monkeypatch, checkout):
    # Point the audit's own-checkout seam at a fixture repository, as if the audit ran from it.
    from scripts.lib import evaluation_release

    monkeypatch.setattr(evaluation_release, "_OWN_CHECKOUT", checkout)


def _restat(path):
    # A new modification time makes git compare the file's content again, through any filter it would run.
    later = path.stat().st_mtime + 5
    os.utime(path, (later, later))


def _commit_all(tmp_path, repository):
    _git(tmp_path, repository, "add", "-A")
    _git(tmp_path, repository, "commit", "-q", "--no-verify", "-m", "Fictional fixture source")
    return {"commit": _git(tmp_path, repository, "rev-parse", "HEAD"),
            "tree": _git(tmp_path, repository, "rev-parse", "HEAD^{tree}")}


def _assert_no_machine_paths(receipt, *paths):
    text = json.dumps(receipt, ensure_ascii=False)
    for path in paths:
        if path.resolve().parent == path.resolve():
            continue  # A filesystem root (HOME=/ in some containers) is a prefix of every path.
        for spelling in {str(path), str(path.resolve()), path.resolve().as_posix()}:
            # Compare in JSON spelling, so Windows backslashes are escaped exactly as in the receipt.
            assert json.dumps(spelling, ensure_ascii=False)[1:-1] not in text


def test_release_inventory_covers_all_allowlisted_files_and_no_extras(release_source):
    from scripts.lib.evaluation_release import audit_inventory

    source, payloads = release_source
    (source / "local-only.txt").write_bytes(b"Outside the reviewed inventory")
    result = audit_inventory(source)
    assert result["passed"] and result["payloads"] == len(payloads)
    assert result["source"]["inventory_sha256"] == sha256(_ledger(payloads)).hexdigest()
    assert result["licensed_catalog"]["version"] == "2.82"
    ledger = source / "SHA256SUMS"
    ledger.write_bytes(ledger.read_bytes() + _ledger({"local-only.txt": (source / "local-only.txt").read_bytes()}))
    with pytest.raises(ValueError, match="allowlist"):
        audit_inventory(source)
    checksums = _ledger(payloads)
    ledger.write_bytes(checksums + checksums.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Duplicate or reserved source ledger checksum entry"):
        audit_inventory(source)


def test_release_receipt_binds_archive_and_source_inventory(tmp_path, release_source):
    from scripts.lib.evaluation_release import audit_release

    source, payloads = release_source
    archive = _zip(tmp_path / "release.zip", payloads)
    destination = tmp_path / "evidence" / "release_receipt.json"
    result = audit_release(archive, source, destination)
    assert json.loads(destination.read_bytes()) == result
    assert result["passed"] and result["archive"]["members"] == len(payloads) + 1
    assert result["archive"]["sha256"] == sha256(archive.read_bytes()).hexdigest()
    assert result["archive"]["inventory_sha256"] == result["source"]["inventory_sha256"]


@pytest.mark.parametrize("mutation", ("changed-notice", "omitted-notice", "duplicate", "unsafe-path", "symlink",
                                      "different-source-bytes", "rehashed-source-notice", "duplicate-ledger"))
def test_source_zip_rejects_rewritten_or_unlicensed_member(tmp_path, release_source, mutation):
    from scripts.lib.evaluation_release import audit_release

    source, payloads = release_source
    archive = tmp_path / "release.zip"
    ledger = _ledger(payloads)
    if mutation == "changed-notice":
        notice = payloads[builder.LICENSE_FILE]
        payloads[builder.LICENSE_FILE] = bytes([notice[0] ^ 1]) + notice[1:]
        _zip(archive, payloads, ledger=ledger)
    elif mutation == "omitted-notice":
        del payloads[builder.LICENSE_FILE]
        _zip(archive, payloads)
    elif mutation == "duplicate":
        _zip(archive, payloads, extra=f"{builder.PREFIX}/LICENSE")
    elif mutation == "unsafe-path":
        _zip(archive, payloads, extra=f"{builder.PREFIX}/../extra.txt")
    elif mutation == "symlink":
        _zip(archive, payloads, mode=stat.S_IFLNK | 0o777)
    elif mutation == "different-source-bytes":
        _zip(archive, payloads)
        (source / "README.md").write_bytes(b"A different source README")
    elif mutation == "rehashed-source-notice":
        payloads[builder.LICENSE_FILE] += b"\n"
        (source / builder.LICENSE_FILE).write_bytes(payloads[builder.LICENSE_FILE])
        (source / "SHA256SUMS").write_bytes(_ledger(payloads))
        _zip(archive, payloads)
    else:
        _zip(archive, payloads, ledger=ledger + ledger.splitlines(keepends=True)[0])
    report = tmp_path / "receipt.json"
    report.write_bytes(b"retained receipt\n")
    with pytest.raises(ValueError):
        audit_release(archive, source, report)
    assert report.read_bytes() == b"retained receipt\n"


def test_release_publish_failure_retains_existing_report(tmp_path, release_source, monkeypatch):
    from scripts.lib import evaluation_release

    source, payloads = release_source
    archive = _zip(tmp_path / "release.zip", payloads)
    report = tmp_path / "receipt.json"
    report.write_bytes(b"retained receipt\n")

    def unavailable(staged, destination):
        assert staged.is_file() and json.loads(staged.read_bytes())["passed"]
        assert destination == report
        raise OSError("publication unavailable")

    monkeypatch.setattr(evaluation_release.os, "replace", unavailable)
    with pytest.raises(OSError, match="publication unavailable"):
        evaluation_release.audit_release(archive, source, report)
    assert report.read_bytes() == b"retained receipt\n"
    assert {item.name for item in tmp_path.iterdir()} == {"release.zip", "source", "receipt.json"}


def test_release_receipt_cannot_replace_audited_input(tmp_path, release_source):
    from scripts.lib.evaluation_release import audit_release

    source, payloads = release_source
    archive = _zip(tmp_path / "release.zip", payloads)
    for path in (archive, source / "LICENSE", source / "SHA256SUMS"):
        original = path.read_bytes()
        with pytest.raises(ValueError, match="audited input"):
            audit_release(archive, source, path)
        assert path.read_bytes() == original


@pytest.mark.parametrize("layout", ("git-directory", "git-file"))
def test_release_receipt_records_git_identity_or_why_not(tmp_path, release_source, monkeypatch, layout):
    from scripts.lib.evaluation_release import audit_inventory, audit_release

    source, payloads = release_source
    assert audit_inventory(source)["source"]["git"] == {"available": False, "reason": _FOREIGN}
    _git_or_skip(monkeypatch, tmp_path)
    _trust(monkeypatch, source)
    # Deterministic whatever lies above pytest's base directory: git never looks above the source.
    assert audit_inventory(source)["source"]["git"] == {"available": False, "reason": _NO_OWN_GIT}
    # A linked worktree's .git is a file naming a repository stored elsewhere, like this project's checkout.
    separate = ("--separate-git-dir", str(tmp_path / "repository.git")) if layout == "git-file" else ()
    _git(tmp_path, source, "init", "-q", *separate)
    assert (source / ".git").is_file() == (layout == "git-file")
    (source / "local-only.txt").write_bytes(b"Tracked outside the reviewed inventory\n")
    identity = _commit_all(tmp_path, source)
    receipt = audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {**identity, "clean": True}
    (source / "untracked.txt").write_bytes(b"Untracked files leave the checkout clean\n")
    assert audit_inventory(source)["source"]["git"] == {**identity, "clean": True}
    (source / "local-only.txt").write_bytes(b"A tracked change outside the reviewed inventory makes it dirty\n")
    report = tmp_path / "receipt.json"
    released = audit_release(_zip(tmp_path / "release.zip", payloads), source, report)
    assert released["passed"] and released["source"]["git"] == {**identity, "clean": False}
    assert json.loads(report.read_bytes()) == released
    _assert_no_machine_paths(released, tmp_path, source)


def test_release_receipt_git_identity_is_the_sources_own_checkout(tmp_path, release_source, monkeypatch):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path)
    source, _ = release_source
    _trust(monkeypatch, source)
    _git(tmp_path, tmp_path, "init", "-q")
    enclosing = _commit_all(tmp_path, tmp_path)
    nested = audit_inventory(source)
    assert nested["passed"] and nested["source"]["git"] == {"available": False, "reason": _NO_OWN_GIT}
    _assert_no_machine_paths(nested, tmp_path, source)
    _git(tmp_path, source, "init", "-q")
    own = _commit_all(tmp_path, source)
    assert own["commit"] != enclosing["commit"]
    # An inherited repository selection never redirects the source's identity.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    assert audit_inventory(source)["source"]["git"] == {**own, "clean": True}


_OBJECT = b"0123456789abcdef0123456789abcdef01234567\n"
_HEAD = _OBJECT.strip().decode()
_READ_ONLY = ["--no-optional-locks", "--no-replace-objects", "--no-lazy-fetch", "-c", "core.fsmonitor=false"]
_OWN_FILTER = "The checkout configures its own content filter, which an audit does not run"
_FOREIGN = "Git metadata is read only from the checkout this audit runs from"
_NO_OWN_GIT = "The directory this audit runs from has no .git of its own, and git never looks above it"
_SEPARATOR = "The checkout's parent path holds the path-list separator, so git could look above it"


def _healthy_git(argv):
    """A healthy checkout's answer to one read-only query, as (exit status, stdout)."""
    if "--show-prefix" in argv:
        return 0, b"true\n\n"
    if "--get-regexp" in argv:
        return 1, b""  # git config's status when no filter is configured
    return (0, b"") if "status" in argv else (0, _OBJECT)


def _replace_git(monkeypatch, source, executable, answer):
    """Replace the audit's git seam (never subprocess.run itself) and check each query's shape."""
    from scripts.lib import evaluation_release

    calls = []

    def run(argv, **options):
        calls.append(argv)
        assert argv[:3] == [executable, "-C", str(source.resolve())] and argv[3:8] == _READ_ONLY
        assert options == {"stdin": subprocess.DEVNULL, "capture_output": True, "timeout": 30, "env": options["env"]}
        inherited = {key: value for key, value in options["env"].items() if key.upper().startswith("GIT_")}
        assert inherited == {"GIT_CEILING_DIRECTORIES": str(source.resolve().parent)}
        if "status" in argv:
            assert argv[8:] == ["status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all"]
        returncode, stdout = answer(argv)
        # git's diagnostics can name machine paths; a receipt must never repeat them.
        return subprocess.CompletedProcess(argv, returncode, stdout, f"fatal: {source}\n".encode())

    monkeypatch.setattr(evaluation_release, "_OWN_CHECKOUT", source)
    (source / ".git").mkdir(exist_ok=True)  # The trusted checkout has a .git of its own.
    if executable is not None:
        monkeypatch.setattr(evaluation_release.shutil, "which", lambda name: executable if name == "git" else None)
    monkeypatch.setattr(evaluation_release, "_run_git", run)
    return calls


@pytest.mark.parametrize(("failure", "reason"), (
    ("missing", "git is not on PATH"), ("relative", "not an absolute path"), ("wrapper", "not an .exe program"),
    ("timeout", "timed out after 30"), ("oserror", "could not run (PermissionError)"),
    ("exit", "exited with status 128"), ("undecodable", "not an object name"), ("malformed", "not an object name"),
    ("subdirectory", "top level"), ("bare", "not a Git work tree"), ("local-filter", _OWN_FILTER),
    ("worktree-filter", _OWN_FILTER), ("command-filter", _OWN_FILTER), ("unknown-scope", _OWN_FILTER),
    ("filter-config", "filter configuration: git exited with status 3"), ("foreign", _FOREIGN)))
def test_release_receipt_git_failure_never_fails_the_audit(tmp_path, release_source, monkeypatch, failure, reason):
    from scripts.lib import evaluation_release

    source, payloads = release_source
    replies = {"undecodable": (0, b"\xff\n"), "malformed": (0, str(source).encode() + b"\n"),
               "subdirectory": (0, b"true\nsource/\n"), "bare": (0, b"false\n\n"),
               "local-filter": (0, b"local\tfilter.fixture.clean cat\n"),
               "worktree-filter": (0, b"global\tfilter.lfs.clean git-lfs clean -- %f\n"
                                      b"worktree\tfilter.fixture.process cat\n"),
               "command-filter": (0, b"command\tfilter.fixture.clean cat\n"),
               "unknown-scope": (0, b"system\tfilter.lfs.clean git-lfs clean -- %f\n"
                                    b"future\tfilter.fixture.clean cat\n"),
               "filter-config": (3, b"")}

    def answer(argv):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 30)
        if failure == "oserror":
            raise PermissionError(f"Permission denied: {source}")
        if failure == "exit":
            return 128, b""
        query = "location" if "--show-prefix" in argv else "filters" if "--get-regexp" in argv else (
            "status" if "status" in argv else "object")
        affected = {"undecodable": "object", "malformed": "object", "subdirectory": "location", "bare": "location"}
        if failure in replies and affected.get(failure, "filters") == query:
            return replies[failure]
        return _healthy_git(argv)

    if failure == "missing":
        empty = tmp_path / "no-executables"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
        executable = None
    elif failure == "wrapper":
        # On Windows a .cmd or .bat wrapper would route the source path through cmd.exe.
        monkeypatch.setattr(evaluation_release, "_WINDOWS", True)
        executable = str(tmp_path / "git.cmd")
    else:
        executable = "git" if failure == "relative" else str(Path(sys.executable).resolve())
    calls = _replace_git(monkeypatch, source, executable, answer)
    if failure == "foreign":
        _trust(monkeypatch, tmp_path)  # The audit runs from some other checkout.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere.git"))
    report = tmp_path / "receipt.json"
    for receipt in (evaluation_release.audit_inventory(source),
                    evaluation_release.audit_release(_zip(tmp_path / "release.zip", payloads), source, report)):
        assert receipt["passed"] and set(receipt["source"]["git"]) == {"available", "reason"}
        assert receipt["source"]["git"]["available"] is False and reason in receipt["source"]["git"]["reason"]
        _assert_no_machine_paths(receipt, tmp_path, source)
    assert json.loads(report.read_bytes()) == receipt
    assert bool(calls) == (failure not in ("missing", "relative", "wrapper", "foreign"))
    if reason == _OWN_FILTER:
        assert not any("status" in argv for argv in calls)  # A filter the checkout names never gets the chance to run.


@pytest.mark.parametrize("setup", ("global-filter", "windows-exe", "undecodable-status"))
def test_release_receipt_git_identity_from_the_machines_own_git(tmp_path, release_source, monkeypatch, setup):
    from scripts.lib import evaluation_release

    source, _ = release_source
    executable = str(Path(sys.executable).resolve())
    if setup == "windows-exe":
        monkeypatch.setattr(evaluation_release, "_WINDOWS", True)
        executable = str(tmp_path / "Git" / "cmd" / "git.EXE")

    def answer(argv):
        if setup == "global-filter" and "--get-regexp" in argv:
            # Filters from the machine's own configuration (Git LFS, say) are not supplied by the inputs.
            return 0, b"system\tfilter.lfs.process git-lfs filter-process\nglobal\tfilter.lfs.required true\n"
        if setup == "undecodable-status" and "status" in argv:
            # A tracked file name that is not UTF-8, printed unquoted (core.quotePath=false), still means "dirty".
            return 0, b" M caf\xe9.txt\n"
        return _healthy_git(argv)

    _replace_git(monkeypatch, source, executable, answer)
    assert evaluation_release.audit_inventory(source)["source"]["git"] == {
        "commit": _HEAD, "tree": _HEAD, "clean": setup != "undecodable-status"}


@pytest.mark.parametrize("key", ("clean", "process"))
def test_release_receipt_never_runs_a_filter_the_checkout_configures(tmp_path, release_source, monkeypatch, key):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    source, _ = release_source
    _trust(monkeypatch, source)
    _git(tmp_path, source, "init", "-q")
    _commit_all(tmp_path, source)
    marker = tmp_path / f"{key}-filter-ran"
    finish = "cat" if key == "clean" else "exit 1"
    program = f"sh -c 'touch \"$0\"; {finish}' {shlex.quote(str(marker))}"
    _git(tmp_path, source, "config", f"filter.fixture.{key}", program)
    (source / ".git" / "info").mkdir(exist_ok=True)
    (source / ".git" / "info" / "attributes").write_text("* filter=fixture\n", encoding="utf-8")
    _restat(source / "README.md")
    receipt = audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {"available": False, "reason": _OWN_FILTER}
    assert not marker.exists()
    _git(tmp_path, source, "status", "--porcelain", check=False)
    assert marker.exists()  # The fixture is armed: a plain git status runs the checkout's filter.


def test_release_receipt_never_runs_the_checkouts_fsmonitor_hook(tmp_path, release_source, monkeypatch):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    source, _ = release_source
    _trust(monkeypatch, source)
    _git(tmp_path, source, "init", "-q")
    identity = _commit_all(tmp_path, source)
    marker = tmp_path / "fsmonitor-ran"
    hook = tmp_path / "fsmonitor-hook"
    hook.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    _git(tmp_path, source, "config", "core.fsmonitor", shlex.quote(str(hook)))
    _restat(source / "README.md")
    receipt = audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {**identity, "clean": True}
    assert not marker.exists()
    _git(tmp_path, source, "status", "--porcelain", check=False)
    assert marker.exists()  # The fixture is armed: a plain git status runs the checkout's hook.


def test_release_receipt_never_enters_a_submodule(tmp_path, release_source, monkeypatch):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    source, _ = release_source
    _trust(monkeypatch, source)
    inner = tmp_path / "inner"
    inner.mkdir()
    _git(tmp_path, inner, "init", "-q")
    (inner / "note.txt").write_bytes(b"Fictional submodule note\n")
    _commit_all(tmp_path, inner)
    _git(tmp_path, source, "init", "-q")
    _git(tmp_path, source, "-c", "protocol.file.allow=always", "submodule", "add", "-q", inner.as_uri(), "inner")
    identity = _commit_all(tmp_path, source)
    # The submodule's own configuration names a filter, which the superproject's configuration cannot show.
    marker = tmp_path / "submodule-filter-ran"
    program = f"sh -c 'touch \"$0\"; cat' {shlex.quote(str(marker))}"
    _git(tmp_path, source / "inner", "config", "filter.fixture.clean", program)
    inner_git = Path(_git(tmp_path, source / "inner", "rev-parse", "--absolute-git-dir"))
    (inner_git / "info").mkdir(exist_ok=True)
    (inner_git / "info" / "attributes").write_text("* filter=fixture\n", encoding="utf-8")
    _restat(source / "inner" / "note.txt")
    receipt = audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {**identity, "clean": True}
    assert not marker.exists()
    _git(tmp_path, source, "status", "--porcelain", check=False)
    assert marker.exists()  # The fixture is armed: a plain git status enters the submodule and runs its filter.


def test_release_receipt_never_fetches_a_partial_clones_missing_objects(tmp_path, monkeypatch):
    from scripts.lib.evaluation_release import _git_identity

    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(tmp_path, origin, "init", "-q")
    lines = "".join(f"Fictional line {number}\n" for number in range(200))
    (origin / "a.txt").write_text(lines, encoding="utf-8")
    _commit_all(tmp_path, origin)
    _git(tmp_path, origin, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "clone"
    _git(tmp_path, tmp_path, "clone", "-q", "--filter=blob:none", "--no-checkout", origin.as_uri(), str(clone))
    # A staged near-copy makes status's rename detection read a blob the partial clone does not have.
    (clone / "b.txt").write_text(lines + "One more fictional line\n", encoding="utf-8")
    _git(tmp_path, clone, "add", "b.txt")
    marker = tmp_path / "ssh-ran"
    _git(tmp_path, clone, "config", "remote.origin.url", "ssh://example.invalid/fixture.git")
    _git(tmp_path, clone, "config", "core.sshCommand", f"sh -c 'touch \"$0\"; exit 1' {shlex.quote(str(marker))}")
    _trust(monkeypatch, clone)
    identity = _git_identity(clone)
    assert identity == {"available": False, "reason": "Cannot read the work-tree status: git exited with status 128"}
    assert not marker.exists()
    _git(tmp_path, clone, "status", "--porcelain", check=False)
    assert marker.exists()  # The fixture is armed: a plain git status fetches through core.sshCommand.


def test_release_receipt_tree_is_heads_own_tree_despite_replace_refs(tmp_path, release_source, monkeypatch):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path)
    source, _ = release_source
    _trust(monkeypatch, source)
    _git(tmp_path, source, "init", "-q")
    (source / "local-only.txt").write_bytes(b"First fictional note\n")
    first = _commit_all(tmp_path, source)
    (source / "local-only.txt").write_bytes(b"Second fictional note\n")
    second = _commit_all(tmp_path, source)
    _git(tmp_path, source, "reset", "-q", "--hard", first["commit"])
    _git(tmp_path, source, "replace", first["commit"], second["commit"])
    assert _git(tmp_path, source, "rev-parse", "HEAD^{tree}") == second["tree"]  # what a replace ref shows by default
    assert audit_inventory(source)["source"]["git"] == {**first, "clean": True}


def test_release_receipt_runs_no_git_outside_the_audits_own_checkout(tmp_path, release_source, monkeypatch):
    from scripts.lib import evaluation_release

    source, payloads = release_source
    calls = []
    real = evaluation_release._run_git

    def spy(command, **options):
        calls.append(command)
        return real(command, **options)

    monkeypatch.setattr(evaluation_release, "_run_git", spy)
    assert evaluation_release.audit_inventory(source)["source"]["git"] == {"available": False, "reason": _FOREIGN}
    assert calls == []
    # A hostile checkout: each program it names would leave a marker outside the source if git ran there.
    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    _git(tmp_path, source, "init", "-q")
    _commit_all(tmp_path, source)
    filter_ran, fsmonitor_ran, hook_ran = (tmp_path / f"{name}-ran" for name in ("filter", "fsmonitor", "hook"))
    program = f"sh -c 'touch \"$0\"; cat' {shlex.quote(str(filter_ran))}"
    _git(tmp_path, source, "config", "filter.fixture.clean", program)
    (source / ".git" / "info").mkdir(exist_ok=True)
    (source / ".git" / "info" / "attributes").write_text("* filter=fixture\n", encoding="utf-8")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for path, marker in ((tmp_path / "fsmonitor-hook", fsmonitor_ran), (hooks / "post-index-change", hook_ran)):
        path.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\nexit 1\n", encoding="utf-8")
        path.chmod(0o755)
    _git(tmp_path, source, "config", "core.fsmonitor", shlex.quote(str(tmp_path / "fsmonitor-hook")))
    _git(tmp_path, source, "config", "core.hooksPath", str(hooks))
    _restat(source / "README.md")
    report = tmp_path / "receipt.json"
    for receipt in (evaluation_release.audit_inventory(source),
                    evaluation_release.audit_release(_zip(tmp_path / "release.zip", payloads), source, report)):
        assert receipt["passed"] and receipt["source"]["git"] == {"available": False, "reason": _FOREIGN}
    assert calls == [] and not any(path.exists() for path in (filter_ran, fsmonitor_ran, hook_ran))
    _git(tmp_path, source, "status", "--porcelain", check=False)
    assert filter_ran.exists() and fsmonitor_ran.exists()  # The fixture is armed: a plain git status runs them.


def test_release_receipt_never_refreshes_the_index_or_runs_its_hook(tmp_path, release_source, monkeypatch):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    source, _ = release_source
    _trust(monkeypatch, source)
    _git(tmp_path, source, "init", "-q")
    identity = _commit_all(tmp_path, source)
    marker = tmp_path / "post-index-change-ran"
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "post-index-change").write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n", encoding="utf-8")
    (hooks / "post-index-change").chmod(0o755)
    _git(tmp_path, source, "config", "core.hooksPath", str(hooks))
    _restat(source / "README.md")
    index = (source / ".git" / "index").read_bytes()
    receipt = audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {**identity, "clean": True}
    assert not marker.exists() and (source / ".git" / "index").read_bytes() == index
    _git(tmp_path, source, "status", "--porcelain", check=False)
    assert marker.exists()  # The fixture is armed: a plain git status refreshes the index and runs the hook.


def test_release_receipt_names_the_audits_own_checkout(tmp_path, monkeypatch):
    from scripts.lib.evaluation_release import _OWN_CHECKOUT, _git_identity

    # The default own checkout is the repository whose scripts/lib holds the running audit code.
    assert Path(_OWN_CHECKOUT).resolve() == _ROOT and (_ROOT / "scripts" / "lib" / "evaluation_release.py").is_file()
    if not (_ROOT / ".git").exists():
        pytest.skip("this copy of the source is not a Git checkout")
    _git_or_skip(monkeypatch, tmp_path)
    identity = _git_identity(_ROOT)
    if identity.get("reason") == _OWN_FILTER:
        pytest.skip("this checkout configures its own content filter")
    assert identity == {"commit": _git(tmp_path, _ROOT, "rev-parse", "HEAD"),
                        "tree": _git(tmp_path, _ROOT, "rev-parse", "HEAD^{tree}"), "clean": identity.get("clean")}
    assert isinstance(identity["clean"], bool)


def _enclosing_repository(tmp_path, source):
    # An enclosing repository whose relative core.worktree makes the source look like its top level.
    _git(tmp_path, tmp_path, "init", "-q")
    _git(tmp_path, tmp_path, "config", "core.worktree", "../source")
    enclosing = _commit_all(tmp_path, source)
    assert _git(tmp_path, source, "rev-parse", "--show-prefix") == ""  # Plain git takes it for the top level.
    return enclosing


def test_release_receipt_runs_no_git_when_its_own_directory_has_no_git_of_its_own(tmp_path, release_source,
                                                                                   monkeypatch):
    from scripts.lib import evaluation_release

    _git_or_skip(monkeypatch, tmp_path)
    source, _ = release_source
    _trust(monkeypatch, source)  # The audit runs from an extracted release nested in some other work tree.
    _enclosing_repository(tmp_path, source)
    calls = []
    real = evaluation_release._run_git

    def spy(command, **options):
        calls.append(command)
        return real(command, **options)

    monkeypatch.setattr(evaluation_release, "_run_git", spy)
    receipt = evaluation_release.audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {"available": False, "reason": _NO_OWN_GIT}
    assert calls == []


def test_release_receipt_git_never_looks_above_its_own_directory(tmp_path, release_source, monkeypatch):
    from scripts.lib.evaluation_release import audit_inventory

    _git_or_skip(monkeypatch, tmp_path, shell_programs=True)
    source, _ = release_source
    _trust(monkeypatch, source)
    enclosing = _enclosing_repository(tmp_path, source)
    # A .git that is not a repository passes the presence check; plain git then walks up to the enclosing one.
    (source / ".git").mkdir()
    assert _git(tmp_path, source, "rev-parse", "HEAD") == enclosing["commit"]
    # A machine-level LFS-style filter runs an extension command that the enclosing repository names.
    marker = tmp_path / "enclosing-extension-ran"
    program = tmp_path / "fixture-lfs"
    program.write_text("#!/bin/sh\next=$(git config --get lfs.extension.fixture.clean)\n"
                       "[ -n \"$ext\" ] && sh -c \"$ext\" </dev/null >/dev/null\nexec cat\n", encoding="utf-8")
    program.chmod(0o755)
    user_config = str(Path(os.environ["HOME"]) / ".gitconfig")
    command = f"{shlex.quote(str(program))} clean -- %f"
    _git(tmp_path, tmp_path, "config", "--file", user_config, "filter.lfs.clean", command)
    _git(tmp_path, tmp_path, "config", "--file", user_config, "filter.lfs.required", "true")
    (tmp_path / ".git" / "info").mkdir(exist_ok=True)
    (tmp_path / ".git" / "info" / "attributes").write_text("* filter=lfs\n", encoding="utf-8")
    _git(tmp_path, tmp_path, "config", "lfs.extension.fixture.clean", f"touch {shlex.quote(str(marker))}")
    _restat(source / "README.md")
    receipt = audit_inventory(source)
    assert receipt["passed"] and receipt["source"]["git"] == {
        "available": False, "reason": "Cannot read the source as a Git checkout: git exited with status 128"}
    assert not marker.exists()
    # The fixture is armed: without the ceiling, plain git status uses the enclosing repository and its filter.
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    # A runner's system LFS process filter would take precedence over the fixture's clean filter.
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=user_config)
    subprocess.run(["git", "-C", str(source), "status", "--porcelain"], env=environment, capture_output=True,
                   check=True, timeout=60)
    assert marker.exists()


def test_release_receipt_own_checkout_is_exactly_the_audits_directory(tmp_path, monkeypatch):
    from scripts.lib import evaluation_release
    from scripts.lib.platform_support import symlink_or_skip

    own = tmp_path / "OwnCheckout"
    (own / "sub").mkdir(parents=True)
    executable = str(Path(sys.executable).resolve())
    calls = _replace_git(monkeypatch, own, executable, _healthy_git)
    identity = {"commit": _HEAD, "tree": _HEAD, "clean": True}
    assert evaluation_release._git_identity(own) == identity and calls
    # Both paths are resolved before they are compared, so a symlink to the checkout is that checkout
    # (and git is given the resolved path); _inspect_source resolves the source in any case.
    link = tmp_path / "link-to-own"
    symlink_or_skip(link, own, target_is_directory=True)
    calls.clear()
    assert evaluation_release._git_identity(link) == identity and calls
    variants = [own / "sub", tmp_path, own / ".git"]
    # On a case-insensitive POSIX volume a case-varied spelling names the same directory, yet it counts as
    # foreign: the resolved spellings must be equal after os.path.normcase, which changes nothing on POSIX.
    varied = tmp_path / "owncheckout"
    if os.name != "nt" and varied.exists():
        variants.append(varied)
    for path in variants:
        calls.clear()
        assert evaluation_release._git_identity(path) == {"available": False, "reason": _FOREIGN}, path
        assert calls == []


def test_release_receipt_refuses_a_checkout_whose_parent_path_holds_the_path_separator(tmp_path, monkeypatch):
    from scripts.lib import evaluation_release

    # GIT_CEILING_DIRECTORIES is a path list, so such a parent could not stop git from looking above it.
    own = tmp_path / f"parent{os.pathsep}name" / "checkout"
    own.mkdir(parents=True)
    calls = _replace_git(monkeypatch, own, str(Path(sys.executable).resolve()), _healthy_git)
    assert evaluation_release._git_identity(own) == {"available": False, "reason": _SEPARATOR}
    assert calls == []


def test_a_symlink_loop_fails_closed_instead_of_raising(tmp_path, monkeypatch):
    from scripts.lib import evaluation_release
    from scripts.lib.platform_support import symlink_or_skip

    loop, back = tmp_path / "loop", tmp_path / "back"
    symlink_or_skip(loop, back)
    symlink_or_skip(back, loop)
    # Armed: resolving the loop raises. Python before 3.13 raises RuntimeError, which the audit converts; later ones
    # raise OSError (ELOOP, or Windows error 1921), which every caller already handles.
    try:
        loop.resolve(strict=True)
    except RuntimeError:
        converted = True
    except OSError:
        converted = False
    else:
        pytest.fail("resolving the symlink loop did not raise")
    # A loop given as the source is not the audit's own checkout: the reason is recorded and no git runs.
    own = tmp_path / "own"
    own.mkdir()
    calls = _replace_git(monkeypatch, own, str(Path(sys.executable).resolve()), _healthy_git)
    assert evaluation_release._git_identity(loop) == {"available": False, "reason": _FOREIGN} and calls == []
    # A loop as the audit's own checkout makes every source foreign.
    monkeypatch.setattr(evaluation_release, "_OWN_CHECKOUT", loop)
    assert evaluation_release._git_identity(own) == {"available": False, "reason": _FOREIGN} and calls == []
    # The inventory refuses a looping source with an error the CLI reports in one line: exit 2, no traceback.
    if converted:
        with pytest.raises(ValueError, match="symlink loop"):
            evaluation_release.audit_inventory(loop)
    script = _ROOT / "scripts" / "audit_evaluation_artifacts.py"
    completed = subprocess.run([sys.executable, "-B", "-E", "-S", str(script), "inventory", "--source", str(loop)],
                               cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 2 and completed.stdout == "", completed.stderr
    assert "Traceback" not in completed.stderr and len(completed.stderr.strip().splitlines()) == 1, completed.stderr
    if converted:
        assert "symlink loop" in completed.stderr


def test_release_receipt_states_unpublished_and_unsigned(tmp_path, release_source):
    from scripts.lib.evaluation_release import audit_inventory, audit_release

    source, payloads = release_source
    report = tmp_path / "receipt.json"
    released = audit_release(_zip(tmp_path / "release.zip", payloads), source, report)
    for receipt in (audit_inventory(source), released, json.loads(report.read_bytes())):
        assert receipt["release_receipt_schema_version"] == 2
        assert receipt["signoffs"] == []
        assert receipt["publication"] == {"state": "unpublished", "evidence": None}


def test_release_receipt_records_runtime_platform(tmp_path, release_source):
    from scripts.lib.evaluation_release import audit_inventory

    source, _ = release_source
    receipt = audit_inventory(source)
    assert receipt["runtime"] == {
        "implementation": platform.python_implementation(), "python_version": sys.version.split()[0],
        "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
        "platform": sys.platform}
    assert all(isinstance(value, str) for value in receipt["runtime"].values())
    _assert_no_machine_paths(receipt, tmp_path, source, Path.home())


def test_release_inventory_cli_prints_v2_receipt_in_isolated_mode(tmp_path, release_source):
    source, _ = release_source
    script = _ROOT / "scripts" / "audit_evaluation_artifacts.py"
    completed = subprocess.run([sys.executable, "-B", "-E", "-S", str(script), "inventory", "--source", str(source)],
                               cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt["release_receipt_schema_version"] == 2 and receipt["mode"] == "inventory"
    assert receipt["source"]["git"] == {"available": False, "reason": _FOREIGN}
    assert receipt["publication"] == {"state": "unpublished", "evidence": None} and receipt["signoffs"] == []
    _assert_no_machine_paths(receipt, tmp_path, source)
