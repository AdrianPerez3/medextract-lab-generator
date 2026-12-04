"""The portable platform gate: step accounting, JUnit reading, tree protection and receipt paths."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scripts.lib import platform_gate as gate


ROOT = Path(__file__).resolve().parents[2]
HELP = b'import argparse\n\nif __name__ == "__main__":\n    argparse.ArgumentParser().parse_args()\n'
FAKE_SUITE = b"""import pytest


def test_one():
    pass


def test_two():
    pass


@pytest.mark.skip(reason="Poppler missing")
def test_three():
    pass


def test_four():
    pytest.skip("Poppler missing")


@pytest.mark.skipif(True, reason="needs Python 3.11.9")
def test_five():
    pass
"""
FAILING_TEST = b"\n\ndef test_six():\n    assert False\n"


def _ledger(root, names):
    lines = [f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)]
    (root / "SHA256SUMS").write_bytes("".join(lines).encode("utf-8"))


CANDIDATE_FILES = {
    "generate_complete_synthetic.py": HELP,
    "scripts/tool.py": HELP,
    "scripts/lib/helper.py": b"",
    "standalone_release/build_source_release.py": HELP,
    "README.md": b"# A fake candidate\n",
}


@pytest.fixture
def candidate(tmp_path):
    """A small source tree with a ledger, in a directory whose name contains a space."""
    root = tmp_path / "candidate root"
    for name, data in CANDIDATE_FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _ledger(root, CANDIDATE_FILES)
    return root


def _snapshot(root):
    """An independent record of every entry under a tree, with directory times, so that any write shows."""
    entries = {".": os.lstat(root).st_mtime_ns}
    for directory, names, files in os.walk(root):
        for name in names + files:
            path = Path(directory, name)
            info = os.lstat(path)
            entries[path.relative_to(root).as_posix()] = (info.st_mode, info.st_size, info.st_mtime_ns)
    return entries


def _plan(monkeypatch, *steps):
    monkeypatch.setattr(gate, "_PLAN", steps)


def _command(name, code, **options):
    def step(ctx):
        ctx.run(name, ["-c", code], **options)
    return step


def _steps(receipt):
    return {step["name"]: step for step in receipt["steps"]}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def test_gate_fails_when_a_required_step_fails(candidate, tmp_path, monkeypatch):
    fails = "import sys; sys.stderr.write('boom' + chr(10)); sys.exit(3)"
    crlf = "import sys; sys.stdout.buffer.write(bytes([97, 13, 10, 98, 13, 10]))"
    _plan(monkeypatch, _command("succeeds", crlf), _command("fails", fails), gate._step_tree_unchanged)
    output = tmp_path / "gate out"
    receipt = gate.run_gate(candidate, output, suite=False)
    steps = _steps(receipt)
    assert receipt["passed"] is False
    succeeded = steps["succeeds"]
    assert succeeded["passed"] is True and succeeded["exit"] == 0
    # The raw digest is platform-exact; the LF digest lets platforms be compared.
    assert (succeeded["stdout_sha256"], succeeded["stdout_sha256_lf"]) == (_sha(b"a\r\nb\r\n"), _sha(b"a\nb\n"))
    failed = steps["fails"]
    assert (failed["required"], failed["status"], failed["exit"], failed["passed"]) == (True, "failed", 3, False)
    assert failed["reason"] == "exited 3: boom" and failed["stderr_tail"].strip() == "boom"
    assert failed["stdout_sha256"] == _sha(b"") and failed["seconds"] >= 0
    assert steps["tree-unchanged"]["stdout_sha256_lf"] is None
    assert receipt["counts"] == {"steps": 3, "required": 3, "passed": 2, "failed": 1}
    assert json.loads((output / gate.RECEIPT_NAME).read_bytes()) == receipt
    assert (output / "logs" / "fails.err").read_bytes().strip() == b"boom"

    from scripts.run_platform_gate import main

    assert main(["--source", str(candidate), "--output", str(tmp_path / "cli out"), "--no-suite"]) == 1


def test_an_optional_step_that_ran_and_failed_fails_the_gate(candidate, tmp_path, monkeypatch):
    _plan(monkeypatch, _command("optional", "import sys; sys.exit(1)", required=False))
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    step = _steps(receipt)["optional"]
    assert (step["required"], step["passed"], step["reason"]) == (False, False, "exited 1")
    assert receipt["passed"] is False


def test_gate_fails_when_the_required_suite_never_ran(candidate, tmp_path, monkeypatch):
    # A plan that forgets the suite must not pass a receipt whose scope claims the suite.
    _plan(monkeypatch, _command("succeeds", "pass"))
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    assert receipt["passed"] is False and "suite not run" not in receipt["scope"]
    # A step function that records nothing is a failure, not a silent pass.
    _plan(monkeypatch, _command("succeeds", "pass"), lambda ctx: None)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    assert receipt["passed"] is False
    assert [step["reason"] for step in receipt["steps"] if step["passed"] is False] == ["the step recorded no result"]


@pytest.mark.parametrize("args", [["-c", "pass"], ["-m", "medextract_gate_missing_module"]],
                         ids=["exit-0-without-junit", "missing-pytest"])
def test_gate_fails_when_the_suite_did_not_produce_junit(candidate, tmp_path, monkeypatch, args):
    monkeypatch.setattr(gate, "_suite_args", lambda junit, basetemp, config: args)
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert (suite["required"], suite["status"], suite["passed"]) == (True, "failed", False)
    assert "no JUnit XML" in suite["reason"]
    assert receipt["passed"] is False
    assert receipt["suite"]["run"] is True and receipt["suite"]["passed"] is None
    assert suite["argv"][:2] == ["python", "-B"]


def test_gate_records_skip_reasons_from_junit(candidate, tmp_path, monkeypatch):
    (candidate / "scripts" / "lib" / "test_fake_suite.py").write_bytes(FAKE_SUITE)
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["passed"] is True, suite["reason"]
    assert suite["argv"] == ["python", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-c", "<scratch>/pytest.ini",
                             "--rootdir", ".", "--confcutdir", ".", "-q", "--junitxml", "<scratch>/suite junit.xml",
                             "--basetemp", "<scratch>/suite tmp"]
    details = suite["details"]
    assert set(details) == {"environment_removed", "python_variables", "pytest11_plugins", "config"}
    assert (details["environment_removed"], details["config"]) == ([], "<scratch>/pytest.ini")
    assert "PYTHONDONTWRITEBYTECODE" in details["python_variables"] and isinstance(details["pytest11_plugins"], list)
    assert receipt["suite"] == {"run": True, "tests": 5, "passed": 2, "failed": 0, "errors": 0, "skipped": 3,
                                "skip_reasons": {"Poppler missing": 2, "needs Python 3.11.9": 1}}
    assert receipt["passed"] is True and "suite not run" not in receipt["scope"]


def test_inherited_pytest_options_cannot_narrow_the_suite(candidate, tmp_path, monkeypatch):
    (candidate / "scripts" / "lib" / "test_fake_suite.py").write_bytes(FAKE_SUITE + FAILING_TEST)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k one")
    monkeypatch.setenv("PYTEST_PLUGINS", "medextract_gate_missing_plugin")
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["passed"] is False and "1 failed" in suite["reason"]
    assert receipt["suite"]["tests"] == 6 and receipt["passed"] is False
    assert suite["details"]["environment_removed"] == ["PYTEST_ADDOPTS", "PYTEST_PLUGINS"]
    text = json.dumps(receipt)
    assert "-k one" not in text and "medextract_gate_missing_plugin" not in text


SAFE_PATH_SUITE = b"""import os
import sys


def test_the_candidate_root_stays_on_sys_path():
    assert "PYTHONSAFEPATH" not in os.environ and not sys.flags.safe_path


def test_the_candidates_plugin_was_loaded(request):
    assert request.config.pluginmanager.has_plugin("medextract-gate-fake")
"""


def test_the_suite_drops_safe_path_and_names_its_python_variables_and_plugins(candidate, tmp_path, monkeypatch):
    # PYTHONSAFEPATH would keep the candidate root off the suite's sys.path; it is dropped like PYTEST_ADDOPTS.
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    monkeypatch.setenv("PYTHONGATEMARKER", "value never recorded")
    (candidate / "scripts" / "lib" / "test_safe_path.py").write_bytes(SAFE_PATH_SUITE)
    # A pytest11 plugin that only the suite's own sys.path (the candidate root first) can see: neither the gate's
    # process nor a child started from scratch would find this distribution.
    dist_info = candidate / "medextract_gate_fake-0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_bytes(b"Metadata-Version: 2.1\nName: medextract-gate-fake\nVersion: 0\n")
    (dist_info / "entry_points.txt").write_bytes(b"[pytest11]\nmedextract-gate-fake = medextract_gate_fake_plugin\n")
    (candidate / "medextract_gate_fake_plugin.py").write_bytes(b"")
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["passed"] is True, (suite["reason"], suite["stderr_tail"])
    assert (receipt["suite"]["tests"], receipt["suite"]["passed"]) == (2, 2)
    details = suite["details"]
    assert details["environment_removed"] == ["PYTHONSAFEPATH"]
    # Names only: neither a variable's value nor a plugin's module is recorded.
    assert {"PYTHONDONTWRITEBYTECODE", "PYTHONGATEMARKER"} <= set(details["python_variables"])
    assert "PYTHONSAFEPATH" not in details["python_variables"]
    assert "medextract-gate-fake" in details["pytest11_plugins"]
    text = json.dumps(receipt)
    assert "value never recorded" not in text and "medextract_gate_fake_plugin" not in text


LAYOUT_SUITE = b"""from pathlib import Path


def test_layout(request, tmp_path, candidate_fixture):
    assert request.config.rootpath == Path.cwd()
    assert request.config.inipath.name == "pytest.ini"
    assert tmp_path.parent.name == "suite tmp" and " " in str(tmp_path)
    assert candidate_fixture == "loaded"
"""
CANDIDATE_CONFTEST = b'import pytest\n\n\n@pytest.fixture\ndef candidate_fixture():\n    return "loaded"\n'


def test_an_ancestor_pytest_configuration_cannot_narrow_the_suite(candidate, tmp_path, monkeypatch):
    # The candidate has no pytest configuration, so pytest would otherwise adopt the nearest ancestor's.
    (tmp_path / "pytest.ini").write_bytes(b"[pytest]\naddopts = -k one\n")
    (tmp_path / "conftest.py").write_bytes(
        b"def pytest_collection_modifyitems(config, items):\n"
        b"    items[:] = [i for i in items if 'six' not in i.name]\n")
    (candidate / "scripts" / "lib" / "test_fake_suite.py").write_bytes(FAKE_SUITE + FAILING_TEST)
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["passed"] is False and "1 failed" in suite["reason"]
    assert receipt["suite"]["tests"] == 6 and receipt["passed"] is False
    assert suite["details"]["config"] == "<scratch>/pytest.ini"


def test_the_suite_configuration_is_explicit_and_its_paths_still_resolve(candidate, tmp_path, monkeypatch):
    (tmp_path / "pytest.ini").write_bytes(b"[pytest]\naddopts = -k nothing_matches\n")
    (candidate / "scripts" / "lib" / "conftest.py").write_bytes(CANDIDATE_CONFTEST)
    (candidate / "scripts" / "lib" / "test_layout.py").write_bytes(LAYOUT_SUITE)
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "scratch config", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["passed"] is True, suite["reason"]
    assert (receipt["suite"]["tests"], receipt["suite"]["passed"]) == (1, 1)
    assert suite["details"]["config"] == "<scratch>/pytest.ini"
    # A candidate's own configuration is used as is, and recorded by its relative path.
    (candidate / "pytest.ini").write_bytes(b"[pytest]\naddopts = -k layout\n")
    (candidate / "scripts" / "lib" / "test_fake_suite.py").write_bytes(FAKE_SUITE + FAILING_TEST)
    receipt = gate.run_gate(candidate, tmp_path / "own config", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["passed"] is True, suite["reason"]
    assert suite["details"]["config"] == "pytest.ini" and "pytest.ini" in suite["argv"]
    assert (receipt["suite"]["tests"], receipt["suite"]["passed"]) == (1, 1)


@pytest.mark.parametrize("files, expected", [
    ({}, None),
    ({"pyproject.toml": b"[project]\nname = 'x'\n", "setup.cfg": b"[metadata]\nname = x\n"}, None),
    ({"pyproject.toml": b"[tool.pytest.ini_options]\naddopts = '-q'\n"}, "pyproject.toml"),
    ({"pyproject.toml": b"[tool.pytest]\naddopts = ['-q']\n"}, "pyproject.toml"),
    ({"tox.ini": b"[pytest]\naddopts = -q\n"}, "tox.ini"),
    ({"tox.ini": b"[tox]\nenvlist = py311\n", "setup.cfg": b"[tool:pytest]\naddopts = -q\n"}, "setup.cfg"),
    ({"pytest.ini": b"", "pyproject.toml": b"[tool.pytest.ini_options]\n"}, "pytest.ini"),
    ({".pytest.ini": b"[pytest]\n"}, ".pytest.ini"),
    # pytest 9 looks for pytest.toml and .pytest.toml first, and adopts either even when it is empty.
    ({"pytest.toml": b"", ".pytest.toml": b"[pytest]\n", "pytest.ini": b"[pytest]\n"}, "pytest.toml"),
    ({".pytest.toml": b"", "pytest.ini": b"[pytest]\n", "pyproject.toml": b"[tool.pytest.ini_options]\n"},
     ".pytest.toml"),
], ids=["none", "unrelated", "ini-options", "native-toml", "tox", "setup-cfg", "pytest-ini-first", "hidden-ini",
        "pytest-toml-first", "hidden-toml-before-ini"])
def test_the_candidates_own_pytest_configuration_is_found(tmp_path, files, expected):
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    assert gate._own_pytest_config(tmp_path) == expected


JUNIT_SKIPPED_ONLY = ('<testsuites><testsuite name="pytest" tests="1">'
                      '<testcase classname="a" name="b"><skipped message="Poppler missing"/></testcase>'
                      '</testsuite></testsuites>')


@pytest.mark.parametrize("junit, reason", [
    ("<testsuites><testcase", "unreadable JUnit XML"),
    ("<report><testcase/></report>", "unexpected root element"),
    (JUNIT_SKIPPED_ONLY, "no test passed"),
])
def test_gate_fails_when_junit_is_corrupt_or_nothing_passed(candidate, tmp_path, monkeypatch, junit, reason):
    write = "import sys; open(sys.argv[1], 'w', encoding='utf-8').write(sys.argv[2])"
    monkeypatch.setattr(gate, "_suite_args", lambda path, basetemp, config: ["-c", write, path, junit])
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["exit"] == 0 and suite["passed"] is False and reason in suite["reason"]
    assert receipt["passed"] is False


@pytest.mark.parametrize("extra, counts, reason", [
    ({"test_fake_suite.py": FAKE_SUITE + FAILING_TEST}, (2, 1, 0), "1 failed, 0 errors"),
    ({"test_fake_suite.py": FAKE_SUITE, "test_broken.py": b"def broken(:\n"}, (0, 0, 1), "0 failed, 1 errors"),
], ids=["failure", "collection-error"])
def test_gate_fails_when_the_suite_reports_a_failure(candidate, tmp_path, monkeypatch, extra, counts, reason):
    for name, data in extra.items():
        (candidate / "scripts" / "lib" / name).write_bytes(data)
    _plan(monkeypatch, gate._step_suite)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=True)
    suite = _steps(receipt)["suite"]
    assert suite["exit"] != 0 and suite["passed"] is False and reason in suite["reason"]
    assert (receipt["suite"]["passed"], receipt["suite"]["failed"], receipt["suite"]["errors"]) == counts
    assert receipt["passed"] is False


@pytest.mark.parametrize("windows", [
    pytest.param(False, marks=pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")), True])
def test_a_step_that_times_out_fails_with_the_reason(candidate, tmp_path, monkeypatch, windows):
    monkeypatch.setattr(gate, "STEP_TIMEOUT", 1)
    monkeypatch.setattr(gate, "_windows", lambda: windows)
    marker = tmp_path / "grandchild finished"
    grandchild = "import pathlib, sys, time; time.sleep(3); pathlib.Path(sys.argv[1]).write_bytes(b'')"
    sleeper = (f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {grandchild!r}, sys.argv[1]]); "
               "time.sleep(60)")
    _plan(monkeypatch, lambda ctx: ctx.run("sleeper", ["-c", sleeper, str(marker)]), gate._step_tree_unchanged)
    started = time.monotonic()
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    assert time.monotonic() - started < 30
    step = _steps(receipt)["sleeper"]
    reason = "timed out after 1 s" + ("; on Windows its grandchildren may survive" if windows else "")
    assert (step["exit"], step["passed"], step["reason"]) == (None, False, reason)
    assert receipt["passed"] is False
    if not windows:  # POSIX children run in their own session, so the whole process group is stopped.
        time.sleep(4)
        assert not marker.exists()


def test_receipt_paths_are_relative_and_executable_is_named_python(candidate, tmp_path, monkeypatch):
    scratches = []
    mkdtemp = gate.tempfile.mkdtemp

    def spy(*args, **kwargs):
        scratches.append(mkdtemp(*args, **kwargs))
        return scratches[-1]

    monkeypatch.setattr(gate.tempfile, "mkdtemp", spy)
    archive = tmp_path / "source archive.zip"
    archive.write_bytes(b"PK\x05\x06" + bytes(18))
    code = ("import os, sys; print(os.getcwd()); "
            "sys.stderr.write(chr(10).join([os.getcwd(), sys.argv[1], sys.argv[2], sys.executable]))")

    def leaky(ctx):
        ctx.run("leaky", ["-c", code, gate._Ref("scratch", "nested dir/out.json"), gate._Ref("archive")])

    _plan(monkeypatch, leaky, gate._step_tree_unchanged)
    receipt = gate.run_gate(candidate, tmp_path / "gate out", suite=False, archive=archive)
    step = _steps(receipt)["leaky"]
    assert step["passed"] is True
    assert step["argv"] == ["python", "-B", "-c", code, "<scratch>/nested dir/out.json", "source archive.zip"]
    assert step["stderr_tail"].splitlines() == ["<root>", "<scratch>/nested dir/out.json", "source archive.zip",
                                                f"<python>/{Path(sys.executable).name}"]
    assert " " in scratches[0] and not Path(scratches[0]).exists()
    assert receipt["interpreter"]["executable_name"] == Path(sys.executable).name
    assert receipt["capabilities"]["path_with_space"] is True
    ledger = _sha((candidate / "SHA256SUMS").read_bytes())
    assert receipt["candidate"] == {"kind": "extracted-archive", "inventory_sha256": ledger,
                                    "payloads": 5, "archive_sha256": _sha(archive.read_bytes())}
    assert "release audit of the supplied archive" in receipt["scope"]
    text = json.dumps(receipt)
    machine = {str(candidate), str(candidate.resolve()), str(tmp_path), str(tmp_path.resolve()), str(archive),
               *scratches, *(str(Path(path).resolve()) for path in scratches), sys.executable, sys.prefix,
               str(Path.home())}
    for path in machine:
        assert json.dumps(path)[1:-1] not in text, path


def test_a_differently_cased_source_path_is_still_redacted(candidate, tmp_path, monkeypatch):
    swapped = candidate.parent / candidate.name.upper()
    if not swapped.exists():
        pytest.skip("the temporary directory is on a case-sensitive filesystem")
    _plan(monkeypatch, _command("cwd", "import os, sys; sys.stderr.write(os.getcwd())"))
    receipt = gate.run_gate(swapped, tmp_path / "out", suite=False)
    assert receipt["capabilities"]["case_insensitive_fs"] is True
    assert _steps(receipt)["cwd"]["stderr_tail"] == "<root>"


def test_windows_paths_with_spaces_and_backslashes_are_redacted():
    scratch = r"C:\Users\runneradmin\AppData\Local\Temp\medextract gate k2j"
    redact = gate._Redactor([(scratch, "<scratch>"), (r"D:\a\repo name", "<root>"), (r"C:\Users\alice", "<home>")],
                            case_insensitive=True)
    text = ('File "d:\\A\\Repo Name\\scripts\\lib\\x.py", line 1\n'
            "C:/Users/runneradmin/AppData/Local/Temp/medextract gate k2j/demo-run/x.json\n"
            "D:\\a\\repo names\\other.py")
    assert redact(text) == ('File "<root>/scripts/lib/x.py", line 1\n'
                            "<scratch>/demo-run/x.json\n"
                            "D:\\a\\repo names\\other.py")
    # An OSError message shows the repr of its filename, with doubled backslashes.
    error = str(FileNotFoundError(2, "No such file or directory", scratch + r"\lab-row replay\score.json"))
    assert redact(error) == "[Errno 2] No such file or directory: '<scratch>/lab-row replay/score.json'"
    assert redact(scratch + r"\nested dir\out.json") == "<scratch>/nested dir/out.json"
    escaped = '{"path": "' + r"D:\a\repo name\examples\x.json".replace("\\", "\\\\") + '"}'
    assert redact(escaped) == '{"path": "<root>/examples/x.json"}'
    assert redact(r"wrote C:\Users\alice.") == "wrote <home>."
    assert gate._Redactor([("/", "<root>")], case_insensitive=False)("/usr/bin") == "/usr/bin"


def test_posix_paths_are_redacted_before_full_stops_inside_file_urls_and_by_case():
    redact = gate._Redactor([("/Users/bob/src/repo", "<root>")], case_insensitive=False)
    assert redact("the source is /Users/bob/src/repo.") == "the source is <root>."
    assert redact("see file:///Users/bob/src/repo/README.md") == "see file://<root>/README.md"
    for unrelated in ("/Users/bob/src/repository", "/Users/bob/src/repo.d/x", "/Users/Bob/src/repo/x"):
        assert redact(unrelated) == unrelated
    folded = gate._Redactor([("/Users/Bob/Copy Root", "<root>")], case_insensitive=True)
    assert folded("cwd: /users/bob/copy root/scripts") == "cwd: <root>/scripts"


@pytest.mark.parametrize("code, entry", [
    ("open('stray.txt', 'w').close()", "stray.txt"),
    ("import os; os.makedirs('scripts/__pycache__')", "scripts/__pycache__"),
    ("import os; os.mkdir('.pytest_cache')", ".pytest_cache"),
    ("open('scripts/tool.py', 'a').write('#')", "scripts/tool.py"),
    ("import os; open('gone.txt', 'w').close(); os.remove('gone.txt')", "."),
    ("import os, stat; os.chmod('scripts/tool.py', stat.S_IREAD)", "scripts/tool.py"),
], ids=["file", "pycache", "pytest-cache", "edit", "transient", "mode"])
def test_gate_never_writes_inside_the_candidate(candidate, tmp_path, monkeypatch, code, entry):
    before = _snapshot(candidate)
    _plan(monkeypatch, _command("benign", "pass"), gate._step_tree_unchanged)
    receipt = gate.run_gate(candidate, tmp_path / "clean out", suite=False)
    assert receipt["passed"] is True and _snapshot(candidate) == before

    _plan(monkeypatch, _command("writer", code), gate._step_tree_unchanged)
    receipt = gate.run_gate(candidate, tmp_path / "dirty out", suite=False)
    check = _steps(receipt)["tree-unchanged"]
    assert receipt["passed"] is False and check["required"] is True and check["passed"] is False
    assert entry in check["details"]["added"] + check["details"]["changed"]


def test_the_output_directory_must_be_outside_the_candidate(candidate, tmp_path, monkeypatch, capsys):
    from scripts.run_platform_gate import main

    _plan(monkeypatch, _command("succeeds", "pass"))
    before = _snapshot(candidate)
    assert main(["--source", str(candidate), "--output", str(candidate / "gate out"), "--no-suite"]) == 2
    assert main(["--source", str(candidate / "scripts"), "--output", str(tmp_path / "out")]) == 2  # no ledger
    assert main(["--source", str(tmp_path / "missing"), "--output", str(tmp_path / "out")]) == 2
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "keep.txt").write_bytes(b"keep")
    assert main(["--source", str(candidate), "--output", str(busy), "--no-suite"]) == 2
    assert (busy / "keep.txt").read_bytes() == b"keep" and _snapshot(candidate) == before
    # An output path that cannot be created is an environment error with a one-line message, not a traceback.
    blocker = tmp_path / "a file"
    blocker.write_bytes(b"")
    capsys.readouterr()
    assert main(["--source", str(candidate), "--output", str(blocker / "out"), "--no-suite"]) == 2
    message = capsys.readouterr().err.strip()
    assert message.startswith("platform gate:") and "\n" not in message and "Traceback" not in message

    # A previous gate output is reused: its receipt, its logs and a staged receipt left by a crash are removed.
    output = tmp_path / "out"
    assert main(["--source", str(candidate), "--output", str(output), "--no-suite"]) == 0
    (output / ".platform_receipt.k2j8x_1q.tmp").write_bytes(b"{")
    _plan(monkeypatch, _command("fails", "import sys; sys.exit(1)"))
    assert main(["--source", str(candidate), "--output", str(output), "--no-suite"]) == 1
    assert json.loads((output / gate.RECEIPT_NAME).read_bytes())["passed"] is False
    assert sorted(path.name for path in output.iterdir()) == ["logs", gate.RECEIPT_NAME]
    assert sorted(path.name for path in (output / "logs").iterdir()) == ["fails.err", "fails.out"]
    # Anything the gate did not write, even inside logs, is refused and kept.
    for stranger in (output / "logs" / "notes.txt", output / "logs" / "nested" / "x.out"):
        stranger.parent.mkdir(exist_ok=True)
        stranger.write_bytes(b"keep")
        assert main(["--source", str(candidate), "--output", str(output), "--no-suite"]) == 2
        assert stranger.read_bytes() == b"keep" and (output / gate.RECEIPT_NAME).exists()
        stranger.unlink()


@pytest.mark.parametrize("form", [["scripts/run_platform_gate.py"], ["-m", "scripts.run_platform_gate"]],
                         ids=["file", "module"])
def test_the_cli_refuses_to_run_while_python_writes_bytecode(tmp_path, form):
    # Bytecode written while the gate imports itself would land in the source before the tree is recorded.
    copy = tmp_path / "copy root"
    for name in ("scripts/run_platform_gate.py", "scripts/lib/platform_gate.py", "scripts/lib/__init__.py"):
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy / name)
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
    command = [sys.executable, *form, "--source", ".", "--output", str(tmp_path / "out")]
    refused = subprocess.run(command, cwd=copy, env=env, capture_output=True, text=True)
    assert refused.returncode == 2 and refused.stdout == ""
    message = refused.stderr.strip()
    assert "python -B" in message and "PYTHONDONTWRITEBYTECODE" in message and "\n" not in message
    assert not [path for path in copy.rglob("*") if path.name == "__pycache__" or path.suffix == ".pyc"]
    assert not (tmp_path / "out").exists()
    # The supported invocations still start.
    for flags, extra in (([sys.executable, "-B"], {}), ([sys.executable], {"PYTHONDONTWRITEBYTECODE": "1"})):
        started = subprocess.run([*flags, *form, "--help"], cwd=copy, env={**env, **extra}, capture_output=True,
                                 text=True)
        assert started.returncode == 0 and started.stdout.startswith("usage:")
    assert not [path for path in copy.rglob("*") if path.name == "__pycache__" or path.suffix == ".pyc"]
    if form[0] == "-m":  # Only the cache this run wrote is removed: an older one is left alone.
        import importlib.util
        import py_compile

        source = copy / "scripts" / "run_platform_gate.py"
        cached = Path(importlib.util.cache_from_source(str(source)))
        py_compile.compile(str(source), cfile=str(cached), doraise=True)
        hour_ago = time.time() - 3600
        os.utime(cached, (hour_ago, hour_ago))
        assert subprocess.run(command, cwd=copy, env=env, capture_output=True).returncode == 2
        assert cached.exists() and int(cached.stat().st_mtime) == int(hour_ago)


def test_candidate_kind_follows_the_git_entry(candidate, tmp_path, monkeypatch):
    _plan(monkeypatch, _command("succeeds", "pass"), gate._step_tree_unchanged)
    receipt = gate.run_gate(candidate, tmp_path / "archive out", suite=False)
    assert receipt["candidate"]["kind"] == "extracted-archive" and "archive not audited" in receipt["scope"]
    (candidate / ".git").write_bytes(b"gitdir: elsewhere\n")
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    assert receipt["candidate"]["kind"] == "checkout" and receipt["candidate"]["archive_sha256"] is None
    assert "no archive supplied, so no release audit" in receipt["scope"]
    assert receipt["passed"] is True


def test_shipped_entry_points_come_from_the_ledger(candidate):
    extra = {"scripts/unlisted.py": HELP, "standalone_release/other.py": HELP, "scripts/notes.txt": b"",
             "scripts/library.py": b"def main():\n    pass\n",
             "scripts/quoted.py": b"TEXT = \"if __name__ == '__main__':\"\n# if __name__ == \"__main__\":\n"}
    for name, data in extra.items():
        (candidate / name).write_bytes(data)
    listed = ["generate_complete_synthetic.py", "scripts/tool.py", "scripts/lib/helper.py", "scripts/notes.txt",
              "standalone_release/build_source_release.py", "standalone_release/other.py", "README.md",
              "scripts/library.py", "scripts/quoted.py"]
    _ledger(candidate, listed)
    assert gate.shipped_entry_points(candidate) == [
        "generate_complete_synthetic.py", "scripts/tool.py", "standalone_release/build_source_release.py"]
    assert gate.library_modules(candidate) == ["scripts/library.py", "scripts/quoted.py"]

    shipped = gate.shipped_entry_points(ROOT)
    assert shipped == sorted(shipped) and all((ROOT / name).is_file() for name in shipped)
    assert {"generate_complete_synthetic.py", "standalone_release/build_source_release.py",
            "scripts/validate_synthetic_dataset.py", "scripts/audit_evaluation_artifacts.py"} <= set(shipped)
    assert not [name for name in shipped if name.startswith("scripts/lib/")]
    assert gate.library_modules(ROOT) == ["scripts/replay_evaluation_baselines.py"]


def test_entry_point_help_must_print_usage_and_library_modules_are_not_run(candidate, tmp_path, monkeypatch):
    (candidate / "generate_complete_synthetic.py").write_bytes(b'if __name__ == "__main__":\n    print("hello")\n')
    (candidate / "scripts" / "library.py").write_bytes(b"VALUE = 1\n")
    _ledger(candidate, [*CANDIDATE_FILES, "scripts/library.py"])
    _plan(monkeypatch, gate._step_entry_points)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    steps = _steps(receipt)
    assert steps["help-scripts-tool"]["passed"] is True
    assert steps["help-standalone_release-build_source_release"]["passed"] is True
    generator = steps["help-generate_complete_synthetic"]
    assert generator["exit"] == 0 and generator["passed"] is False and "usage:" in generator["reason"]
    library = steps["library-scripts-library"]
    assert (library["required"], library["status"], library["passed"], library["argv"]) == (
        False, "not run", None, None)
    assert "library module" in library["reason"] and receipt["passed"] is False


def test_optional_unavailable_capability_does_not_fail(candidate, tmp_path, monkeypatch):
    which = shutil.which
    monkeypatch.setattr(gate.shutil, "which", lambda name, *args, **kwargs: None if name in {
        "pdfinfo", "pdftotext", "tesseract"} else which(name, *args, **kwargs))
    _plan(monkeypatch, gate._step_multipage_poppler, gate._step_tree_unchanged)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    capabilities = receipt["capabilities"]
    assert capabilities["poppler"] == {"available": False, "reason": "pdfinfo and pdftotext not found on PATH"}
    assert capabilities["tesseract"] == {"available": False, "reason": "tesseract not found on PATH"}
    assert capabilities["loinc_release"]["available"] is False
    audit = _steps(receipt)["v3-multipage-poppler-audit"]
    assert (audit["required"], audit["status"], audit["passed"], audit["argv"], audit["exit"]) == (
        False, "unavailable", None, None, None)
    assert "Poppler" in audit["reason"] and "the optional Poppler audit was unavailable" in receipt["scope"]
    assert receipt["passed"] is True


@pytest.mark.parametrize("output, expected", [
    ("pdfinfo version 4.04\nCopyright 1996-2022 Glyph & Cog, LLC\n",
     {"available": False, "reason": "pdfinfo -v does not name Poppler"}),
    ("pdfinfo version 25.12.0\nCopyright 2005-2025 The Poppler Developers - http://poppler.freedesktop.org\n",
     {"available": True, "version": "25.12.0"}),
], ids=["xpdf", "poppler"])
def test_poppler_is_available_only_when_the_tools_name_poppler(tmp_path, monkeypatch, output, expected):
    monkeypatch.setattr(gate.shutil, "which", lambda name, *args, **kwargs: f"/opt/{name}")
    monkeypatch.setattr(gate, "_tool_text", lambda path, arguments: (0, output))
    assert gate._poppler() == expected


def test_a_failed_package_probe_is_recorded(candidate, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONUTF8", "1")
    _plan(monkeypatch, _command("succeeds", "pass"))
    receipt = gate.run_gate(candidate, tmp_path / "good", suite=False)
    assert receipt["package_probe"] == {"passed": True, "reason": None}
    assert receipt["interpreter"]["utf8_mode"] is True
    assert isinstance(receipt["interpreter"]["utf8_mode_isolated"], bool)

    monkeypatch.setattr(gate, "_PROBE", "import sys; sys.stderr.write('probe broke'); sys.exit(3)")
    receipt = gate.run_gate(candidate, tmp_path / "bad", suite=False)
    assert receipt["package_probe"] == {"passed": False, "reason": "exited 3: probe broke"}
    assert set(receipt["packages"].values()) == {None} and receipt["interpreter"]["utf8_mode"] is None


def test_a_package_probe_that_times_out_records_only_the_timeout(candidate, tmp_path, monkeypatch):
    run = subprocess.run

    def probe_times_out(argv, *args, **kwargs):
        if gate._PROBE in argv:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return run(argv, *args, **kwargs)

    monkeypatch.setattr(gate.subprocess, "run", probe_times_out)
    _plan(monkeypatch, _command("succeeds", "pass"))
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    # The timeout's own text repeats the whole command line, probe script included; the receipt keeps the fact.
    assert receipt["package_probe"] == {"passed": False, "reason": "timed out after 120 s"}
    assert "importlib.metadata" not in json.dumps(receipt)


def test_the_gate_runs_where_no_home_directory_can_be_found(candidate, tmp_path, monkeypatch):
    # Without HOME or USERPROFILE (and no account record to fall back on), os.path.expanduser leaves "~" unchanged and
    # Path.home() raises RuntimeError. The gate then redacts every other prefix and still writes its receipt.
    for name in ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(os.path, "expanduser", lambda path: path)
    with pytest.raises(RuntimeError):
        Path.home()
    _plan(monkeypatch, _command("cwd", "import os, sys; sys.stderr.write(os.getcwd())"), gate._step_tree_unchanged)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    assert receipt["passed"] is True and _steps(receipt)["cwd"]["stderr_tail"] == "<root>"
    assert json.loads((tmp_path / "out" / gate.RECEIPT_NAME).read_bytes()) == receipt


def test_the_frozen_bundled_baselines_are_pinned(candidate, tmp_path, monkeypatch):
    registry = candidate / gate.REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_bytes(json.dumps({"registry_schema_version": 1, "baselines": [
        {"baseline_id": "row-association-example-v1", "reproduction_mode": "score_replay",
         "asset": {"origin": "caller"}},
        {"baseline_id": "other-v1", "reproduction_mode": "aggregate_only", "asset": {"origin": "pinned_reference"}},
    ]}).encode())
    _plan(monkeypatch, gate._step_baselines)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    steps = _steps(receipt)
    assert gate.FROZEN_BASELINES == ("row-association-example-v1", "paired-photocopy-v1")
    moved = steps["baseline-row-association-example-v1"]
    assert (moved["required"], moved["passed"], moved["argv"]) == (True, False, None)
    assert "no longer a bundled score replay" in moved["reason"]
    missing = steps["baseline-paired-photocopy-v1"]
    assert missing["passed"] is False and "missing from the registry" in missing["reason"]
    assert steps["baseline-other-v1"]["status"] == "unavailable" and receipt["passed"] is False

    registry.write_bytes(b'{"registry_schema_version": 1, "baselines": []}')
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    assert "lists no baselines" in _steps(receipt)["baselines"]["reason"]


def _ctx(facts=None):
    return SimpleNamespace(candidate={"inventory_sha256": "a" * 64}, facts=facts or {})


def _dump(value):
    return json.dumps(value).encode()


V3_RECEIPT = {"passed": True, "reports": 3, "pages": 4,
              "checks": {"artifact_integrity": {"status": "pass"}, "pdf_text_geometry": {"status": "pass"}}}
CHECKS = {
    "not-json": lambda: gate._json_object(b"not json"),
    "not-an-object": lambda: gate._json_object(b"[1]"),
    "inventory-did-not-pass": lambda: gate._inventory_check(
        _ctx(), _dump({"passed": False, "source": {"inventory_sha256": "a" * 64}})),
    "inventory-other-ledger": lambda: gate._inventory_check(
        _ctx(), _dump({"passed": True, "source": {"inventory_sha256": "b" * 64}})),
    "replay-did-not-pass": lambda: gate._replay_check("x", _dump({"passed": False, "baseline_id": "x"})),
    "replay-other-baseline": lambda: gate._replay_check("x", _dump({"passed": True, "baseline_id": "y"})),
    "row-outcome-differs": lambda: gate._row_outcome(
        _ctx(), "extracted", _dump({**gate.README_ROW_OUTCOMES["extracted"], "submitted_predictions": 16})),
    "swapped-not-worse": lambda: gate._row_outcome(
        _ctx({"rows-extracted": 0}), "swapped", _dump(gate.README_ROW_OUTCOMES["swapped"])),
    "claim-did-not-pass": lambda: gate._claim_check(
        {"reports": 1, "page_images": 1, "result_rows": 1, "codes": 1},
        _dump({"passed": False, "reports": 1, "images": 1, "results": 1, "unique_loincs": 1})),
    "v3-did-not-pass": lambda: gate._v3_validate_check(_dump({**V3_RECEIPT, "passed": False})),
    "v3-one-page-each": lambda: gate._v3_validate_check(_dump({**V3_RECEIPT, "pages": 3})),
    "v3-geometry-unchecked": lambda: gate._v3_validate_check(
        _dump({**V3_RECEIPT, "checks": {"artifact_integrity": {"status": "pass"}}})),
    "poppler-did-not-pass": lambda: gate._poppler_check(
        _dump({"passed": False, "checks": {"pdf_cells": {"status": "pass"}}})),
    "poppler-cells-unchecked": lambda: gate._poppler_check(
        _dump({"passed": True, "checks": {"pdf_cells": {"status": "unavailable"}}})),
    "help-without-usage": lambda: gate._help_check(b"hello\nusage is printed elsewhere\n"),
}


@pytest.mark.parametrize("name", CHECKS)
def test_each_step_check_refuses_a_wrong_result(name):
    with pytest.raises(gate.StepFailure):
        CHECKS[name]()


def test_each_file_check_refuses_a_wrong_result(tmp_path):
    expected, produced = tmp_path / "expected.json", tmp_path / "produced.json"
    expected.write_bytes(b'{"a": 1}\n')
    produced.write_bytes(b'{"a": 1}\r\n')  # A pinned score must match byte for byte, newlines included.
    with pytest.raises(gate.StepFailure, match="differs"):
        gate._lab_row_check(produced, expected)
    produced.write_bytes(expected.read_bytes())
    assert gate._lab_row_check(produced, expected) == {"score_sha256": _sha(b'{"a": 1}\n')}

    reports = tmp_path / "reports.jsonl"
    reports.write_bytes(b'{"pages": 1}\n{"pages": 1}\n{"pages": 1}\n')
    with pytest.raises(gate.StepFailure, match="two pages"):
        gate._v3_pages_check(reports)
    reports.write_bytes(b'{"pages": 1}\n{"pages": 2}\n')
    with pytest.raises(gate.StepFailure, match="two pages"):
        gate._v3_pages_check(reports)

    report = tmp_path / "release-receipt.json"
    report.write_bytes(_dump({"passed": True, "archive": {"sha256": "c" * 64, "members": 2}}))
    with pytest.raises(gate.StepFailure, match="release audit"):
        gate._release_check(report, "d" * 64)
    report.write_bytes(_dump({"passed": False, "archive": {"sha256": "d" * 64, "members": 2}}))
    with pytest.raises(gate.StepFailure, match="release audit"):
        gate._release_check(report, "d" * 64)


def test_readme_quickstart_command_and_claim_are_read_from_the_readme():
    readme = ("Intro\n\n## Generate your first reports\n\nRun these.\n\n```sh\npython -m pip install -r x.txt\n"
              "python generate_complete_synthetic.py --count 2 --seed 4 --output run\n"
              "python scripts/validate_synthetic_dataset.py --dataset run --expected-count 2\n```\n\n"
              "The checked run produced **2 reports, 3 page images and 1,234 result rows covering all 7 demo codes**.\n"
              "\n## Next section\n\n"
              "produced **9 reports, 9 page images and 9 result rows covering all 9 demo codes**\n")
    assert gate._readme_quickstart(readme) == {
        "generate": ["generate_complete_synthetic.py", "--count", "2", "--seed", "4", "--output", "run"],
        "validate": ["scripts/validate_synthetic_dataset.py", "--dataset", "run", "--expected-count", "2"],
        "dataset": "run", "claim": {"reports": 2, "page_images": 3, "result_rows": 1234, "codes": 7}}
    # A rewrapped claim, with or without a serial comma, is still read.
    rewrapped = readme.replace("3 page images and 1,234 result rows", "3 page\nimages, and 1,234  result rows")
    assert gate._readme_quickstart(rewrapped)["claim"] == {"reports": 2, "page_images": 3, "result_rows": 1234,
                                                            "codes": 7}
    with pytest.raises(ValueError, match="claim"):
        gate._readme_quickstart(readme.replace("1,234 result rows", "many result rows"))
    with pytest.raises(ValueError, match="same dataset"):
        gate._readme_quickstart(readme.replace("--dataset run", "--dataset other"))

    # The shipped README's command is the registered quickstart-v2 recipe.
    shipped = gate._readme_quickstart((ROOT / "README.md").read_bytes().decode("utf-8"))
    registry = json.loads((ROOT / gate.REGISTRY).read_bytes())
    entry = next(entry for entry in registry["baselines"] if entry["baseline_id"] == "quickstart-v2")
    recipe = entry["asset"]["recipe"]
    assert ["python", *("RUN" if token == shipped["dataset"] else token for token in shipped["generate"])] == recipe


def test_the_quickstart_claim_check_names_each_difference():
    claim = {"reports": 16, "page_images": 16, "result_rows": 291, "codes": 32}
    observed = {"passed": True, "reports": 16, "pages": 16, "images": 16, "results": 288, "unique_loincs": 32}
    assert gate._claim_check(claim, json.dumps({**observed, "results": 291}).encode()) == {
        "claimed": claim, "observed": claim}
    with pytest.raises(gate.StepFailure, match="result_rows: README 291, observed 288"):
        gate._claim_check(claim, json.dumps(observed).encode())
    with pytest.raises(gate.StepFailure, match="did not pass"):
        gate._claim_check(claim, json.dumps({**observed, "results": 291, "passed": False}).encode())


def test_an_unreadable_quickstart_run_is_informational_only(candidate, tmp_path, monkeypatch):
    def digest(ctx):
        ctx.facts["registry"] = {"quickstart-v2": {"sha256": "0" * 64, "runtime": {}}}
        gate._quickstart_digest(ctx, gate._Ref("scratch", "never written"), {"dataset": "run", "generate": []})

    _plan(monkeypatch, _command("quickstart-generate", "pass"), digest)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    record = _steps(receipt)["quickstart-v2-digest"]
    assert (record["required"], record["status"], record["passed"]) == (False, "informational", None)
    assert record["reason"].startswith("quickstart output unreadable") and receipt["passed"] is True


def test_the_quickstart_digest_lists_runtime_keys_it_cannot_observe(candidate, tmp_path, monkeypatch):
    def digest(ctx):
        run = gate._Ref("scratch", "run")
        ctx.path(run).mkdir()
        (ctx.path(run) / "reports.jsonl").write_bytes(b"{}\n")
        (ctx.path(run) / "metadata.json").write_bytes(b'{"schema_version": 2, "simulation_revision": 5}')
        ctx.facts["registry"] = {"quickstart-v2": {
            "sha256": _sha(b"{}\n"), "data_revision": "schema-v2-simulation-revision-5",
            "runtime": {"python": platform.python_version(), "loinc": "2.82"}}}
        gate._quickstart_digest(ctx, run, {"dataset": "run", "generate": []})

    _plan(monkeypatch, _command("quickstart-generate", "pass"), digest)
    receipt = gate.run_gate(candidate, tmp_path / "out", suite=False)
    details = _steps(receipt)["quickstart-v2-digest"]["details"]
    assert (details["reproduced"], details["runtime_match"], details["runtime_differences"]) == (True, True, {})
    assert details["runtime_unobserved"] == ["loinc"]


def test_gate_runs_on_this_checkout_without_suite(tmp_path):
    receipt = gate.run_gate(ROOT, tmp_path / "gate receipt", suite=False)
    steps = _steps(receipt)
    failed = {name: step["reason"] for name, step in steps.items() if step["required"] and step["passed"] is not True}
    assert not failed
    assert receipt["passed"] is True and "suite not run" in receipt["scope"]
    assert (steps["suite"]["required"], steps["suite"]["status"]) == (False, "not run")
    for name in ("inventory", "baseline-row-association-example-v1", "baseline-paired-photocopy-v1", "lab-row-score",
                 "readme-extract", "readme-score-extracted", "readme-score-swapped", "quickstart-generate",
                 "quickstart-validate", "v3-multipage-generate", "v3-multipage-validate", "inventory-final",
                 "tree-unchanged"):
        assert steps[name]["required"] is True and steps[name]["passed"] is True, name
    assert steps["inventory-final"]["details"]["inventory_sha256"] == receipt["candidate"]["inventory_sha256"]
    # The README's stated row outcomes: the extracted rows associate, the swapped control credits none.
    assert steps["readme-score-extracted"]["details"] == {
        "submitted_predictions": 17, "association_matched_rows": 17, "exact_value_matched_rows": 12,
        "exact_text_at_value_cell": 12}
    assert steps["readme-score-swapped"]["details"] == {
        "submitted_predictions": 2, "association_matched_rows": 0, "exact_value_matched_rows": 0,
        "exact_text_at_value_cell": 2}
    assert max(steps["v3-multipage-generate"]["details"]["pages"]) >= 2
    helps = [name for name in steps if name.startswith("help-")]
    assert len(helps) == len(gate.shipped_entry_points(ROOT)) and all(steps[name]["passed"] for name in helps)
    assert steps["library-scripts-replay_evaluation_baselines"]["status"] == "not run"
    unavailable = {name for name, step in steps.items() if step["status"] == "unavailable"}
    assert {"baseline-ocr-punctuation-v1", "baseline-source-allowlist-cedb3969", "baseline-starter-v0.1.0",
            "baseline-starter-v0.2.0", "baseline-historical-70000", "baseline-quickstart-v2"} <= unavailable
    digest = steps["quickstart-v2-digest"]
    assert (digest["required"], digest["status"], digest["passed"]) == (False, "informational", None)
    assert {"reproduced", "runtime_match", "expected_sha256", "observed_sha256"} <= digest["details"].keys()
