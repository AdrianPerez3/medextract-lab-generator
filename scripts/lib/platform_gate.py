"""Gate one source candidate with the portable recipient workflow and write its platform receipt.

The gate uses the standard library only and makes no network access. Each step runs as a subprocess of
``sys.executable`` with ``-B``, from the candidate root, and writes its outputs into a scratch directory whose path
contains a space. Child output goes to ``<output>/logs/<step>.out|.err``. The gated tree is snapshotted before the
first step and must be unchanged after the last one, so the gate never writes inside it.

A step is required unless it is marked optional. An optional step may be unavailable (an external asset, a missing
tool), and is then recorded with its reason. An optional step that ran and failed fails the gate like a required one.
Informational records never fail it. The receipt passes only when every required step ran and passed.
"""

import ast
from collections import Counter
import configparser
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from xml.etree import ElementTree


RECEIPT_SCHEMA_VERSION = 1
RECEIPT_NAME = "platform_receipt.json"
LEDGER = "SHA256SUMS"
REGISTRY = "docs/benchmarks/baselines-v1.json"
STEP_TIMEOUT = 900
SUITE_TIMEOUT = 3600
PACKAGES = ("numpy", "Pillow", "pypdfium2", "opencv-python-headless", "reportlab", "charset-normalizer", "pytest")
# The frozen, bundled score replays every gate run must replay. A registry that drops either, or turns either into
# an external asset, fails the gate instead of quietly recording it as unavailable.
FROZEN_BASELINES = ("row-association-example-v1", "paired-photocopy-v1")
_SCRATCH_PREFIX = "medextract gate "
_LEDGER_SCRIPT = re.compile(r"scripts/[^/]+\.py")
_EXTRA_LEDGER_SCRIPTS = ("generate_complete_synthetic.py", "standalone_release/build_source_release.py")
_TAIL_BYTES, _TAIL_LINES, _LISTED = 4096, 20, 20
# Inherited settings that could narrow or redirect the suite while its receipt still claims the full suite: pytest's
# options and plugins, and PYTHONSAFEPATH, which keeps the candidate root off the suite's sys.path.
_SUITE_DROPPED_ENVIRONMENT = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONSAFEPATH")
# pytest's own configuration files at a root, in the order pytest 9 looks for them. The first four are adopted
# whenever they exist, even when empty.
_PYTEST_CONFIGS = ("pytest.toml", ".pytest.toml", "pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini",
                   "setup.cfg")
_ALWAYS_CONFIGS = ("pytest.toml", ".pytest.toml", "pytest.ini", ".pytest.ini")
# What a previous gate output may hold: logs named by the gate, its receipt, and a receipt staged by
# tempfile.mkstemp(prefix=".platform_receipt.", suffix=".tmp") that a crash left before os.replace.
_LOG_FILE = re.compile(r"[A-Za-z0-9._-]+\.(?:out|err)")
_STAGED_RECEIPT = re.compile(r"\.platform_receipt\.[A-Za-z0-9_]+\.tmp")
_INVENTORY = ("scripts/audit_evaluation_artifacts.py", "inventory", "--source", ".")
_LAB_ROWS = "examples/lab-row-scoring"
_QUICKSTART_HEADING = "## Generate your first reports"
_CLAIM = re.compile(r"(\d[\d,]*)\s+reports,\s+(\d[\d,]*)\s+page\s+images,?\s+and\s+(\d[\d,]*)\s+result\s+rows\s+"
                    r"covering\s+all\s+(\d[\d,]*)\s+demo\s+codes")
_CLAIM_FIELDS = ("reports", "page_images", "result_rows", "codes")
_VALIDATOR_FIELDS = {"reports": "reports", "page_images": "images", "result_rows": "results", "codes": "unique_loincs"}
# The README's "Extract rows from a page image" outcomes, as the commands print them today: the saved-TSV
# predictions associate every row; the swapped control keeps both numbers' text and credits no association.
README_ROW_OUTCOMES = {
    "extracted": {"report_id": "RPT_000000", "space": "image-pixels", "expected_rows": 17, "submitted_predictions": 17,
                  "association": {"matched_rows": 17, "missing_rows": 0, "precision": 1.0, "recall": 1.0},
                  "association_and_exact_value": {"matched_rows": 12, "missing_rows": 5},
                  "exact_text_at_value_cell": 12},
    "swapped": {"report_id": "RPT_000000", "space": "image-pixels", "expected_rows": 17, "submitted_predictions": 2,
                "association": {"matched_rows": 0, "missing_rows": 17, "precision": 0.0, "recall": 0.0},
                "association_and_exact_value": {"matched_rows": 0, "missing_rows": 17},
                "exact_text_at_value_cell": 2, "wrong_row_offsets": {"-1": 1, "1": 1}},
}
_ROW_SCORER = ("scripts/score_row_associations.py", "--coordinates", "examples/image-to-row/coordinates.json",
               "--ground-truth", "examples/visible.json", "--predictions")
# A small schema-v3 run whose third case continues onto a second page (26, 26 and 52 rows, en-US sectioned table).
_V3_DATASET, _V3_COUNT = "v3 multipage", 3
_V3_GENERATE = ("generate_complete_synthetic.py", "--schema-version", "3", "--format", "pdf",
                "--scenario", "coherent-routine-v1", "--report-profile", "en-US",
                "--template-family", "sectioned-table",
                "--case-namespace", "platform-gate", "--seed", "42", "--count", str(_V3_COUNT), "--workers", "2")
# quickstart-v2 runtime keys the gate can observe, and where it observes each.
_RUNTIME_KEYS = {"python": None, "reportlab": "reportlab", "numpy": "numpy", "opencv": "opencv-python-headless",
                 "Pillow": "Pillow", "pypdfium2": "pypdfium2", "PDFium": "pdfium"}
_PROBE = """import json, sys
from importlib.metadata import PackageNotFoundError, version
packages = {}
for name in json.loads(sys.argv[1]):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None
try:
    from pypdfium2.version import PDFIUM_INFO
    packages["pdfium"] = str(PDFIUM_INFO)
except Exception:
    packages["pdfium"] = None
print(json.dumps({"packages": packages, "utf8_mode": bool(sys.flags.utf8_mode)}))
"""
_ISOLATED_PROBE = "import sys; print(int(sys.flags.utf8_mode))"
# The names (never the values) of the pytest11 entry points, which pytest loads unless plugin autoloading is disabled.
_PLUGIN_PROBE = """import json
from importlib.metadata import entry_points
print(json.dumps(sorted({entry.name for entry in entry_points(group="pytest11")})))
"""
_PROBE_TIMEOUT = 120


class GateError(Exception):
    """The gate cannot run: a usage or environment error (exit 2). No receipt is written."""


class StepFailure(Exception):
    """A step's result differs from what the gate requires."""

    def __init__(self, reason, details=None):
        super().__init__(reason)
        self.reason, self.details = reason, details


@dataclass(frozen=True)
class _Ref:
    """A path argument in the scratch directory, or the supplied archive, recorded without the machine's prefix."""

    base: str
    relative: str = ""


def _windows():
    return os.name == "nt"


def _ledger_scripts(root):
    names = []
    for line in (Path(root) / LEDGER).read_bytes().decode("utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid {LEDGER} record")
        if _LEDGER_SCRIPT.fullmatch(name) or name in _EXTRA_LEDGER_SCRIPTS:
            names.append(name)
    return sorted(names)


def _has_main_guard(path):
    """Whether a script has a top-level ``if __name__ == "__main__":`` guard, read statically from its source."""
    try:
        module = ast.parse(path.read_bytes(), filename=path.name)
    except (OSError, SyntaxError, ValueError):
        return True  # An unreadable script stays an entry point, so its --help step shows the defect.
    for node in module.body:
        test = node.test if isinstance(node, ast.If) else None
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
            operands = (test.left, *test.comparators)
            if (any(isinstance(item, ast.Name) and item.id == "__name__" for item in operands)
                    and any(isinstance(item, ast.Constant) and item.value == "__main__" for item in operands)):
                return True
    return False


def shipped_entry_points(root: Path) -> list[str]:
    """Return the ledger's command-line entry points as sorted relative POSIX paths.

    An entry point is a ledger-listed top-level script (``scripts/*.py``, ``generate_complete_synthetic.py`` or
    ``standalone_release/build_source_release.py``) with an ``if __name__ == "__main__":`` guard.
    """
    return [name for name in _ledger_scripts(root) if _has_main_guard(Path(root) / name)]


def library_modules(root: Path) -> list[str]:
    """Return the ledger's top-level scripts without a ``__main__`` guard: library modules, not commands."""
    return [name for name in _ledger_scripts(root) if not _has_main_guard(Path(root) / name)]


class _Redactor:
    """Replace machine path prefixes in free text with placeholders, separators included.

    Each prefix is matched as given, with forward slashes, with backslashes and with doubled backslashes (the repr
    of a Windows path in an ``OSError`` message or JSON text). A match must start a path (after a non-path character
    or ``file://``) and end at a separator, whitespace, quote, closing bracket, ``:;,``, a final full stop or the end.
    After a placeholder, backslashes up to the next quote, ``<>|`` or line end become ``/``.
    """

    def __init__(self, pairs, case_insensitive):
        variants = {}
        for prefix, label in pairs:
            prefix = str(prefix).rstrip("\\/")
            # A filesystem root or a very short prefix would rewrite unrelated text.
            if len(prefix) < 4 or Path(prefix) == Path(Path(prefix).anchor):
                continue
            backslashed = prefix.replace("/", "\\")
            for variant in (prefix, prefix.replace("\\", "/"), backslashed, backslashed.replace("\\", "\\\\")):
                variants.setdefault(variant, label)
        flags = re.IGNORECASE if case_insensitive else 0
        start = r"(?:(?<![\w.~\\/-])|(?<=file://)|(?<=file:///))"
        end = r"(?=[\\/\s\"':;,)\]}>]|\.(?!\w)|$)"
        self._patterns = [(re.compile(start + re.escape(variant) + end, flags), label)
                          for variant, label in sorted(variants.items(), key=lambda item: -len(item[0]))]
        placeholders = sorted({re.escape(label) for _, label in self._patterns if label.startswith("<")})
        self._tail = re.compile(rf"({'|'.join(placeholders)})([^\"'<>|\r\n]*)") if placeholders else None

    def __call__(self, text):
        for pattern, label in self._patterns:
            text = pattern.sub(lambda _, label=label: label, text)
        if self._tail is not None:
            text = self._tail.sub(lambda match: match[1] + re.sub(r"\\+", "/", match[2]), text)
        return text

    def apply(self, value):
        if isinstance(value, str):
            return self(value)
        if isinstance(value, dict):
            return {self.apply(key): self.apply(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.apply(item) for item in value]
        return value


@dataclass
class _Context:
    root: Path
    scratch: Path
    logs: Path
    archive: Path | None
    suite: bool
    env: dict
    candidate: dict
    capabilities: dict = field(default_factory=dict)
    packages: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    tree_before: dict = field(default_factory=dict)
    suite_summary: dict = field(default_factory=lambda: {
        "run": False, "tests": None, "passed": None, "failed": None, "errors": None, "skipped": None,
        "skip_reasons": {}})

    def path(self, ref):
        return self.scratch.joinpath(*ref.relative.split("/")) if ref.relative else self.scratch

    def actual(self, argument):
        if isinstance(argument, _Ref):
            return str(self.archive if argument.base == "archive" else self.path(argument))
        return str(argument)

    def display(self, argument):
        if isinstance(argument, _Ref):
            if argument.base == "archive":
                return self.archive.name
            return "<scratch>/" + argument.relative if argument.relative else "<scratch>"
        return str(argument)

    def passed(self, name):
        return any(step["name"] == name and step["passed"] is True for step in self.steps)

    def record(self, name, *, required, status, argv=None, exit=None, seconds=None, stdout=None, stderr=None,
               reason=None, details=None):
        if any(step["name"] == name for step in self.steps):
            raise ValueError(f"Duplicate gate step: {name}")
        passed = True if status == "passed" else False if required or status == "failed" else None
        step = {"name": name, "required": required, "status": status, "argv": argv, "exit": exit, "passed": passed,
                "seconds": seconds,
                "stdout_sha256": None if stdout is None else hashlib.sha256(stdout).hexdigest(),
                "stdout_sha256_lf": None if stdout is None else hashlib.sha256(
                    stdout.replace(b"\r\n", b"\n")).hexdigest(),
                "stderr_tail": None if stderr is None else _tail(stderr), "reason": reason}
        if details is not None:
            step["details"] = details
        self.steps.append(step)
        timing = "" if seconds is None else f" in {seconds:.1f} s"
        print(f"[platform gate] {name}: {status}{timing}" + (f" ({reason})" if reason else ""),
              file=sys.stderr, flush=True)
        return step

    def skip(self, name, prerequisites, *, required=True):
        """Record a step as not run when a prerequisite did not pass; return whether it was skipped."""
        missing = [prerequisite for prerequisite in prerequisites if not self.passed(prerequisite)]
        if missing:
            self.record(name, required=required, status="not run",
                        reason=f"prerequisite {', '.join(missing)} did not pass")
        return bool(missing)

    def run(self, name, args, *, required=True, timeout=None, check=None, isolated=False, check_always=False,
            env=None):
        """Run ``python -B [-E -S] *args`` from the candidate root and record the result."""
        timeout = STEP_TIMEOUT if timeout is None else timeout
        flags = ["-B", "-E", "-S"] if isolated else ["-B"]
        argv = [sys.executable, *flags, *(self.actual(argument) for argument in args)]
        shown = ["python", *flags, *(self.display(argument) for argument in args)]
        log = re.sub(r"[^A-Za-z0-9._-]+", "-", name)
        out_path, err_path = self.logs / f"{log}.out", self.logs / f"{log}.err"
        started = time.monotonic()
        code, reason = _execute(argv, self.root, self.env if env is None else env, timeout, out_path, err_path)
        seconds = round(time.monotonic() - started, 3)
        stdout, stderr = out_path.read_bytes(), err_path.read_bytes()
        if reason is None and code != 0:
            reason = _exit_reason(code, stderr)
        details = None
        if check is not None and code is not None and (code == 0 or check_always):
            try:
                details = check(stdout)
            except StepFailure as failure:
                reason = "; ".join(filter(None, (reason, failure.reason)))
                details = failure.details
            except Exception as exc:  # A crashing check fails the step with its reason.
                reason = "; ".join(filter(None, (reason, f"check error: {type(exc).__name__}: {exc}")))
        return self.record(name, required=required, status="passed" if reason is None else "failed", argv=shown,
                           exit=code, seconds=seconds, stdout=stdout, stderr=stderr, reason=reason, details=details)


def _exit_reason(code, stderr):
    last = _tail(stderr).splitlines()[-1:]
    return f"exited {code}" + (f": {last[0].strip()[:200]}" if last and last[0].strip() else "")


def _execute(argv, cwd, env, timeout, out_path, err_path):
    """Run one child with its output in files, so that a stopped child cannot leave a reader waiting on a pipe."""
    options = {} if _windows() else {"start_new_session": True}
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        try:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                       **options)
        except OSError as exc:
            return None, f"could not start: {exc}"
        try:
            return process.wait(timeout=timeout), None
        except subprocess.TimeoutExpired:
            _stop(process)
            note = "; on Windows its grandchildren may survive" if _windows() else ""
            return None, f"timed out after {timeout} s{note}"
        except BaseException:
            _stop(process)
            raise


def _stop(process):
    # The child has not been reaped, so its PID and process group cannot belong to an unrelated process.
    # Windows gets no process-group signalling: only the direct child is stopped.
    if _windows():
        process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            process.kill()
    process.wait()


def _tail(data):
    lines = data[-_TAIL_BYTES:].decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-_TAIL_LINES:])


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_object(data):
    try:
        value = json.loads(data.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise StepFailure(f"output is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise StepFailure("output is not a JSON object")
    return value


def _statuses(receipt):
    return {name: (check or {}).get("status") for name, check in (receipt.get("checks") or {}).items()}


def _mismatches(expected, observed, prefix=""):
    """Return the dotted keys where ``observed`` differs from the pinned subset ``expected``."""
    differences = []
    for key, value in expected.items():
        actual = observed.get(key) if isinstance(observed, dict) else None
        if isinstance(value, dict) and key not in ("wrong_row_offsets",):
            differences += _mismatches(value, actual, f"{prefix}{key}.")
        elif actual != value or type(actual) is not type(value):
            differences.append(f"{prefix}{key}: pinned {value!r}, observed {actual!r}")
    return differences


def _within(path, root):
    for candidate in (path, *path.parents):
        try:
            if candidate.exists() and os.path.samefile(candidate, root):
                return True
        except OSError:
            continue
    return False


def _tree(root):
    """Map every entry under the tree (except a top-level ``.git``) to its kind, mode, size and modification time."""
    info = os.lstat(root)
    entries = {".": ("dir", info.st_mode, info.st_mtime_ns)}

    def walk(directory, prefix):
        try:
            with os.scandir(directory) as iterator:
                children = list(iterator)
        except OSError as exc:
            entries[prefix.rstrip("/") or "."] = ("unreadable", type(exc).__name__)
            return
        for entry in children:
            relative = prefix + entry.name
            if relative == ".git":
                continue
            try:
                # Windows directory entries carry cached, partial stat data, so ask the filesystem there.
                info = os.lstat(entry.path) if _windows() else entry.stat(follow_symlinks=False)
            except OSError as exc:  # The entry vanished or became unreadable while the tree was read.
                entries[relative] = ("unreadable", type(exc).__name__)
                continue
            if stat.S_ISLNK(info.st_mode):
                entries[relative] = ("link", os.readlink(entry.path))
            elif stat.S_ISDIR(info.st_mode):
                entries[relative] = ("dir", info.st_mode, info.st_mtime_ns)
                walk(entry.path, relative + "/")
            elif stat.S_ISREG(info.st_mode):
                entries[relative] = ("file", info.st_mode, info.st_size, info.st_mtime_ns)
            else:
                entries[relative] = ("other", info.st_mode)

    walk(root, "")
    return entries


def _tool_text(path, arguments):
    result = subprocess.run([path, *arguments], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    return result.returncode, (result.stdout + result.stderr).decode("utf-8", errors="replace")


def _tool(name, arguments, *, vendor=None):
    path = shutil.which(name)
    if path is None:
        return {"available": False, "reason": f"{name} not found on PATH"}
    command = " ".join((name, *arguments))
    try:
        code, text = _tool_text(path, arguments)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": f"{command} could not run: {type(exc).__name__}"}
    if code:
        return {"available": False, "reason": f"{command} exited {code}"}
    if vendor is not None and vendor.casefold() not in text.casefold():
        return {"available": False, "reason": f"{command} does not name {vendor}"}
    match = re.search(r"\d+(?:\.\d+)+", text)
    return {"available": True, "version": match[0] if match else text.strip().splitlines()[0]}


def _poppler():
    """Poppler is available when both audit tools exist and identify themselves as Poppler's (not xpdf's)."""
    missing = [name for name in ("pdfinfo", "pdftotext") if shutil.which(name) is None]
    if missing:
        return {"available": False, "reason": f"{' and '.join(missing)} not found on PATH"}
    tools = [_tool(name, ["-v"], vendor="Poppler") for name in ("pdfinfo", "pdftotext")]
    return next((tool for tool in tools if not tool["available"]), tools[0])


def _capabilities(root, scratch):
    probe, swapped = root / LEDGER, root / LEDGER.swapcase()
    try:
        insensitive = swapped.exists() and os.path.samefile(probe, swapped)
    except OSError:
        insensitive = False
    target, link = scratch / "symlink probe target", scratch / "symlink probe"
    target.write_bytes(b"")
    try:
        os.symlink(target, link)
        symlinks = link.is_symlink()
    except (OSError, NotImplementedError):
        symlinks = False
    finally:
        for path in (link, target):
            if path.is_symlink() or path.exists():
                path.unlink()
    return {
        "poppler": _poppler(),
        "tesseract": _tool("tesseract", ["--version"]),
        "loinc_release": {"available": False,
                          "reason": "the licensed LOINC release is not a gate input; pack rebuilds are not run"},
        "case_insensitive_fs": insensitive,
        "symlinks": symlinks,
        "path_with_space": " " in str(scratch),
    }


def _probe(scratch, env):
    """Read package versions and UTF-8 mode as the steps see them: once as ``-B`` steps, once as ``-E -S`` steps."""
    result = {"packages": dict.fromkeys((*PACKAGES, "pdfium")), "utf8_mode": None, "utf8_mode_isolated": None,
              "package_probe": {"passed": False, "reason": None}}
    try:
        run = subprocess.run([sys.executable, "-B", "-c", _PROBE, json.dumps(PACKAGES)], cwd=scratch, env=env,
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=_PROBE_TIMEOUT)
        if run.returncode:
            raise ValueError(_exit_reason(run.returncode, run.stderr))
        probe = json.loads(run.stdout)
        if not isinstance(probe.get("packages"), dict) or not isinstance(probe.get("utf8_mode"), bool):
            raise ValueError("the package probe printed an unexpected record")
        result.update(packages={name: probe["packages"].get(name) for name in result["packages"]},
                      utf8_mode=probe["utf8_mode"], package_probe={"passed": True, "reason": None})
    except subprocess.TimeoutExpired as exc:  # Its text would repeat the whole command line, probe script included.
        result["package_probe"] = {"passed": False, "reason": f"timed out after {exc.timeout} s"}
    except (OSError, ValueError, AttributeError) as exc:
        result["package_probe"] = {"passed": False, "reason": str(exc) or type(exc).__name__}
    try:
        run = subprocess.run([sys.executable, "-B", "-E", "-S", "-c", _ISOLATED_PROBE], cwd=scratch, env=env,
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        if run.returncode == 0 and run.stdout.strip() in (b"0", b"1"):
            result["utf8_mode_isolated"] = run.stdout.strip() == b"1"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return result


# Step checks: each raises StepFailure when a result differs from what the gate requires --------------------------

def _inventory_check(ctx, stdout):
    receipt = _json_object(stdout)
    observed = (receipt.get("source") or {}).get("inventory_sha256")
    details = {"inventory_sha256": observed, "payloads": receipt.get("payloads")}
    if receipt.get("passed") is not True:
        raise StepFailure("the inventory receipt did not pass", details)
    if observed != ctx.candidate["inventory_sha256"]:
        raise StepFailure("the inventory receipt names a different ledger", details)
    return details


def _release_check(report, archive_sha256):
    receipt = _json_object(Path(report).read_bytes())
    archive = receipt.get("archive") or {}
    details = {"archive_sha256": archive.get("sha256"), "members": archive.get("members")}
    if receipt.get("passed") is not True or archive.get("sha256") != archive_sha256:
        raise StepFailure("the release audit did not pass for this archive", details)
    return details


def _replay_check(baseline_id, stdout):
    receipt = _json_object(stdout)
    details = {"checks": _statuses(receipt)}
    if receipt.get("passed") is not True or receipt.get("baseline_id") != baseline_id:
        raise StepFailure("the frozen replay did not pass", details)
    return details


def _lab_row_check(produced, expected):
    data = Path(produced).read_bytes()
    details = {"score_sha256": hashlib.sha256(data).hexdigest()}
    if data != Path(expected).read_bytes():
        raise StepFailure(f"score.json differs from {_LAB_ROWS}/score.json", details)
    return details


def _row_outcome(ctx, which, stdout):
    score = _json_object(stdout)
    details = {"submitted_predictions": score.get("submitted_predictions"),
               "association_matched_rows": (score.get("association") or {}).get("matched_rows"),
               "exact_value_matched_rows": (score.get("association_and_exact_value") or {}).get("matched_rows"),
               "exact_text_at_value_cell": score.get("exact_text_at_value_cell")}
    differences = _mismatches(README_ROW_OUTCOMES[which], score)
    if differences:
        raise StepFailure("differs from the README outcome pinned in the gate: " + "; ".join(differences), details)
    ctx.facts[f"rows-{which}"] = details["association_matched_rows"]
    if which == "swapped" and "rows-extracted" in ctx.facts and not (
            details["association_matched_rows"] < ctx.facts["rows-extracted"]):
        raise StepFailure("the swapped control does not score worse than the extracted rows", details)
    return details


def _claim_check(claim, stdout):
    receipt = _json_object(stdout)
    observed = {key: receipt.get(field) for key, field in _VALIDATOR_FIELDS.items()}
    details = {"claimed": claim, "observed": observed}
    if receipt.get("passed") is not True:
        raise StepFailure("the quickstart dataset did not pass validation", details)
    differences = [f"{key}: README {claim[key]}, observed {observed[key]}" for key in _CLAIM_FIELDS
                   if observed[key] != claim[key]]
    if differences:
        raise StepFailure("the README claim differs from the quickstart run: " + "; ".join(differences), details)
    return details


def _v3_pages_check(reports):
    counts = [json.loads(line)["pages"] for line in Path(reports).read_bytes().splitlines() if line.strip()]
    details = {"reports": len(counts), "pages": counts}
    if len(counts) != _V3_COUNT or max(counts, default=0) < 2:
        raise StepFailure("the v3 smoke has no report with at least two pages", details)
    return details


def _v3_validate_check(stdout):
    receipt = _json_object(stdout)
    checks = _statuses(receipt)
    details = {"reports": receipt.get("reports"), "pages": receipt.get("pages"), "checks": checks}
    if (receipt.get("passed") is not True or receipt.get("reports") != _V3_COUNT
            or not (receipt.get("pages") or 0) > _V3_COUNT
            or (checks.get("artifact_integrity"), checks.get("pdf_text_geometry")) != ("pass", "pass")):
        raise StepFailure("the multi-page v3 dataset did not pass source-verified validation", details)
    return details


def _poppler_check(stdout):
    receipt = _json_object(stdout)
    checks = _statuses(receipt)
    details = {"checks": checks, "pdf_cells_checked": (receipt.get("observed") or {}).get("pdf_cells_checked")}
    if receipt.get("passed") is not True or checks.get("pdf_cells") != "pass":
        raise StepFailure("the independent Poppler audit did not pass", details)
    return details


def _help_check(stdout):
    if not re.search(rb"(?m)^usage:", stdout):
        raise StepFailure("--help printed no usage: line on stdout")
    return None


# Steps -----------------------------------------------------------------------------------------------------------

def _step_inventory(ctx):
    ctx.run("inventory", list(_INVENTORY), isolated=True, check=lambda stdout: _inventory_check(ctx, stdout))


def _step_release_audit(ctx):
    if ctx.archive is None:
        ctx.record("release-audit", required=False, status="not run", reason="no archive supplied (--archive)")
        return
    report = _Ref("scratch", "release-receipt.json")
    ctx.run("release-audit", ["scripts/audit_evaluation_artifacts.py", "release", "--archive", _Ref("archive"),
                              "--source", ".", "--report", report], isolated=True,
            check=lambda _: _release_check(ctx.path(report), ctx.candidate["archive_sha256"]))


def _bundled(entry):
    return entry.get("reproduction_mode") == "score_replay" and (entry.get("asset") or {}).get("origin") == "repository"


def _step_baselines(ctx):
    try:
        registry = _json_object((ctx.root / REGISTRY).read_bytes())
        entries = registry["baselines"]
        if not isinstance(entries, list) or not entries or not all(
                isinstance(entry, dict) and isinstance(entry.get("baseline_id"), str) for entry in entries):
            raise StepFailure("the registry lists no baselines")
    except (OSError, KeyError, StepFailure) as exc:
        ctx.record("baselines", required=True, status="failed", reason=f"unreadable baseline registry: {exc}")
        return
    ctx.facts["registry"] = {entry["baseline_id"]: entry for entry in entries}
    for baseline_id in FROZEN_BASELINES:
        if baseline_id not in ctx.facts["registry"]:
            ctx.record(f"baseline-{baseline_id}", required=True, status="failed",
                       reason="a pinned frozen baseline is missing from the registry")
    for entry in entries:
        baseline_id, asset = entry["baseline_id"], entry.get("asset") or {}
        name = f"baseline-{baseline_id}"
        if _bundled(entry):
            ctx.run(name, ["scripts/audit_evaluation_artifacts.py", "replay", "--baselines", REGISTRY,
                           "--baseline", baseline_id], isolated=True,
                    check=lambda stdout, baseline_id=baseline_id: _replay_check(baseline_id, stdout))
        elif baseline_id in FROZEN_BASELINES:
            ctx.record(name, required=True, status="failed",
                       reason="a pinned frozen baseline is no longer a bundled score replay")
        elif asset.get("origin") == "regenerated_local":
            reason = ("same-runtime regeneration: recorded by quickstart-v2-digest"
                      if baseline_id == "quickstart-v2" else "same-runtime regeneration: not run by the gate")
            ctx.record(name, required=False, status="unavailable", reason=reason)
        else:
            ctx.record(name, required=False, status="unavailable", reason="external asset")


def _step_lab_row_score(ctx):
    output = _Ref("scratch", "lab-row replay")
    ctx.run("lab-row-score", ["scripts/run_ocr_evaluation.py", "replay", "--manifest", f"{_LAB_ROWS}/manifest.jsonl",
                              "--predictions", f"{_LAB_ROWS}/predictions.jsonl", "--protocol",
                              f"{_LAB_ROWS}/protocol.json", "--output", output], isolated=True,
            check=lambda _: _lab_row_check(ctx.path(output) / "score.json", ctx.root / _LAB_ROWS / "score.json"))


def _step_readme_rows(ctx):
    predictions = _Ref("scratch", "predictions.json")

    def save(stdout):
        document = _json_object(stdout)
        ctx.path(predictions).write_bytes(stdout)
        return {"report_id": document.get("report_id"), "predictions": len(document.get("predictions") or ())}

    ctx.run("readme-extract", ["scripts/extract_ocr_rows.py", "--tsv", "examples/image-to-row/report.tsv",
                               "--report-id", "RPT_000000"], isolated=True, check=save)
    if not ctx.skip("readme-score-extracted", ["readme-extract"]):
        ctx.run("readme-score-extracted", [*_ROW_SCORER, predictions], isolated=True,
                check=lambda stdout: _row_outcome(ctx, "extracted", stdout))
    ctx.run("readme-score-swapped", [*_ROW_SCORER, "examples/image-to-row/swapped.json"], isolated=True,
            check=lambda stdout: _row_outcome(ctx, "swapped", stdout))


def _readme_quickstart(text):
    """Read the quickstart commands and the checked-run claim from the README's quickstart section."""
    text = text.replace("\r\n", "\n")
    start = text.find(f"\n{_QUICKSTART_HEADING}\n")
    if start < 0:
        raise ValueError(f"the README has no '{_QUICKSTART_HEADING[3:]}' section")
    section = text[start + 1:]
    end = section.find("\n## ")
    section = section if end < 0 else section[:end]
    commands = {}
    for line in section.splitlines():
        if line.startswith("python "):
            tokens = shlex.split(line)
            if len(tokens) > 1 and tokens[1] in (
                    "generate_complete_synthetic.py", "scripts/validate_synthetic_dataset.py"):
                commands.setdefault(tokens[1], tokens[1:])
    if len(commands) != 2:
        raise ValueError("the README quickstart lacks the generator or the validator command")
    generate, validate = commands["generate_complete_synthetic.py"], commands["scripts/validate_synthetic_dataset.py"]
    dataset = generate[generate.index("--output") + 1] if "--output" in generate[:-1] else None
    if not dataset or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", dataset):
        raise ValueError("the README quickstart writes no simple relative --output directory")
    if "--dataset" not in validate[:-1] or validate[validate.index("--dataset") + 1] != dataset:
        raise ValueError("the README quickstart does not validate the same dataset it generates")
    claim = _CLAIM.search(section)
    if claim is None:
        raise ValueError("the README quickstart states no checked-run claim of reports, page images, rows and codes")
    values = (int(value.replace(",", "")) for value in claim.groups())
    return {"generate": generate, "validate": validate, "dataset": dataset,
            "claim": dict(zip(_CLAIM_FIELDS, values, strict=True))}


def _same_version(recorded, observed):
    return observed is not None and (observed == recorded or observed.startswith(f"{recorded}."))


def _quickstart_digest(ctx, dataset, quickstart):
    name = "quickstart-v2-digest"
    entry = ctx.facts.get("registry", {}).get("quickstart-v2")
    if entry is None:
        ctx.record(name, required=False, status="unavailable", reason="quickstart-v2 is not in the registry")
        return
    if ctx.skip(name, ["quickstart-generate"], required=False):
        return
    root = ctx.path(dataset)
    try:
        observed = _sha256_file(root / "reports.jsonl")
        metadata = json.loads((root / "metadata.json").read_bytes())
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json is not a JSON object")
    except (OSError, ValueError) as exc:  # Informational: an unreadable run is recorded, never a gate failure.
        ctx.record(name, required=False, status="informational", reason=f"quickstart output unreadable: {exc}")
        return
    runtime = entry.get("runtime") or {}
    seen = {"python": platform.python_version(), **ctx.packages}
    differences = {key: {"recorded": runtime[key], "observed": seen.get(source or "python")}
                   for key, source in _RUNTIME_KEYS.items()
                   if key in runtime and not _same_version(runtime[key], seen.get(source or "python"))}
    recipe = ["python", *("RUN" if token == quickstart["dataset"] else token for token in quickstart["generate"])]
    details = {
        "expected_sha256": entry.get("sha256"), "observed_sha256": observed,
        "reproduced": observed == entry.get("sha256"),
        "runtime_match": not differences, "runtime_differences": differences,
        "runtime_unobserved": sorted(key for key in runtime if key not in _RUNTIME_KEYS),
        "data_revision": {"recorded": entry.get("data_revision"),
                          "observed": f"schema-v{metadata.get('schema_version')}-simulation-revision-"
                                      f"{metadata.get('simulation_revision')}"},
        "recipe_matches_readme": recipe == (entry.get("asset") or {}).get("recipe"),
        "platform_newline": "LF" if os.linesep == "\n" else "CRLF",
    }
    ctx.record(name, required=False, status="informational", details=details,
               reason="a same-runtime digest: recorded, never required")


def _step_quickstart(ctx):
    try:
        quickstart = _readme_quickstart((ctx.root / "README.md").read_bytes().decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        ctx.record("quickstart-generate", required=True, status="failed", reason=f"README quickstart unreadable: {exc}")
        return
    dataset = _Ref("scratch", quickstart["dataset"])
    ctx.run("quickstart-generate", [dataset if token == quickstart["dataset"] else token
                                    for token in quickstart["generate"]])
    if not ctx.skip("quickstart-validate", ["quickstart-generate"]):
        ctx.run("quickstart-validate", [dataset if token == quickstart["dataset"] else token
                                        for token in quickstart["validate"]],
                check=lambda stdout: _claim_check(quickstart["claim"], stdout))
    _quickstart_digest(ctx, dataset, quickstart)


def _step_multipage(ctx):
    dataset = _Ref("scratch", _V3_DATASET)
    ctx.run("v3-multipage-generate", [*_V3_GENERATE, "--output", dataset],
            check=lambda _: _v3_pages_check(ctx.path(dataset) / "reports.jsonl"))
    if not ctx.skip("v3-multipage-validate", ["v3-multipage-generate"]):
        ctx.run("v3-multipage-validate", ["scripts/validate_synthetic_dataset.py", "--dataset", dataset,
                                          "--expected-count", str(_V3_COUNT), "--verify-source", "--json-receipt"],
                check=_v3_validate_check)


def _step_multipage_poppler(ctx):
    name = "v3-multipage-poppler-audit"
    poppler = ctx.capabilities["poppler"]
    if not poppler["available"]:
        ctx.record(name, required=False, status="unavailable", reason=f"Poppler unavailable: {poppler['reason']}")
        return
    if ctx.skip(name, ["v3-multipage-generate"], required=False):
        return
    ctx.run(name, ["scripts/audit_evaluation_artifacts.py", "dataset", "--dataset", _Ref("scratch", _V3_DATASET),
                   "--expected-count", str(_V3_COUNT), "--pdf-oracle", "poppler"], required=False,
            check=_poppler_check)


def _step_entry_points(ctx):
    try:
        names, libraries = shipped_entry_points(ctx.root), library_modules(ctx.root)
    except (OSError, UnicodeError, ValueError) as exc:
        ctx.record("entry-points", required=True, status="failed", reason=f"unreadable ledger: {exc}")
        return
    if not names:
        ctx.record("entry-points", required=True, status="failed", reason="the ledger lists no entry points")
    for name in names:
        ctx.run("help-" + name.removesuffix(".py").replace("/", "-"), [name, "--help"], check=_help_check)
    for name in libraries:
        ctx.record("library-" + name.removesuffix(".py").replace("/", "-"), required=False, status="not run",
                   reason='library module without an `if __name__ == "__main__":` guard; --help is not run')


def _own_pytest_config(root):
    """Return the candidate root's own pytest configuration file, as pytest would choose it, or None."""
    for name in _PYTEST_CONFIGS:
        path = Path(root) / name
        if not path.is_file():
            continue
        if name in _ALWAYS_CONFIGS:
            return name
        try:
            text = path.read_bytes().decode("utf-8")
            if name == "pyproject.toml":
                tool = tomllib.loads(text).get("tool")
                if isinstance(tool, dict) and isinstance(tool.get("pytest"), dict):
                    return name
                continue
            parser = configparser.ConfigParser(interpolation=None)
            parser.read_string(text)
            if parser.has_section("pytest" if name == "tox.ini" else "tool:pytest"):
                return name
        except (UnicodeError, ValueError, configparser.Error):
            return name  # An unreadable file stays the candidate's own: pytest then reports it.
    return None


def _suite_args(junit, basetemp, config):
    # The configuration, rootdir and conftest boundary are explicit, so nothing above the candidate root (an
    # ancestor pytest.ini, pyproject.toml, tox.ini, setup.cfg or conftest.py) can select or drop tests.
    return ["-m", "pytest", "-p", "no:cacheprovider", "-c", config, "--rootdir", ".", "--confcutdir", ".", "-q",
            "--junitxml", junit, "--basetemp", basetemp]


def _suite_plugins(root, env):
    """Name the pytest11 entry points the suite's interpreter sees, or return None when the probe could not run.

    The probe runs as the suite does: this interpreter with ``-B``, from the candidate root and with the suite's
    environment, so its ``sys.path`` starts with the root just as the suite's does. Neither the package probe (run from
    scratch with the gate's environment) nor the gate's own process (which may have been started with ``-s``, ``-E``
    or ``-I``) need see the same distributions: one installed in the root, say, is seen only from the root.
    """
    try:
        run = subprocess.run([sys.executable, "-B", "-c", _PLUGIN_PROBE], cwd=root, env=env, stdin=subprocess.DEVNULL,
                             capture_output=True, timeout=_PROBE_TIMEOUT)
        names = json.loads(run.stdout) if run.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return names if isinstance(names, list) and all(isinstance(name, str) for name in names) else None


def _parse_junit(path):
    try:
        document = ElementTree.parse(path).getroot()
    except (ElementTree.ParseError, OSError) as exc:
        raise StepFailure(f"unreadable JUnit XML: {exc}") from exc
    if document.tag not in ("testsuites", "testsuite"):
        raise StepFailure(f"unreadable JUnit XML: unexpected root element {document.tag}")
    counts, reasons = Counter(), Counter()
    for case in document.iter("testcase"):
        counts["tests"] += 1
        kinds = {child.tag for child in case}
        counts["failed"] += "failure" in kinds
        counts["errors"] += "error" in kinds
        if not kinds & {"failure", "error"}:
            skipped = case.find("skipped")
            if skipped is None:
                counts["passed"] += 1
            else:
                counts["skipped"] += 1
                reasons[skipped.get("message") or (skipped.text or "").strip() or "unspecified"] += 1
    return {"tests": counts["tests"], "passed": counts["passed"], "failed": counts["failed"],
            "errors": counts["errors"], "skipped": counts["skipped"], "skip_reasons": dict(sorted(reasons.items()))}


def _step_suite(ctx):
    if not ctx.suite:
        ctx.record("suite", required=False, status="not run", reason="not requested (--no-suite): suite not run")
        return
    junit, basetemp = _Ref("scratch", "suite junit.xml"), _Ref("scratch", "suite tmp")
    ctx.suite_summary = {**ctx.suite_summary, "run": True}
    # Inherited pytest options or plugins could narrow the run (-k, -m, --deselect, --ignore), and PYTHONSAFEPATH
    # would keep the candidate root off sys.path; they are dropped, and only their names are recorded. So are the
    # names of the PYTHON* variables the suite still inherits and of the pytest11 plugins its interpreter sees.
    env = {key: value for key, value in ctx.env.items() if key.upper() not in _SUITE_DROPPED_ENVIRONMENT}
    removed = sorted({key.upper() for key in ctx.env} & set(_SUITE_DROPPED_ENVIRONMENT))
    python_variables = sorted(key for key in env if key.upper().startswith("PYTHON"))
    plugins = _suite_plugins(ctx.root, env)
    config = _own_pytest_config(ctx.root)
    if config is None:  # Without its own file, the candidate runs under an empty configuration, not an ancestor's.
        config = _Ref("scratch", "pytest.ini")
        ctx.path(config).write_bytes(b"[pytest]\n")

    def check(_):
        details = {"environment_removed": removed, "python_variables": python_variables, "pytest11_plugins": plugins,
                   "config": ctx.display(config)}
        path = ctx.path(junit)
        if not path.is_file():
            raise StepFailure("the suite wrote no JUnit XML", details)
        try:
            summary = _parse_junit(path)
        except StepFailure as failure:
            raise StepFailure(failure.reason, details) from failure
        ctx.suite_summary = {"run": True, **summary}
        if summary["failed"] or summary["errors"]:
            raise StepFailure(f"{summary['failed']} failed, {summary['errors']} errors", details)
        if not summary["passed"]:
            raise StepFailure("no test passed", details)
        return details

    ctx.run("suite", _suite_args(junit, basetemp, config), timeout=SUITE_TIMEOUT, check=check, check_always=True,
            env=env)


def _step_inventory_final(ctx):
    ctx.run("inventory-final", list(_INVENTORY), isolated=True, check=lambda stdout: _inventory_check(ctx, stdout))


def _step_tree_unchanged(ctx):
    after = _tree(ctx.root)
    before = ctx.tree_before
    difference = {"added": sorted(after.keys() - before.keys()), "removed": sorted(before.keys() - after.keys()),
                  "changed": sorted(name for name in before.keys() & after.keys() if before[name] != after[name])}
    if any(difference.values()):
        listed = {key: names[:_LISTED] for key, names in difference.items()}
        summary = ", ".join(f"{len(names)} {key}" for key, names in difference.items() if names)
        ctx.record("tree-unchanged", required=True, status="failed", details=listed,
                   reason=f"the gated tree changed during the run ({summary})")
    else:
        ctx.record("tree-unchanged", required=True, status="passed", details={"entries": len(after)})


_PLAN = (_step_inventory, _step_release_audit, _step_baselines, _step_lab_row_score, _step_readme_rows,
         _step_quickstart, _step_multipage, _step_multipage_poppler, _step_entry_points, _step_suite,
         _step_inventory_final, _step_tree_unchanged)


# Gate --------------------------------------------------------------------------------------------------------------

def _source_root(source):
    root = Path(source).resolve()
    if not root.is_dir():
        raise GateError(f"the source is not a directory: {source}")
    if not (root / LEDGER).is_file():
        raise GateError(f"the source has no {LEDGER} ledger, so it is not a source candidate: {source}")
    return root


def _regular(path):
    return path.is_file() and not path.is_symlink()


def _prepare_output(output, root):
    """Accept a new, empty or previous gate output, and remove only what the gate itself wrote there."""
    output = Path(output).resolve()
    if _within(output, root):
        raise GateError("the output directory must be outside the gated source tree")
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise GateError(f"the output path is not a directory: {output}")
    receipts, logs = [], []
    if output.exists():
        for entry in output.iterdir():
            if (entry.name == RECEIPT_NAME or _STAGED_RECEIPT.fullmatch(entry.name)) and _regular(entry):
                receipts.append(entry)
            elif entry.name == "logs" and entry.is_dir() and not entry.is_symlink():
                for log in entry.iterdir():
                    if not (_LOG_FILE.fullmatch(log.name) and _regular(log)):
                        raise GateError(f"the output's logs directory holds an entry the gate did not write: {log}")
                    logs.append(log)
            else:
                raise GateError(f"the output directory must be new, empty or a previous gate output: {entry}")
    # The receipt goes first, so that a stale passing receipt cannot survive a run that later fails or stops.
    for path in (*sorted(receipts, key=lambda path: path.name != RECEIPT_NAME), *logs):
        path.unlink()
    (output / "logs").mkdir(parents=True, exist_ok=True)
    return output


def _scope(ctx):
    covered = ("the source inventory, the bundled baseline replays, the frozen lab-row score, the README row and "
               "quickstart smokes, a multi-page v3 smoke, entry-point help")
    covered += " and the full test suite" if ctx.suite else "; suite not run"
    kind = ctx.candidate["kind"]
    if ctx.archive is not None:
        clauses = ["the release audit of the supplied archive ran against this tree"]
    elif kind == "extracted-archive":
        clauses = ["archive not audited (no --archive)"]
    else:
        clauses = ["no archive supplied, so no release audit"]
    poppler = next((step["status"] for step in ctx.steps if step["name"] == "v3-multipage-poppler-audit"), None)
    if poppler in ("passed", "failed"):
        clauses.append("the optional Poppler audit ran")
    elif poppler is not None:
        clauses.append(f"the optional Poppler audit was {poppler}")
    return (f"Recipient workflow of this {kind.replace('-', ' ')} ({covered}) with this interpreter, these packages "
            f"and this platform only; {'; '.join(clauses)}; it claims nothing about other platforms or runtimes, "
            "external or licensed assets (external baselines, LOINC rebuilds), Tesseract recognition, or "
            "byte-identical outputs across runtimes.")


def _receipt(ctx, interpreter, package_probe):
    steps = ctx.steps
    suite_ran = (not ctx.suite) or any(step["name"] == "suite" and step["passed"] is True for step in steps)
    passed = (bool(steps) and suite_ran and all(step["passed"] is True for step in steps if step["required"])
              and not any(step["passed"] is False for step in steps))
    return {
        "platform_receipt_schema_version": RECEIPT_SCHEMA_VERSION,
        "passed": passed,
        "scope": _scope(ctx),
        "candidate": ctx.candidate,
        "interpreter": interpreter,
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                     "platform": platform.platform()},
        "packages": ctx.packages,
        "package_probe": package_probe,
        "capabilities": ctx.capabilities,
        "steps": steps,
        "suite": ctx.suite_summary,
        "counts": {"steps": len(steps), "required": sum(step["required"] for step in steps),
                   "passed": sum(step["passed"] is True for step in steps),
                   "failed": sum(step["passed"] is False for step in steps)},
    }


def _write_receipt(output, receipt):
    data = (json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    descriptor, staged = tempfile.mkstemp(prefix=".platform_receipt.", suffix=".tmp", dir=output)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, output / RECEIPT_NAME)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise


def run_gate(root: Path, output: Path, *, suite: bool = True, archive: Path | None = None) -> dict:
    """Gate one source candidate, write ``output/platform_receipt.json`` atomically and return the receipt."""
    root = _source_root(root)
    if archive is not None:
        archive = Path(archive).resolve()
        if not archive.is_file():
            raise GateError(f"the archive is not a file: {archive}")
    output = _prepare_output(output, root)
    scratch = Path(tempfile.mkdtemp(prefix=_SCRATCH_PREFIX)).resolve()
    try:
        if _within(scratch, root) or " " not in str(scratch):
            raise GateError("the scratch directory must be outside the source and its path must contain a space")
        ledger = (root / LEDGER).read_bytes()
        candidate = {"kind": "checkout" if os.path.lexists(root / ".git") else "extracted-archive",
                     "inventory_sha256": hashlib.sha256(ledger).hexdigest(), "payloads": len(ledger.splitlines()),
                     "archive_sha256": None if archive is None else _sha256_file(archive)}
        # Children inherit the environment; bytecode stays off for grandchildren that are started without -B.
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        ctx = _Context(root=root, scratch=scratch, logs=output / "logs", archive=archive, suite=suite, env=env,
                       candidate=candidate)
        ctx.tree_before = _tree(root)
        ctx.capabilities = _capabilities(root, scratch)
        probe = _probe(scratch, env)
        ctx.packages = probe["packages"]
        interpreter = {"implementation": platform.python_implementation(), "version": platform.python_version(),
                       "executable_name": Path(sys.executable).name, "utf8_mode": probe["utf8_mode"],
                       "utf8_mode_isolated": probe["utf8_mode_isolated"]}
        for step in _PLAN:
            label = getattr(step, "__name__", "step").removeprefix("_step_").replace("_", "-")
            recorded = len(ctx.steps)
            try:
                step(ctx)
            except Exception as exc:  # A gate defect fails the receipt with its reason instead of losing it.
                ctx.record(f"{label}-error-{len(ctx.steps)}", required=True, status="failed",
                           reason=f"gate error: {type(exc).__name__}: {exc}")
            if len(ctx.steps) == recorded:
                ctx.record(f"{label}-{recorded}", required=True, status="failed", reason="the step recorded no result")
        prefixes = [(root, "<root>"), (scratch, "<scratch>"), (output, "<output>"),
                    (Path(sys.executable).parent, "<python>"), (sys.prefix, "<python>"), (sys.exec_prefix, "<python>"),
                    (sys.base_prefix, "<python>"), (tempfile.gettempdir(), "<tmp>")]
        try:
            prefixes.append((Path.home(), "<home>"))
        except RuntimeError:  # Neither HOME nor USERPROFILE names a home directory: there is no such prefix to hide.
            pass
        if archive is not None:
            prefixes.insert(0, (archive, archive.name))
        variants = []
        for prefix, label in prefixes:
            variants.append((str(prefix), label))
            try:
                variants.append((str(Path(prefix).resolve()), label))
            except OSError:
                pass
        # Match prefixes without regard to case wherever the filesystem ignores it: a child's working directory can
        # come back in the filesystem's own case, not the case the source was given in.
        redact = _Redactor(variants, case_insensitive=_windows() or ctx.capabilities["case_insensitive_fs"])
        receipt = redact.apply(_receipt(ctx, interpreter, probe["package_probe"]))
        _write_receipt(output, receipt)
        return receipt
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
