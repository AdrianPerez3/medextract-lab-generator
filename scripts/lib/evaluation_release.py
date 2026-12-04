"""Independently audit the reviewed source-release inventory and archive bytes."""

import ast
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from unicodedata import normalize
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as CompressionError

from .build_terminology import DIGESTS
from .dataset_output import file_sha256


_ROOT = Path(__file__).resolve().parents[2]
_BUILDER = "standalone_release/build_source_release.py"
_LEDGER = "SHA256SUMS"
_CATALOG = "scripts/lib/resources/loinc_2_82.json"
_POLICY = "scripts/lib/resources/simulation_policy.json"
_DECLARATIONS = {"SOURCE_FILES", "RELEASE_FILES", "DEMO_SHA256", "DATA_DIR", "PREFIX", "LICENSE_FILE", "LICENSE_SHA256"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_OBJECT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_GIT_TIMEOUT = 30
_WINDOWS = os.name == "nt"


def _safe_parts(name):
    parts = name.split("/")
    if any(part in ("", ".", "..") or not part.isprintable() or part != part.strip()
           or part.endswith(".") or any(char in part for char in '\\:<>"|?*') for part in parts):
        raise ValueError(f"Unsafe release path: {name!r}")
    return parts


def _portable_name(name):
    return normalize("NFC", name.casefold())


def _reviewed_contract():
    # Read only the reviewed builder's literal declarations. The supplied checkout and ZIP are
    # evidence inputs, and the audit never imports them or runs code from them. git runs only when
    # the source is the directory holding this audit's code and that directory has its own .git; it
    # never looks above it. There it follows that checkout's Git configuration, including filters
    # from this machine's configuration. For any other source no git command runs (see _git_identity).
    builder = (_ROOT / _BUILDER).read_bytes()
    parsed = ast.parse(builder, filename=_BUILDER)
    constants = {}
    for node in parsed.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in _DECLARATIONS):
            name = node.targets[0].id
            if name in constants:
                raise ValueError(f"Repeated reviewed release declaration: {name}")
            constants[name] = ast.literal_eval(node.value)
    if constants.keys() != _DECLARATIONS:
        raise ValueError("Reviewed source-builder allowlist declarations are incomplete")
    license_file = constants["LICENSE_FILE"]
    pins = {f"{constants['DATA_DIR']}/{name}": digest for name, digest in constants["DEMO_SHA256"].items()}
    pins[license_file] = constants["LICENSE_SHA256"]
    names = (*constants["SOURCE_FILES"], *constants["RELEASE_FILES"], "scripts/lib/test_release_demo.py",
             _CATALOG, _POLICY, *pins)
    for name in (*names, constants["PREFIX"]):
        _safe_parts(name)
    if len(set(map(_portable_name, names))) != len(names) or _LEDGER in names:
        raise ValueError("Duplicate or reserved path in reviewed release allowlist")
    return constants["PREFIX"], tuple(sorted(names)), pins, license_file, sha256(builder).hexdigest()


def _source_file(root, name):
    path = root.joinpath(*_safe_parts(name))
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.resolve(strict=True) != path:
            raise ValueError(f"Expected an ordinary release source file: {name}")
    except FileNotFoundError as exc:
        raise ValueError(f"Missing release source file: {name}") from exc
    return path


def _parse_ledger(data, location):
    digests = {}
    portable = set()
    for line in data.decode("utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not _SHA256.fullmatch(digest):
            raise ValueError(f"Invalid {location} checksum record")
        _safe_parts(name)
        identity = _portable_name(name)
        if identity == _portable_name(_LEDGER) or identity in portable:
            raise ValueError(f"Duplicate or reserved {location} checksum entry: {name}")
        portable.add(identity)
        digests[name] = digest
    return digests


def _inventory_matches(observed, expected, location):
    actual, allowlist = set(observed), set(expected)
    if actual != allowlist:
        raise ValueError(f"{location} differs from the reviewed allowlist "
                         f"(missing: {', '.join(sorted(allowlist - actual)) or 'none'}; "
                         f"unexpected: {', '.join(sorted(actual - allowlist)) or 'none'})")


class _GitUnavailable(Exception):
    pass


# Hardening for every query on the audit's own checkout, which still follows that checkout's Git
# configuration (the trust gate in _git_identity keeps every other source away from git):
# - no optional index refresh (so no post-index-change hook);
# - replace refs ignored, so `tree` is HEAD's own tree;
# - no lazy fetch, so a partial clone never contacts its promisor remote or runs core.sshCommand
#   (an option rather than GIT_NO_LAZY_FETCH, because git before 2.44 rejects the option with
#   status 129 and the receipt fails closed, where it would silently ignore the variable);
# - no file-system monitor hook or daemon.
_GIT_READ_ONLY = ("--no-optional-locks", "--no-replace-objects", "--no-lazy-fetch", "-c", "core.fsmonitor=false")
_OWN_FILTER = "The checkout configures its own content filter, which an audit does not run"
_FOREIGN = "Git metadata is read only from the checkout this audit runs from"
_NO_OWN_GIT = "The directory this audit runs from has no .git of its own, and git never looks above it"
_SEPARATOR = "The checkout's parent path holds the path-list separator, so git could look above it"
_MACHINE_SCOPES = ("system", "global")
# The repository whose scripts/lib holds this module: a seam that tests point at a fixture repository.
_OWN_CHECKOUT = _ROOT


def _run_git(command, **options):
    # The one place git runs: tests replace this seam, never subprocess.run, which the platform
    # module also uses on Windows.
    return subprocess.run(command, **options)


def _own_checkout(root):
    """Return the resolved source if it is exactly the directory holding this audit's code, else None."""
    try:
        root, own = Path(root).resolve(strict=True), Path(_OWN_CHECKOUT).resolve(strict=True)
        # samefile alone would match any two paths on a filesystem without inode numbers (st_ino 0),
        # and a differently cased spelling of the path counts as another directory.
        if (os.path.samefile(root, own) and os.stat(own).st_ino != 0
                and os.path.normcase(str(root)) == os.path.normcase(str(own))):
            return root
    # A symlink loop raises RuntimeError from resolve() before Python 3.13 (OSError later): not this checkout either.
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def _git_identity(root):
    """Name the source checkout's HEAD commit and tree, or say why not. This never fails the audit."""
    # Trust gate. Every git query opens files, paths and programs that a checkout's metadata names
    # (configuration and its includes, alternates, hooks, filters), so git runs only on the checkout
    # whose code is running this audit. Any other source runs no git command at all.
    root = _own_checkout(root)
    if root is None:
        return {"available": False, "reason": _FOREIGN}
    # Without a .git of its own, git would discover an enclosing repository above the directory.
    if not os.path.lexists(root / ".git"):
        return {"available": False, "reason": _NO_OWN_GIT}
    # The ceiling below is a path list, so a separator in the parent's path would break it.
    if os.pathsep in str(root.parent):
        return {"available": False, "reason": _SEPARATOR}
    executable = shutil.which("git")
    if executable is None:
        return {"available": False, "reason": "git is not on PATH"}
    if not os.path.isabs(executable):
        return {"available": False, "reason": "git on PATH is not an absolute path"}
    # A .cmd or .bat wrapper would pass the source path through cmd.exe.
    if _WINDOWS and not executable.lower().endswith(".exe"):
        return {"available": False, "reason": "git on PATH is not an .exe program"}
    # Only the source path selects the repository: an inherited GIT_DIR or GIT_WORK_TREE is dropped.
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    # Discovery stops at the checkout: even when its .git is not a repository, git never looks above it.
    environment["GIT_CEILING_DIRECTORIES"] = str(root.parent)

    def git(purpose, *arguments, accepted=(0,)):
        command = [executable, "-C", str(root), *_GIT_READ_ONLY, *arguments]
        try:
            completed = _run_git(command, stdin=subprocess.DEVNULL, capture_output=True,
                                 timeout=_GIT_TIMEOUT, env=environment)
        except subprocess.TimeoutExpired as exc:
            raise _GitUnavailable(f"{purpose}: git timed out after {_GIT_TIMEOUT} seconds") from exc
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise _GitUnavailable(f"{purpose}: git could not run ({type(exc).__name__})") from exc
        # git's own messages can name paths on this machine, so a receipt keeps only the exit status.
        if completed.returncode not in accepted:
            raise _GitUnavailable(f"{purpose}: git exited with status {completed.returncode}")
        # Object names must match exactly, and status output only needs to be empty, so replacing
        # undecodable bytes never turns a wrong answer into an accepted one.
        return completed.stdout.decode("utf-8", errors="replace")

    def object_name(purpose, revision):
        name = git(purpose, "rev-parse", "--verify", revision).strip()
        if not _GIT_OBJECT.fullmatch(name):
            raise _GitUnavailable(f"{purpose}: git printed something that is not an object name")
        return name

    try:
        location = git("Cannot read the source as a Git checkout",
                       "rev-parse", "--is-inside-work-tree", "--show-prefix").splitlines()
        if location[:1] != ["true"]:
            return {"available": False, "reason": "The source is not a Git work tree"}
        # A source extracted inside some other checkout must not take that checkout's identity.
        if location[1:] != [""]:
            return {"available": False, "reason": "The source is inside a Git work tree but is not its top level"}
        # Defence in depth: status runs content filters while it compares files. Only filters from
        # this machine's own system or global configuration are acceptable; any other scope (local,
        # worktree, command, or one git adds later) means status is never run. Status 1 means none.
        filters = git("Cannot read the checkout's filter configuration",
                      "config", "--show-scope", "--get-regexp", r"^filter\.", accepted=(0, 1))
        if any(line.split("\t", 1)[0] not in _MACHINE_SCOPES for line in filters.splitlines()):
            return {"available": False, "reason": _OWN_FILTER}
        commit = object_name("Cannot read HEAD", "HEAD")
        tree = object_name("Cannot read the HEAD tree", "HEAD^{tree}")
        # Submodules are separate checkouts with their own configuration, so status does not enter them.
        status = git("Cannot read the work-tree status",
                     "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    except _GitUnavailable as exc:
        return {"available": False, "reason": str(exc)}
    return {"commit": commit, "tree": tree, "clean": status == ""}


@dataclass(frozen=True)
class _SourceInventory:
    root: Path
    prefix: str
    ledger: bytes
    digests: dict
    sizes: dict
    receipt: dict


def _inspect_source(source):
    try:
        root = source.resolve(strict=True)
    except RuntimeError as exc:  # Python before 3.13 reports a symlink loop so; later ones raise OSError.
        raise ValueError("Cannot resolve the release source: it is a symlink loop") from exc
    prefix, names, pins, license_file, reviewed_builder_digest = _reviewed_contract()
    ledger = _source_file(root, _LEDGER).read_bytes()
    digests = _parse_ledger(ledger, "source ledger")
    _inventory_matches(digests, names, "Source checksum inventory")
    sizes = {}
    catalog = None
    for name in names:
        data = _source_file(root, name).read_bytes()
        if sha256(data).hexdigest() != digests[name]:
            raise ValueError(f"Source payload SHA-256 mismatch: {name}")
        if name in pins and digests[name] != pins[name]:
            raise ValueError(f"Source payload differs from its reviewed pin: {name}")
        if name == _CATALOG:
            catalog = json.loads(data)
        sizes[name] = len(data)
    if (not isinstance(catalog, dict) or catalog.get("version") != "2.82"
            or catalog.get("source_sha256") != DIGESTS):
        raise ValueError("Bundled catalog provenance differs from the reviewed LOINC 2.82 source pins")
    receipt = {
        "release_receipt_schema_version": 2,
        "mode": "inventory",
        "passed": True,
        "payloads": len(names),
        "source": {"inventory_sha256": sha256(ledger).hexdigest(), "builder_sha256": digests[_BUILDER],
                   "reviewed_builder_sha256": reviewed_builder_digest,
                   "allowlist_sha256": sha256(("\n".join(names) + "\n").encode("utf-8")).hexdigest(),
                   "git": _git_identity(root)},
        "licensed_catalog": {"version": catalog["version"], "recorded_source_sha256": catalog["source_sha256"],
                             "catalog_sha256": digests[_CATALOG], "notice_sha256": digests[license_file]},
        "runtime": {"implementation": platform.python_implementation(), "python_version": sys.version.split()[0],
                    "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                    "platform": sys.platform},
        # An audit is neither a sign-off nor a publication, so a receipt never records either itself.
        "signoffs": [],
        "publication": {"state": "unpublished", "evidence": None},
    }
    return _SourceInventory(root, prefix, ledger, digests, sizes, receipt)


def audit_inventory(source: Path) -> dict:
    """Check the source ledger's exact reviewed payload set and its local files."""
    return _inspect_source(source).receipt


def _inspect_archive(path, source):
    try:
        with path.open("rb") as stream:
            archive_sha256 = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with ZipFile(stream) as archive:
                members = {}
                portable = set()
                for item in archive.infolist():
                    prefix, *relative = _safe_parts(item.orig_filename)
                    if prefix != source.prefix or not relative:
                        raise ValueError(f"Unexpected ZIP root: {item.orig_filename}")
                    name = "/".join(relative)
                    identity = _portable_name(name)
                    if identity in portable:
                        raise ValueError(f"Duplicate ZIP member: {name}")
                    if (item.filename != item.orig_filename or item.flag_bits & 1 or item.is_dir()
                            or item.external_attr & 0x10 or item.create_system != 3
                            or stat.S_IFMT(item.external_attr >> 16) != stat.S_IFREG):
                        raise ValueError(f"ZIP member must be an unencrypted regular file: {name}")
                    if item.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                        raise ValueError(f"Unsupported compression in source ZIP: {name}")
                    portable.add(identity)
                    members[name] = item
                _inventory_matches(members, {*source.digests, _LEDGER}, "ZIP member inventory")
                if members[_LEDGER].file_size > 2 * len(source.ledger):
                    raise ValueError("ZIP checksum ledger exceeds the reviewed source inventory size")
                ledger = archive.read(members[_LEDGER])
                digests = _parse_ledger(ledger, "ZIP ledger")
                _inventory_matches(digests, source.digests, "ZIP checksum inventory")
                if digests != source.digests or ledger != source.ledger:
                    raise ValueError("ZIP checksum ledger differs from the exact source ledger")
                for name, expected in source.digests.items():
                    if members[name].file_size != source.sizes[name]:
                        raise ValueError(f"ZIP payload size differs from source: {name}")
                    with archive.open(members[name]) as member:
                        if file_digest(member, "sha256").hexdigest() != expected:
                            raise ValueError(f"ZIP payload SHA-256 mismatch: {name}")
    except (BadZipFile, CompressionError, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f"Invalid source ZIP: {exc}") from exc
    return {"sha256": archive_sha256, "inventory_sha256": sha256(ledger).hexdigest(),
            "prefix": source.prefix, "members": len(members)}


def _verify_unchanged(archive, archive_digest, source):
    if not archive.is_file() or file_sha256(archive) != archive_digest:
        raise ValueError("Source ZIP changed during the release audit")
    if _source_file(source.root, _LEDGER).read_bytes() != source.ledger:
        raise ValueError("Source checksum ledger changed during the release audit")
    for name, digest in source.digests.items():
        if file_sha256(_source_file(source.root, name)) != digest:
            raise ValueError(f"Source payload changed during the release audit: {name}")


def audit_release(archive: Path, source: Path, report: Path) -> dict:
    """Check a ZIP against a reviewed source and atomically write its audit receipt."""
    archive = archive.resolve(strict=True)
    if not archive.is_file():
        raise ValueError("Expected a regular source ZIP file")
    inventory = _inspect_source(source)
    destination = report.parent.resolve() / report.name
    protected = [archive, *(inventory.root / name for name in (*inventory.digests, _LEDGER))]
    if destination in protected or (destination.exists() and any(destination.samefile(path) for path in protected)):
        raise ValueError("Release audit receipt cannot replace an audited input")
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ValueError("Release audit receipt must be a new or ordinary file")

    archive_report = _inspect_archive(archive, inventory)
    receipt = {**inventory.receipt, "mode": "release", "archive": archive_report}
    data = (json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".release-audit-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        staged.write_bytes(data)
        _verify_unchanged(archive, archive_report["sha256"], inventory)
        os.replace(staged, destination)
    return receipt
