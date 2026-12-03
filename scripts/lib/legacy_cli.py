"""Read a script's argparse options without doing its work, and freeze the command lines published at a commit.

``parser_spec`` runs a script as ``__main__`` with :mod:`runpy` while the ``ArgumentParser`` parse methods are
replaced by a stub that captures the parser and raises a private sentinel. The script stops at its first parse call,
so it reads no arguments and does none of its work. It returns ``{key: {"dest", "default", "required", "choices",
"nargs", "action", "type", "const", "exclusive_group"}}``:

- an optional argument is keyed by each of its option strings (``--european`` and ``--no-european`` share one entry);
- a positional argument by ``positional <n>``, counting from 1 in the order the parser takes them;
- the options of a subcommand by ``<command> <key>``.

Values (defaults, consts and each choice) are encoded portably and deterministically:

- JSON scalars stay as they are (finite floats only); lists and tuples become lists encoded element by element, and
  sets become lists sorted by their JSON text;
- a path becomes ``{"path": ...}`` when relative and ``{"root_path": ...}`` (relative POSIX) when absolute inside the
  script's release root, so ``<root>/src/data`` compares equal across checkouts and platforms; an absolute path
  outside the release root is a machine path and raises ``ValueError``;
- a callable becomes ``{"callable": "<module>.<qualname>"}`` and anything else ``{"repr": ...}``.

``action`` is the name argparse registers the action class under (``store``, ``store_true``, ``append``, ``count``,
``version``, ``parsers``...), else its class name (``BooleanOptionalAction``) or ``<module>.<qualname>``. ``type`` is
``None``, a builtin's name (``int``) or ``<module>.<qualname>`` (``pathlib.Path``). ``exclusive_group`` is ``None`` or
``{"members": [keys of every member], "required": bool}``.

The script runs in this process from an empty temporary directory, with its own directory first on ``sys.path`` like
``python <script>``; argparse, ``sys.argv``, ``sys.path`` and the working directory are restored afterwards. A script
with no ``ArgumentParser(...)`` call is never run. Imports stay in ``sys.modules``, so a process should read the scripts
of one source tree only. The fixture is made by::

    python -B scripts/lib/legacy_cli.py --commit cedb3969 --output scripts/lib/fixtures/legacy_cli_cedb3969.json

which extracts ``git archive <commit>`` into a temporary directory and records every entry point of that tree, by the
platform gate's rule applied to the tree's own ledger. Standard library only.
"""

import argparse
import ast
import io
import json
import math
import os
from pathlib import Path, PurePath
import platform
import re
import runpy
import subprocess
import sys
import tarfile
import tempfile

if __package__:
    from .platform_gate import shipped_entry_points
else:  # python scripts/lib/legacy_cli.py
    from platform_gate import shipped_entry_points


FIXTURE_SCHEMA_VERSION = 3
LEDGER = "SHA256SUMS"
_PARSE_METHODS = ("parse_args", "parse_known_args", "parse_intermixed_args", "parse_known_intermixed_args")
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_FIELDS = ("dest", "default", "required", "nargs", "action", "type", "const")


class NoParserError(LookupError):
    """The script never asked argparse to parse its command line."""


class ParserCaptureError(RuntimeError):
    """The script caught the capture sentinel and kept running."""


class _Captured(BaseException):
    """Raised by the stubbed parse methods. A ``BaseException``, so a script's ``except Exception`` cannot hide it."""

    def __init__(self, parser):
        super().__init__()
        self.parser = parser


def fixture_path(commit: str) -> str:
    """The fixture's repository-relative path."""
    return f"scripts/lib/fixtures/legacy_cli_{commit}.json"


def generator_command(commit: str) -> str:
    """The command, run from the repository root, that writes the fixture for ``commit`` to its place."""
    return f"python -B scripts/lib/legacy_cli.py --commit {commit} --output {fixture_path(commit)}"


def _release_root(script):
    for directory in script.parents:
        if (directory / LEDGER).is_file():
            return directory
    return script.parent


def _builds_parser(source, name):
    try:
        tree = ast.parse(source, filename=name)
    except SyntaxError:
        return True  # Running it reports the syntax error.
    return any(isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id == "ArgumentParser")
        or (isinstance(node.func, ast.Attribute) and node.func.attr == "ArgumentParser")) for node in ast.walk(tree))


def capture_parser(script: Path) -> argparse.ArgumentParser:
    """Run ``script`` up to its first parse call and return that parser.

    Raises ``NoParserError`` when the script has no ``ArgumentParser(...)`` call (it is then not run) or ends without
    parsing, and ``ParserCaptureError`` when it catches the sentinel and keeps running.
    """
    script = Path(script).absolute()
    if not _builds_parser(script.read_bytes(), script.name):
        raise NoParserError(f"{script.name} never calls ArgumentParser(...)")  # Not run: it may work without arguments.
    originals = {name: argparse.ArgumentParser.__dict__[name] for name in _PARSE_METHODS}
    saved_argv, saved_path, saved_cwd = sys.argv, list(sys.path), os.getcwd()
    captured = []

    def stop(self, *args, **kwargs):
        captured.append(self)
        raise _Captured(self)

    with tempfile.TemporaryDirectory(prefix="legacy cli run ", ignore_cleanup_errors=True) as empty:
        try:
            for name in _PARSE_METHODS:
                setattr(argparse.ArgumentParser, name, stop)
            sys.argv = [str(script)]
            sys.path.insert(0, str(script.parent))
            os.chdir(empty)
            runpy.run_path(str(script), run_name="__main__")
        except _Captured as exc:
            if len(captured) == 1:
                return exc.parser
        except SystemExit as exc:
            if not captured:
                raise NoParserError(f"{script.name} exited ({exc.code!r}) before parsing its arguments") from None
        except Exception:
            if not captured:
                raise
        finally:
            for name, method in originals.items():
                setattr(argparse.ArgumentParser, name, method)
            sys.argv = saved_argv
            sys.path[:] = saved_path
            os.chdir(saved_cwd)
    if captured:
        raise ParserCaptureError(f"{script.name}: sentinel swallowed; the script kept running after its parse call")
    raise NoParserError(f"{script.name} finished without parsing its arguments")


def _is_scalar(value):
    return value is None or isinstance(value, (bool, int, str)) or (isinstance(value, float) and math.isfinite(value))


def _path_value(value, root):
    if not value.is_absolute():
        return {"path": value.as_posix()}
    for base in (root, root.resolve()):
        for candidate in (Path(value), Path(value).resolve()):
            try:
                return {"root_path": candidate.relative_to(base).as_posix()}
            except ValueError:
                pass
    raise ValueError("absolute default path outside the release root")


def _callable_name(value):
    module = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", type(value).__qualname__)
    return qualname if module == "builtins" else f"{module}.{qualname}"


def _json_value(value, root):
    if _is_scalar(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item, root) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_value(item, root) for item in value), key=_encoded)
    if isinstance(value, PurePath):
        return _path_value(value, root)
    if callable(value):
        qualname = getattr(value, "__qualname__", type(value).__qualname__)
        return {"callable": f"{getattr(value, '__module__', None)}.{qualname}"}
    return {"repr": _ADDRESS.sub("", repr(value))}


def _action_kind(parser, action):
    names = {kind: name for name, kind in parser._registries.get("action", {}).items() if name is not None}
    kind = type(action)
    if kind in names:
        return names[kind]
    return kind.__name__ if kind.__module__ == "argparse" else f"{kind.__module__}.{kind.__qualname__}"


def _action_spec(parser, action, root, group):
    choices = action.choices
    if isinstance(choices, dict):  # subcommands: their names, in order
        choices = list(choices)
    return {"dest": action.dest, "default": _json_value(action.default, root), "required": bool(action.required),
            "choices": None if choices is None else _json_value(choices, root), "nargs": action.nargs,
            "action": _action_kind(parser, action), "type": None if action.type is None else _callable_name(action.type),
            "const": _json_value(action.const, root), "exclusive_group": group}


def _actions_spec(parser, root, prefix=""):
    keys, position = {}, 0
    for action in parser._actions:
        if action.option_strings:
            keys[action] = [prefix + option for option in action.option_strings]
        else:
            position += 1
            keys[action] = [f"{prefix}positional {position}"]
    groups = {}
    for group in parser._mutually_exclusive_groups:
        members = sorted(key for action in group._group_actions for key in keys[action])
        for action in group._group_actions:
            groups[action] = {"members": members, "required": bool(group.required)}
    spec = {}
    for action in parser._actions:
        try:
            entry = _action_spec(parser, action, root, groups.get(action))
        except ValueError as exc:
            raise ValueError(f"{keys[action][0]}: {exc}") from None
        spec.update((key, dict(entry)) for key in keys[action])
        if isinstance(action, argparse._SubParsersAction):
            for command, subparser in action.choices.items():
                spec.update(_actions_spec(subparser, root, f"{prefix}{command} "))
    return spec


def parser_spec(script: Path, *, root: Path | None = None) -> dict:
    """Return the script's options as JSON-safe ``{key: {"dest", "default", "required", "choices", "nargs", "action",
    "type", "const", "exclusive_group"}}``.

    ``root`` defaults to the nearest directory above the script that holds the release ledger, else its directory.
    Raises ``NoParserError`` when the script never parses a command line, ``ParserCaptureError`` when it swallows the
    capture sentinel, and ``ValueError`` for an absolute path outside the release root.
    """
    script = Path(script).absolute()
    root = Path(root).absolute() if root is not None else _release_root(script)
    return _actions_spec(capture_parser(script), root)


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _group_differences(key, old, new, legacy):
    before, after = old["exclusive_group"], new["exclusive_group"]
    if before is not None:
        if after is None:
            return [f"{key}: exclusive group removed"]
        problems = []
        if after["required"] != before["required"]:
            problems.append(f"{key}: exclusive group required {_encoded(after['required'])}, "
                            f"was {_encoded(before['required'])}")
        dropped = [member for member in before["members"] if member not in after["members"]]
        if dropped:
            problems.append(f"{key}: exclusive group dropped {', '.join(dropped)}")
        return problems
    if after is None:
        return []
    if after["required"]:
        return [f"{key}: joined a required exclusive group"]
    # A new group of this option and new options keeps every published command valid; one with another legacy option
    # (other than this option's own strings, which share its dest) does not.
    others = [member for member in after["members"]
              if member in legacy and legacy[member]["dest"] != old["dest"]]
    return [f"{key}: joined an exclusive group with {', '.join(others)}"] if others else []


def legacy_differences(legacy: dict, candidate: dict, *, deferred: dict | None = None) -> list[str]:
    """List how ``candidate`` breaks ``legacy``.

    A break is a missing option; a different dest, default, required flag, nargs, action, type or const, compared by
    JSON text so ``0`` differs from ``false`` and ``1000`` from ``1000.0``; choices that are not a superset
    (unrestricted ``None`` accepts anything, and restricting it is a break); or a changed exclusive group: one removed,
    its required flag changed, a member dropped, or a legacy option newly grouped with another legacy option or into
    a required group. ``deferred`` maps an option to its published default: that option may instead default to
    ``None`` (the published value is filled in after parsing), and nothing else about it may change.
    """
    deferred = deferred or {}
    problems = [f"{key}: deferred default for an option that was not published" for key in sorted(deferred)
                if key not in legacy]
    for key, old in sorted(legacy.items()):
        new = candidate.get(key)
        if new is None:
            problems.append(f"{key}: missing")
            continue
        if key in deferred and _encoded(deferred[key]) != _encoded(old["default"]):
            problems.append(f"{key}: deferred default {_encoded(deferred[key])}, "
                            f"but {_encoded(old['default'])} was published")
        for field in _FIELDS:
            accepted = field == "default" and key in deferred and new[field] is None
            if _encoded(new[field]) != _encoded(old[field]) and not accepted:
                problems.append(f"{key}: {field} {_encoded(new[field])}, was {_encoded(old[field])}")
        if old["choices"] is None:
            if new["choices"] is not None:
                problems.append(f"{key}: choices {_encoded(new['choices'])}, was unrestricted")
        elif new["choices"] is not None:
            kept = {_encoded(choice) for choice in new["choices"]}
            dropped = [_encoded(choice) for choice in old["choices"] if _encoded(choice) not in kept]
            if dropped:
                problems.append(f"{key}: choices dropped {', '.join(dropped)}")
        problems.extend(_group_differences(key, old, new, legacy))
    return problems


def build_fixture(source: Path, *, commit: str, commit_sha: str) -> dict:
    """Record the parser of every entry point in the source tree, by the gate's rule applied to its own ledger."""
    source = Path(source).absolute()
    specs, without = {}, []
    for name in shipped_entry_points(source):
        try:
            specs[name] = parser_spec(source / name, root=source)
        except NoParserError:
            without.append(name)
    return {"fixture_schema_version": FIXTURE_SCHEMA_VERSION, "commit": commit, "commit_sha": commit_sha,
            "generator": generator_command(commit), "python": platform.python_version(), "scripts": specs,
            "scripts_without_parser": without}


def _git(repository, *args):
    return subprocess.run(["git", "-C", str(repository), *args], check=True, capture_output=True).stdout


def main(argv=None):
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Freeze the argparse options published at one commit.")
    parser.add_argument("--commit", required=True, help="Published commit, as it is named in the fixture")
    parser.add_argument("--output", type=Path,
                        help="Fixture JSON to write (default: its place in the repository, as the header records)")
    parser.add_argument("--repository", type=Path, default=repository,
                        help="Git checkout holding the commit (default: this one)")
    args = parser.parse_args(argv)
    try:
        sha = _git(args.repository, "rev-parse", "--verify", f"{args.commit}^{{commit}}").decode("ascii").strip()
        archive = _git(args.repository, "archive", "--format=tar", sha)
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"cannot archive {args.commit}: {exc}")
    with tempfile.TemporaryDirectory(prefix="legacy cli ") as directory:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(directory, filter="data")
        fixture = build_fixture(Path(directory), commit=args.commit, commit_sha=sha)
    output = args.output if args.output is not None else args.repository / fixture_path(args.commit)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(fixture, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    counts = ", ".join(f"{name} {len(spec)}" for name, spec in fixture["scripts"].items())
    print(f"{len(fixture['scripts'])} scripts at {sha[:12]}: {counts}")
    return 0


if __name__ == "__main__":
    # Run as a file, this directory leads sys.path; the published scripts must import only their own tree.
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != Path(__file__).resolve().parent]
    sys.exit(main())
