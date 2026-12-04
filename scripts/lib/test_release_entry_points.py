"""The plan's named entry-point tests: the published command lines still answer, and v3 routes need an opt-in.

"Legacy" means the entry points and options published at commit cedb3969 (Day 19 DESIGN, decision 7). The fixture
``fixtures/legacy_cli_cedb3969.json`` records the argparse options of every entry point published there; its header
holds the command that regenerates it.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.lib import platform_gate
from scripts.lib.legacy_cli import NoParserError, ParserCaptureError, generator_command, legacy_differences, \
    parser_spec


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "legacy_cli_cedb3969.json"
LAB_ROWS = "examples/lab-row-scoring"
FROZEN_BASELINES = ("row-association-example-v1", "paired-photocopy-v1")
GENERATOR = "generate_complete_synthetic.py"
PACKAGER = "scripts/package_training_data.py"
# The entry points of cedb3969: its ledger's top-level scripts with a __main__ guard, the gate's rule.
PUBLISHED = [GENERATOR, "scripts/analyze_synthetic_dataset.py", "scripts/extract_ocr_rows.py",
             "scripts/generate_paired_ocr_challenge.py", "scripts/make_paired_views.py", PACKAGER,
             "scripts/score_ocr_benchmark.py", "scripts/score_paired_ocr.py", "scripts/score_row_associations.py",
             "scripts/validate_synthetic_dataset.py", "standalone_release/build_source_release.py"]
# Deferred defaults (coordinator ruling, Day 19 Task 5 fix round 0). Since 67f57a8 these legacy options default to
# None, so the v3 routes can tell an explicit legacy flag from an omitted one, and the published value is filled in
# after parsing. The legacy contract is the effective behaviour: each entry maps (script, option) to its published
# default and the arguments that pass that default explicitly, and _deferred_default_problems checks that the
# script's published v2 route (DEFERRED_ROUTES) gives the same bytes with and without them. Exactly these five option
# strings (four options) may differ; any other default change still fails.
DEFERRED_DEFAULTS = {
    (GENERATOR, "--european"): (True, ("--european",)),
    (GENERATOR, "--no-european"): (True, ("--european",)),
    (GENERATOR, "--name-style"): ("routine-es", ("--name-style", "routine-es")),
    (PACKAGER, "--split"): ("80,10,10", ("--split", "80,10,10")),
    (PACKAGER, "--seed"): (42, ("--seed", "42")),
}
RULED_DEFERRED = [(GENERATOR, "--european"), (GENERATOR, "--name-style"), (GENERATOR, "--no-european"),
                  (PACKAGER, "--seed"), (PACKAGER, "--split")]
# The common arguments of each comparison run, in run order; the packager packages the generator's run without the
# deferred options ({dataset}).
DEFERRED_ROUTES = {
    GENERATOR: ("--count", "4", "--workers", "1", "--seed", "42", "--dpi", "100"),
    PACKAGER: ("--dataset", "{dataset}"),
}
# Wall-clock fields, the only ones masked when two generator runs are compared.
_TIMING_FIELDS = {"metadata.json": ("generated_at",), "coverage_report.json": ("elapsed_seconds", "reports_per_second")}


def _run(*args, cwd=ROOT, flags=("-B",)):
    return subprocess.run([sys.executable, *flags, *map(str, args)], cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


def _tail(text, lines=5):
    return " | ".join(text.strip().splitlines()[-lines:])


def _parallel(function, items):
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(function, items))


def _fixture_problems(fixture):
    problems = []
    if sorted(fixture["scripts"]) != sorted(PUBLISHED):
        problems.append(f"fixture scripts {sorted(fixture['scripts'])}, expected {sorted(PUBLISHED)}")
    problems += [f"{script}: fixture spec has no --help" for script, spec in sorted(fixture["scripts"].items())
                 if "--help" not in spec]
    if fixture["scripts_without_parser"] != []:
        problems.append(f"fixture scripts without a parser: {fixture['scripts_without_parser']}")
    if fixture["generator"] != generator_command("cedb3969"):
        problems.append(f"fixture generator command {fixture['generator']!r}")
    return problems


def _help_problems(published):
    names = platform_gate.shipped_entry_points(ROOT)
    problems = [f"{name}: listed in SHA256SUMS but missing" for name in names if not (ROOT / name).is_file()]
    problems += [f"{name}: published at cedb3969 but no longer an entry point" for name in published
                 if name not in names]
    library = platform_gate.library_modules(ROOT)
    if library != ["scripts/replay_evaluation_baselines.py"]:
        problems.append(f"library modules {library}, expected only scripts/replay_evaluation_baselines.py")
    present = [name for name in names if (ROOT / name).is_file()]
    for name, result in _parallel(lambda name: (name, _run(name, "--help")), present):
        if result.returncode != 0 or "Traceback" in result.stderr or not result.stdout.startswith("usage:"):
            problems.append(f"{name} --help: exit {result.returncode}, stdout {result.stdout[:40]!r}: "
                            f"{_tail(result.stderr)}")
    return problems


def _legacy_option_problems(fixture):
    problems = []
    for script, legacy in sorted(fixture["scripts"].items()):
        if not (ROOT / script).is_file():
            problems.append(f"{script}: published at cedb3969 but missing")
            continue
        deferred = {option: old for (name, option), (old, _) in DEFERRED_DEFAULTS.items() if name == script}
        try:
            lines = legacy_differences(legacy, parser_spec(ROOT / script), deferred=deferred)
        except Exception as exc:  # one broken script must not hide the others
            lines = [f"cannot be read: {type(exc).__name__}: {exc}"]
        problems.extend(f"{script} {line}" for line in lines)
    return problems


def _deferred_table_problems(fixture, deferred, routes):
    """Every deferred option names a published script, which has a comparison route that leaves the option out."""
    problems = []
    for (script, option), (_, explicit) in sorted(deferred.items()):
        if script not in fixture["scripts"]:
            problems.append(f"{script} {option}: deferred default for a script that was not published")
        if script not in routes:
            problems.append(f"{script} {option}: deferred default without a comparison route")
        elif set(explicit) & {arg for arg in routes[script] if arg.startswith("-")}:
            problems.append(f"{script} {option}: the comparison route already passes {' '.join(explicit)}")
    return problems


def _tree(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            name, data = path.relative_to(root).as_posix(), path.read_bytes()
            if name in _TIMING_FIELDS:
                record = json.loads(data)
                for field in _TIMING_FIELDS[name]:
                    record.pop(field, None)
                data = json.dumps(record, sort_keys=True).encode()
            files[name] = data
    return files


def _same_tree_problems(label, reference, other):
    first, second = _tree(reference), _tree(other)
    differing = sorted(name for name in first.keys() | second.keys() if first.get(name) != second.get(name))
    return [f"{label}: differs from the run without it in {differing[:5]}"] if differing else []


def _variant_problems(script, common, tmp_path):
    """Run ``script`` without its deferred options, then once per old default passed explicitly, and compare.

    Returns the output of the run without them and the problems found.
    """
    variants = [()] + sorted({explicit for (name, _), (_, explicit) in DEFERRED_DEFAULTS.items() if name == script})
    outputs = [tmp_path / f"{Path(script).stem} {index}" for index in range(len(variants))]
    results = _parallel(lambda item: _run(ROOT / script, *common, *item[0], "--output", item[1], cwd=tmp_path),
                        list(zip(variants, outputs)))
    failed = [f"{script} {' '.join(variant)}: exit {result.returncode}: {_tail(result.stderr)}"
              for variant, result in zip(variants, results) if result.returncode != 0]
    if failed:
        return outputs[0], failed
    return outputs[0], [problem for explicit, output in zip(variants[1:], outputs[1:])
                        for problem in _same_tree_problems(f"{script} {' '.join(explicit)}", outputs[0], output)]


def _deferred_default_problems(tmp_path):
    """The published v2 routes give the same bytes without each deferred option as with its old default."""
    problems, dataset = [], None
    for script, common in DEFERRED_ROUTES.items():
        if dataset is None and any("{dataset}" in arg for arg in common):
            problems.append(f"{script}: no dataset to package from an earlier route")
            continue
        reference, found = _variant_problems(script, [arg.format(dataset=dataset) for arg in common], tmp_path)
        problems += found
        if script == GENERATOR and reference.is_dir():
            dataset = reference
    return problems


def _frozen_output_problems(tmp_path):
    problems = []
    output = tmp_path / "lab-row replay"
    replay = _run("scripts/run_ocr_evaluation.py", "replay", "--manifest", f"{LAB_ROWS}/manifest.jsonl",
                  "--predictions", f"{LAB_ROWS}/predictions.jsonl", "--protocol", f"{LAB_ROWS}/protocol.json",
                  "--output", output, flags=("-B", "-E", "-S"))
    if replay.returncode != 0:
        problems.append(f"lab-row replay: exit {replay.returncode}: {_tail(replay.stderr)}")
    elif (output / "score.json").read_bytes() != (ROOT / LAB_ROWS / "score.json").read_bytes():
        problems.append(f"lab-row replay: score.json differs from {LAB_ROWS}/score.json")
    for baseline in FROZEN_BASELINES:
        result = _run("scripts/audit_evaluation_artifacts.py", "replay", "--baselines",
                      "docs/benchmarks/baselines-v1.json", "--baseline", baseline, flags=("-B", "-E", "-S"))
        try:
            receipt = json.loads(result.stdout)
        except ValueError:
            receipt = {}
        if result.returncode != 0 or receipt.get("passed") is not True or receipt.get("baseline_id") != baseline:
            problems.append(f"{baseline} replay: exit {result.returncode}, passed {receipt.get('passed')!r}: "
                            f"{_tail(result.stderr)}")
    return problems


def _part(name, function, *args):
    try:
        return function(*args)
    except Exception as exc:  # every part always runs, so one failure report lists every difference
        return [f"{name} crashed: {type(exc).__name__}: {exc}"]


def test_legacy_cli_help_defaults_and_frozen_outputs_match(tmp_path):
    fixture = json.loads(FIXTURE.read_bytes())
    assert fixture["commit"] == "cedb3969" and fixture["fixture_schema_version"] == 3
    assert sorted(DEFERRED_DEFAULTS) == RULED_DEFERRED
    problems = (_fixture_problems(fixture) + _part("help", _help_problems, fixture["scripts"])
                + _part("options", _legacy_option_problems, fixture)
                + _deferred_table_problems(fixture, DEFERRED_DEFAULTS, DEFERRED_ROUTES)
                + _part("deferred defaults", _deferred_default_problems, tmp_path)
                + _part("frozen outputs", _frozen_output_problems, tmp_path))
    assert not problems, "\n".join(problems)


def test_the_deferred_default_table_is_checked():
    fixture = json.loads(FIXTURE.read_bytes())
    assert _deferred_table_problems(fixture, DEFERRED_DEFAULTS, DEFERRED_ROUTES) == []
    unpublished = {**DEFERRED_DEFAULTS, ("scripts/new_tool.py", "--mode"): ("a", ("--mode", "a"))}
    assert _deferred_table_problems(fixture, unpublished, {**DEFERRED_ROUTES, "scripts/new_tool.py": ()}) == [
        "scripts/new_tool.py --mode: deferred default for a script that was not published"]
    assert _deferred_table_problems(fixture, DEFERRED_DEFAULTS, {GENERATOR: DEFERRED_ROUTES[GENERATOR]}) == [
        f"{PACKAGER} --seed: deferred default without a comparison route",
        f"{PACKAGER} --split: deferred default without a comparison route"]
    routes = {**DEFERRED_ROUTES, PACKAGER: ("--dataset", "{dataset}", "--seed", "42")}
    assert _deferred_table_problems(fixture, DEFERRED_DEFAULTS, routes) == [
        f"{PACKAGER} --seed: the comparison route already passes --seed 42"]


def test_the_legacy_comparison_fails_on_a_changed_default_or_narrowed_choices(tmp_path):
    # A temporary copy of a published, frozen script stands in for the candidate.
    script = "scripts/score_row_associations.py"
    legacy = json.loads(FIXTURE.read_bytes())["scripts"][script]
    original = (ROOT / script).read_text("utf-8")
    choices = 'choices=("pdf-points", "image-pixels"),'
    assert original.count(choices) == 1
    copy = tmp_path / "scripts" / "score_row_associations.py"
    copy.parent.mkdir()
    copy.write_text(original, "utf-8")
    assert legacy_differences(legacy, parser_spec(copy)) == []
    # The deferred-default error paths: a published value that differs from the allowlist, an unpublished option.
    assert legacy_differences(legacy, parser_spec(copy), deferred={"--space": "pdf-points", "--nope": 1}) == [
        "--nope: deferred default for an option that was not published",
        '--space: deferred default "pdf-points", but null was published']
    copy.write_text(original.replace(choices, choices + ' default="pdf-points",'), "utf-8")
    assert legacy_differences(legacy, parser_spec(copy)) == ['--space: default "pdf-points", was null']
    # A deferred default is accepted only for an allowlisted option and its published value.
    assert legacy_differences(legacy, parser_spec(copy), deferred={"--space": None}) == [
        '--space: default "pdf-points", was null']
    copy.write_text(original.replace(choices, 'choices=("pdf-points",),'), "utf-8")
    assert legacy_differences(legacy, parser_spec(copy)) == ['--space: choices dropped "image-pixels"']
    copy.write_text(original.replace('"--ground-truth", type=Path, required=True', '"--truth", type=Path'), "utf-8")
    assert legacy_differences(legacy, parser_spec(copy)) == ["--ground-truth: missing"]


TOOL = """import argparse

parser = argparse.ArgumentParser()
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--image")
source.add_argument("--tsv")
parser.add_argument("--page", type=int, default=1)
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--tag", nargs="+")
parser.parse_args()
"""


@pytest.mark.parametrize(("old", "new", "expected"), [
    ('source.add_argument("--tsv")', 'source.add_argument("--tsv")\nsource.add_argument("--tsv-dir")', []),
    ("(required=True)", "(required=False)", ["--image: exclusive group required false, was true",
                                             "--tsv: exclusive group required false, was true"]),
    ("source = parser.add_mutually_exclusive_group(required=True)", "source = parser",
     ["--image: exclusive group removed", "--tsv: exclusive group removed"]),
    ('"--verbose", action="store_true"', '"--verbose", action="store_const", const=True, default=False',
     ['--verbose: action "store_const", was "store_true"']),
    ('nargs="+"', 'nargs="*"', ['--tag: nargs "*", was "+"']),
    ('parser.add_argument("--page", type=int, default=1)\nparser.add_argument("--verbose", action="store_true")',
     'late = parser.add_mutually_exclusive_group()\nlate.add_argument("--page", type=int, default=1)\n'
     'late.add_argument("--verbose", action="store_true")',
     ["--page: joined an exclusive group with --verbose", "--verbose: joined an exclusive group with --page"]),
    ('parser.add_argument("--page", type=int, default=1)',
     'late = parser.add_mutually_exclusive_group(required=True)\nlate.add_argument("--page", type=int, default=1)',
     ["--page: joined a required exclusive group"]),
    ("default=1)", "default=1.0)", ["--page: default 1.0, was 1"]),
    ('"--verbose", action="store_true"', '"--verbose", action="store_true", default=0',
     ["--verbose: default 0, was false"]),
    ("type=int", "type=float", ['--page: type "float", was "int"']),
    ('"--verbose", action="store_true"', '"--verbose", action="store_const", const=1, default=False',
     ['--verbose: action "store_const", was "store_true"', "--verbose: const 1, was true"]),
], ids=["group gains a new member", "group no longer required", "group removed", "action changed", "nargs changed",
        "legacy options joined a group", "joined a required group", "int default became float",
        "false default became 0", "type changed", "const changed"])
def test_the_legacy_comparison_checks_actions_nargs_and_exclusive_groups(tmp_path, old, new, expected):
    script = tmp_path / "tool.py"
    script.write_text(TOOL, "utf-8")
    legacy = parser_spec(script)
    assert legacy["--image"]["exclusive_group"] == {"members": ["--image", "--tsv"], "required": True}
    assert (legacy["--verbose"]["action"], legacy["--verbose"]["nargs"], legacy["--tag"]["nargs"]) == (
        "store_true", 0, "+")
    assert (legacy["--page"]["type"], legacy["--verbose"]["const"]) == ("int", True)
    assert TOOL.count(old) == 1
    script.write_text(TOOL.replace(old, new), "utf-8")
    assert legacy_differences(legacy, parser_spec(script)) == expected


def _state():
    return ({name: argparse.ArgumentParser.__dict__[name] for name in ("parse_args", "parse_known_args")},
            list(sys.argv), list(sys.path), os.getcwd())


@pytest.mark.parametrize(("body", "error"), [
    ("import argparse\nargparse.ArgumentParser()\nraise RuntimeError('boom')\n", RuntimeError),
    ("import argparse, sys\nargparse.ArgumentParser()\nsys.exit(3)\n", NoParserError),
    ("import argparse, os\nos.chdir({elsewhere!r})\nargparse.ArgumentParser().parse_args()\n", None),
    ("import argparse\nargs, rest = argparse.ArgumentParser().parse_known_args()\n", None),
    ("import argparse\nparser = argparse.ArgumentParser()\ntry:\n    parser.parse_args()\nexcept:\n    pass\n"
     "open('RAN', 'w').close()\n", ParserCaptureError),
    ("# not argparse-based, see the argparse docs\nopen('RAN', 'w').close()\n", NoParserError),
    ("import argparse\nclass P(argparse.ArgumentParser):\n    def parse_args(self, args=None, namespace=None):\n"
     "        return argparse.Namespace()\nP().parse_args()\nopen('RAN', 'w').close()\n", NoParserError),
], ids=["raises", "exits", "changes directory", "parse_known_args", "sentinel swallowed", "argparse only in a comment",
        "subclass never parses"])
def test_parser_spec_restores_state_and_never_runs_past_the_parse(tmp_path, monkeypatch, body, error):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    script = tmp_path / "tool.py"
    script.write_text(body.format(elsewhere=str(elsewhere)), "utf-8")
    monkeypatch.chdir(tmp_path)
    before = _state()
    if error is None:
        assert parser_spec(script)["--help"]["action"] == "help"
    else:
        with pytest.raises(error) as raised:
            parser_spec(script)
        assert error is not ParserCaptureError or "sentinel swallowed" in str(raised.value)
    assert _state() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["elsewhere", "tool.py"]  # its writes went elsewhere
    assert list(elsewhere.iterdir()) == []


def test_parser_spec_encodes_values_portably(tmp_path):
    script = tmp_path / "tool.py"
    script.write_text("""import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--pair", default=(1, Path("a/b")))
parser.add_argument("--kinds", default=frozenset({"b", "a", "c"}), choices={"c", "a", "b"})
parser.add_argument("--outside", type=Path, default=Path({outside!r}))
parser.parse_args()
""".replace("{outside!r}", repr(str(tmp_path.parent.resolve() / "elsewhere"))), "utf-8")
    with pytest.raises(ValueError, match="--outside: absolute default path outside the release root"):
        parser_spec(script, root=tmp_path)
    script.write_text(script.read_text("utf-8").replace('parser.add_argument("--outside"', "# "), "utf-8")
    spec = parser_spec(script, root=tmp_path)
    assert spec["--pair"]["default"] == [1, {"path": "a/b"}]
    assert spec["--kinds"]["default"] == spec["--kinds"]["choices"] == ["a", "b", "c"]


def test_parser_spec_reads_the_parser_without_running_the_script(tmp_path):
    marker = tmp_path / "ran"
    script = tmp_path / "tool.py"
    script.write_text(f"""import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=Path("out/run"))
    parser.add_argument("--mode", choices=("a", "b"), default="a")
    parser.add_argument("--rate", type=float, default=float("inf"))
    parser.add_argument("--hook", default=print)
    parser.add_argument("--european", action=argparse.BooleanOptionalAction, default=True)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check").add_argument("--strict", action="store_true", required=True)
    try:
        parser.parse_args()
    except Exception:
        pass
    Path({str(marker)!r}).write_text("ran")


if __name__ == "__main__":
    main()
""", "utf-8")
    import argparse

    before = (argparse.ArgumentParser.parse_args, list(sys.argv), list(sys.path))
    spec = parser_spec(script, root=tmp_path)
    assert (argparse.ArgumentParser.parse_args, sys.argv, sys.path) == before and not marker.exists()
    plain = {"default": None, "required": False, "choices": None, "nargs": None, "action": "store", "type": None,
             "const": None, "exclusive_group": None}
    assert spec["positional 1"] == {**plain, "dest": "source", "required": True, "type": "pathlib.Path"}
    assert spec["--data-dir"] == {**plain, "dest": "data_dir", "default": {"root_path": "data"},
                                  "type": "pathlib.Path"}
    assert spec["--output"]["default"] == {"path": "out/run"}
    assert spec["--mode"] == {**plain, "dest": "mode", "default": "a", "choices": ["a", "b"]}
    assert (spec["--rate"]["default"], spec["--rate"]["type"]) == ({"repr": "inf"}, "float")
    assert spec["--hook"]["default"] == {"callable": "builtins.print"}
    assert spec["--european"] == spec["--no-european"] == {
        **plain, "dest": "european", "default": True, "nargs": 0, "action": "BooleanOptionalAction"}
    assert spec["positional 2"] == {**plain, "dest": "command", "choices": ["check"], "nargs": "A...",
                                    "action": "parsers"}
    assert spec["check --strict"] == {**plain, "dest": "strict", "default": False, "required": True, "nargs": 0,
                                      "action": "store_true", "const": True}
    assert spec["-h"] == spec["--help"] == {**plain, "dest": "help", "default": "==SUPPRESS==", "nargs": 0,
                                            "action": "help"}
    no_parser = tmp_path / "no_parser.py"
    no_parser.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n", "utf-8")
    with pytest.raises(NoParserError):
        parser_spec(no_parser)
    assert not marker.exists()


# --- v3 routes without the opt-in ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    """A one-report schema-v2 PDF run and a one-case schema-v3 PDF run."""
    root = tmp_path_factory.mktemp("legacy refusals")
    common = ("--format", "pdf", "--count", "1", "--workers", "1")
    for name, options in (("v2", ()), ("v3", ("--schema-version", "3", "--case-namespace", "legacy-refusal"))):
        result = _run(ROOT / GENERATOR, *common, *options, "--output", root / name, cwd=root)
        assert result.returncode == 0, result.stderr
    (root / "predictions.json").write_text('{"predictions": []}', "utf-8")
    return root


def _generator_case(flags, message):
    argv = [GENERATOR, "--count", "1", "--workers", "1", "--output", "{out}", *flags]
    return argv, 2, f"{GENERATOR}: error: {message}"


PROFILE = "--report-profile and --template-family require --schema-version 3"
SCENARIO = "--scenario requires --schema-version 3"
# (argv with {data} and {out} placeholders, exit code, the one message line). Each message is the existing one.
REFUSALS = {
    "generator --report-profile": _generator_case(["--report-profile", "en-US"], PROFILE),
    "generator --template-family": _generator_case(["--template-family", "sectioned-table"], PROFILE),
    "generator --scenario coherent-routine-v1": _generator_case(["--scenario", "coherent-routine-v1"], SCENARIO),
    "generator --scenario coherent-previous-v1": _generator_case(["--scenario", "coherent-previous-v1"], SCENARIO),
    "generator --scenario glucose-absent-repeat-v1": _generator_case(
        ["--scenario", "glucose-absent-repeat-v1"], SCENARIO),
    "generator --case-namespace": _generator_case(
        ["--case-namespace", "legacy-refusal"], "--case-namespace requires --schema-version 3"),
    "generator --include-correction": _generator_case(
        ["--include-correction"], "--include-correction requires --schema-version 3"),
    "packager --task without --evaluation-splits": (
        ["scripts/package_training_data.py", "--dataset", "{data}/v2", "--task", "extraction", "--output", "{out}"],
        1, "ERROR: --task requires --evaluation-splits"),
    "packager v3 dataset without --evaluation-splits": (
        ["scripts/package_training_data.py", "--dataset", "{data}/v3", "--output", "{out}"],
        1, "ERROR: A report manifest requires schema-v2 generator metadata"),
    "analyzer v3 dataset": (
        ["scripts/analyze_synthetic_dataset.py", "--dataset", "{data}/v3", "--html", "{out}"],
        1, "Analysis failed: Expected a schema-v2 generator dataset and a known media format"),
    "paired views v3 dataset": (
        ["scripts/make_paired_views.py", "{data}/v3", "{out}"],
        2, "make_paired_views.py: RPT_000000: expected clean tier-0 page images and row/cell coordinates"),
    "row scorer v3 coordinates": (
        ["scripts/score_row_associations.py", "--coordinates", "{data}/v3/coordinates/RPT_000000.json",
         "--ground-truth", "{data}/v3/ground_truth/RPT_000000.json", "--predictions", "{data}/predictions.json"],
        2, "score_row_associations.py: Expected coordinate schema version 1"),
    "capture scoring --status-contract on a v2 dataset": (
        ["scripts/prepare_capture_scoring.py", "--dataset", "{data}/v2", "--view", "clean", "{data}/no-captures",
         "{data}/no-projection", "--output", "{out}", "--status-contract"],
        2, "Scoring preparation error: View clean did not validate "
           "(source_integrity: This operation requires the schema-v3 PDF preview)"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_v3_route_fails_cleanly_without_opt_in(datasets, tmp_path, case):
    argv, code, message = REFUSALS[case]
    out = tmp_path / "out"
    result = _run(ROOT / argv[0], *(arg.format(data=datasets, out=out) for arg in argv[1:]), cwd=tmp_path)
    lines = result.stderr.splitlines()
    assert (result.returncode, result.stdout) == (code, ""), result.stderr
    assert "Traceback" not in result.stderr and lines and lines[-1] == message, result.stderr
    # One message line, after argparse's usage block when argparse refuses.
    assert len(lines) == 1 or (lines[0].startswith("usage: ") and all(line[:1] == " " for line in lines[1:-1]))
    assert list(tmp_path.iterdir()) == []  # no output, and nothing in the working directory
