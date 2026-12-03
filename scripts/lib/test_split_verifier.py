"""The independent group crossing verifier and its crossing_receipt.json (Day 17, E2).

Every dataset here is a fictional synthetic cohort. Plans are made with the split builder's own CLI, so the verifier is
checked against real assignments; the verifier modules themselves never import the builder (see the AST test).
"""

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest

import generate_complete_synthetic as generator
from scripts.audit_evaluation_artifacts import audit_dataset
from scripts.build_evaluation_splits import main as plan_main
from scripts.lib import split_verifier
from scripts.package_training_data import main as package_main
from scripts.verify_evaluation_splits import main as verify_main


REPO = Path(__file__).resolve().parents[2]
VERIFIER_FILES = (REPO / "scripts" / "lib" / "split_verifier.py", REPO / "scripts" / "verify_evaluation_splits.py")
BUILDER_MODULES = {"evaluation_splits", "evaluation_source", "build_evaluation_splits", "training_package_v3"}
CASES = 4
PROFILES = ("es-ES", "es-MX", "en-US")
FAMILIES = ("sectioned-table", "stacked-panel")
ROUTINE, PREVIOUS, ABSENT = "coherent-routine-v1", "coherent-previous-v1", "glucose-absent-repeat-v1"
PREVIEW = None  # the default glucose preview, the only scenario with a correction
# name -> (scenario, case namespace, seed, cases, profile, family, correction)
RUNS = {
    **{f"shared/{profile}/{family}": (ROUTINE, "t3-shared", 42, CASES, profile, family, False)
       for profile in PROFILES for family in FAMILIES},
    "previous/es-ES": (PREVIOUS, "t3-shared", 42, CASES, "es-ES", "cumulative-table", False),
    "absent/es-ES": (ABSENT, "t3-absent", 42, 3, "es-ES", "sectioned-table", False),
    "sectioned/es-ES": (ROUTINE, "t3-sectioned", 211, CASES, "es-ES", "sectioned-table", False),
    "stacked/es-ES": (ROUTINE, "t3-stacked", 101, CASES, "es-ES", "stacked-panel", False),
    "corrected": (PREVIEW, "t3-corrected", 7, 8, None, None, True),
}
SHARED = tuple(f"shared/{profile}/{family}" for profile in PROFILES for family in FAMILIES)
ZERO = dict.fromkeys(split_verifier.RELATIONS, 0)


@dataclass(frozen=True)
class Dataset:
    root: Path
    audit: Path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Generate and E1-audit each named run once, on first use."""
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("The independent PDF audit requires Poppler")
    base = tmp_path_factory.mktemp("d17-verifier")
    built = {}

    def build(name):
        if name not in built:
            scenario, namespace, seed, cases, profile, family, correction = RUNS[name]
            root = base / name.replace("/", "-")
            argv = ["--schema-version", "3", "--format", "pdf", "--workers", "1", "--case-namespace", namespace,
                    "--seed", str(seed), "--count", str(cases), "--output", str(root)]
            if scenario:
                argv += ["--scenario", scenario]
            if profile:
                argv += ["--report-profile", profile, "--template-family", family]
            if correction:
                argv.append("--include-correction")
            assert generator.main(argv) == 0
            count = json.loads((root / "metadata.json").read_bytes())["count"]
            audit = audit_dataset(root, expected_count=count, pdf_oracle="poppler")
            assert audit["passed"], audit["failures"]
            path = base / f"{root.name}.e1-audit.json"
            path.write_text(json.dumps(audit, sort_keys=True), encoding="utf-8")
            built[name] = Dataset(root, path)
        return built[name]

    return build


def policy(*holdouts, train=80, val=10, test=10):
    return {"schema_version": 1, "fractions": {"train": train, "val": val, "test": test},
            "min_groups": {"train": int(train > 0), "val": int(val > 0), "test": int(test > 0)},
            "min_primary_groups": 1, "holdouts": list(holdouts)}


def plan(dataset, names, output, settings):
    """Plan with the builder's CLI; return the policy file the verifier must be given."""
    config = output.with_name(output.name + "-policy.json")
    config.write_text(json.dumps(settings), encoding="utf-8")
    argv = ["--policy", str(config), "--output", str(output), "--seed", "173"]
    for name in names:
        argv += ["--dataset", str(dataset(name).root), "--audit-receipt", str(dataset(name).audit)]
    assert plan_main(argv) == 0
    return config


def verify(dataset, names, splits, config, output, package=None):
    argv = ["--splits", str(splits), "--policy", str(config), "--output", str(output)]
    for name in names:
        argv += ["--dataset", str(dataset(name).root)]
    if package is not None:
        argv += ["--package", str(package)]
    return verify_main(argv)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_plan(path, assignment):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(assignment, sort_keys=True), encoding="utf-8")
    return path


def other_split(split):
    return next(candidate for candidate in ("train", "val", "test") if candidate != split)


# --- Independence --------------------------------------------------------------------------------------------------

def imported_modules(source):
    """Every module path a source imports, statically or through importlib/__import__ with a literal name."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            found.add(base)
            found.update(f"{base}.{alias.name}" if node.module else base + alias.name for alias in node.names)
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant):
                found.add(str(node.args[0].value))
    return found


def builder_imports(source):
    return sorted(module for module in imported_modules(source)
                  if BUILDER_MODULES & set(module.replace(".", " ").split()))


def test_verifier_is_independent_of_the_builder():
    # The check itself catches every import form.
    probes = ("from .evaluation_splits import build_splits", "from . import evaluation_source",
              "import scripts.lib.evaluation_source", "from scripts.lib import training_package_v3",
              "from scripts import build_evaluation_splits as b",
              "import importlib\nimportlib.import_module('scripts.lib.evaluation_splits')",
              "__import__('scripts.build_evaluation_splits')")
    assert all(builder_imports(probe) for probe in probes)
    assert builder_imports("from scripts.lib import evaluation_release, split_strata") == []
    for path in VERIFIER_FILES:
        source = path.read_text(encoding="utf-8")
        assert builder_imports(source) == [], path.name
        tops = {module.split(".")[0] for module in imported_modules(source) if not module.startswith(".")}
        project = tops - set(sys.stdlib_module_names) - {"__future__"}
        assert project == ({"scripts"} if path.name == "verify_evaluation_splits.py" else set()), path.name
    cli = imported_modules(VERIFIER_FILES[1].read_text(encoding="utf-8"))
    assert {module for module in cli if module.startswith("scripts")} <= {
        "scripts.lib.split_verifier", "scripts.lib", "scripts"} | {
        f"scripts.lib.split_verifier.{name}" for name in dir(split_verifier)}
    # At run time, too: loading the CLI loads no other project module.
    loaded = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, scripts.verify_evaluation_splits\n"
         "print('\\n'.join(sorted(name for name in sys.modules if name.startswith('scripts'))))"],
        cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert loaded == ["scripts", "scripts.lib", "scripts.lib.split_verifier", "scripts.verify_evaluation_splits"]


# --- Clean plans ---------------------------------------------------------------------------------------------------

def test_clean_plan_verifies_with_zero_crossings(dataset, tmp_path):
    output = tmp_path / "plan"
    config = plan(dataset, SHARED, output, policy())
    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, SHARED, output / "evaluation_splits.json", config, receipt_path) == 0
    receipt = read(receipt_path)
    builder = read(output / "split_receipt.json")
    assert receipt["passed"] is True
    assert receipt["crossings_by_relation"] == ZERO and receipt["crossings"] == []
    assert receipt["split_assignment_schema_version"] == 2
    assert receipt["sources"] == builder["sources"]
    assert receipt["reports"] == len(SHARED) * CASES
    components = receipt["components"]
    assert components["count"] == builder["components"] == CASES  # each case links all six renderings
    assert components["largest_reports"] == len(SHARED) and components["split"] == 0
    assert sum(components["by_partition"].values()) == CASES
    assert receipt["assignment_checks"]["passed"] is True
    assert receipt["assignment_checks"]["group_mismatches"] == 0
    assert receipt["receipt_checks"]["passed"] is True
    assert receipt["holdout_checks"] == [] and receipt["package_checks"] is None
    assert receipt_path.read_bytes().endswith(b"\n")


def test_previous_results_are_hard_keys(dataset):
    root = dataset("previous/es-ES").root
    loaded = split_verifier.read_dataset(root, 0)
    namespace = read(root / "metadata.json")["case_namespace"]
    assert len(loaded.reports) == CASES
    for report in loaded.reports:
        label = read(root / "normalized_ground_truth" / f"{report.report_id}.json")
        assert label["previous_results"]
        expected = {(kind, namespace, item[f"{kind}_id"]) for item in label["previous_results"]
                    for kind in ("observation", "specimen")}
        assert expected <= report.keys


def test_verifier_and_builder_agree_on_components(dataset, tmp_path):
    names = ("shared/es-ES/sectioned-table", "previous/es-ES", "absent/es-ES")
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, names, output / "evaluation_splits.json", config, receipt_path) == 0
    receipt = read(receipt_path)
    builder = read(output / "split_receipt.json")
    # Same namespace and seed but another scenario never links; the absent-only cohort is one content component.
    assert receipt["components"]["count"] == builder["components"] == CASES + CASES + 1
    assert receipt["components"]["largest_reports"] == builder["largest_component_reports"] == 6
    assert receipt["assignment_checks"]["group_mismatches"] == 0
    assert receipt["assignment_checks"]["group_id_mismatches"] == 0
    # And the membership agrees exactly, not just the count.
    reports = [report for index, name in enumerate(names)
               for report in split_verifier.read_dataset(dataset(name).root, index).reports]
    mine = {frozenset(reports[index].name for index in members)
            for members in split_verifier.components(reports)}
    theirs = defaultdict(set)
    for row in read(output / "evaluation_splits.json")["assignments"]:
        theirs[row["group_id"]].add((row["dataset"], row["report_id"]))
    assert mine == {frozenset(members) for members in theirs.values()}


# --- Tampered assignments ------------------------------------------------------------------------------------------

def test_moved_report_is_a_crossing(dataset, tmp_path):
    names = ("corrected",)
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    assignment = read(output / "evaluation_splits.json")
    assert assignment["split_assignment_schema_version"] == 1
    correction = next(row for row in rows(dataset("corrected").root / "reports.jsonl")
                      if row.get("replaces_report_id"))
    moved = next(row for row in assignment["assignments"] if row["report_id"] == correction["report_id"])
    original = next(row for row in assignment["assignments"]
                    if row["report_id"] == correction["replaces_report_id"])
    assert moved["group_id"] == original["group_id"] and moved["split"] == original["split"]
    moved["split"] = other_split(moved["split"])
    tampered = write_plan(tmp_path / "tampered" / "evaluation_splits.json", assignment)

    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, names, tampered, config, receipt_path) == 1
    receipt = read(receipt_path)
    assert receipt["passed"] is False
    counts = receipt["crossings_by_relation"]
    # The correction shares its predecessor's case, episode, specimen and observations.
    assert counts["replaces_report_id"] == counts["case"] == counts["episode"] == 1
    assert counts["observation"] >= 1 and counts["report"] == 0
    named = [item for item in receipt["crossings"] if item["relation"] == "replaces_report_id"]
    assert named == [{"relation": "replaces_report_id", "key": [moved["source_scope"], original["report_id"]],
                      "partitions": sorted({moved["split"], original["split"]}),
                      "reports": sorted([[0, original["report_id"], original["split"]],
                                         [0, moved["report_id"], moved["split"]]])}]
    assert receipt["components"]["split"] == 1
    assert receipt["receipt_checks"] is None  # the tampered plan has no sibling builder receipt


def test_split_case_across_datasets_is_a_crossing(dataset, tmp_path):
    output = tmp_path / "plan"
    config = plan(dataset, SHARED, output, policy())
    tampered_dir = tmp_path / "tampered"
    shutil.copytree(output, tampered_dir)  # keep the builder's receipt beside the tampered assignment
    assignment = read(tampered_dir / "evaluation_splits.json")
    last = len(SHARED) - 1
    moved = next(row for row in assignment["assignments"] if row["dataset"] == last)
    siblings = [row for row in assignment["assignments"] if row["group_id"] == moved["group_id"]]
    assert sorted(row["dataset"] for row in siblings) == list(range(len(SHARED)))
    kept = moved["split"]
    moved["split"] = other_split(kept)
    write_plan(tampered_dir / "evaluation_splits.json", assignment)

    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, SHARED, tampered_dir / "evaluation_splits.json", config, receipt_path) == 1
    receipt = read(receipt_path)
    assert receipt["passed"] is False
    counts = receipt["crossings_by_relation"]
    label = read(dataset(SHARED[last]).root / "normalized_ground_truth" / f"{moved['report_id']}.json")
    assert counts["case"] == counts["episode"] == 1
    assert counts["observation"] == len(label["results"])
    assert counts["specimen"] == len({item["specimen_id"] for item in label["results"]})
    assert counts["report"] == counts["replaces_report_id"] == counts["pdf_bytes"] == 0
    case = next(item for item in receipt["crossings"] if item["relation"] == "case")
    assert case["partitions"] == sorted({kept, moved["split"]})
    placed = {(dataset_index, split) for dataset_index, _, split in case["reports"]}
    assert placed == {(index, kept) for index in range(last)} | {(last, moved["split"])}
    assert receipt["receipt_checks"]["assignment_sha256_matches"] is False
    assert receipt["receipt_checks"]["passed"] is False


def test_held_family_in_train_fails_holdout_check(dataset, tmp_path):
    names = ("sectioned/es-ES", "stacked/es-ES")
    rule = {"split": "test", "by": "family", "values": ["stacked-panel"]}
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy(rule, train=60, val=10, test=30))
    clean = tmp_path / "clean.json"
    assert verify(dataset, names, output / "evaluation_splits.json", config, clean) == 0
    [check] = read(clean)["holdout_checks"]
    assert check["holdout"] == ["test", "family", "stacked-panel"]
    assert check["primary_reports"] == check["primary_components"] == CASES
    assert check["reports_by_partition"] == {"test": CASES} and check["violations"] == 0 and check["passed"]

    assignment = read(output / "evaluation_splits.json")
    for row in assignment["assignments"]:
        if row["dataset"] == 1:  # every held-family report, whole components, so no hard relation crosses
            row["split"] = "train"
            row.pop("reason", None)
    tampered = write_plan(tmp_path / "tampered" / "evaluation_splits.json", assignment)
    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, names, tampered, config, receipt_path) == 1
    receipt = read(receipt_path)
    assert receipt["passed"] is False and receipt["crossings_by_relation"] == ZERO
    [check] = receipt["holdout_checks"]
    assert check["violations"] == CASES and check["passed"] is False
    assert check["reports_by_partition"] == {"train": CASES}
    assert sorted(check["examples"]) == sorted([1, row["report_id"], "train"] for row in assignment["assignments"]
                                               if row["dataset"] == 1)


def test_plan_groups_and_builder_receipt_are_cross_checked(dataset, tmp_path):
    names = ("corrected",)
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy(train=100, val=0, test=0))
    assignment = read(output / "evaluation_splits.json")
    sizes = Counter(row["group_id"] for row in assignment["assignments"])
    pair = next(group for group, size in sizes.items() if size == 2)  # the original and its correction
    first, second = sorted(group for group, size in sizes.items() if size == 1)[:2]
    for row in assignment["assignments"]:  # every report stays in train, so nothing crosses a partition
        if row["group_id"] == second:  # claim two independent components are one group
            row["group_id"] = first
    next(row for row in assignment["assignments"] if row["group_id"] == pair)["group_id"] = "0" * 64  # and split one
    regrouped = write_plan(tmp_path / "regrouped" / "evaluation_splits.json", assignment)
    receipt_path = tmp_path / "regrouped.json"
    assert verify(dataset, names, regrouped, config, receipt_path) == 1
    receipt = read(receipt_path)
    assert receipt["crossings_by_relation"] == ZERO and receipt["components"]["split"] == 0
    checks = receipt["assignment_checks"]
    assert checks["group_mismatches"] == checks["group_id_mismatches"] == 2 and checks["passed"] is False

    inflated = tmp_path / "inflated"
    shutil.copytree(output, inflated)
    builder = read(inflated / "split_receipt.json")
    builder["components"] += 1
    (inflated / "split_receipt.json").write_text(json.dumps(builder), encoding="utf-8")
    receipt_path = tmp_path / "inflated.json"
    assert verify(dataset, names, inflated / "evaluation_splits.json", config, receipt_path) == 1
    receipt = read(receipt_path)
    assert receipt["assignment_checks"]["passed"] is True and receipt["crossings_by_relation"] == ZERO
    assert receipt["receipt_checks"]["components_match"] is False
    assert receipt["receipt_checks"]["assignment_sha256_matches"] is True and receipt["passed"] is False


# --- Packaged outputs ----------------------------------------------------------------------------------------------

def test_package_image_of_a_test_report_in_train_fails(dataset, tmp_path):
    pytest.importorskip("pypdfium2")
    names = ("sectioned/es-ES",)
    root = dataset(names[0]).root
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    splits = output / "evaluation_splits.json"
    package = tmp_path / "package"
    assert package_main(["--dataset", str(root), "--evaluation-splits", str(splits), "--output", str(package)]) == 0

    clean = tmp_path / "clean.json"
    assert verify(dataset, names, splits, config, clean, package=package) == 0
    checks = read(clean)["package_checks"]
    assert checks["passed"] is True and checks["assignment_sha256_matches"] is True
    referenced = sum(checks["streams"][f"{kind}_{split}.jsonl"]["images"]
                     for kind in ("sft", "dpo", "grpo") for split in ("train", "val", "test"))
    assert referenced == 3 * sum(row["pages"] for row in rows(root / "reports.jsonl"))

    tampered = tmp_path / "tampered"
    shutil.copytree(package, tampered)
    held = next(row["report_id"] for row in read(splits)["assignments"] if row["split"] == "test")
    leaked = f"images/train/{held}_p001.png"
    shutil.copyfile(tampered / "images" / "test" / f"{held}_p001.png", tampered / leaked)
    stream = tampered / "sft_train.jsonl"
    records = rows(stream)
    records[0]["images"] = [leaked]
    stream.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    index = rows(tampered / "example_index.jsonl")
    line = next(number for number, entry in enumerate(index, 1) if entry["split"] == "train")
    index[line - 1]["pages"][0]["path"] = leaked
    (tampered / "example_index.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in index),
                                                  encoding="utf-8")

    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, names, splits, config, receipt_path, package=tampered) == 1
    receipt = read(receipt_path)
    assert receipt["passed"] is False and receipt["crossings_by_relation"] == ZERO
    checks = receipt["package_checks"]
    assert checks["passed"] is False
    assert checks["image_crossings"] == 2 and checks["image_file_crossings"] == 1
    assert checks["index_crossings"] == checks["split_directory_mismatches"] == 0
    for file, number in (("sft_train.jsonl", 1), ("example_index.jsonl", line)):
        assert {"file": file, "line": number, "image": leaked, "report_id": held, "assigned": "test",
                "reason": "image_crossing"} in checks["examples"]


def test_package_image_content_swap_is_a_crossing(dataset, tmp_path):
    pytest.importorskip("pypdfium2")
    names = ("sectioned/es-ES",)
    root = dataset(names[0]).root
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    splits = output / "evaluation_splits.json"
    package = tmp_path / "package"
    assert package_main(["--dataset", str(root), "--evaluation-splits", str(splits), "--output", str(package)]) == 0
    clean = tmp_path / "clean.json"
    assert verify(dataset, names, splits, config, clean, package=package) == 0  # no false alarm on a valid package
    checks = read(clean)["package_checks"]
    assert checks["image_content_crossings"] == checks["index_pdf_mismatches"] == 0 and checks["passed"] is True

    tampered = tmp_path / "tampered"
    shutil.copytree(package, tampered)
    placed = {row["report_id"]: row["split"] for row in read(splits)["assignments"]}
    held = next(report for report, split in placed.items() if split == "test")
    trained = next(report for report, split in placed.items() if split == "train")
    # A test report's page under a train report's own path: every path still names a train report.
    shutil.copyfile(tampered / "images" / "test" / f"{held}_p001.png",
                    tampered / "images" / "train" / f"{trained}_p001.png")
    index = rows(tampered / "example_index.jsonl")
    line = next(number for number, entry in enumerate(index, 1) if entry["report_id"] == trained)
    index[line - 1]["source_pdf_sha256"] = "0" * 64
    (tampered / "example_index.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in index),
                                                  encoding="utf-8")
    receipt_path = tmp_path / "crossing_receipt.json"
    assert verify(dataset, names, splits, config, receipt_path, package=tampered) == 1
    receipt = read(receipt_path)
    checks = receipt["package_checks"]
    assert receipt["passed"] is False and receipt["crossings_by_relation"] == ZERO
    assert checks["image_crossings"] == checks["image_file_crossings"] == 0
    assert checks["image_content_crossings"] == 1 and checks["index_pdf_mismatches"] == 1
    assert {"file": None, "line": None, "image": sorted([f"images/test/{held}_p001.png",
                                                         f"images/train/{trained}_p001.png"]),
            "report_id": None, "assigned": None, "reason": "image_content_crossing"} in checks["examples"]
    assert {"file": "example_index.jsonl", "line": line, "image": None, "report_id": trained, "assigned": "train",
            "reason": "index_pdf_mismatch"} in checks["examples"]


# --- Unbound inputs ------------------------------------------------------------------------------------------------

def test_unbound_inputs_are_refused(dataset, tmp_path, capsys):
    names = ("sectioned/es-ES", "stacked/es-ES")
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    splits = output / "evaluation_splits.json"
    other = tmp_path / "other-policy.json"
    other.write_text(json.dumps(policy({"split": "test", "by": "family", "values": ["stacked-panel"]})),
                     encoding="utf-8")
    capsys.readouterr()
    for listed, settings, message in ((names[::-1], config, "does not match the plan's source"),
                                      (names[:1], config, "does not match the plan's source"),
                                      (names, other, "policy does not match")):
        receipt_path = tmp_path / "crossing_receipt.json"
        assert verify(dataset, listed, splits, settings, receipt_path) == 2
        assert message in capsys.readouterr().err
        assert not receipt_path.exists()
    inside = dataset(names[0]).root / "crossing_receipt.json"
    assert verify(dataset, names, splits, config, inside) == 2
    assert not inside.exists()
    builder = (output / "split_receipt.json").read_bytes()
    assert verify(dataset, names, splits, config, output / "split_receipt.json") == 2
    assert (output / "split_receipt.json").read_bytes() == builder
    assert verify(dataset, names, splits, config, output / "crossing_receipt.json") == 0  # beside the plan is fine


def case_insensitive(directory):
    probe = directory / "case-probe"
    probe.write_text("x", encoding="utf-8")
    try:
        return (directory / "CASE-PROBE").exists()
    finally:
        probe.unlink()


def test_case_variant_output_cannot_replace_an_input(dataset, tmp_path):
    if not case_insensitive(tmp_path):
        pytest.skip("The filesystem is case-sensitive")
    names = ("sectioned/es-ES",)
    root = dataset(names[0]).root
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    frozen = {path.name: path.read_bytes() for path in output.iterdir()}
    policy_bytes = config.read_bytes()
    variant = root.parent / root.name.upper()
    targets = [output / "EVALUATION_SPLITS.json", output / "Split_Receipt.json", config.with_name(config.name.upper()),
               variant / "crossing_receipt.json", variant / "PDFS" / "crossing_receipt.json"]
    if (output / "split_strata.json").exists():
        targets.append(output / "SPLIT_STRATA.JSON")
    for target in targets:
        assert verify(dataset, names, output / "evaluation_splits.json", config, target) == 2, target
    assert {path.name: path.read_bytes() for path in output.iterdir()} == frozen
    assert config.read_bytes() == policy_bytes
    assert not (root / "crossing_receipt.json").exists() and not (root / "pdfs" / "crossing_receipt.json").exists()


def test_receipt_never_lands_on_a_protected_path_that_does_not_exist_yet(tmp_path):
    strata, package = tmp_path / "split_strata.json", tmp_path / "package"  # neither exists: names decide
    for target in (strata, package / "crossing_receipt.json"):
        with pytest.raises(split_verifier.VerificationInputError, match="inside or over an input"):
            split_verifier.write_receipt(target, {"passed": True}, protected=[strata, package])
    assert sorted(path.name for path in tmp_path.iterdir()) == []  # and no staging file is left behind
    split_verifier.write_receipt(tmp_path / "crossing_receipt.json", {"passed": True}, protected=[strata, package])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["crossing_receipt.json"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o022, 0o027])
def test_receipt_permissions_follow_the_umask(tmp_path, umask):
    """The staging file of the atomic write is private (0600); the published receipt is an ordinary file."""
    previous = os.umask(umask)
    try:
        split_verifier.write_receipt(tmp_path / "crossing_receipt.json", {"passed": True})
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "crossing_receipt.json").stat().st_mode) == 0o666 & ~umask


def test_receipt_is_written_without_posix_modes(tmp_path, monkeypatch):
    """Windows before Python 3.13 has no os.fchmod: the receipt is still written and the umask is left alone.

    Only the verifier's own ``os`` reference is replaced, because a global ``os.name`` would switch pathlib to
    Windows paths.
    """
    class WindowsOs:
        name = "nt"

        def __getattr__(self, attribute):
            if attribute == "fchmod":
                raise AttributeError(attribute)
            return getattr(os, attribute)

    monkeypatch.setattr(split_verifier, "os", WindowsOs())
    before = os.umask(0o222)
    try:
        # Read back what this platform keeps of the probe. The Windows CRT keeps only 0o600 bits, so the probe has
        # the write bit (0o200 there) and a leaked umask is visible on Windows too; POSIX keeps all of 0o222.
        prior = os.umask(0o222)
        split_verifier.write_receipt(tmp_path / "crossing_receipt.json", {"passed": True})
        after = os.umask(before)
    finally:
        os.umask(before)
    assert after == prior
    assert sorted(path.name for path in tmp_path.iterdir()) == ["crossing_receipt.json"]
    assert json.loads((tmp_path / "crossing_receipt.json").read_bytes()) == {"passed": True}


@pytest.mark.parametrize("nested", ["reports.jsonl", "splits", "policy"])
def test_deeply_nested_json_exits_2_without_a_receipt(dataset, tmp_path, capsys, nested):
    names = ("sectioned/es-ES",)
    output = tmp_path / "plan"
    config = plan(dataset, names, output, policy())
    root, splits = dataset(names[0]).root, output / "evaluation_splits.json"
    deep = b"[" * 100_000 + b"]" * 100_000
    if nested == "reports.jsonl":
        root = tmp_path / "copy"
        shutil.copytree(dataset(names[0]).root, root)
        (root / "reports.jsonl").write_bytes(deep + b"\n")
    else:
        target = tmp_path / f"nested-{nested}.json"
        target.write_bytes(deep)
        splits, config = (target, config) if nested == "splits" else (splits, target)
    receipt_path = tmp_path / "crossing_receipt.json"
    capsys.readouterr()
    assert verify_main(["--dataset", str(root), "--splits", str(splits), "--policy", str(config),
                        "--output", str(receipt_path)]) == 2
    assert "nested too deeply" in capsys.readouterr().err
    assert not receipt_path.exists()


@pytest.mark.parametrize("raw", [
    {"schema_version": 1},
    {"schema_version": 1, "fractions": {"train": 70, "val": 0, "test": 30}},
    policy({"split": "test", "by": "alias", "values": ["  GLUCOSA ", "glucosa", "Úrea"]},
           {"split": "val", "by": "profile", "values": ["en-US"]}, train=60, val=20, test=20),
    {**policy({"split": "test", "by": "family", "values": ["stacked-panel"]}), "joint_holdout": True},
    {**policy(), "min_stratum_groups": 3},
    {**policy(), "allocation": "largest-component-first-v2"},
])
def test_policy_digest_agrees_with_the_builder(raw):
    # The test may read the builder; the verifier may not.
    from scripts.lib.evaluation_splits import _policy, content_sha256

    assert split_verifier.digest(split_verifier.canonical(split_verifier.normalize_policy(raw))) == (
        content_sha256(_policy(raw)))


@pytest.mark.parametrize("strata", [0, "3", True])
def test_invalid_stratum_minimum_is_refused(strata):
    with pytest.raises(split_verifier.VerificationInputError, match="min_stratum_groups"):
        split_verifier.normalize_policy({"schema_version": 1, "min_stratum_groups": strata})


def test_alias_holdout_checks_exact_keys_and_fingerprints():
    def report(dataset_index, aliases):
        return split_verifier.Report(dataset_index, f"R{dataset_index}", "scope", 1, None, None, None,
                                     frozenset(aliases), frozenset())

    reports = [report(0, {"glucosa"}), report(1, {"glucosa (ayunas)"}), report(2, {"glúcosa"}), report(3, {"urea"})]
    placements = {(0, "R0"): "test", (1, "R1"): "train", (2, "R2"): "train", (3, "R3"): "train"}
    [check] = split_verifier.check_holdouts(reports, placements, [["test", "alias", "glucosa"]],
                                            [[0], [1], [2], [3]])
    assert check["primary_reports"] == 1 and check["violations"] == 0
    # "glúcosa" folds to the held fingerprint, so it must be held or quarantined too.
    assert check["fingerprint_violations"] == 1 and check["passed"] is False
    assert Counter(split_verifier.alias_key(name) for name in (" GLUCOSA ", "Glucosa", "glucosa")) == {"glucosa": 3}
