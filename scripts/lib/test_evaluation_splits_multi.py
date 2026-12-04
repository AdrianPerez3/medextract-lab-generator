"""Multi-dataset split plans, linked renderings and linked visits (Day 17, E2).

Every dataset here is a fictional synthetic cohort. A "shared" cohort is one case namespace and seed rendered in
several locale profiles and layouts; the renderings share their case, episode, specimen and observation IDs.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil

import pytest

import generate_complete_synthetic as generator
from scripts.audit_evaluation_artifacts import audit_dataset
from scripts.build_evaluation_splits import main
from scripts.lib.evaluation_source import PdfSplitSource
from scripts.lib.evaluation_splits import SplitRecord, SplitRow, build_splits, canonical_bytes, relation_keys
from scripts.package_training_data import main as package_main


CASES = 6  # case indexes 2 and 5 print cumulative reports; 4 and 5 print scheduled absences
SPLITS = ("train", "val", "test")
FIELDS = {"test_name", "value", "unit", "reference_range", "flag", "panel"}
IDENTITY_KINDS = ("case", "episode", "specimen", "observation")
ROUTINE, PREVIOUS, ABSENT = "coherent-routine-v1", "coherent-previous-v1", "glucose-absent-repeat-v1"
# name -> (scenario, case namespace, seed, cases, profile, family)
RUNS = {
    "shared/es-ES/sectioned-table": (ROUTINE, "d17-shared", 42, CASES, "es-ES", "sectioned-table"),
    "shared/es-ES/stacked-panel": (ROUTINE, "d17-shared", 42, CASES, "es-ES", "stacked-panel"),
    "shared/en-US/sectioned-table": (ROUTINE, "d17-shared", 42, CASES, "en-US", "sectioned-table"),
    "shared/en-US/stacked-panel": (ROUTINE, "d17-shared", 42, CASES, "en-US", "stacked-panel"),
    "previous/es-ES": (PREVIOUS, "d17-shared", 42, CASES, "es-ES", "cumulative-table"),
    "unrelated/es-ES": (ROUTINE, "d17-unrelated", 42, CASES, "es-ES", "sectioned-table"),
    "disjoint/es-ES": (ROUTINE, "d17-disjoint-es", 101, 4, "es-ES", "sectioned-table"),
    "disjoint/en-US": (ROUTINE, "d17-disjoint-us", 211, 4, "en-US", "sectioned-table"),
    "control/es-ES": (ROUTINE, "d17-control", 307, 2, "es-ES", "sectioned-table"),
    "control/en-US": (ROUTINE, "d17-control", 307, 2, "en-US", "sectioned-table"),
    "absent/es-ES": (ABSENT, "d17-absent", 42, 3, "es-ES", "sectioned-table"),
}
SHARED = ("shared/es-ES/sectioned-table", "shared/es-ES/stacked-panel",
          "shared/en-US/sectioned-table", "shared/en-US/stacked-panel")


@dataclass(frozen=True)
class Dataset:
    root: Path
    audit: Path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Generate and E1-audit each named run once, on first use."""
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("The independent PDF audit requires Poppler")
    base = tmp_path_factory.mktemp("d17-multi")
    built = {}

    def build(name):
        if name not in built:
            scenario, namespace, seed, cases, profile, family = RUNS[name]
            root = base / name.replace("/", "-")
            assert generator.main(["--schema-version", "3", "--format", "pdf", "--workers", "1",
                                   "--scenario", scenario, "--case-namespace", namespace, "--seed", str(seed),
                                   "--count", str(cases), "--report-profile", profile, "--template-family", family,
                                   "--output", str(root)]) == 0
            audit = audit_dataset(root, expected_count=PdfSplitSource.read(root).meta["count"], pdf_oracle="poppler")
            assert audit["passed"], audit["failures"]
            path = base / f"{root.name}.e1-audit.json"
            path.write_bytes(canonical_bytes(audit))
            built[name] = Dataset(root, path)
        return built[name]

    return build


def policy(*holdouts, train=80, val=10, test=10):
    return {"schema_version": 1, "fractions": {"train": train, "val": val, "test": test},
            "min_groups": {"train": int(train > 0), "val": int(val > 0), "test": int(test > 0)},
            "min_primary_groups": 1, "holdouts": list(holdouts)}


def plan(dataset, names, output, settings, *, receipts=True):
    config = output.with_name(output.name + "-policy.json")
    config.write_text(json.dumps(settings), encoding="utf-8")
    argv = ["--policy", str(config), "--output", str(output), "--seed", "173"]
    for name in names:
        argv += ["--dataset", str(dataset(name).root)]
        if receipts:
            argv += ["--audit-receipt", str(dataset(name).audit)]
    return main(argv)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def manifest(root):
    return rows(root / "reports.jsonl")


def catalog(dataset, names):
    """(source_scope, report_id) -> (dataset index, manifest record, split record), in CLI order."""
    entries = {}
    for index, name in enumerate(names):
        source = PdfSplitSource.read(dataset(name).root)
        for raw, record in zip(source.records(), source.split_records(), strict=True):
            assert record.key not in entries
            entries[record.key] = (index, raw, record)
    return entries


def outputs(directory):
    return read(directory / "evaluation_splits.json"), read(directory / "split_receipt.json")


def tag(value):
    return sha256(value.encode()).hexdigest()


# --- One dataset: byte-identical to 966dca0 ------------------------------------------------------------------------

# Recorded from commit 966dca0 (Day 16c), before Day 17. Procedure, on 2026-12-02 with this same interpreter:
# `git archive 966dca0 | tar -x -C <base>` in a scratch directory; in <base>, run
# `<python> -B generate_complete_synthetic.py` with the "shared/es-ES/sectioned-table" flags of RUNS (and
# `--schema-version 3 --format pdf --workers 1`), then `<python> -B scripts/build_evaluation_splits.py --dataset <run>
# --policy <policy()> --output <out> --seed 173` without --audit-receipt, so the planner audits in process. The two
# files were then digested by _pinned_digest below. The raw whole-file digests of the 966dca0 run and of this code's
# run were also equal on that date. Only the three binding digests that depend on the environment, not on the
# planner, are replaced by fixed tokens before digesting: metadata.json embeds the generator source digests and the
# interpreter and runtime versions, the E1 audit embeds the Poppler versions, and the assignment digest covers the
# metadata digest. The test checks each of them against its own definition instead.
_PINNED_SINGLE = {
    "evaluation_splits.json": "0cd3173a3adaef46116b05a5c074bc09e874b4333431aec4300215d8864b7282",
    "split_receipt.json": "f99413b2115e12a1e0d194c8cb972afda794378dc3b5d59e3199111675bb9d50",
}


def _pinned_digest(path, bindings):
    data = path.read_bytes()
    for name, value in bindings.items():
        token = value.encode()
        if token in data:
            assert data.count(token) == 1, name
            data = data.replace(token, f"<{name}>".encode())
    return sha256(data).hexdigest()


def test_single_dataset_outputs_unchanged(dataset, tmp_path):
    source = dataset("shared/es-ES/sectioned-table")
    output = tmp_path / "single"
    assert plan(dataset, ["shared/es-ES/sectioned-table"], output, policy(), receipts=False) == 0
    assignment, receipt = outputs(output)
    pdf = PdfSplitSource.read(source.root)
    audit = audit_dataset(source.root, expected_count=CASES, pdf_oracle="poppler")
    bindings = {"metadata_sha256": sha256((source.root / "metadata.json").read_bytes()).hexdigest(),
                "e1_audit_sha256": sha256(canonical_bytes(audit)).hexdigest(),
                "assignment_sha256": sha256((output / "evaluation_splits.json").read_bytes()).hexdigest()}
    assert assignment["source"] == receipt["source"] == pdf.source
    assert pdf.source["metadata_sha256"] == bindings["metadata_sha256"]
    assert receipt["e1_audit_sha256"] == bindings["e1_audit_sha256"]
    assert receipt["assignment_sha256"] == bindings["assignment_sha256"]
    assert assignment["split_assignment_schema_version"] == 1 and "sources" not in receipt
    assert {name: _pinned_digest(output / name, bindings) for name in _PINNED_SINGLE} == _PINNED_SINGLE


# --- Several datasets ----------------------------------------------------------------------------------------------

def test_same_cohort_links_across_profiles_and_layouts(dataset, tmp_path):
    output = tmp_path / "plan"
    assert plan(dataset, SHARED, output, policy()) == 0
    assignment, receipt = outputs(output)
    sources = [{"dataset": index, **PdfSplitSource.read(dataset(name).root).source}
               for index, name in enumerate(SHARED)]
    assert assignment["split_assignment_schema_version"] == 2 and "source" not in assignment
    assert assignment["sources"] == receipt["sources"] == sources
    assert "source" not in receipt and receipt["eligible"] is True
    assert receipt["assignment_sha256"] == sha256((output / "evaluation_splits.json").read_bytes()).hexdigest()
    entries = catalog(dataset, SHARED)
    assert len(assignment["assignments"]) == len(entries) == 4 * CASES
    by_case = defaultdict(list)
    for row in assignment["assignments"]:
        index, raw, _ = entries[row["source_scope"], row["report_id"]]
        assert row["dataset"] == index
        by_case[raw["case_id"]].append(row)
    assert len(by_case) == receipt["components"] == CASES
    for linked in by_case.values():
        assert sorted(row["dataset"] for row in linked) == [0, 1, 2, 3]
        assert len({row["group_id"] for row in linked}) == 1
        assert len({row["split"] for row in linked}) == 1
    assert len({linked[0]["group_id"] for linked in by_case.values()}) == CASES
    assert not any(receipt["hard_crossings"].values())
    for split in SPLITS:
        counts = receipt["partitions"][split]
        assert counts["profiles"] == ({"es-ES": counts["reports"] // 2, "en-US": counts["reports"] // 2}
                                      if counts["reports"] else {})


def test_unrelated_namespaces_never_link(dataset, tmp_path):
    # Another namespace with the same seed and presentation, and another scenario in the same namespace and seed.
    names = ("shared/es-ES/sectioned-table", "unrelated/es-ES", "previous/es-ES")
    output = tmp_path / "plan"
    assert plan(dataset, names, output, policy()) == 0
    assignment, receipt = outputs(output)
    entries = catalog(dataset, names)
    owners = defaultdict(set)
    for row in assignment["assignments"]:
        owners[row["group_id"]].add(entries[row["source_scope"], row["report_id"]][0])
    assert receipt["components"] == len(owners) == 3 * CASES
    assert all(len(datasets) == 1 for datasets in owners.values())
    identities = [set() for _ in names]
    for index, _, record in entries.values():
        identities[index] |= {key for key in relation_keys(record) if key[0] in IDENTITY_KINDS}
    assert all(not identities[left] & identities[right] for left, right in combinations(range(len(names)), 2))


def test_locale_holdout_on_shared_cohort_is_not_eligible(dataset, tmp_path):
    reference = tmp_path / "reference"
    assert plan(dataset, SHARED, reference, policy()) == 0
    groups = sorted({row["group_id"] for row in outputs(reference)[0]["assignments"]})
    output = tmp_path / "held"
    assert plan(dataset, SHARED, output, policy({"split": "test", "by": "profile", "values": ["es-ES"]})) == 2
    assert {path.name for path in output.iterdir()} == {"split_receipt.json"}
    receipt = read(output / "split_receipt.json")
    assert receipt["eligible"] is False and receipt["assignment_sha256"] is None
    assert receipt["partitions"]["train"]["components"] == receipt["partitions"]["train"]["reports"] == 0
    assert receipt["partitions"]["test"]["reports"] == 4 * CASES
    assert receipt["holdouts"]["test:profile:es-ES"]["coheld_reports"] == 2 * CASES
    cause = [finding for finding in receipt["diagnostics"] if finding["reason"] == "coheld_linked_components"]
    assert cause == [{"reason": "coheld_linked_components", "holdout": ["test", "profile", "es-ES"],
                      "components": groups, "coheld_reports": 2 * CASES}]
    assert {"reason": "insufficient_components", "split": "train", "observed": 0, "required": 1} in (
        receipt["diagnostics"])
    assert [item["group_id"] for item in receipt["coheld_components"]] == groups


def test_locale_holdout_with_disjoint_cohorts_and_shared_control(dataset, tmp_path):
    names = ("disjoint/es-ES", "disjoint/en-US", "control/es-ES", "control/en-US")
    rule = {"split": "test", "by": "profile", "values": ["en-US"]}
    output = tmp_path / "plan"
    assert plan(dataset, names, output, policy(rule, train=60, val=10, test=30)) == 0
    assignment, receipt = outputs(output)
    entries = catalog(dataset, names)
    placed = {(row["source_scope"], row["report_id"]): row for row in assignment["assignments"]}
    assert placed.keys() == entries.keys()
    assert all(placed[key]["split"] == "test" for key, (_, _, record) in entries.items()
               if record.report_profile == "en-US")
    control = sorted({placed[key]["group_id"] for key, (index, _, _) in entries.items() if index >= 2})
    assert len(control) == 2
    assert all(placed[key]["split"] == "test" for key, (index, _, _) in entries.items() if index >= 2)
    assert receipt["coheld_components"] == [
        {"holdout": ["test", "profile", "en-US"], "group_id": group, "reports": 2, "primary_reports": 1,
         "coheld_reports": 1} for group in control]
    assert receipt["holdouts"]["test:profile:en-US"]["coheld_reports"] == 2
    assert receipt["holdouts"]["test:profile:en-US"]["primary_groups"] == 4 + 2
    assert receipt["partitions"]["train"]["profiles"] == {"es-ES": receipt["partitions"]["train"]["reports"]} != {}


def test_audit_receipts_align_with_datasets(dataset, tmp_path, capsys):
    names = ("shared/es-ES/sectioned-table", "shared/en-US/sectioned-table")
    first, second = (dataset(name) for name in names)
    config = tmp_path / "policy.json"
    config.write_text(json.dumps(policy()), encoding="utf-8")
    common = ["--policy", str(config), "--dataset", str(first.root), "--dataset", str(second.root)]
    for receipts in ((second.audit, first.audit), (first.audit,)):
        output = tmp_path / f"misaligned-{len(receipts)}"
        assert main([*common, *(f"--audit-receipt={path}" for path in receipts), "--output", str(output)]) == 2
        assert not output.exists()
    copy = tmp_path / "copy"
    shutil.copytree(first.root, copy)
    capsys.readouterr()
    for listed, message in (((first.root, first.root), "listed only once"),
                            ((first.root, copy), "Datasets 0 and 1 share a source scope")):
        repeated = tmp_path / f"repeated-{listed[1].name}"
        assert main(["--policy", str(config), *(f"--dataset={path}" for path in listed),
                     "--output", str(repeated)]) == 2
        assert message in capsys.readouterr().err
        assert not repeated.exists()
    audited = tmp_path / "audited"
    assert main([*common, "--output", str(audited)]) == 0
    assert [source["dataset"] for source in read(audited / "split_receipt.json")["sources"]] == [0, 1]


# --- Linked visits and the newer scenarios -------------------------------------------------------------------------

def test_previous_results_join_their_report_group(dataset):
    source = PdfSplitSource.read(dataset("previous/es-ES").root)
    namespace = source.meta["case_namespace"]
    records = list(source.split_records())
    labels = [read(source.root / raw["normalized_ground_truth"]) for raw in source.records()]
    for record, label in zip(records, labels, strict=True):
        assert len(label["previous_results"]) == len(record.rows)
        linked = {(kind, namespace, item[f"{kind}_id"]) for item in label["previous_results"]
                  for kind in ("observation", "specimen")}
        assert linked <= relation_keys(record)
    # A report that prints visit 0 as its own result, under another case and episode, joins the visit-1 report.
    first = labels[0]["previous_results"][0]
    visit0 = SplitRecord("visit-0-run", records[0].report_id, "case-visit-0", "episode-visit-0",
                         (SplitRow(first["observation_id"], first["specimen_id"], first["loinc"],
                                   records[0].rows[0].test_name, "10*3/uL", "7,27"),),
                         tag("visit-0 visible"), tag("visit-0 normalized"), 1, identity_scope=namespace)
    result = build_splits([*records, visit0], split_policy=policy(train=100, val=0, test=0), seed=173)
    groups = {(row["source_scope"], row["report_id"]): row["group_id"] for row in result.assignments}
    assert groups[visit0.key] == groups[records[0].key]
    assert result.receipt["components"] == len(records)


def test_previous_visit_ids_are_validated(dataset):
    from dataclasses import replace

    linked = next(PdfSplitSource.read(dataset("previous/es-ES").root).split_records())
    current = linked.rows[0]
    first = linked.previous_observations[0]
    for previous in ((), ((current.observation_id, "specimen-x"),), (first, first), ((first[0], " "),)):
        with pytest.raises(ValueError, match="previous-visit observation"):
            build_splits([replace(linked, previous_observations=previous)], split_policy=policy(), seed=173)


@pytest.mark.parametrize(("name", "fractions"), [
    ("absent/es-ES", (100, 0, 0)),
    ("shared/es-ES/sectioned-table", (80, 10, 10)),
    ("previous/es-ES", (80, 10, 10)),
])
def test_newer_scenarios_split_without_crossings(dataset, tmp_path, name, fractions):
    root = dataset(name).root
    train, val, test = fractions
    output = tmp_path / "plan"
    assert plan(dataset, [name], output, policy(train=train, val=val, test=test)) == 0
    assignment, receipt = outputs(output)
    assert not any(receipt["hard_crossings"].values())
    split_of = {row["report_id"]: row["split"] for row in assignment["assignments"]}
    assert set(split_of.values()) == {split for split, weight in zip(SPLITS, fractions, strict=True) if weight}
    placements = defaultdict(set)  # an independent oracle over the identities the labels declare
    previous = cumulative = 0
    for raw in manifest(root):
        label = read(root / raw["normalized_ground_truth"])
        visits = label["results"] + label.get("previous_results", [])
        previous += len(label.get("previous_results", []))
        cumulative += len({item["effective_at"] for item in label["results"]}) > 1
        relations = {("case", raw["case_id"]), ("episode", raw["episode_id"]), ("pdf", raw["sha256"][raw["pdf"]])}
        relations |= {(kind, item[f"{kind}_id"]) for item in visits for kind in ("observation", "specimen")}
        for relation in relations:
            placements[relation].add(split_of[raw["report_id"]])
    assert all(len(splits) == 1 for splits in placements.values())
    scenario = RUNS[name][0]
    if scenario == ABSENT:  # every absent-only issue prints the same target, so the cohort is one component
        assert receipt["components"] == 1 and len(split_of) == 2 * RUNS[name][3]
    else:
        assert receipt["components"] == CASES
    assert (previous > 0) == (scenario == PREVIOUS)
    assert (cumulative > 0) == (scenario == ROUTINE)


def answer(kind, sample):
    return json.loads(sample["solution"] if kind == "grpo" else sample["messages"][-1]["content"])


@pytest.mark.parametrize("name", ["shared/es-ES/sectioned-table", "previous/es-ES"])
def test_coherent_scenarios_package_with_current_rows_only(dataset, tmp_path, name):
    root = dataset(name).root
    splits = tmp_path / "plan"
    assert plan(dataset, [name], splits, policy()) == 0
    package = tmp_path / "package"
    assert package_main(["--dataset", str(root), "--evaluation-splits", str(splits / "evaluation_splits.json"),
                         "--output", str(package)]) == 0
    index = rows(package / "example_index.jsonl")
    assert len(index) == CASES
    opaque, printed_previous = set(), 0
    for raw in manifest(root):
        opaque |= {raw["case_id"], raw["episode_id"]}
        label = read(root / raw["normalized_ground_truth"])
        opaque |= {item[key] for item in label["results"] + label.get("previous_results", [])
                   for key in ("observation_id", "specimen_id")}
    for entry in index:
        visible = read(root / "ground_truth" / f"{entry['report_id']}.json")["results"]
        printed_previous += sum("previous_value" in row for row in visible)
        expected = {"results": [{field: row[field] for field in FIELDS} for row in visible]}
        for kind in ("sft", "dpo", "grpo"):
            sample = rows(package / f"{kind}_{entry['split']}.jsonl")[entry["line"] - 1]
            assert answer(kind, sample) == expected
        rejected = json.loads(rows(package / f"dpo_{entry['split']}.jsonl")[entry["line"] - 1]["rejected_response"])
        assert [key for good, bad in zip(expected["results"], rejected["results"], strict=True)
                for key in FIELDS if good[key] != bad[key]] == ["value"]
    assert (printed_previous > 0) == (RUNS[name][0] == PREVIOUS)
    streams = b"".join((package / f"{kind}_{split}.jsonl").read_bytes()
                       for kind in ("sft", "dpo", "grpo") for split in SPLITS)
    assert b"previous" not in streams
    assert not [identifier for identifier in opaque if identifier.encode() in streams]


def test_packaging_refuses_multi_dataset_assignment(dataset, tmp_path, capsys):
    names = ("shared/es-ES/sectioned-table", "shared/en-US/sectioned-table")
    splits = tmp_path / "plan"
    assert plan(dataset, names, splits, policy()) == 0
    capsys.readouterr()
    for position, name in enumerate(names):
        package = tmp_path / f"package-{position}"
        assert package_main(["--dataset", str(dataset(name).root),
                             "--evaluation-splits", str(splits / "evaluation_splits.json"),
                             "--output", str(package)]) == 1
        assert "Packaging supports single-dataset split plans only" in capsys.readouterr().err
        assert not package.exists()
