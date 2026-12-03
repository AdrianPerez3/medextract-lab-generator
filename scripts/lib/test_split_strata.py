"""Stratum denominators and availability for evaluation split plans (Day 17, E2).

Every dataset here is a fictional synthetic cohort. Report IDs repeat across renderings, so a report is identified by
``(source_scope, report_id)``.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil

import pytest

import generate_complete_synthetic as generator
from scripts.audit_evaluation_artifacts import audit_dataset
from scripts.build_evaluation_splits import main
from scripts.lib.evaluation_source import PdfSplitSource
from scripts.lib.evaluation_splits import SplitRecord, SplitRow, _policy, build_splits, canonical_bytes, content_sha256
from scripts.lib.split_strata import AXES, DEFAULT_MIN_STRATUM_GROUPS, source_strata, stratum_report
from scripts.package_training_data import main as package_main


ROUTINE, ABSENT = "coherent-routine-v1", "glucose-absent-repeat-v1"
SPLITS = ("train", "val", "test")
RENDERINGS = (("es-ES", "sectioned-table"), ("es-ES", "stacked-panel"),
              ("en-US", "sectioned-table"), ("en-US", "stacked-panel"))
CASES = 6  # coherent-routine-v1 case indexes 4 and 5 print scheduled absences
# name -> (scenario, case namespace, seed, cases, profile, family)
RUNS = {
    **{f"shared/{profile}/{family}": (ROUTINE, "d17-strata", 42, CASES, profile, family)
       for profile, family in RENDERINGS},
    "absent/es-ES": (ABSENT, "d17-strata-absent", 42, 3, "es-ES", "sectioned-table"),
}
SHARED = tuple(f"shared/{profile}/{family}" for profile, family in RENDERINGS)

# Recorded with commit 966dca0's scripts/lib/evaluation_splits.py (`git archive 966dca0 scripts`), on 2026-12-02 with
# this interpreter: the normalized default policy, its digest, and content_sha256 of the receipt and the assignments
# that build_splits gives for SYNTHETIC below with the policy {"schema_version": 1} and seed 173.
_DEFAULT_POLICY = {"schema_version": 1, "fractions": {"train": 80, "val": 10, "test": 10},
                   "min_groups": {"train": 1, "val": 1, "test": 10}, "min_primary_groups": 10,
                   "joint_holdout": False, "holdouts": []}
_DEFAULT_POLICY_SHA256 = "d848c8abe3fd36a719eb99f6b256782044106bf6f5bcf779afbed572a63c5849"
_SYNTHETIC_RECEIPT_SHA256 = "3d7436afe93c4471e31c3ec1d16510289f64261490a38c943477ac3069cafef7"
_SYNTHETIC_ASSIGNMENTS_SHA256 = "c1f0201e310225bbfc5a556dcdc482485ddec8ebdf098c37274e656fb2b34961"


def tag(value):
    return sha256(value.encode()).hexdigest()


def record(name, *, scope="run-a", case=None, profile=None, family=None, layout=None, rows=1):
    """One fictional report; renderings of one case share its case, episode, specimen and observation IDs."""
    case = case or name
    items = tuple(SplitRow(f"obs-{case}-{index}", f"specimen-{case}", "2345-7", "Glucosa", "mg/dL", "90")
                  for index in range(rows))
    return SplitRecord(scope, name, "case-" + case, "episode-" + case, items, tag("visible" + scope + name),
                       tag("normalized" + scope + name), 1, identity_scope="cohort", template_family_id=family,
                       report_profile=profile, layout_id=layout, layout_revision=None if layout is None else "1")


def rendering(case, profile, family, *, rows=2):
    return record(case, scope=f"{profile}/{family}", case=case, profile=profile, family=family,
                  layout=f"{family}-standard", rows=rows)


def synthetic():
    return [record(f"r{number:02d}", profile=("es-ES", "en-US")[number % 2], family="sectioned-table",
                   layout="sectioned-table", rows=1 + number % 3) for number in range(30)]


def policy(*holdouts, train=80, val=10, test=10, **extra):
    return {"schema_version": 1, "fractions": {"train": train, "val": val, "test": test},
            "min_groups": {"train": int(train > 0), "val": int(val > 0), "test": int(test > 0)},
            "min_primary_groups": 1, "holdouts": list(holdouts), **extra}


def quantities(records):
    return {item.key: ("quantity",) * len(item.rows) for item in records}


def scenarios(records, scenario=ROUTINE):
    return {item.source_scope: scenario for item in records}


def placed(key, group, split):
    return {"source_scope": key[0], "report_id": key[1], "group_id": tag(group), "split": split}


def counts(components, reports, rows):
    return {"components": components, "reports": reports, "rows": rows}


# --- The report itself ---------------------------------------------------------------------------------------------

def test_strata_count_independent_components_not_reports():
    records = [rendering(f"c{number}", profile, family) for number in range(CASES) for profile, family in RENDERINGS]
    result = build_splits(records, split_policy=policy(train=100, val=0, test=0), seed=173)
    assert result.receipt["components"] == CASES and len(result.assignments) == 4 * CASES
    report = stratum_report(result.assignments, records, quantities(records), minimum=10,
                            scenarios=scenarios(records))
    assert report["axes"] == list(AXES) == ["report_profile", "template_family_id", "layout_id", "scenario",
                                            "result_kind"]
    train = report["partitions"]["train"]
    assert train["scenario"] == {ROUTINE: counts(CASES, 4 * CASES, 8 * CASES)}
    assert train["result_kind"] == {"quantity": counts(CASES, 4 * CASES, 8 * CASES)}
    half = counts(CASES, 2 * CASES, 4 * CASES)
    assert train["report_profile"] == {"en-US": half, "es-ES": half}
    assert train["template_family_id"] == {"sectioned-table": half, "stacked-panel": half}
    assert train["layout_id"] == {"sectioned-table-standard": half, "stacked-panel-standard": half}
    assert all(report["partitions"][split] == dict.fromkeys(AXES, {}) for split in ("val", "test", "quarantine"))

    # The four renderings of one case are one independent component in every stratum they share.
    case = [item for item in records if item.case_id == "case-c0"]
    keys = {item.key for item in case}
    alone = stratum_report([row for row in result.assignments if (row["source_scope"], row["report_id"]) in keys],
                           case, quantities(case), minimum=1, scenarios=scenarios(case))["partitions"]["train"]
    assert alone["scenario"] == {ROUTINE: counts(1, 4, 8)}
    assert alone["report_profile"] == {"en-US": counts(1, 2, 4), "es-ES": counts(1, 2, 4)}


def test_undercovered_stratum_is_unavailable_with_reason():
    spanish = [record(f"e{number:02d}", profile="es-ES", family="sectioned-table") for number in range(22)]
    american = [record(f"u{number}", profile="en-US", family="stacked-panel") for number in range(4)]
    legacy = [record("legacy", family="legacy-table")]  # no profile: counted on the axes it has only
    records = [*spanish, *american, *legacy]
    split_of = {**{item.key: "train" for item in spanish[:12]}, **{item.key: "test" for item in spanish[12:]},
                **{item.key: "test" for item in american[:3]}, american[3].key: "val", legacy[0].key: "train"}
    assignments = [placed(item.key, item.case_id, split_of[item.key]) for item in records]
    report = stratum_report(assignments, records, quantities(records), minimum=10, scenarios=scenarios(records))
    assert report["min_stratum_groups"] == 10
    assert set(report["availability"]) == {"val", "test"}
    test, val = report["availability"]["test"], report["availability"]["val"]
    assert test["report_profile"] == {
        "es-ES": {"available": True, "components": 10, "minimum": 10, "reason": None},
        "en-US": {"available": False, "components": 3, "minimum": 10, "reason": "insufficient_components"},
    }
    assert val["report_profile"] == {
        "es-ES": {"available": False, "components": 0, "minimum": 10, "reason": "no_components"},
        "en-US": {"available": False, "components": 1, "minimum": 10, "reason": "insufficient_components"},
    }
    # A stratum seen only in train is listed for evaluation, with no components.
    assert test["template_family_id"]["legacy-table"] == {
        "available": False, "components": 0, "minimum": 10, "reason": "no_components"}
    assert test["template_family_id"]["sectioned-table"]["available"] is True
    assert test["scenario"] == {ROUTINE: {"available": True, "components": 13, "minimum": 10, "reason": None}}
    assert report["partitions"]["train"]["report_profile"] == {"es-ES": counts(12, 12, 12)}
    assert report["partitions"]["train"]["template_family_id"]["legacy-table"] == counts(1, 1, 1)
    assert report["partitions"]["train"]["scenario"][ROUTINE] == counts(13, 13, 13)
    # The same denominators are available under a lower minimum.
    lower = stratum_report(assignments, records, quantities(records), minimum=3, scenarios=scenarios(records))
    assert lower["availability"]["test"]["report_profile"]["en-US"] == {
        "available": True, "components": 3, "minimum": 3, "reason": None}
    assert lower["partitions"] == report["partitions"]


def test_result_kind_rows_are_counted_per_partition():
    records = [record(f"k{number}", rows=3) for number in range(6)]
    kinds = {records[0].key: ("quantity", "absent", "absent"), records[1].key: ("quantity",) * 3,
             records[2].key: ("censored", "quantity", "quantity"), records[3].key: ("absent", "quantity", "absent"),
             records[4].key: ("quantity", "quantity", "censored"), records[5].key: ("quantity",) * 3}
    # Reports 0 and 1 are one component in train; 2 is another in train; 3 and 4 share a test component; 5 is in val.
    layout = {0: ("g01", "train"), 1: ("g01", "train"), 2: ("g2", "train"), 3: ("g34", "test"), 4: ("g34", "test"),
              5: ("g5", "val")}
    assignments = [placed(records[index].key, *layout[index]) for index in range(6)]
    report = stratum_report(assignments, records, kinds, minimum=1, scenarios=scenarios(records))
    by_kind = {split: report["partitions"][split]["result_kind"] for split in (*SPLITS, "quarantine")}
    assert by_kind["train"] == {"quantity": counts(2, 3, 6), "absent": counts(1, 1, 2), "censored": counts(1, 1, 1)}
    assert by_kind["test"] == {"quantity": counts(1, 2, 3), "absent": counts(1, 1, 2), "censored": counts(1, 1, 1)}
    assert by_kind["val"] == {"quantity": counts(1, 1, 3)}
    assert by_kind["quarantine"] == {}
    # Reports and rows by result kind add up to the partition's own reports and rows on a metadata axis.
    for split in SPLITS:
        rows = sum(entry["rows"] for entry in by_kind[split].values())
        assert rows == report["partitions"][split]["scenario"][ROUTINE]["rows"]
    assert report["availability"]["val"]["result_kind"] == {
        "absent": {"available": False, "components": 0, "minimum": 1, "reason": "no_components"},
        "censored": {"available": False, "components": 0, "minimum": 1, "reason": "no_components"},
        "quantity": {"available": True, "components": 1, "minimum": 1, "reason": None},
    }


def test_quarantined_components_never_count_toward_availability():
    held = [record(f"q{number}", profile="es-ES") for number in range(3)]
    tested = [record(f"t{number}", profile="es-ES") for number in range(2)]
    trained = [record(f"d{number}", profile="es-ES") for number in range(4)]
    records = [*held, *tested, *trained]
    assignments = [{**placed(item.key, item.case_id, "quarantine"), "reason": "conflicting_holdouts"} for item in held]
    assignments += [placed(item.key, item.case_id, "test") for item in tested]
    assignments += [placed(item.key, item.case_id, "train") for item in trained]
    report = stratum_report(assignments, records, quantities(records), minimum=3, scenarios=scenarios(records))
    for axis, value in (("report_profile", "es-ES"), ("scenario", ROUTINE), ("result_kind", "quantity")):
        assert report["partitions"]["quarantine"][axis] == {value: counts(3, 3, 3)}
        assert report["partitions"]["test"][axis] == {value: counts(2, 2, 2)}
        assert report["availability"]["test"][axis] == {value: {
            "available": False, "components": 2, "minimum": 3, "reason": "insufficient_components"}}
        assert report["availability"]["val"][axis] == {value: {
            "available": False, "components": 0, "minimum": 3, "reason": "no_components"}}


def test_default_policy_and_receipt_unchanged_without_minimum():
    default = _policy({"schema_version": 1})
    assert default == _DEFAULT_POLICY and "min_stratum_groups" not in default
    assert content_sha256(default) == _DEFAULT_POLICY_SHA256
    assert DEFAULT_MIN_STRATUM_GROUPS == 10
    result = build_splits(synthetic(), split_policy={"schema_version": 1}, seed=173)
    assert result.receipt["eligible"] is True
    assert content_sha256(result.receipt) == _SYNTHETIC_RECEIPT_SHA256
    assert content_sha256(list(result.assignments)) == _SYNTHETIC_ASSIGNMENTS_SHA256

    # With the key, the normalized policy carries it, replays to itself, and changes nothing but the policy binding.
    bound = _policy({"schema_version": 1, "min_stratum_groups": 3})
    assert bound == {**_DEFAULT_POLICY, "min_stratum_groups": 3} and _policy(bound) == bound
    explicit = build_splits(synthetic(), split_policy={"schema_version": 1, "min_stratum_groups": 3}, seed=173)
    assert explicit.assignments == result.assignments
    differing = {key for key in result.receipt.keys() | explicit.receipt.keys()
                 if result.receipt.get(key) != explicit.receipt.get(key)}
    assert differing == {"policy", "policy_sha256"}
    for value in (0, -1, True, 2.0, "10", None):
        with pytest.raises(ValueError, match="min_stratum_groups"):
            _policy({"schema_version": 1, "min_stratum_groups": value})


def test_stratum_report_is_order_independent():
    records = [rendering(f"c{number}", profile, family, rows=1 + number % 3)
               for number in range(12) for profile, family in RENDERINGS[:3]]
    kinds = {item.key: tuple("absent" if (index + len(item.report_id)) % 4 == 0 else "quantity"
                             for index in range(len(item.rows))) for item in records}
    result = build_splits(records, split_policy=policy(train=60, val=20, test=20), seed=173)
    expected = canonical_bytes(stratum_report(result.assignments, records, kinds, minimum=2,
                                              scenarios=scenarios(records)))
    shuffler = random.Random(173)
    for _ in range(5):
        shuffled_records, shuffled_rows = list(records), list(result.assignments)
        shuffler.shuffle(shuffled_records)
        shuffler.shuffle(shuffled_rows)
        shuffled_kinds = dict(sorted(kinds.items(), key=lambda _: shuffler.random()))
        assert canonical_bytes(stratum_report(shuffled_rows, shuffled_records, shuffled_kinds, minimum=2,
                                              scenarios=scenarios(shuffled_records))) == expected


def test_stratum_report_rejects_inconsistent_inputs():
    records = [record(f"r{number}", profile="es-ES", rows=2) for number in range(3)]
    rows = [placed(item.key, item.case_id, "train") for item in records]
    kinds = quantities(records)
    cases = [
        (rows[:2], records, kinds, {}, "cover"),
        ([*rows, placed(("run-a", "extra"), "extra", "train")], records, kinds, {}, "cover"),
        ([*rows, rows[0]], records, kinds, {}, "more than once"),
        (rows, [*records, records[0]], kinds, {}, "more than once"),
        ([{**rows[0], "split": "holdout"}, *rows[1:]], records, kinds, {}, "partition"),
        ([{**rows[0], "group_id": ""}, *rows[1:]], records, kinds, {}, "group"),
        ([{key: value for key, value in rows[0].items() if key != "split"}, *rows[1:]], records, kinds, {}, "split"),
        ([{**rows[0], "group_id": rows[1]["group_id"], "split": "test"}, *rows[1:]], records, kinds, {},
         "more than one partition"),
        (rows, records, {**kinds, records[0].key: ("quantity",)}, {}, "result kind"),
        (rows, records, {**kinds, records[0].key: ("quantity", "number")}, {}, "result kind"),
        (rows, records, {key: value for key, value in kinds.items() if key != records[0].key}, {}, "result kind"),
        (rows, records, kinds, {"minimum": 0}, "minimum"),
        (rows, records, kinds, {"minimum": True}, "minimum"),
        (rows, records, kinds, {"scenarios": {}}, "scenario"),
    ]
    for assignments, items, row_kinds, options, message in cases:
        options = {"minimum": 10, "scenarios": scenarios(records), **options}
        with pytest.raises(ValueError, match=message):
            stratum_report(assignments, items, row_kinds, **options)
    # Without scenario metadata the scenario axis stays empty, like an unprofiled report on the profile axis.
    plain = stratum_report(rows, records, kinds, minimum=10)
    assert plain["partitions"]["train"]["scenario"] == {} and plain["availability"]["test"]["scenario"] == {}


# --- The planner writes split_strata.json --------------------------------------------------------------------------

@dataclass(frozen=True)
class Dataset:
    root: Path
    audit: Path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Generate and E1-audit each named run once, on first use."""
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("The independent PDF audit requires Poppler")
    base = tmp_path_factory.mktemp("d17-strata")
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


def plan(dataset, names, output, settings):
    config = output.with_name(output.name + "-policy.json")
    config.write_text(json.dumps(settings), encoding="utf-8")
    argv = ["--policy", str(config), "--output", str(output), "--seed", "173"]
    for name in names:
        argv += ["--dataset", str(dataset(name).root), "--audit-receipt", str(dataset(name).audit)]
    return main(argv)


def read(path):
    return json.loads(path.read_bytes())


def labelled(dataset, names):
    """(source_scope, report_id) -> (manifest record, normalized label), from the datasets themselves."""
    entries = {}
    for name in names:
        source = PdfSplitSource.read(dataset(name).root)
        for raw, item in zip(source.records(), source.split_records(), strict=True):
            entries[item.key] = (raw, read(source.root / raw["normalized_ground_truth"]))
    return entries


def test_strata_file_is_deterministic_and_order_independent(dataset, tmp_path):
    names = SHARED[:3]
    first, second, reverse = (tmp_path / name for name in ("first", "second", "reverse"))
    assert plan(dataset, names, first, policy()) == 0
    assert plan(dataset, names, second, policy()) == 0
    assert plan(dataset, tuple(reversed(names)), reverse, policy()) == 0
    assert {path.name for path in first.iterdir()} == {"evaluation_splits.json", "split_receipt.json",
                                                       "split_strata.json"}
    assert (first / "split_strata.json").read_bytes() == (second / "split_strata.json").read_bytes()
    strata, reversed_strata = read(first / "split_strata.json"), read(reverse / "split_strata.json")
    assert strata["partitions"] == reversed_strata["partitions"]
    assert strata["availability"] == reversed_strata["availability"]
    for directory in (first, reverse):
        document, receipt = read(directory / "split_strata.json"), read(directory / "split_receipt.json")
        assert document["split_strata_schema_version"] == 1
        assert document["sources"] == receipt["sources"] and "source" not in document
        assert {key: document[key] for key in ("seed", "input_sha256", "policy_sha256", "assignment_sha256")} == {
            key: receipt[key] for key in ("seed", "input_sha256", "policy_sha256", "assignment_sha256")}
        assert document["assignment_sha256"] == sha256((directory / "evaluation_splits.json").read_bytes()).hexdigest()
        assert document["split_receipt_sha256"] == sha256((directory / "split_receipt.json").read_bytes()).hexdigest()
        assert "strata" not in (directory / "split_receipt.json").read_text()
    assert strata["sources"] != reversed_strata["sources"]


def test_cli_strata_count_linked_renderings_once(dataset, tmp_path):
    output = tmp_path / "plan"
    assert plan(dataset, SHARED, output, policy()) == 0
    strata = read(output / "split_strata.json")
    entries = labelled(dataset, SHARED)
    cases, reports = defaultdict(set), Counter()
    for row in read(output / "evaluation_splits.json")["assignments"]:
        raw, _ = entries[row["source_scope"], row["report_id"]]
        cases[row["split"]].add(raw["case_id"])
        reports[row["split"]] += 1
    assert sum(len(found) for found in cases.values()) == CASES
    for split in SPLITS:
        components = len(cases[split])
        scenario = strata["partitions"][split]["scenario"]
        assert ({name: {"components": entry["components"], "reports": entry["reports"]}
                 for name, entry in scenario.items()}
                == ({ROUTINE: {"components": components, "reports": 4 * components}} if components else {}))
        for axis in ("report_profile", "template_family_id"):
            assert all(entry["components"] == components and entry["reports"] == 2 * components
                       for entry in strata["partitions"][split][axis].values())
        assert reports[split] == 4 * components
    assert strata["min_stratum_groups"] == 10
    assert strata["availability"]["test"]["report_profile"]["en-US"] == {
        "available": False, "components": len(cases["test"]), "minimum": 10, "reason": "insufficient_components"}


@pytest.mark.parametrize(("name", "fractions"), [("shared/es-ES/sectioned-table", (80, 10, 10)),
                                                 ("absent/es-ES", (100, 0, 0))])
def test_cli_result_kinds_come_from_the_normalized_labels(dataset, tmp_path, name, fractions):
    train, val, test = fractions
    output = tmp_path / "plan"
    assert plan(dataset, [name], output, policy(train=train, val=val, test=test)) == 0
    strata, receipt = read(output / "split_strata.json"), read(output / "split_receipt.json")
    assert strata["source"] == receipt["source"] and "sources" not in strata
    entries = labelled(dataset, [name])
    expected = {split: defaultdict(lambda: [set(), 0, 0]) for split in (*SPLITS, "quarantine")}
    for row in read(output / "evaluation_splits.json")["assignments"]:
        _, label = entries[row["source_scope"], row["report_id"]]
        for kind, rows in Counter(item["result"]["kind"] for item in label["results"]).items():
            entry = expected[row["split"]][kind]
            entry[0].add(row["group_id"])
            entry[1] += 1
            entry[2] += rows
    for split, by_kind in expected.items():
        assert strata["partitions"][split]["result_kind"] == {
            kind: counts(len(groups), reports, rows) for kind, (groups, reports, rows) in by_kind.items()}
        assert all(entry["rows"] == receipt["partitions"][split]["rows"]
                   for entry in strata["partitions"][split]["scenario"].values())
    absent_rows = sum(by_kind["absent"][2] for by_kind in expected.values() if "absent" in by_kind)
    assert absent_rows > 0
    assert set(strata["partitions"]["train"]["scenario"]) == {RUNS[name][0]}


def test_cli_mixed_scenarios_read_kinds_and_scenario_from_their_own_dataset(dataset, tmp_path):
    # Both datasets issue RPT_000000..RPT_000005, so a lookup in the wrong dataset cannot go unnoticed.
    for names in ((SHARED[0], "absent/es-ES"), ("absent/es-ES", SHARED[0])):
        output = tmp_path / "-".join(name.replace("/", "-") for name in names)
        assert plan(dataset, names, output, policy()) == 0
        strata = read(output / "split_strata.json")
        owner = {key: name for name in names for key in labelled(dataset, [name])}
        entries = labelled(dataset, names)
        scenario_axis = {split: defaultdict(lambda: [set(), 0, 0]) for split in (*SPLITS, "quarantine")}
        kind_axis = {split: defaultdict(lambda: [set(), 0, 0]) for split in (*SPLITS, "quarantine")}
        absent_by_dataset = Counter()
        for row in read(output / "evaluation_splits.json")["assignments"]:
            key = row["source_scope"], row["report_id"]
            assert names[row["dataset"]] == owner[key]
            _, label = entries[key]
            kinds = Counter(item["result"]["kind"] for item in label["results"])
            absent_by_dataset[owner[key]] += kinds["absent"]
            for axis, value, rows in [(scenario_axis, RUNS[owner[key]][0], len(label["results"])), *(
                    (kind_axis, kind, count) for kind, count in kinds.items())]:
                entry = axis[row["split"]][value]
                entry[0].add(row["group_id"])
                entry[1] += 1
                entry[2] += rows
        for split in (*SPLITS, "quarantine"):
            for axis, expected in (("scenario", scenario_axis[split]), ("result_kind", kind_axis[split])):
                assert strata["partitions"][split][axis] == {
                    value: counts(len(groups), reports, rows) for value, (groups, reports, rows) in expected.items()}
        assert all(absent_by_dataset[name] > 0 for name in names)
        assert sum(entry["rows"] for split in SPLITS
                   for entry in [strata["partitions"][split]["result_kind"].get("absent", counts(0, 0, 0))]) == (
            sum(absent_by_dataset.values()))
        found = {value: sum(strata["partitions"][split]["scenario"].get(value, counts(0, 0, 0))["reports"]
                            for split in SPLITS) for value in (ROUTINE, ABSENT)}
        assert found == {ROUTINE: CASES, ABSENT: 2 * RUNS["absent/es-ES"][3]}


def test_source_strata_reads_kinds_in_row_order_and_rejects_unlabelled_rows(dataset):
    source = PdfSplitSource.read(dataset("shared/es-ES/sectioned-table").root)
    records = list(source.split_records())
    owners = dict.fromkeys((item.key for item in records), 0)
    row_kinds, found = source_strata([source], records, owners)
    assert found == {records[0].source_scope: ROUTINE}
    for raw, item in zip(source.records(), records, strict=True):
        by_id = {entry["observation_id"]: entry["result"]["kind"]
                 for entry in read(source.root / raw["normalized_ground_truth"])["results"]}
        assert row_kinds[item.key] == tuple(by_id[row.observation_id] for row in item.rows)
    first = records[0]
    stray = replace(first, rows=(replace(first.rows[0], observation_id="obs-not-in-the-labels"), *first.rows[1:]))
    with pytest.raises(ValueError, match="do not match the rows"):
        source_strata([source], [stray, *records[1:]], owners)
    with pytest.raises(ValueError, match="do not match the rows"):
        source_strata([source], [replace(first, rows=first.rows[1:]), *records[1:]], owners)


def test_cli_policy_minimum_sets_availability_and_still_packages(dataset, tmp_path):
    name = "shared/es-ES/sectioned-table"
    default, lowered = tmp_path / "default", tmp_path / "lowered"
    assert plan(dataset, [name], default, policy()) == 0
    assert plan(dataset, [name], lowered, policy(min_stratum_groups=1)) == 0
    assert "min_stratum_groups" not in read(default / "split_receipt.json")["policy"]
    receipt = read(lowered / "split_receipt.json")
    assert receipt["policy"]["min_stratum_groups"] == 1
    assert (read(default / "evaluation_splits.json")["assignments"]
            == read(lowered / "evaluation_splits.json")["assignments"])
    before, after = read(default / "split_strata.json"), read(lowered / "split_strata.json")
    assert (before["min_stratum_groups"], after["min_stratum_groups"]) == (10, 1)
    assert before["partitions"] == after["partitions"]
    for split in ("val", "test"):
        assert before["availability"][split]["scenario"][ROUTINE] == {
            "available": False, "components": 1, "minimum": 10, "reason": "insufficient_components"}
        assert after["availability"][split]["scenario"][ROUTINE] == {
            "available": True, "components": 1, "minimum": 1, "reason": None}
    # The frozen-replay packaging check accepts a policy that carries the key; the strata file is not part of it.
    package = tmp_path / "package"
    assert package_main(["--dataset", str(dataset(name).root), "--evaluation-splits",
                         str(lowered / "evaluation_splits.json"), "--output", str(package)]) == 0
    # An ineligible plan publishes only its diagnostic receipt.
    held = tmp_path / "held"
    assert plan(dataset, [name], held, policy({"split": "test", "by": "profile", "values": ["es-ES"]})) == 2
    assert {path.name for path in held.iterdir()} == {"split_receipt.json"}
