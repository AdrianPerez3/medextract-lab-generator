"""Independent group crossing verifier for evaluation split plans (E2).

This is a second implementation of the contract in ``docs/benchmarks/split-policy.md``. It uses the standard library
only and imports nothing from the split builder or the packager. It re-derives every hard relation from the dataset
files themselves: ``reports.jsonl``, ``metadata.json``, the visible labels, the normalized labels (``results`` and
``previous_results``) and the PDF bytes. It then computes its own union-find components and checks a plan against
them:

- every component sits in exactly one partition (``quarantine`` counts as one), so no relation key crosses;
- every declared holdout (family, profile, exact alias key, and the alias fingerprint) is honoured;
- with a packaged output, every SFT, DPO and GRPO record references only images of reports assigned to its own split.

Reports are identified by ``(dataset, report_id)``, because report IDs repeat across the datasets of one plan.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable, Sequence
from unicodedata import combining, normalize


RECEIPT_SCHEMA_VERSION = 1
VERIFIER = "independent-union-find-v1"
PARTITIONS = ("train", "val", "test", "quarantine")
SPLITS = ("train", "val", "test")
RELATIONS = ("report", "replaces_report_id", "case", "episode", "specimen", "observation",
             "pdf_bytes", "visible_target", "normalized_target")
PRINTED_FIELDS = ("test_name", "value", "unit", "reference_range", "flag", "panel")
STREAMS = ("sft", "dpo", "grpo")
EXAMPLES = 20  # named examples kept per relation or check; the counts are always complete

_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IMAGE = re.compile(r"images/([^/]+)/([^/]+)_p([0-9]{3,})\.png")
_POLICY_KEYS = frozenset(("schema_version", "fractions", "min_groups", "min_primary_groups", "holdouts",
                          "joint_holdout", "min_stratum_groups", "allocation"))
_AXES = ("alias", "family", "profile")
_PRESENTATION = ("report_profile", "template_family_id", "layout_id", "layout_revision")
# Package finding -> its count in package_checks; any nonzero count fails the package.
_PACKAGE_FINDINGS = {
    "image_crossing": "image_crossings", "split_directory_mismatch": "split_directory_mismatches",
    "unknown_image_report": "unknown_image_reports", "malformed_image_path": "malformed_image_paths",
    "page_out_of_range": "pages_out_of_range", "missing_image_file": "missing_image_files",
    "image_file_crossing": "image_file_crossings", "unexpected_image_file": "unexpected_image_files",
    "image_content_crossing": "image_content_crossings", "index_crossing": "index_crossings",
    "index_pdf_mismatch": "index_pdf_mismatches", "missing_stream": "missing_streams",
    "missing_example_index": "missing_example_index",
}


class VerificationInputError(ValueError):
    """The inputs cannot be verified: unreadable, malformed, or not the plan's own datasets or policy."""


def _require(condition, message):
    if not condition:
        raise VerificationInputError(message)


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _strict_json(data: bytes, what: str):
    def unique(pairs):
        members = dict(pairs)
        _require(len(members) == len(pairs), f"Duplicate JSON member in {what}")
        return members

    def finite(token):
        raise VerificationInputError(f"Non-finite number in {what}: {token}")

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=finite)
    except UnicodeDecodeError as error:
        raise VerificationInputError(f"{what} is not UTF-8") from error
    except json.JSONDecodeError as error:
        raise VerificationInputError(f"{what} is not valid JSON: {error.msg}") from error
    except RecursionError as error:
        raise VerificationInputError(f"{what} is nested too deeply to read") from error


def _object(data: bytes, what: str) -> dict:
    value = _strict_json(data, what)
    _require(isinstance(value, dict), f"{what} must be a JSON object")
    return value


def _text(container: dict, field: str, what: str) -> str:
    value = container.get(field)
    _require(isinstance(value, str) and bool(value.strip()), f"{what} needs a nonblank {field}")
    return value


def alias_key(name: str) -> str:
    """NFKC, case folding and whitespace folding, as the contract defines an alias key."""
    return " ".join(normalize("NFKC", name).casefold().split())


def alias_fingerprint(key: str) -> str:
    """The second alias fingerprint: drop combining marks and treat punctuation as separators."""
    letters = (char for char in normalize("NFKD", key) if not combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in letters).split())


# --- Reading datasets ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Report:
    """One issued report and the hard relation keys it owns."""

    dataset: int
    report_id: str
    source_scope: str
    pages: int
    profile: str | None
    family: str | None
    replaces: str | None
    aliases: frozenset[str]
    keys: frozenset[tuple[str, ...]]

    @property
    def name(self) -> tuple[int, str]:
        return self.dataset, self.report_id


@dataclass(frozen=True)
class Dataset:
    index: int
    root: Path
    source: dict
    reports: tuple[Report, ...]


def _regular_file(root: Path, relative: str) -> Path:
    _require(isinstance(relative, str) and relative and not Path(relative).is_absolute(),
             f"Invalid artifact path {relative!r}")
    location = (root / relative).resolve()
    _require(location.is_relative_to(root) and location.is_file(), f"Missing or outside artifact {relative}")
    return location


def _artifact(root: Path, entry: dict, role: str, what: str) -> bytes:
    relative = _text(entry, role, what)
    recorded = entry["sha256"].get(relative)
    _require(isinstance(recorded, str) and _SHA256.fullmatch(recorded) is not None,
             f"{what} records no SHA-256 for {relative}")
    data = _regular_file(root, relative).read_bytes()
    _require(digest(data) == recorded, f"{relative} differs from its manifest SHA-256")
    return data


def _typed_result(result, what: str) -> dict:
    """The typed result as labelled; decimals keep their printed precision, as the contract requires."""
    _require(isinstance(result, dict) and isinstance(result.get("kind"), str), f"{what} has no typed result")
    for field in ("decimal", "limit_decimal"):
        if field in result:
            _require(isinstance(result[field], str) and _DECIMAL.fullmatch(result[field]) is not None,
                     f"{what} has an invalid {field}")
    return result


def _report_keys(root: Path, entry: dict, namespace: str, scope: str, what: str):
    """Recompute one report's hard keys and alias keys from its PDF bytes and labels."""
    pdf = _artifact(root, entry, "pdf", what)
    visible = _object(_artifact(root, entry, "ground_truth", what), f"{what} visible label").get("results")
    label = _object(_artifact(root, entry, "normalized_ground_truth", what), f"{what} normalized label")
    current, previous = label.get("results"), label.get("previous_results", [])
    _require(isinstance(visible, list) and visible and isinstance(current, list) and isinstance(previous, list),
             f"{what} labels need nonempty results lists")
    by_id = {}
    for item in (*current, *previous):
        _require(isinstance(item, dict), f"{what} has a malformed normalized observation")
    for item in current:
        observation = _text(item, "observation_id", what)
        _require(observation not in by_id, f"{what} repeats observation {observation}")
        by_id[observation] = item
    printed, typed, aliases, seen = [], [], set(), set()
    for row in visible:
        _require(isinstance(row, dict), f"{what} has a malformed visible row")
        observation = _text(row, "observation_id", what)
        _require(observation in by_id and observation not in seen and row.get("loinc") == by_id[observation].get(
            "loinc"), f"{what} visible row {observation} does not join one normalized observation")
        seen.add(observation)
        for field in PRINTED_FIELDS:
            _require(field in row and (isinstance(row[field], str) or (field == "flag" and row[field] is None)),
                     f"{what} visible row {observation} lacks printed {field}")
        printed.append({field: row[field] for field in PRINTED_FIELDS})
        typed.append([_text(by_id[observation], "loinc", what), _typed_result(by_id[observation].get("result"), what)])
        aliases.add(alias_key(row["test_name"]))
    _require(seen == by_id.keys(), f"{what} has normalized observations that are never printed")

    keys = {("report", scope, entry["report_id"]), ("case", namespace, entry["case_id"]),
            ("episode", namespace, entry["episode_id"]), ("pdf_bytes", digest(pdf)),
            ("visible_target", digest(canonical({"results": printed}))),
            ("normalized_target", digest(canonical(typed)))}
    # The previous visit printed beside each result links the report through its own observation and specimen IDs.
    for item in (*current, *previous):
        keys.add(("observation", namespace, _text(item, "observation_id", what)))
        keys.add(("specimen", namespace, _text(item, "specimen_id", what)))
    return keys, aliases


def read_dataset(root: Path, index: int) -> Dataset:
    """Read one schema-v3 PDF dataset and recompute every report's hard relation keys."""
    try:
        root = Path(root).resolve(strict=True)
        metadata_raw = _regular_file(root, "metadata.json").read_bytes()
        manifest_raw = _regular_file(root, "reports.jsonl").read_bytes()
    except OSError as error:
        raise VerificationInputError(f"Dataset {index} cannot be read: {error}") from error
    meta = _object(metadata_raw, f"dataset {index} metadata.json")
    _require(meta.get("schema_version") == 3 and meta.get("format") == "pdf",
             f"Dataset {index} is not a schema-v3 PDF dataset")
    namespace = _text(meta, "case_namespace", f"dataset {index} metadata")
    scenario, seed, european = meta.get("scenario"), meta.get("seed"), meta.get("european")
    _require(isinstance(scenario, str) and type(seed) is int and type(european) is bool,
             f"Dataset {index} metadata lacks its scenario, seed or number format")
    # A report and its predecessor are scoped to their source run: the population, seed, scenario, number format and
    # presentation.
    run = [namespace, seed, scenario, european]
    entries = [_object(line, f"dataset {index} reports.jsonl line {number}")
               for number, line in enumerate(manifest_raw.splitlines(), 1)]
    _require(entries and meta.get("count") == len(entries), f"Dataset {index} manifest count differs from metadata")

    drafts = {}
    for entry in entries:
        report_id = _text(entry, "report_id", f"dataset {index} manifest")
        what = f"dataset {index} report {report_id}"
        _require(report_id not in drafts, f"Dataset {index} repeats report {report_id}")
        for field in ("case_id", "episode_id"):
            _text(entry, field, what)
        _require(type(entry.get("pages")) is int and entry["pages"] >= 1 and isinstance(entry.get("sha256"), dict),
                 f"{what} lacks its page count or artifact digests")
        # A profiled run records its whole presentation on every report; an unprofiled preview records none of it.
        presentation = [entry.get(field) for field in _PRESENTATION] if "report_profile" in entry else []
        scope = digest(canonical([*run, *presentation]))
        replaces = entry.get("replaces_report_id")
        _require(replaces is None or (isinstance(replaces, str) and replaces.strip() and replaces != report_id),
                 f"{what} has an invalid replaces_report_id")
        keys, aliases = _report_keys(root, entry, namespace, scope, what)
        drafts[report_id] = (entry, scope, presentation, replaces, keys, aliases)

    lineage = defaultdict(set)
    for report_id, (_, scope, _, replaces, _, _) in drafts.items():
        if replaces is not None:
            _require(replaces in drafts and drafts[replaces][1] == scope,
                     f"Dataset {index} report {report_id} replaces an unknown report {replaces}")
            link = ("replaces_report_id", scope, replaces)
            lineage[report_id].add(link)
            lineage[replaces].add(link)
    reports = tuple(
        Report(index, report_id, scope, entry["pages"], *(presentation[:2] if presentation else (None, None)),
               replaces, frozenset(aliases), frozenset(keys | lineage[report_id]))
        for report_id, (entry, scope, presentation, replaces, keys, aliases) in drafts.items())
    source = {"metadata_sha256": digest(metadata_raw), "reports_sha256": digest(manifest_raw)}
    return Dataset(index, root, source, reports)


# --- Components ----------------------------------------------------------------------------------------------------

def components(reports: Sequence[Report]) -> list[list[int]]:
    """Union-find over shared relation keys; each component lists report indexes in ascending order."""
    parent = list(range(len(reports)))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    first_owner = {}
    for index, report in enumerate(reports):
        for key in report.keys:
            other = first_owner.setdefault(key, index)
            left, right = find(index), find(other)
            if left != right:
                parent[max(left, right)] = min(left, right)
    members = defaultdict(list)
    for index in range(len(reports)):
        members[find(index)].append(index)
    return sorted(members.values())


# --- Policy --------------------------------------------------------------------------------------------------------

def normalize_policy(raw) -> dict:
    """The contract's normalized policy: defaults filled in and holdouts as sorted (split, by, value) rules."""
    _require(isinstance(raw, dict) and not raw.keys() - _POLICY_KEYS and type(raw.get("schema_version")) is int
             and raw["schema_version"] == 1, "Expected split policy schema version 1")
    fractions = raw.get("fractions", {"train": 80, "val": 10, "test": 10})
    _require(isinstance(fractions, dict) and fractions.keys() == set(SPLITS)
             and all(type(value) is int and value >= 0 for value in fractions.values()),
             "Policy fractions must give nonnegative integers for train, val and test")
    defaults = {"train": 1, "val": 1, "test": 10}
    minimum = raw.get("min_groups", {split: defaults[split] if fractions[split] else 0 for split in SPLITS})
    _require(isinstance(minimum, dict) and minimum.keys() == set(SPLITS)
             and all(type(value) is int and value >= 0 for value in minimum.values()),
             "Policy min_groups must give nonnegative integers for train, val and test")
    rules = raw.get("holdouts", [])
    _require(isinstance(rules, list), "Policy holdouts must be a list")
    held = set()
    for rule in rules:
        _require(isinstance(rule, dict) and rule.keys() == {"split", "by", "values"}
                 and rule["split"] in ("test", "val") and rule["by"] in _AXES and isinstance(rule["values"], list)
                 and rule["values"] and all(isinstance(value, str) and value.strip() for value in rule["values"]),
                 "Holdout rules need split (test or val), by (alias, family or profile) and nonblank values")
        held.update((rule["split"], rule["by"], alias_key(value) if rule["by"] == "alias" else value)
                    for value in rule["values"])
    policy = {"schema_version": 1, "fractions": fractions, "min_groups": minimum,
              "min_primary_groups": raw.get("min_primary_groups", 10),
              "joint_holdout": raw.get("joint_holdout", False), "holdouts": [list(rule) for rule in sorted(held)]}
    if "allocation" in raw:
        _require(raw["allocation"] in ("largest-component-first-v1", "largest-component-first-v2"),
                 "Invalid split allocation revision")
        policy["allocation"] = raw["allocation"]
    if "min_stratum_groups" in raw:  # an optional strata minimum; absent from the default policy and its digest
        strata = raw["min_stratum_groups"]
        _require(type(strata) is int and strata >= 1, "Policy min_stratum_groups must be a positive integer")
        policy["min_stratum_groups"] = strata
    return policy


# --- Checks --------------------------------------------------------------------------------------------------------

def _crossings(reports, placements):
    owners = defaultdict(list)
    for report in reports:
        if report.name in placements:
            for key in report.keys:
                owners[key].append(report)
    counts = Counter()
    named = defaultdict(list)
    for key, members in owners.items():
        partitions = {placements[report.name] for report in members}
        if len(partitions) > 1:
            counts[key[0]] += 1
            named[key[0]].append({"relation": key[0], "key": list(key[1:]), "partitions": sorted(partitions),
                                  "reports": sorted([report.dataset, report.report_id, placements[report.name]]
                                                    for report in members)})
    examples = [item for relation in RELATIONS
                for item in sorted(named[relation], key=lambda item: item["key"])[:EXAMPLES]]
    return {relation: counts[relation] for relation in RELATIONS}, examples


def _component_summary(reports, groups, placements):
    by_partition = Counter()
    split = []
    for members in groups:
        partitions = {placements[reports[index].name] for index in members if reports[index].name in placements}
        if len(partitions) == 1:
            by_partition[next(iter(partitions))] += 1
        elif len(partitions) > 1:
            split.append({"partitions": sorted(partitions),
                          "reports": sorted([reports[index].dataset, reports[index].report_id,
                                             placements.get(reports[index].name)] for index in members)})
    return {"count": len(groups), "largest_reports": max(map(len, groups), default=0),
            "by_partition": {partition: by_partition[partition] for partition in sorted(by_partition.keys()
                                                                                        | set(PARTITIONS))},
            "split": len(split), "split_examples": split[:EXAMPLES]}


def _assignment_checks(plan, schema, reports, groups, placements_out):
    """Map each assignment row onto a report and check coverage, scopes and group identities."""
    rows = plan.get("assignments")
    _require(isinstance(rows, list), "The plan has no assignments list")
    by_name = {report.name: report for report in reports}
    unknown, duplicate, scopes, partitions = [], [], [], []
    group_of = {}
    expected_fields = {"source_scope", "report_id", "group_id", "split"} | ({"dataset"} if schema == 2 else set())
    for row in rows:
        _require(isinstance(row, dict) and expected_fields <= row.keys() <= expected_fields | {"reason"}
                 and all(isinstance(row[field], str) for field in ("source_scope", "report_id", "group_id", "split"))
                 and (schema == 1 or type(row["dataset"]) is int), f"Malformed assignment row {row!r}")
        name = (row["dataset"] if schema == 2 else 0, row["report_id"])
        if name not in by_name:
            unknown.append(list(name))
            continue
        if name in placements_out:
            duplicate.append(list(name))
            continue
        placements_out[name] = row["split"]
        group_of[name] = row["group_id"]
        if row["source_scope"] != by_name[name].source_scope:
            scopes.append(list(name))
        if row["split"] not in PARTITIONS:
            partitions.append([*name, row["split"]])
    unassigned = sorted([*name] for name in by_name.keys() - placements_out.keys())

    # The plan's groups must be exactly these components, and each group ID must hash its sorted scoped reports.
    component_of = {}
    group_mismatches = group_id_mismatches = 0
    for number, members in enumerate(groups):
        names = [reports[index].name for index in members]
        ids = {group_of[name] for name in names if name in group_of}
        group_mismatches += len(ids) > 1
        expected = digest(canonical(sorted([reports[index].source_scope, reports[index].report_id]
                                           for index in members)))
        group_id_mismatches += any(value != expected for value in ids)
        for value in ids:
            component_of.setdefault(value, set()).add(number)
    group_mismatches += sum(len(numbers) > 1 for numbers in component_of.values())
    checks = {
        "rows": len(rows), "unknown_rows": unknown[:EXAMPLES], "unknown_row_count": len(unknown),
        "duplicate_rows": duplicate[:EXAMPLES], "duplicate_row_count": len(duplicate),
        "unassigned_reports": unassigned[:EXAMPLES], "unassigned_report_count": len(unassigned),
        "source_scope_mismatches": len(scopes), "invalid_partitions": partitions[:EXAMPLES],
        "invalid_partition_count": len(partitions), "group_mismatches": group_mismatches,
        "group_id_mismatches": group_id_mismatches,
    }
    checks["passed"] = not (unknown or duplicate or unassigned or scopes or partitions
                            or group_mismatches or group_id_mismatches)
    return checks


def check_holdouts(reports: Sequence[Report], placements: dict, rules: Iterable[Sequence[str]],
                   groups: Sequence[Sequence[int]]) -> list[dict]:
    """Check that every report matching a holdout sits in that holdout's split or in quarantine.

    A rule matches a report by its profile, its layout family or an exact alias key of one of its printed test names.
    For an alias rule, a report whose alias fingerprint matches must also be held or quarantined.
    """
    results = []
    for split, axis, value in rules:
        allowed = {split, "quarantine"}
        fingerprint = alias_fingerprint(value) if axis == "alias" else ""
        primary, near = [], []
        for report in reports:
            if axis == "alias":
                if value in report.aliases:
                    primary.append(report)
                if fingerprint and fingerprint in {alias_fingerprint(alias) for alias in report.aliases}:
                    near.append(report)
            elif (report.profile if axis == "profile" else report.family) == value:
                primary.append(report)
        placed = Counter(placements[report.name] for report in primary if report.name in placements)
        violations = sorted([report.dataset, report.report_id, placements[report.name]] for report in primary
                            if placements.get(report.name, split) not in allowed)
        near_violations = sorted([report.dataset, report.report_id, placements[report.name]] for report in near
                                 if placements.get(report.name, split) not in allowed)
        held = {report.name for report in primary}
        entry = {
            "holdout": [split, axis, value], "primary_reports": len(primary),
            "primary_components": sum(any(reports[index].name in held for index in members) for members in groups),
            "reports_by_partition": dict(sorted(placed.items())), "violations": len(violations),
            "examples": violations[:EXAMPLES],
        }
        if axis == "alias":
            entry.update(fingerprint_matches=len(near), fingerprint_violations=len(near_violations),
                         fingerprint_examples=near_violations[:EXAMPLES])
        else:
            entry["reports_without_metadata"] = sum(
                (report.profile if axis == "profile" else report.family) is None for report in reports)
        entry["passed"] = not violations and not near_violations
        results.append(entry)
    return results


def _jsonl(path: Path, what: str) -> list:
    records = []
    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        records.append(_object(line, f"{what} line {number}"))
    return records


def check_package(package: Path, reports: Sequence[Report], placements: dict, splits_sha256: str) -> dict:
    """Check a single-dataset package's streams, example index and image files against the plan."""
    package = Path(package).resolve(strict=True)
    owners = {report.report_id: report for report in reports}
    pdf_of = {report.report_id: next(key[1] for key in report.keys if key[0] == "pdf_bytes") for report in reports}
    counts = Counter()
    examples = []
    streams = {}

    def finding(reason, file, line, image, report_id=None):
        counts[reason] += 1
        if len(examples) < EXAMPLES:
            assigned = placements.get((0, report_id)) if report_id is not None else None
            examples.append({"file": file, "line": line, "image": image, "report_id": report_id,
                             "assigned": assigned, "reason": reason})

    def image(file, line, split, path):
        match = _IMAGE.fullmatch(path) if isinstance(path, str) else None
        if match is None:
            return finding("malformed_image_path", file, line, path)
        directory, report_id, page = match.group(1), match.group(2), int(match.group(3))
        report = owners.get(report_id)
        if report is None:
            return finding("unknown_image_report", file, line, path, None)
        if placements.get((0, report_id)) != split:
            finding("image_crossing", file, line, path, report_id)
        if directory != split:
            finding("split_directory_mismatch", file, line, path, report_id)
        if not 1 <= page <= report.pages:
            finding("page_out_of_range", file, line, path, report_id)
        if not (package / path).is_file():
            finding("missing_image_file", file, line, path, report_id)

    for kind in STREAMS:
        for split in SPLITS:
            name = f"{kind}_{split}.jsonl"
            path = package / name
            if not path.is_file():
                finding("missing_stream", name, None, None)
                continue
            records = _jsonl(path, name)
            referenced = 0
            for number, record in enumerate(records, 1):
                images = record.get("images")
                if not isinstance(images, list):
                    finding("malformed_image_path", name, number, None)
                    continue
                for value in images:
                    referenced += 1
                    image(name, number, split, value)
            streams[name] = {"records": len(records), "images": referenced}

    index_path = package / "example_index.jsonl"
    if index_path.is_file():
        for number, entry in enumerate(_jsonl(index_path, "example_index.jsonl"), 1):
            report_id, split = entry.get("report_id"), entry.get("split")
            if placements.get((0, report_id)) != split or split not in SPLITS:
                finding("index_crossing", "example_index.jsonl", number, None, report_id)
            if report_id in pdf_of and entry.get("source_pdf_sha256") != pdf_of[report_id]:
                finding("index_pdf_mismatch", "example_index.jsonl", number, None, report_id)
            pages = entry.get("pages")
            if not isinstance(pages, list):
                finding("malformed_image_path", "example_index.jsonl", number, None, report_id)
                continue
            for page in pages:
                image("example_index.jsonl", number, split, page.get("path") if isinstance(page, dict) else page)
    else:
        finding("missing_example_index", "example_index.jsonl", None, None)

    # Image files on disk, referenced or not, must belong to reports of their own split directory. Their bytes must
    # not repeat across split directories either: an exact raster is a hard relation, and the packager refuses one
    # that crosses partitions, so a test page copied over a train report's own path is still caught.
    images_root = package / "images"
    contents = defaultdict(list)
    for path in sorted(images_root.rglob("*")) if images_root.is_dir() else ():
        if path.is_dir():
            continue
        relative = path.relative_to(package).as_posix()
        parts = relative.split("/")
        if len(parts) > 2:
            contents[digest(path.read_bytes())].append((parts[1], relative))
        match = _IMAGE.fullmatch(relative)
        if match is None or match.group(2) not in owners:
            finding("unexpected_image_file", relative, None, relative)
        elif placements.get((0, match.group(2))) != match.group(1):
            finding("image_file_crossing", relative, None, relative, match.group(2))
    for places in contents.values():
        if len({directory for directory, _ in places}) > 1:
            finding("image_content_crossing", None, None, sorted(relative for _, relative in places))

    recorded = None
    report_path = package / "packaging_report.json"
    if report_path.is_file():
        recorded = _object(report_path.read_bytes(), "packaging_report.json").get("assignment_sha256")
    checks = {name: counts[reason] for reason, name in _PACKAGE_FINDINGS.items()}
    checks.update(streams=streams, examples=examples, assignment_sha256_matches=recorded == splits_sha256)
    checks["passed"] = not any(counts.values()) and checks["assignment_sha256_matches"]
    return checks


def _receipt_checks(path: Path, splits_sha256: str, component_count: int):
    if not path.is_file():
        return None
    receipt = _object(path.read_bytes(), path.name)
    crossings = receipt.get("hard_crossings")
    checks = {
        "file": path.name, "sha256": digest(path.read_bytes()), "eligible": receipt.get("eligible") is True,
        "assignment_sha256_matches": receipt.get("assignment_sha256") == splits_sha256,
        "reported_components": receipt.get("components"),
        "components_match": receipt.get("components") == component_count,
        "hard_crossings_zero": isinstance(crossings, dict) and bool(crossings)
        and all(value == 0 for value in crossings.values()),
    }
    checks["passed"] = all(checks[name] for name in (
        "eligible", "assignment_sha256_matches", "components_match", "hard_crossings_zero"))
    return checks


# --- Entry point ---------------------------------------------------------------------------------------------------

def _bind_sources(plan, schema, datasets):
    if schema == 1:
        _require(len(datasets) == 1, "A single-dataset plan needs exactly one --dataset")
        _require(plan.get("source") == datasets[0].source,
                 "Dataset 0 does not match the plan's source (metadata or manifest digest differs)")
        return [{"dataset": 0, **datasets[0].source}]
    sources = plan.get("sources")
    _require(isinstance(sources, list) and len(sources) == len(datasets),
             f"Dataset count does not match the plan's sources ({len(datasets)} given)")
    expected = [{"dataset": dataset.index, **dataset.source} for dataset in datasets]
    for index, (listed, actual) in enumerate(zip(sources, expected, strict=True)):
        _require(listed == actual, f"Dataset {index} does not match the plan's source {index} "
                                   "(give the datasets in the plan's order)")
    return expected


def verify_plan(datasets: Sequence[Path], splits: Path, policy: Path, package: Path | None = None) -> dict:
    """Verify one split plan against its datasets, its policy and, optionally, a packaged output.

    Raises VerificationInputError when the inputs cannot be verified; otherwise returns the crossing receipt, whose
    ``passed`` is false for any crossing or failed check.
    """
    _require(datasets, "Give at least one --dataset")
    roots = [Path(root).resolve() for root in datasets]
    _require(len(set(roots)) == len(roots), "Each dataset can be listed only once")
    loaded = [read_dataset(root, index) for index, root in enumerate(roots)]
    try:
        splits_raw = Path(splits).read_bytes()
        policy_raw = Path(policy).read_bytes()
    except OSError as error:
        raise VerificationInputError(f"Cannot read the plan or policy: {error}") from error
    plan = _object(splits_raw, "the split assignment")
    schema = plan.get("split_assignment_schema_version")
    _require(type(schema) is int and schema in (1, 2) and plan.get("dataset_schema_version") == 3,
             "Expected a schema-1 or schema-2 split assignment of schema-v3 datasets")
    sources = _bind_sources(plan, schema, loaded)
    settings = normalize_policy(_object(policy_raw, "the policy"))
    policy_sha256 = digest(canonical(settings))
    _require(plan.get("policy_sha256") == policy_sha256, "The policy does not match the plan's policy_sha256")

    reports = [report for dataset in loaded for report in dataset.reports]
    scopes = {}
    for report in reports:
        owner = scopes.setdefault(report.source_scope, report.dataset)
        _require(owner == report.dataset, f"Datasets {owner} and {report.dataset} share a source scope")
    groups = components(reports)
    placements = {}
    assignment = _assignment_checks(plan, schema, reports, groups, placements)
    crossings, named = _crossings(reports, placements)
    summary = _component_summary(reports, groups, placements)
    holdouts = check_holdouts(reports, placements, settings["holdouts"], groups)
    splits_sha256 = digest(splits_raw)
    package_checks = None
    if package is not None:
        _require(schema == 1, "--package needs a single-dataset plan: packaging reads single-dataset plans only")
        try:
            package_checks = check_package(package, reports, placements, splits_sha256)
        except OSError as error:
            raise VerificationInputError(f"Cannot read the package: {error}") from error
    receipt_checks = _receipt_checks(Path(splits).with_name("split_receipt.json"), splits_sha256, len(groups))
    passed = (not any(crossings.values()) and summary["split"] == 0 and assignment["passed"]
              and all(check["passed"] for check in holdouts)
              and (package_checks is None or package_checks["passed"])
              and (receipt_checks is None or receipt_checks["passed"]))
    return {
        "crossing_receipt_schema_version": RECEIPT_SCHEMA_VERSION, "verifier": VERIFIER,
        "split_assignment_schema_version": schema, "splits_sha256": splits_sha256, "sources": sources,
        "policy_sha256": policy_sha256, "seed": plan.get("seed"), "reports": len(reports),
        "components": summary, "crossings_by_relation": crossings, "crossings": named,
        "assignment_checks": assignment, "holdout_checks": holdouts, "package_checks": package_checks,
        "receipt_checks": receipt_checks, "passed": passed,
    }


def receipt_bytes(receipt: dict) -> bytes:
    return (json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _same_entry(path: Path, location: Path) -> bool:
    try:
        return os.path.samefile(path, location)
    except OSError:
        return False


def write_receipt(path: Path, receipt: dict, *, protected: Iterable[Path] = ()) -> None:
    """Write the receipt atomically, never inside a dataset or package nor over an input file.

    Paths are compared by name and by file identity, so a case variant on a case-insensitive filesystem, a symlink or
    a hard link cannot reach a protected file or directory either.
    """
    destination = Path(path).parent.resolve() / Path(path).name
    _require(not destination.is_dir(), "The receipt path is a directory")
    existing = [entry for entry in (destination, *destination.parents) if entry.exists()]
    for location in map(Path, protected):
        resolved = location.resolve()
        _require(destination != resolved and not destination.is_relative_to(resolved)
                 and not any(_same_entry(entry, location) for entry in existing),
                 f"The receipt cannot be written inside or over an input: {location}")
    posix = os.name == "posix"  # file modes only; os.fchmod is missing on Windows before Python 3.13
    if posix:
        umask = os.umask(0o077)  # read the umask (there is no getter), then restore it at once
        os.umask(umask)
    descriptor, staging = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if posix:
                os.fchmod(stream.fileno(), 0o666 & ~umask)  # mkstemp creates 0600; publish an ordinary file instead
            stream.write(receipt_bytes(receipt))
        os.replace(staging, destination)
    finally:
        if os.path.exists(staging):
            os.unlink(staging)
