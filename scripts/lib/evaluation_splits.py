"""Deterministic, group-constrained evaluation splits over audited report records."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from unicodedata import combining, normalize


PARTITIONS = ("train", "val", "test")
_RELATIONS = ("report", "case", "episode", "specimen", "observation", "source_document", "pair",
              "pdf_bytes", "raster_bytes", "visible_target", "normalized_target")
_ALLOCATION = "largest-component-first-v1"
_REBALANCED_ALLOCATION = "largest-component-first-v2"
_ALIAS_REVISION = "nfkc-casefold-space-v1"
_FINGERPRINT_REVISION = "nfkd-casefold-letters-digits-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_AXES = {"alias": None, "family": "template_family_id", "profile": "report_profile"}


@dataclass(frozen=True)
class SplitRow:
    observation_id: str
    specimen_id: str
    loinc: str
    test_name: str
    unit: str
    value: str


@dataclass(frozen=True)
class SplitRecord:
    source_scope: str
    report_id: str
    case_id: str
    episode_id: str
    rows: tuple[SplitRow, ...]
    visible_target_sha256: str
    normalized_target_sha256: str
    pages: int
    identity_scope: str | None = None
    replaces_report_id: str | None = None
    source_document_id: str | None = None
    pair_id: str | None = None
    pdf_sha256: str | None = None
    raster_sha256: tuple[str, ...] = ()
    template_family_id: str | None = None
    report_profile: str | None = None
    layout_id: str | None = None
    layout_revision: str | None = None

    @property
    def key(self):
        return self.source_scope, self.report_id

    @property
    def population(self):
        return self.identity_scope or self.source_scope


@dataclass(frozen=True)
class LinkedVisitRecord(SplitRecord):
    """A report that also prints an earlier visit's observations as context, such as a previous-result column.

    Each (observation_id, specimen_id) pair is a hard key of the report in its identity scope, never a target row.
    Reports without an earlier visit stay plain SplitRecords, so their canonical planning input is unchanged.
    """

    previous_observations: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SplitResult:
    assignments: tuple[dict, ...]
    receipt: dict


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def content_sha256(value):
    return sha256(canonical_bytes(value)).hexdigest()


def assignment_bytes(result: SplitResult, source: dict):
    receipt = result.receipt
    return canonical_bytes({
        "split_assignment_schema_version": 1, "dataset_schema_version": 3, "source": source,
        "input_sha256": receipt["input_sha256"], "policy_sha256": receipt["policy_sha256"],
        "seed": receipt["seed"], "assignments": result.assignments,
    }) + b"\n"


def alias_key(name):
    return " ".join(normalize("NFKC", name).casefold().split())


def alias_fingerprint(key):
    characters = (char for char in normalize("NFKD", key) if not combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in characters).split())


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def _sha(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _policy(raw):
    """Validate and normalize a split policy.

    Optional settings are kept only when given, to preserve existing default policy digests.
    """
    keys = {"schema_version", "fractions", "min_groups", "min_primary_groups", "holdouts", "joint_holdout",
            "min_stratum_groups", "allocation"}
    if (not isinstance(raw, dict) or raw.keys() - keys or type(raw.get("schema_version")) is not int
            or raw["schema_version"] != 1):
        raise ValueError("Expected split policy schema version 1")
    weights = raw.get("fractions", {"train": 80, "val": 10, "test": 10})
    default_minimum = {"train": 1, "val": 1, "test": 10}
    minimum = raw.get("min_groups")
    if "min_groups" not in raw and isinstance(weights, dict):
        minimum = {split: default_minimum[split] if weights.get(split) else 0 for split in PARTITIONS}
    for label, values in (("fractions", weights), ("min_groups", minimum)):
        if (not isinstance(values, dict) or values.keys() != set(PARTITIONS)
                or any(type(value) is not int or value < 0 for value in values.values())):
            raise ValueError(f"Policy {label} must give nonnegative integers for train, val and test")
    if sum(weights.values()) != 100 or any(not weights[split] and minimum[split] for split in PARTITIONS):
        raise ValueError("Policy fractions must sum to 100 and excluded partitions need a zero minimum")
    primary = raw.get("min_primary_groups", 10)
    joint = raw.get("joint_holdout", False)
    rules = raw.get("holdouts", [])
    if type(primary) is not int or primary < 1 or type(joint) is not bool or not isinstance(rules, list):
        raise ValueError("Invalid holdout policy settings")
    holdouts = set()
    for rule in rules:
        if not isinstance(rule, dict) or rule.keys() != {"split", "by", "values"}:
            raise ValueError("Holdout rules require split, by and values")
        split, by, values = rule["split"], rule["by"], rule["values"]
        if (split not in ("test", "val") or not weights[split] or not isinstance(by, str) or by not in _AXES
                or not isinstance(values, list) or not values or not all(_nonblank(value) for value in values)):
            raise ValueError("Holdout must reserve an included test or val partition by alias, family or profile")
        holdouts.update((split, by, alias_key(value) if by == "alias" else value) for value in values)
    normalized = {"schema_version": 1, "fractions": weights, "min_groups": minimum, "min_primary_groups": primary,
                  "joint_holdout": joint, "holdouts": sorted(holdouts)}
    if "allocation" in raw:
        if raw["allocation"] not in (_ALLOCATION, _REBALANCED_ALLOCATION):
            raise ValueError("Invalid split allocation revision")
        normalized["allocation"] = raw["allocation"]
    if "min_stratum_groups" in raw:
        strata = raw["min_stratum_groups"]
        if type(strata) is not int or strata < 1:
            raise ValueError("Policy min_stratum_groups must be a positive integer")
        normalized["min_stratum_groups"] = strata
    return normalized


def _validate_record(record):
    if not isinstance(record, SplitRecord):
        raise ValueError("Expected a validated split record")
    if (not all(_nonblank(value) for value in (*record.key, record.case_id, record.episode_id))
            or not record.rows or type(record.pages) is not int or record.pages < 1
            or not _sha(record.visible_target_sha256) or not _sha(record.normalized_target_sha256)):
        raise ValueError(f"Incomplete report identity, page or target inventory for {record.report_id}")
    strings = (record.identity_scope, record.replaces_report_id, record.source_document_id, record.pair_id,
               record.template_family_id, record.report_profile, record.layout_id, record.layout_revision)
    if (any(value is not None and not _nonblank(value) for value in strings)
            or (record.layout_id is None) != (record.layout_revision is None)
            or (record.pdf_sha256 is not None and not _sha(record.pdf_sha256))
            or any(not _sha(value) for value in record.raster_sha256)):
        raise ValueError(f"Invalid split metadata for {record.report_id}")
    identities = set()
    for row in record.rows:
        if (not isinstance(row, SplitRow)
                or not all(_nonblank(value) for value in (row.observation_id, row.specimen_id, row.loinc, row.test_name))
                or not isinstance(row.unit, str) or not isinstance(row.value, str) or row.observation_id in identities):
            raise ValueError(f"Unmatched or invalid observation in {record.report_id}")
        identities.add(row.observation_id)
    if isinstance(record, LinkedVisitRecord):
        previous = record.previous_observations
        if (not isinstance(previous, tuple) or not previous
                or any(not isinstance(pair, tuple) or len(pair) != 2 or not all(map(_nonblank, pair))
                       for pair in previous)
                or len({observation for observation, _ in previous}) != len(previous)
                or identities & {observation for observation, _ in previous}):
            raise ValueError(f"Invalid previous-visit observation in {record.report_id}")


def relation_keys(record):
    """Use opaque lineage IDs in their declared scope and global hashes by kind."""
    scope = record.population
    keys = {("report", *record.key), ("case", scope, record.case_id), ("episode", scope, record.episode_id),
            ("visible_target", record.visible_target_sha256), ("normalized_target", record.normalized_target_sha256)}
    for kind, value in (("source_document", record.source_document_id), ("pair", record.pair_id)):
        if value is not None:
            keys.add((kind, scope, value))
    if record.pdf_sha256 is not None:
        keys.add(("pdf_bytes", record.pdf_sha256))
    if record.replaces_report_id is not None:
        keys.add(("report", record.source_scope, record.replaces_report_id))
    keys.update(("raster_bytes", value) for value in record.raster_sha256)
    keys.update(("specimen", scope, row.specimen_id) for row in record.rows)
    keys.update(("observation", scope, row.observation_id) for row in record.rows)
    if isinstance(record, LinkedVisitRecord):
        keys.update(("specimen", scope, specimen) for _, specimen in record.previous_observations)
        keys.update(("observation", scope, observation) for observation, _ in record.previous_observations)
    return keys


def _components(keys_by_record):
    parents = list(range(len(keys_by_record)))
    sizes = [1] * len(parents)
    owners = {}

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, keys in enumerate(keys_by_record):
        for key in keys:
            left, right = root(index), root(owners.setdefault(key, index))
            if left != right:
                if sizes[left] < sizes[right]:
                    left, right = right, left
                parents[right] = left
                sizes[left] += sizes[right]
    groups = defaultdict(list)
    for index in range(len(parents)):
        groups[root(index)].append(index)
    return list(groups.values())


def _holdout_matches(records, rules):
    primary = defaultdict(set)
    near = defaultdict(set)
    exact_keys = defaultdict(list)
    fingerprints = defaultdict(set)
    by_alias = any(axis == "alias" for _, axis, _ in rules)
    for rule in rules:
        _, axis, value = rule
        exact_keys[axis, value].append(rule)
        if axis == "alias" and (fingerprint := alias_fingerprint(value)):
            fingerprints[fingerprint].add(rule)
    for index, record in enumerate(records):
        if by_alias:
            for key in {alias_key(row.test_name) for row in record.rows}:
                primary[index].update(exact_keys.get(("alias", key), ()))
                near[index].update(fingerprints.get(alias_fingerprint(key), ()))
        for axis, field in _AXES.items():
            if field is not None:
                primary[index].update(exact_keys.get((axis, getattr(record, field)), ()))
    return primary, near


def _holdout_adjusted_targets(weights, report_counts, total):
    """Return proportional targets as integer numerators and a shared denominator.

    A reserved split above its proportional share keeps its reports. Recompute the shares among the remaining splits,
    which may reveal another overfilled reservation. There is always capacity for at least one proportional share.
    """
    remaining = total
    open_weights = {split: weight for split, weight in weights.items() if weight}
    fixed = {}
    while True:
        denominator = sum(open_weights.values())
        overfilled = [split for split, weight in open_weights.items()
                      if report_counts[split] * denominator > remaining * weight]
        if not overfilled:
            targets = {split: reports * denominator for split, reports in fixed.items()}
            targets.update({split: weight * remaining for split, weight in open_weights.items()})
            return targets, denominator
        for split in overfilled:
            fixed[split] = report_counts[split]
            remaining -= report_counts[split]
            del open_weights[split]


def _allocate(groups, identifiers, forced, policy, seed):
    weights = policy["fractions"]
    active = [split for split in PARTITIONS if weights[split]]
    minimum = {split: max(1, policy["min_groups"][split]) for split in active}
    partitions = dict(forced)
    group_counts = Counter(partition for partition, _ in forced.values())
    report_counts = Counter()
    for group, (partition, _) in forced.items():
        report_counts[partition] += len(groups[group])
    total = sum(map(len, groups)) - report_counts["quarantine"]
    targets, denominator = {split: weights[split] * total for split in active}, 100
    if policy.get("allocation") == _REBALANCED_ALLOCATION:
        targets, denominator = _holdout_adjusted_targets(weights, report_counts, total)
    pending = sorted((g for g in range(len(groups)) if g not in forced),
                     key=lambda g: (-len(groups[g]), content_sha256([seed, identifiers[g]])))
    for position, group in enumerate(pending):
        unmet = [split for split in active if group_counts[split] < minimum[split]]
        deficit = sum(minimum[split] - group_counts[split] for split in unmet)
        candidates = unmet if len(pending) - position <= deficit else active
        split = max(candidates, key=lambda key: targets[key] - denominator * report_counts[key])
        partitions[group] = (split, None)
        group_counts[split] += 1
        report_counts[split] += len(groups[group])
    return partitions, group_counts, total


def _holdout_summary(records, groups, placements, primary, rules):
    summary = {rule: {"primary_groups": 0, "primary_reports": 0, "primary_rows": 0,
                      "coheld_reports": 0, "coheld_rows": 0, "quarantined_primary_reports": 0,
                      "quarantined_primary_rows": 0}
               for rule in rules}
    for group_id, members in enumerate(groups):
        partition, _ = placements[group_id]
        present = Counter(rule for index in members for rule in primary.get(index, ()))
        row_count = sum(len(records[index].rows) for index in members)
        for rule, reports in present.items():
            entry = summary[rule]
            _, axis, value = rule
            primary_rows = sum(axis != "alias" or alias_key(row.test_name) == value
                               for index in members if rule in primary.get(index, ())
                               for row in records[index].rows)
            if partition == rule[0]:
                entry["primary_groups"] += 1
                entry["primary_reports"] += reports
                entry["primary_rows"] += primary_rows
                entry["coheld_reports"] += len(members) - reports
                entry["coheld_rows"] += row_count - primary_rows
            elif partition == "quarantine":
                entry["quarantined_primary_reports"] += reports
                entry["quarantined_primary_rows"] += primary_rows
    return summary


def _coverage(records, partitions):
    reports = defaultdict(list)
    for record, partition in zip(records, partitions, strict=True):
        reports[partition].append(record)
    summaries, values = {}, {}
    for split in (*PARTITIONS, "quarantine"):
        subset = reports[split]
        occurrences = defaultdict(set)
        aliases = defaultdict(set)
        fingerprints = set()
        tuples = Counter()
        code_counts = Counter()
        profiles = Counter()
        families = Counter()
        layouts = Counter()
        family_profiles = Counter()
        for record in subset:
            if record.report_profile:
                profiles[record.report_profile] += 1
            if record.template_family_id:
                families[record.template_family_id] += 1
            if record.layout_id:
                layouts[canonical_bytes([record.layout_id, record.layout_revision]).decode()] += 1
            if record.template_family_id and record.report_profile:
                family_profiles[canonical_bytes([record.template_family_id, record.report_profile]).decode()] += 1
            for row in record.rows:
                alias = alias_key(row.test_name)
                code_counts[row.loinc] += 1
                occurrences[row.loinc].add((record.population, row.observation_id))
                aliases[alias].add((row.loinc, row.unit))
                fingerprints.add(alias_fingerprint(alias))
                tuples[alias, row.unit, row.value, row.loinc] += 1
        values[split] = (aliases, fingerprints - {""}, tuples, families, profiles, layouts, family_profiles)
        summaries[split] = {
            "reports": len(subset), "views": len(subset), "pages": sum(record.pages for record in subset),
            "rows": sum(code_counts.values()), "unique_observations": len(set().union(*occurrences.values())),
            "printed_rows_by_loinc": dict(code_counts),
            "unique_observations_by_loinc": {code: len(ids) for code, ids in occurrences.items()},
            "aliases": len(aliases), "ambiguous_aliases": sum(len(meanings) > 1 for meanings in aliases.values()),
            "alias_code_units": {alias: [list(pair) for pair in sorted(meanings)]
                                 for alias, meanings in sorted(aliases.items()) if len(meanings) > 1},
            "profiles": dict(profiles), "template_families": dict(families),
            "layouts": dict(layouts), "family_profile_pairs": dict(family_profiles),
        }
    overlap = {}
    train_aliases, _, train_tuples, *_ = values["train"]
    for split in ("val", "test"):
        aliases, fingerprints, tuples, families, profiles, layouts, pairs = values[split]
        common_tuples = train_tuples.keys() & tuples.keys()
        repeated_by_code = Counter()
        for key in common_tuples:
            repeated_by_code[key[-1]] += tuples[key]
        overlap[split] = {
            "aliases_seen_in_train": len(train_aliases.keys() & aliases.keys()),
            "aliases_unseen_in_train": len(aliases.keys() - train_aliases.keys()),
            "shared_alias_fingerprints": len(values["train"][1] & fingerprints),
            "distinct_tuples_seen_in_train": len(common_tuples),
            "tuple_rows_seen_in_train": sum(repeated_by_code.values()),
            "tuple_rows_total": sum(tuples.values()),
            "top_repeated_tuple_codes": sorted(repeated_by_code.items(), key=lambda pair: (-pair[1], pair[0]))[:10],
            "shared_families_with_train": sorted(values["train"][3].keys() & families.keys()),
            "shared_profiles_with_train": sorted(values["train"][4].keys() & profiles.keys()),
            "shared_layouts_with_train": sorted(values["train"][5].keys() & layouts.keys()),
            "shared_family_profiles_with_train": sorted(values["train"][6].keys() & pairs.keys()),
        }
    soft_crossings = {}
    for index, axis in enumerate(("template_family", "profile", "layout", "family_profile"), 3):
        counts = Counter(value for split in PARTITIONS for value in values[split][index])
        soft_crossings[axis] = sum(count > 1 for count in counts.values())
    return summaries, overlap, soft_crossings


def _hard_crossings(keys_by_record, partitions):
    spread = defaultdict(set)
    for keys, split in zip(keys_by_record, partitions, strict=True):
        for key in keys:
            spread[key].add(split)
    counts = Counter(key[0] for key, splits in spread.items() if len(splits) > 1)
    return {kind: counts[kind] for kind in _RELATIONS}


def build_splits(records, *, split_policy, seed: int) -> SplitResult:
    """Allocate complete lineage components and report partition adequacy."""
    if type(seed) is not int:
        raise ValueError("Split seed must be an integer")
    policy = _policy(split_policy)
    records = list(records)
    if not records:
        raise ValueError("Expected at least one audited report")
    for record in records:
        _validate_record(record)
    records.sort(key=lambda record: record.key)
    by_key = {record.key: record for record in records}
    if len(records) != len(by_key):
        raise ValueError("Duplicate report within a source scope")
    for record in records:
        predecessor = record.replaces_report_id
        if predecessor is not None and (predecessor == record.report_id or
                                       (record.source_scope, predecessor) not in by_key):
            raise ValueError(f"Unknown correction predecessor for {record.report_id}")
    keys_by_record = [relation_keys(record) for record in records]
    groups = sorted(_components(keys_by_record), key=lambda members: members[0])
    identities = [content_sha256([records[index].key for index in members]) for members in groups]

    rules = policy["holdouts"]
    primary, near = _holdout_matches(records, rules)
    forced = {}
    for group, members in enumerate(groups):
        destinations = {rule[0] for index in members for rule in primary.get(index, ())}
        near_rules = {rule for index in members for rule in near.get(index, set()) - primary.get(index, set())
                      if rule[0] not in destinations}
        if len(destinations) > 1:
            forced[group] = ("quarantine", "conflicting_holdouts")
        elif near_rules:
            forced[group] = ("quarantine", "alias_fingerprint_collision")
        elif destinations:
            forced[group] = (destinations.pop(), "holdout")
    placements, group_counts, eligible_total = _allocate(groups, identities, forced, policy, seed)
    assignments = [None] * len(records)
    for group, members in enumerate(groups):
        split, reason = placements[group]
        for index in members:
            record = records[index]
            assignments[index] = {"source_scope": record.source_scope, "report_id": record.report_id,
                                  "group_id": identities[group], "split": split}
            if reason:
                assignments[index]["reason"] = reason
    partitions = [assignment["split"] for assignment in assignments]
    crossings = _hard_crossings(keys_by_record, partitions)
    if any(crossings.values()):
        raise ValueError("Split allocation crosses a hard report relation")
    holdout_crossings = {
        "primary": sum(partition not in (rule[0], "quarantine") for index, partition in enumerate(partitions)
                       for rule in primary.get(index, ())),
        "alias_fingerprint": sum(partition not in (rule[0], "quarantine")
                                 for index, partition in enumerate(partitions) for rule in near.get(index, ())),
    }
    if any(holdout_crossings.values()):
        raise ValueError("Split allocation crosses a requested holdout")
    summary, overlaps, soft_crossings = _coverage(records, partitions)
    holdouts = _holdout_summary(records, groups, placements, primary, rules)
    diagnostics = []
    metadata_axes = {by for _, by, _ in rules} - {"alias"}
    if "family" in metadata_axes and not policy["joint_holdout"]:
        metadata_axes.add("profile")
    for axis in sorted(metadata_axes):
        if any(getattr(record, _AXES[axis]) is None for record in records):
            diagnostics.append({"reason": "unavailable_holdout_metadata", "by": axis})
    for split in PARTITIONS:
        counts = summary[split]
        counts["components"] = group_counts[split]
        counts["fraction_percent"] = 100 * counts["reports"] / eligible_total if eligible_total else None
        counts["deviation_percentage_points"] = (counts["fraction_percent"] - policy["fractions"][split]
                                                  if eligible_total else None)
        if policy["fractions"][split] and group_counts[split] < max(1, policy["min_groups"][split]):
            diagnostics.append({"reason": "insufficient_components", "split": split, "observed": group_counts[split],
                                "required": max(1, policy["min_groups"][split])})
    summary["quarantine"]["components"] = group_counts["quarantine"]
    for rule, stats in holdouts.items():
        if stats["primary_groups"] < policy["min_primary_groups"]:
            diagnostics.append({"reason": "undercovered_holdout", "holdout": list(rule),
                                "observed": stats["primary_groups"], "required": policy["min_primary_groups"]})
    held_families = {value for _, axis, value in rules if axis == "family"}
    if held_families and not policy["joint_holdout"]:
        development = {record.report_profile for record, split in zip(records, partitions, strict=True)
                       if split in ("train", "val")
                       and record.template_family_id is not None and record.template_family_id not in held_families}
        for profile in sorted({record.report_profile for record in records if record.report_profile} - development):
            diagnostics.append({"reason": "no_development_family", "profile": profile})
    input_digest = sha256()
    for record in records:
        input_digest.update(canonical_bytes(asdict(record)) + b"\n")
    receipt = {
        "split_receipt_schema_version": 1, "eligible": not diagnostics, "seed": seed,
        "allocation": policy.get("allocation", _ALLOCATION), "alias_key_revision": _ALIAS_REVISION,
        "alias_fingerprint_revision": _FINGERPRINT_REVISION, "policy": policy,
        "policy_sha256": content_sha256(policy), "input_sha256": input_digest.hexdigest(),
        "components": len(groups), "largest_component_reports": max(map(len, groups)),
        "hard_crossings": crossings, "holdout_crossings": holdout_crossings, "soft_crossings": soft_crossings,
        "partitions": summary,
        "overlap_with_train": overlaps, "holdouts": {":".join(rule): stats for rule, stats in holdouts.items()},
        "metadata_coverage": {field: sum(getattr(record, field) is not None for record in records)
                              for field in ("template_family_id", "report_profile", "layout_id",
                                            "pdf_sha256", "source_document_id", "pair_id")},
        "quarantined": [assignment for assignment in assignments if assignment["split"] == "quarantine"],
        "diagnostics": diagnostics,
    }
    return SplitResult(tuple(assignments) if receipt["eligible"] else (), receipt)


def coheld_components(records, result: SplitResult) -> list[dict]:
    """List each holdout's reserved components that also hold reports outside the holdout's primary slice.

    Renderings of one cohort share their lineage IDs, so reserving one locale or layout also reserves the cases'
    other renderings. Quarantined components are left out. Group IDs and rule matching are build_splits' own, and the
    list is available whether or not the plan is eligible.
    """
    rules = [tuple(rule) for rule in result.receipt["policy"]["holdouts"]]
    if not rules:
        return []
    quarantined = {row["group_id"] for row in result.receipt["quarantined"]}
    records = sorted(records, key=lambda record: record.key)
    primary, _ = _holdout_matches(records, rules)
    listed = []
    for members in _components([relation_keys(record) for record in records]):
        group_id = content_sha256([records[index].key for index in members])
        if group_id in quarantined:
            continue
        for rule, reports in Counter(rule for index in members for rule in primary.get(index, ())).items():
            if reports < len(members):
                listed.append({"holdout": list(rule), "group_id": group_id, "reports": len(members),
                               "primary_reports": reports, "coheld_reports": len(members) - reports})
    return sorted(listed, key=lambda item: (item["holdout"], item["group_id"]))
