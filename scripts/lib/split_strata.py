"""Per-stratum denominators and evaluation availability for an evaluation split plan (E2).

A stratum is one value of one axis: the locale profile, template family, layout, scenario or row result kind. For
each partition and stratum, the report counts the independent components (lineage groups), the reports and the
printed target rows. Four renderings of one case are one component. For ``val`` and ``test``, every stratum value
seen anywhere in the plan is ``available`` only when the partition holds at least the minimum number of independent
components in it, and otherwise carries the reason.

Result kinds are read from the bound normalized labels, beside the split records, never stored in ``SplitRow``, so
the canonical planning input and its digest do not change. The report is a separate file, outside the split receipt
and its frozen-replay check.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from .evaluation_source import checked_labels
from .evaluation_splits import PARTITIONS, SplitRecord
from .observations import parse_observation_v3


SPLIT_STRATA_SCHEMA_VERSION = 1
DEFAULT_MIN_STRATUM_GROUPS = 10
AXES = ("report_profile", "template_family_id", "layout_id", "scenario", "result_kind")
RESULT_KINDS = frozenset(("absent", "censored", "coded", "quantity", "titre"))
EVALUATED = ("val", "test")
_PLACEMENTS = (*PARTITIONS, "quarantine")
_METADATA_AXES = ("report_profile", "template_family_id", "layout_id")
_ASSIGNMENT_FIELDS = ("source_scope", "report_id", "group_id", "split")


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def _records(records):
    by_key = {}
    for record in records:
        if not isinstance(record, SplitRecord):
            raise ValueError("Expected split records")
        if record.key in by_key:
            raise ValueError(f"Report {record.report_id} is listed more than once")
        by_key[record.key] = record
    return by_key


def _placements(assignments):
    placements, partitions = {}, {}
    for row in assignments:
        if not isinstance(row, Mapping) or any(field not in row for field in _ASSIGNMENT_FIELDS):
            raise ValueError("Assignment rows need source_scope, report_id, group_id and split")
        key, group, split = (row["source_scope"], row["report_id"]), row["group_id"], row["split"]
        if not _nonblank(group):
            raise ValueError(f"Assignment of {row['report_id']} has no group ID")
        if split not in _PLACEMENTS:
            raise ValueError(f"Unknown partition {split!r} for {row['report_id']}")
        if key in placements:
            raise ValueError(f"Report {row['report_id']} is assigned more than once")
        if partitions.setdefault(group, split) != split:
            raise ValueError(f"Group {group} is assigned to more than one partition")
        placements[key] = (split, group)
    return placements


def _kinds(record, kinds):
    kinds = tuple(kinds)
    if len(kinds) != len(record.rows) or not set(kinds) <= RESULT_KINDS:
        raise ValueError(f"Expected one known result kind per row of {record.report_id}")
    return kinds


def _availability(entry, minimum):
    components = entry["components"] if entry else 0
    reason = None
    if not components:
        reason = "no_components"
    elif components < minimum:
        reason = "insufficient_components"
    return {"available": reason is None, "components": components, "minimum": minimum, "reason": reason}


def stratum_report(assignments: Iterable[Mapping], records: Iterable[SplitRecord],
                   row_kinds: Mapping[tuple[str, str], Iterable[str]], *, minimum: int,
                   scenarios: Mapping[str, str] | None = None) -> dict:
    """Count independent components, reports and rows per partition and stratum, and judge val/test availability.

    ``assignments`` are the plan's rows (``source_scope``, ``report_id``, ``group_id``, ``split``) and must cover
    exactly ``records``. ``row_kinds`` maps each record key ``(source_scope, report_id)`` to its rows' result kinds,
    in row order. ``scenarios`` maps each source scope to its dataset's scenario; without it the scenario axis is
    empty. A report without a profile, family or layout is not counted on that axis. On the result-kind axis a report
    and its component count once for each kind they print, and ``rows`` counts the rows of that kind. The output does
    not depend on the order of any input.
    """
    if type(minimum) is not int or minimum < 1:
        raise ValueError("The stratum minimum must be a positive integer")
    by_key = _records(records)
    placements = _placements(assignments)
    if placements.keys() != by_key.keys():
        raise ValueError("Assignments must cover exactly the split records")
    if row_kinds.keys() != by_key.keys():
        raise ValueError("Expected the result kinds of exactly the split records")
    if scenarios is not None and any(not _nonblank(scenarios.get(record.source_scope))
                                     for record in by_key.values()):
        raise ValueError("Every source scope needs its scenario")

    tallies = {split: {axis: defaultdict(lambda: [set(), 0, 0]) for axis in AXES} for split in _PLACEMENTS}
    for key, record in by_key.items():
        split, group = placements[key]
        values = {axis: getattr(record, axis) for axis in _METADATA_AXES}
        values["scenario"] = None if scenarios is None else scenarios[record.source_scope]
        weighted = [(axis, value, len(record.rows)) for axis, value in values.items() if value is not None]
        weighted += [("result_kind", kind, rows) for kind, rows in Counter(_kinds(record, row_kinds[key])).items()]
        for axis, value, rows in weighted:
            entry = tallies[split][axis][value]
            entry[0].add(group)
            entry[1] += 1
            entry[2] += rows

    partitions = {split: {axis: {value: {"components": len(groups), "reports": reports, "rows": rows}
                                 for value, (groups, reports, rows) in sorted(tallies[split][axis].items())}
                          for axis in AXES}
                  for split in _PLACEMENTS}
    values = {axis: sorted({value for split in _PLACEMENTS for value in partitions[split][axis]}) for axis in AXES}
    availability = {split: {axis: {value: _availability(partitions[split][axis].get(value), minimum)
                                   for value in values[axis]}
                            for axis in AXES}
                    for split in EVALUATED}
    return {"split_strata_schema_version": SPLIT_STRATA_SCHEMA_VERSION, "axes": list(AXES),
            "min_stratum_groups": minimum, "partitions": partitions, "availability": availability}


def _result_kinds(source):
    """report_id -> {observation_id: result kind}, from the normalized labels the manifest binds."""
    kinds = {}
    for raw in source.records():
        normalized = checked_labels(source.root, raw, "normalized_ground_truth")
        kinds[raw["report_id"]] = {item.observation_id: item.result.kind
                                   for item in map(parse_observation_v3, normalized["results"])}
    return kinds


def source_strata(sources, records, owners) -> tuple[dict, dict]:
    """The row result kinds and the scenarios of split records read from their bound PDF sources.

    ``owners`` maps each record key to its source's index in ``sources``. Returns ``row_kinds`` (record key to its
    rows' result kinds, in row order) and ``scenarios`` (source scope to the dataset's scenario), as
    ``stratum_report`` takes them.
    """
    by_source = [_result_kinds(source) for source in sources]
    row_kinds, scenarios = {}, {}
    for record in records:
        index = owners[record.key]
        by_observation = by_source[index].get(record.report_id, {})
        if {row.observation_id for row in record.rows} != by_observation.keys():
            raise ValueError(f"Normalized result kinds do not match the rows of {record.report_id}")
        row_kinds[record.key] = tuple(by_observation[row.observation_id] for row in record.rows)
        scenario = sources[index].meta["scenario"]
        if scenarios.setdefault(record.source_scope, scenario) != scenario:
            raise ValueError("One source scope cannot hold two scenarios")
    return row_kinds, scenarios
