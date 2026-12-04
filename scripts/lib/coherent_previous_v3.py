"""Schema-v3 previous-result reports: D3 visit 1 printed beside visit 0 in a cumulative table (Day 16b).

Each report prints one D3 case's visit 1 (2030-01-30) as the current result and the same case's visit 0
(2030-01-02) in the previous-result column, which sits right of the current value and is headed with the
earlier collection date in parentheses. The previous value is a distractor with its own observation ID; the
target row stays the current observation. A declared schedule by report index modulo 6 marks one measurement
not performed in each direction: the RBC count at the current visit (index 4), so the calculated HCT, MCH and
MCHC are absent too, and glucose at the previous visit (index 5), so the previous cell prints the glossary's
absent literal while the current glucose is measured. The unit column belongs to the printed row: it shows the
current quantity's unit, else the previous quantity's, and is blank only when both visits are absent, so a
previous number never prints without its unit. The case draw, glossary, header values and provenance
are Day 16's (coherent_reports_v3); only the identity namespace and the visit pairing differ.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from . import coherent_reports_v3 as coherent
from .observations import Quantity

SCENARIO = "coherent-previous-v1"
FAMILY = "cumulative-table"
# Case index modulo 6 -> (visit, measurements not performed at that visit).
ABSENCE_SCHEDULE = {4: (1, ("789-8",)), 5: (0, ("2345-7",))}
CURRENT_VISIT, PREVIOUS_VISIT = 1, 0
_NAMESPACE = uuid5(NAMESPACE_URL, coherent._PROJECT_URL + SCENARIO)


def _identity(*parts) -> str:
    return str(uuid5(_NAMESPACE, json.dumps(parts, separators=(",", ":"))))


def provenance() -> dict:
    """The same trusted digests as Day 16: panel policy, calibration and glossary."""
    return coherent.provenance()


def source_files() -> dict:
    """Day 16's coherent sources, then this module and the extended layout registry."""
    from .report_profiles import EXTENDED_LAYOUTS_PATH

    return {**coherent.source_files(), "scripts/lib/coherent_previous_v3.py": Path(__file__).resolve(),
            "scripts/lib/resources/report_layouts_extended.json": EXTENDED_LAYOUTS_PATH}


def case_report(namespace: str, seed: int, index: int):
    """(case, case_id, episode_id, current, previous): visits 1 and 0 of one D3 case, in policy panel order."""
    from .panel_simulation import CaseContext, PanelOrder, cohort_case

    simulator = coherent._simulator(seed)
    drawn = cohort_case(simulator.policy, seed, index)
    case_id = _identity("case", namespace, seed, index)
    episode_id = _identity("episode", case_id, 0)
    case = CaseContext(case_id, drawn.sex, drawn.age_years, drawn.scenario)
    absent_visit, absent_codes = ABSENCE_SCHEDULE.get(index % 6, (None, ()))
    visits = {}
    for visit in (CURRENT_VISIT, PREVIOUS_VISIT):
        order = PanelOrder.for_panels(simulator.policy, *coherent.PANEL_ORDER, visit=visit,
                                      not_performed=absent_codes if visit == absent_visit else ())
        visits[visit] = simulator.simulate(case, order).observations
    current, previous = visits[CURRENT_VISIT], visits[PREVIOUS_VISIT]
    if [o.loinc for o in current] != [o.loinc for o in previous]:
        raise ValueError("The current and previous visits must report the same codes in the same order")
    return case, case_id, episode_id, current, previous


def _visit_date(observations, which: str) -> str:
    dates = {observation.effective_at[:10] for observation in observations}
    if len(dates) != 1:
        raise ValueError(f"The {which} visit must have one collection date, not {sorted(dates)}")
    return dates.pop()


def previous_date(previous) -> str:
    """The ISO yyyy-mm-dd collection date of the previous visit, printed in the previous column's heading."""
    return _visit_date(previous, "previous")


def row_unit(current, previous) -> str:
    """The unit printed on a row: the current quantity's, else the previous quantity's, else blank (both absent).

    The unit column belongs to the printed row, so a measured previous value never prints without its unit.
    """
    if isinstance(current.result, Quantity) and isinstance(previous.result, Quantity) \
            and current.result.ucum != previous.result.ucum:
        raise ValueError(f"The visits of {current.loinc} report different units")
    for observation in (current, previous):
        if isinstance(observation.result, Quantity):
            return observation.result.ucum
    return ""


def visible_rows(current, previous, profile) -> list[dict]:
    """Day 16's printed row for each current observation, plus the previous visit's literal and identity."""
    if len(current) != len(previous) or _visit_date(previous, "previous") >= _visit_date(current, "current"):
        raise ValueError("Each current row needs one earlier previous observation")
    rows = coherent.visible_rows(current, profile)
    for row, earlier, now, before in zip(rows, coherent.visible_rows(previous, profile), current, previous,
                                         strict=True):
        if earlier["loinc"] != row["loinc"]:
            raise ValueError(f"The previous observation for {row['loinc']} reports {earlier['loinc']}")
        row["unit"] = row_unit(now, before)
        row["previous_value"] = earlier["value"]
        row["previous_observation_id"] = earlier["observation_id"]
    return rows


def coverage(namespace: str, seed: int, count: int, pages: int) -> dict:
    """Coverage of the current rows only; the previous values are distractors, not targets."""
    counts = {}
    for index in range(count):
        for observation in case_report(namespace, seed, index)[3]:
            counts[observation.loinc] = counts.get(observation.loinc, 0) + 1
    return {"total_reports": count, "total_pages": pages, "loinc_counts": dict(sorted(counts.items()))}
