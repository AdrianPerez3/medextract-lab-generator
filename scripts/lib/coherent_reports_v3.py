"""Schema-v3 coherent routine reports: D3 observations printed in every locale profile and layout (Day 16).

Each case draws its sex, age band and scenario from the D3 cohort stream and gets a complete CBC,
basic chemistry and lipid order. Every third case (index 2, 5, 8, ...) is a cumulative report that
prints the first visit and its follow-up 28 days later, each section headed with its date in parentheses, so
reports continue onto a second page. A declared deterministic schedule marks some first-visit
measurements not performed (RBC count at index 4 modulo 6, glucose at index 5 modulo 6), so typed
absences and their calculated consequences are printed; index 5 is also cumulative and shows the
repeat. The observations never depend on the profile or layout; only the glossary literals, decimal
mark, dates and paper do.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from .observations import Absent, Censored, Quantity

SCENARIO = "coherent-routine-v1"
GLOSSARY_PATH = Path(__file__).with_name("resources") / "coherent_report_glossary.json"
ABSENT_REASONS = ("not-performed", "unknown", "error", "not-a-number", "not-applicable", "unsupported")
ABSENCE_SCHEDULE = {4: ("789-8",), 5: ("2345-7",)}  # case index modulo 6 -> measurements not performed
PANEL_ORDER = ("cbc", "basic_chemistry", "lipids")
CUMULATIVE_EVERY = 3  # case index modulo 3 == 2 prints visits 0 and 1
_PROJECT_URL = "https://github.com/AdrianPerez3/medextract-lab-generator/"
_NAMESPACE = uuid5(NAMESPACE_URL, _PROJECT_URL + SCENARIO)
_DATA_ABSENT_REASON = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
_PROFILE_KEYS = {"terminology_profile", "panel_titles", "sex_labels", "absent_literals", "assay_labels"}


def _identity(*parts) -> str:
    return str(uuid5(_NAMESPACE, json.dumps(parts, separators=(",", ":"))))


@lru_cache(maxsize=1)
def load_glossary() -> dict:
    """Validate the authored glossary against the frozen panel policy and the base-14 encoding."""
    from .panel_models import load_policy

    data = json.loads(GLOSSARY_PATH.read_bytes())
    policy = load_policy()
    if set(data) != {"glossary_schema_version", "status", "profiles"} or data["glossary_schema_version"] != 1:
        raise ValueError("Unsupported coherent report glossary")
    for profile_id, entry in data["profiles"].items():
        if set(entry) != _PROFILE_KEYS:
            raise ValueError(f"Glossary profile {profile_id} fields differ from schema v1")
        expected = {"assay_labels": set(policy.analytes), "panel_titles": set(policy.data["panels"]),
                    "absent_literals": set(ABSENT_REASONS), "sex_labels": {"female", "male"}}
        for key, keys in expected.items():
            if set(entry[key]) != keys:
                raise ValueError(f"Glossary {profile_id} {key} must cover {sorted(keys)}")
            for text in entry[key].values():
                if not isinstance(text, str) or not text.strip() or text != " ".join(text.split()):
                    raise ValueError(f"Glossary {profile_id} {key} needs nonblank single-spaced literals")
                text.encode("cp1252")  # every literal is printable with the base-14 Helvetica encoding
    return data["profiles"]


def glossary_sha256() -> str:
    return sha256(GLOSSARY_PATH.read_bytes()).hexdigest()


def provenance() -> dict:
    """Trusted digests recorded in, and checked against, the run metadata."""
    from .panel_calibration import load_calibration
    from .panel_models import load_policy

    policy = load_policy()
    return {"panel_policy_sha256": policy.sha256, "panel_calibration_sha256": load_calibration(policy)["sha256"],
            "coherent_glossary_sha256": glossary_sha256()}


def source_files() -> dict:
    root = Path(__file__).resolve().parent
    names = ("coherent_reports_v3.py", "panel_simulation.py", "panel_calibration.py", "panel_models.py",
             "panel_invariants.py")
    files = {f"scripts/lib/{name}": root / name for name in names}
    for name in ("coherent_report_glossary.json", "routine_panel_models.json", "routine_panel_calibration.json",
                 "loinc_2_82.json"):
        files[f"scripts/lib/resources/{name}"] = root / "resources" / name
    return files


@lru_cache(maxsize=4)
def _simulator(seed: int):
    from .panel_simulation import PanelSimulator

    return PanelSimulator(seed=seed)


def case_report(namespace: str, seed: int, index: int):
    """(case, case_id, episode_id, observations) for one report; independent of profile and layout."""
    from .panel_simulation import CaseContext, PanelOrder, cohort_case

    simulator = _simulator(seed)
    drawn = cohort_case(simulator.policy, seed, index)
    case_id = _identity("case", namespace, seed, index)
    episode_id = _identity("episode", case_id, 0)
    case = CaseContext(case_id, drawn.sex, drawn.age_years, drawn.scenario)
    visits = (0, 1) if index % CUMULATIVE_EVERY == CUMULATIVE_EVERY - 1 else (0,)
    observations = []
    for visit in visits:
        order = PanelOrder.for_panels(simulator.policy, *PANEL_ORDER, visit=visit,
                                      not_performed=ABSENCE_SCHEDULE.get(index % 6, ()) if visit == 0 else ())
        observations.extend(simulator.simulate(case, order).observations)
    return case, case_id, episode_id, tuple(observations)


def visible_rows(observations, profile) -> list[dict]:
    """The literal printed row for each observation, in the profile's language and number format."""
    terms = load_glossary()[profile.profile_id]
    cumulative = len({observation.effective_at for observation in observations}) > 1
    rows = []
    for observation in observations:
        result = observation.result
        if isinstance(result, Quantity):
            value, unit = format(result.decimal, "f").replace(".", profile.decimal_separator), result.ucum
        elif isinstance(result, Absent) and result.reason_system == _DATA_ABSENT_REASON \
                and result.reason in terms["absent_literals"]:
            value, unit = terms["absent_literals"][result.reason], ""
        elif isinstance(result, Censored):
            raise ValueError("Censored results are not produced by the coherent routine scenario")
        else:
            raise ValueError(f"Unsupported coherent result for {observation.loinc}")
        rows.append({
            "observation_id": observation.observation_id, "loinc": observation.loinc,
            "test_name": terms["assay_labels"][observation.loinc], "value": value, "unit": unit,
            "reference_range": "", "flag": None,
            "panel": (f"{terms['panel_titles'][observation.panel_id]} ({profile.format_date(observation.effective_at[:10])})"
                      if cumulative else terms["panel_titles"][observation.panel_id]),
        })
    return rows


def header_values(case, profile) -> tuple[int, str]:
    return case.age_years, load_glossary()[profile.profile_id]["sex_labels"][case.sex]


def coverage(namespace: str, seed: int, count: int, pages: int) -> dict:
    counts = {}
    for index in range(count):
        for observation in case_report(namespace, seed, index)[3]:
            counts[observation.loinc] = counts.get(observation.loinc, 0) + 1
    return {"total_reports": count, "total_pages": pages, "loinc_counts": dict(sorted(counts.items()))}
