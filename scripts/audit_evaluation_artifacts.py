#!/usr/bin/env python3
"""Independently audit manifest-listed media, labels and result cells."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import math
from pathlib import Path
from random import Random
import re
import shutil
import subprocess
import sys
from unicodedata import normalize
from uuid import NAMESPACE_URL, uuid5
from xml.etree import ElementTree


_MANAGED = ("pdfs", "images", "ground_truth", "normalized_ground_truth", "coordinates")
_FIELDS = ("test_name", "value", "unit", "reference_range", "flag", "method")
_CHECKS = ("manifest", "labels", "media", "geometry", "pdf_cells", "registration")
_COUNTS = ("reports", "pages", "pdfs", "pdf_pages", "jpeg_images", "visible_labels", "normalized_labels",
           "visible_rows", "normalized_rows", "coordinate_files", "coordinate_pages", "coordinate_rows", "cells")
_A4 = (210 / 25.4 * 72, 297 / 25.4 * 72)
_EPS = 0.001
_POPPLER_BOX_EPS = 0.02  # pdfinfo rounds box coordinates to two decimal places.
_XML = "{http://www.w3.org/1999/xhtml}"
_MAX_FINDINGS = 100
_CORRECTION = "glucose-repeat-draw-correction-v1"
_ABSENT_REPEAT = "glucose-absent-repeat-v1"
_COHERENT = "coherent-routine-v1"
_PREVIOUS = "coherent-previous-v1"
_D3_SCENARIOS = (_COHERENT, _PREVIOUS)
_V3_SCENARIOS = ("glucose-repeat-draw-v1", _CORRECTION, _ABSENT_REPEAT, *_D3_SCENARIOS)
_COHERENT_RESOURCES = Path(__file__).resolve().parent / "lib" / "resources"
_COHERENT_GLOSSARY = _COHERENT_RESOURCES / "coherent_report_glossary.json"
_COHERENT_DIGESTS = {"panel_policy_sha256": "routine_panel_models.json",
                     "panel_calibration_sha256": "routine_panel_calibration.json",
                     "coherent_glossary_sha256": "coherent_report_glossary.json"}
_EXTENDED_LAYOUTS = _COHERENT_RESOURCES / "report_layouts_extended.json"
_PROJECT_URL = "https://github.com/AdrianPerez3/medextract-lab-generator/"
_COHERENT_NAMESPACE = uuid5(NAMESPACE_URL, _PROJECT_URL + _COHERENT)
_PREVIOUS_NAMESPACE = uuid5(NAMESPACE_URL, _PROJECT_URL + _PREVIOUS)
# The documented coherent-routine-v1 schedule, restated here rather than imported from the producer or sampler:
# panels in print order, first-visit measurements not performed by report index modulo 6, and the visit calendar.
_COHERENT_PANELS = ("cbc", "basic_chemistry", "lipids")
_COHERENT_ABSENCES = {4: ("789-8",), 5: ("2345-7",)}
_COHERENT_FIRST_DAY, _COHERENT_VISIT_DAYS = date(2030, 1, 2), 28
# The documented coherent-previous-v1 contract, restated in the same way: one D3 case per report in the
# cumulative-table family (its columns and previous-column labels are read from the extended layout resource),
# visit 1 printed as the current result and visit 0 in the previous column, and by report index modulo 6 one
# measurement not performed at one visit: 4, the RBC count at the current visit; 5, glucose at the previous one.
_PREVIOUS_FAMILY = "cumulative-table"
_CURRENT_VISIT, _PREVIOUS_VISIT = 1, 0
_PREVIOUS_ABSENCES = {4: (_CURRENT_VISIT, ("789-8",)), 5: (_PREVIOUS_VISIT, ("2345-7",))}
# A profile's five column titles name these fields, in this order. A named-column family may also print the
# previous visit's value, whose title is computed per report.
_TITLED_FIELDS = ("test_name", "value", "unit", "reference_range", "flag")
_NAMED_FIELDS = (*_TITLED_FIELDS, "previous_value")
_DATA_ABSENT_REASON = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
_PRESENTATION_FIELDS = ("report_profile", "template_family_id", "layout_id", "layout_revision")
_PRESENTATION_METADATA = (*_PRESENTATION_FIELDS, "terminology_profile", "paper_points",
                          "report_profiles_sha256", "font_metrics_sha256")
_PROFILE_HEADER_LIMIT = 140
_PROFILE_FOOTER_DEPTH = 50
_ABSENT_REPEAT_NAMESPACE = uuid5(
    NAMESPACE_URL, f"https://github.com/AdrianPerez3/medextract-lab-generator/{_ABSENT_REPEAT}"
)


@dataclass
class _Audit:
    expected: int
    schema: int | None = None
    source: dict = field(default_factory=dict)
    oracle: dict | None = None
    decoders: dict = field(default_factory=dict)
    declared: Counter = field(default_factory=Counter)
    observed: Counter = field(default_factory=Counter)
    completed: Counter = field(default_factory=Counter)
    errors: Counter = field(default_factory=Counter)
    unavailable: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    pdf_cell_mismatches: int = 0
    ambiguous_words: int = 0
    cases: set = field(default_factory=set)
    observations: set = field(default_factory=set)
    predecessor: tuple | None = None
    scenario: str | None = None
    profile: str | None = None
    coherent_header: tuple | None = None
    coherent_counts: Counter = field(default_factory=Counter)
    layout: "_NamedLayout | None" = None

    def fail(self, check, message, **location):
        self.errors[check] += 1
        if len(self.failures) < _MAX_FINDINGS:
            self.failures.append({"check": check, "message": message, **location})

    def receipt(self):
        checks = {}
        scanned = self.observed["reports"]
        complete_inventory = scanned > 0 and scanned == self.declared["reports"]
        for check in _CHECKS:
            if check in self.unavailable:
                checks[check] = {"status": "unavailable", "reason": self.unavailable[check]}
            elif self.errors[check]:
                checks[check] = {"status": "fail"}
            elif complete_inventory and self.completed[check] == scanned:
                checks[check] = {"status": "pass"}
            else:
                checks[check] = {"status": "unavailable", "reason": "audit_incomplete"}
        observed = {name: self.observed[name] for name in _COUNTS}
        observed["pdf_cells_checked"] = self.observed["pdf_cells_checked"]
        if self.schema == 3:
            observed.update(cases=len(self.cases), unique_observations=len(self.observations))
        if self.scenario == _ABSENT_REPEAT:
            observed.update({name: self.observed[name] for name in (
                "episodes", "absent_rows", "quantity_rows", "pdf_header_fields_checked",
            )})
        if self.profile is not None:
            observed["pdf_profile_fields_checked"] = self.observed["pdf_profile_fields_checked"]
        if self.scenario in _D3_SCENARIOS:
            observed["d3_visits_checked"] = self.observed["d3_visits_checked"]
        if self.scenario == _PREVIOUS:
            observed["previous_cells_checked"] = self.observed["previous_cells_checked"]
        return {
            "audit_schema_version": 1, "dataset_schema_version": self.schema,
            "passed": not self.errors, "expected_reports": self.expected,
            "source": self.source, "pdf_oracle": self.oracle, "checks": checks,
            "media_decoders": self.decoders,
            "declared": {name: self.declared[name] for name in _COUNTS}, "observed": observed,
            "pdf_cell_mismatches": self.pdf_cell_mismatches, "ambiguous_words": self.ambiguous_words,
            "failure_count": sum(self.errors.values()), "failures": self.failures,
        }


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_number(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _object(data):
    result = json.loads(data, object_pairs_hook=_unique_keys, parse_constant=_reject_number)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def _entry(root, relative, *, directory=False):
    target = (root / relative).resolve(strict=True)
    # Test the ancestor's filesystem identity so filesystem casing rules apply.
    if not Path(*target.parts[:len(root.parts)]).samefile(root):
        raise ValueError(f"Artifact leaves the dataset: {relative}")
    if not (target.is_dir() if directory else target.is_file()):
        raise ValueError(f"Unexpected artifact type: {relative}")
    return target


def _run(tool, args, data=None):
    try:
        result = subprocess.run([tool, *args], input=data, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"{Path(tool).name} could not complete: {exc}") from exc
    if result.returncode:
        raise ValueError(f"{Path(tool).name} exited {result.returncode}: "
                         f"{result.stderr.decode('utf-8', errors='replace').strip()[:240]}")
    return result


def _tool_version(tool):
    result = _run(tool, ["-v"])
    return (result.stderr or result.stdout).decode("utf-8", errors="replace").splitlines()[0]


def _profile_selection(meta):
    if meta.keys().isdisjoint(_PRESENTATION_METADATA):
        return None
    if __package__:
        from .lib.report_profiles import get_layout_family, get_report_profile, presentation_metadata
    else:
        from lib.report_profiles import get_layout_family, get_report_profile, presentation_metadata

    if not set(_PRESENTATION_METADATA) <= meta.keys() or type(meta["layout_revision"]) is not int:
        raise ValueError("Incomplete schema-v3 report presentation metadata")
    profile = get_report_profile(meta["report_profile"])
    family = get_layout_family(meta["template_family_id"])
    expected = presentation_metadata(profile, family, verify_font_metrics=False)
    for name in _PRESENTATION_METADATA:
        if meta[name] != expected[name]:
            raise ValueError(f"Report presentation metadata differs from the trusted profile: {name}")
    if meta.get("european") is not (profile.decimal_separator == ","):
        raise ValueError("Decimal convention differs from the trusted report profile")
    return profile, family


@dataclass(frozen=True)
class _NamedLayout:
    """The cumulative-table family as its resource file states it, for one report profile."""

    layout_id: str
    layout_revision: int
    fields: tuple
    widths: tuple
    previous_label: str


def _named_layout(profile_id):
    """Read the cumulative-table family from the extended layout resource beside the auditor, not the producer."""
    try:
        content = _object(_EXTENDED_LAYOUTS.read_bytes())
        family = content["families"][_PREVIOUS_FAMILY]
        columns, label = family["columns"], family["previous_labels"][profile_id]
        fields = tuple(column["field"] for column in columns)
        widths = tuple(column["width_pct"] for column in columns)
        valid = (content["schema_version"] == 1 and isinstance(family["layout_id"], str)
                 and type(family["layout_revision"]) is int and len(set(fields)) == len(fields)
                 and set(fields) <= set(_NAMED_FIELDS) and "previous_value" in fields
                 and all(type(width) in (int, float) and 0 < width for width in widths)
                 and sum(widths) <= 1 + 1e-9 and isinstance(label, str) and label)
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid extended layout resource") from exc
    if not valid:
        raise ValueError("Invalid extended layout resource")
    return _NamedLayout(family["layout_id"], family["layout_revision"], fields, widths, label)


def _column_titles(profile, family, layout):
    """Each printed column's title: the profile's titles, and the dated previous title of a named-column family."""
    if layout is None:
        return list(zip(_FIELDS[:family.column_count], profile.column_titles, strict=True))
    titles = dict(zip(_TITLED_FIELDS, profile.column_titles, strict=True))
    titles["previous_value"] = f"{layout.previous_label} ({profile.format_date(_d3_day(_PREVIOUS_VISIT)[:10])})"
    return [(name, titles[name]) for name in layout.fields]


def _frame(media, crop, rotation, paper=_A4, paper_name="A4"):
    expected = (0.0, 0.0, *paper)
    if (rotation != 0 or len(media) != 4 or len(crop) != 4
            or any(not math.isfinite(v) or abs(v - ref) > _POPPLER_BOX_EPS
                   for box in (media, crop) for v, ref in zip(box, expected))):
        raise ValueError(f"Unsupported PDF frame: expected unrotated, zero-origin {paper_name} MediaBox and CropBox")


def _pdf_page_count(data, pdfinfo, declared, paper=_A4, paper_name="A4"):
    if pdfinfo:
        # Poppler reports the effective CropBox clipped to the MediaBox.
        info = _run(pdfinfo, ["-f", "1", "-l", str(declared), "-box", "-"], data).stdout.decode("utf-8", errors="replace")
        count = re.search(r"^Pages:\s*(\d+)\s*$", info, re.MULTILINE)
        if count is None or int(count[1]) < 1:
            raise ValueError("pdfinfo did not report a positive page count")
        total = int(count[1])
        if total != declared:
            return total
        rotations = re.findall(r"^Page(?:\s+\d+)?\s+rot:\s*(-?\d+)\s*$", info, re.MULTILINE)
        media = re.findall(r"^(?:Page\s+\d+\s+)?MediaBox:[ \t]*(.*)$", info, re.MULTILINE)
        crop = re.findall(r"^(?:Page\s+\d+\s+)?CropBox:[ \t]*(.*)$", info, re.MULTILINE)
        if not (len(rotations) == len(media) == len(crop) == total):
            raise ValueError("pdfinfo did not report all page frames")
        for a, b, angle in zip(media, crop, rotations, strict=True):
            _frame(tuple(map(float, a.split())), tuple(map(float, b.split())), int(angle), paper, paper_name)
        return total

    import pypdfium2

    with closing(pypdfium2.PdfDocument(data)) as pdf:
        for index in range(len(pdf)):
            with closing(pdf[index]) as page:
                _frame(page.get_mediabox(), page.get_cropbox(), page.get_rotation(), paper, paper_name)
        return len(pdf)


def _jpg_size(data):
    from PIL import Image

    with Image.open(BytesIO(data)) as picture:
        if picture.format != "JPEG":
            raise ValueError("Expected a JPEG page image")
        picture.load()
        return picture.size


def _report_paths(record, report_id, fmt, coordinates):
    pages, count = record.get("pages"), record.get("result_count")
    if type(pages) is not int or pages < 1 or type(count) is not int or count < 1:
        raise ValueError("Invalid declared page or result count")
    pdf = f"pdfs/{report_id}.pdf" if fmt != "jpg" else None
    images = record.get("images", [])
    if record.get("pdf") != pdf or not isinstance(images, list) or len(images) != (pages if fmt != "pdf" else 0):
        raise ValueError("PDF or JPEG page inventory differs from the declared output format")
    for number, path in enumerate(images, 1):
        suffix = "" if number == 1 else f"_p{number:03d}"
        if path != f"images/{report_id}{suffix}.jpg":
            raise ValueError("JPEG filename or page order differs from the manifest")
    expected = {name: f"{name}/{report_id}.json" for name in ("ground_truth", "normalized_ground_truth")}
    if coordinates:
        expected["coordinates"] = f"coordinates/{report_id}.json"
    elif "coordinates" in record:
        raise ValueError("Unexpected coordinates for a run without coordinate labels")
    if any(record.get(name) != path for name, path in expected.items()):
        raise ValueError("Unexpected report label or coordinate path")
    artifacts = [*expected.values(), *images]
    if pdf is not None:
        artifacts.append(pdf)
    if not isinstance(record.get("sha256"), dict) or record["sha256"].keys() != set(artifacts):
        raise ValueError("Artifact digest inventory differs from the report paths")
    return artifacts, pdf, images


def _report_bytes(root, record, paths, inventory):
    contents = {}
    for path in paths:
        directory, name = path.split("/", 1)
        if name not in inventory[directory]:
            raise ValueError(f"Missing dataset artifact: {path}")
        # Consume the declared name even when its bytes fail verification.
        inventory[directory].remove(name)
        data = _entry(root, path).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"][path]:
            raise ValueError(f"Digest differs for {path}")
        contents[path] = data
    return contents


def _labels(record, data, schema):
    indexed = []
    identity = "observation_id" if schema == 3 else "loinc"
    for field in ("ground_truth", "normalized_ground_truth"):
        rows = _object(data[record[field]]).get("results")
        if not isinstance(rows, list) or len(rows) != record["result_count"]:
            raise ValueError(f"{field} row count differs from the manifest")
        by_identity = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Invalid {field} row")
            key, loinc = row.get(identity), row.get("loinc")
            if not isinstance(key, str) or not key or not isinstance(loinc, str) or not loinc or key in by_identity:
                raise ValueError(f"Invalid or repeated {identity} in {field}")
            if field == "ground_truth":
                if (any(not isinstance(row.get(name), str)
                        for name in ("test_name", "value", "unit", "reference_range", "panel"))
                        or row.get("flag") is not None and not isinstance(row["flag"], str)):
                    raise ValueError("Invalid printed field in ground_truth")
            by_identity[key] = loinc
        indexed.append((rows, by_identity))
    if indexed[0][1] != indexed[1][1]:
        raise ValueError("Visible and normalized identities or codes differ")
    return indexed[0][0], indexed[1][0]


def _v3_lineage(state, meta, record, index, normalized):
    case, episode = record.get("case_id"), record.get("episode_id")
    if not all(isinstance(value, str) and value for value in (case, episode)):
        raise ValueError("Missing v3 case or episode identity")
    occurrences = {}
    for row in normalized:
        measurement = tuple(row.get(name) for name in ("loinc", "specimen_id", "effective_at"))
        if not all(isinstance(value, str) and value for value in measurement):
            raise ValueError("Missing v3 specimen or observation time")
        occurrences[row["observation_id"]] = measurement
    if meta["scenario"] == _CORRECTION:
        corrected = index == meta["count"] - 1
        if (type(record.get("report_version")) is not int or record["report_version"] != (2 if corrected else 1)
                or record.get("report_status") != ("corrected" if corrected else "final")):
            raise ValueError("Invalid original or correction version and status")
        issue = datetime.fromisoformat(record["issued_at"])
        if issue.utcoffset() is None:
            raise ValueError("Report issue time requires a UTC offset")
        prior = record.get("replaces_report_id")
        if corrected:
            previous = state.predecessor
            if previous is None or (prior, case, episode, occurrences) != previous[:4]:
                raise ValueError("The correction does not retain its earlier report's case, episode and observations")
            if issue <= previous[4]:
                raise ValueError("The correction must be issued after its original")
        elif prior is not None:
            raise ValueError("An original report cannot replace another report")
        elif index == 0:
            state.predecessor = (record["report_id"], case, episode, occurrences, issue)
    state.cases.add(case)
    state.observations.update((case, identity) for identity in occurrences)


def _absent_repeat_id(*parts):
    return str(uuid5(_ABSENT_REPEAT_NAMESPACE, json.dumps(parts, separators=(",", ":"))))


def _audit_absent_repeat(state, meta, record, index, labels, normalized, *, profile=None):
    case_number, episode_slot = divmod(index, 2)
    day = f"2030-01-0{episode_slot + 2}"
    case = _absent_repeat_id("case", meta["case_namespace"], meta["seed"], case_number)
    episode = _absent_repeat_id("episode", case, episode_slot)
    observation = _absent_repeat_id("observation", episode, 0, 0)
    specimen = _absent_repeat_id("specimen", episode, 0)
    if (record["case_id"], record["episode_id"]) != (case, episode):
        raise ValueError("Absent-repeat case or episode identity differs from the independent schedule")
    if (type(record.get("report_version")) is not int or record["report_version"] != 1
            or record.get("report_status") != "final" or "replaces_report_id" not in record
            or record["replaces_report_id"] is not None or record.get("issued_at") != f"{day}T10:00:00Z"):
        raise ValueError("Absent-repeat report issue or chronology differs from the independent schedule")
    if record["result_count"] != 1 or (profile is None and record["column_count"] != 3):
        raise ValueError("Absent-repeat issue requires one observation" + (" in three columns" if profile is None else ""))

    if episode_slot == 0:
        result = {"kind": "absent", "reason": "not-performed",
                  "reason_system": "http://terminology.hl7.org/CodeSystem/data-absent-reason"}
        status, literal, unit = "cancelled", "No realizado", ""
    else:
        whole, fraction = divmod(Random(case).randrange(8000, 11000), 100)
        decimal = f"{whole}.{fraction:02d}"
        result = {"kind": "quantity", "decimal": decimal, "ucum": "mg/dL"}
        status, literal, unit = "final", decimal.replace(".", ",") if meta["european"] else decimal, "mg/dL"
    expected_observation = {
        "observation_id": observation, "specimen_id": specimen, "loinc": "2345-7", "loinc_version": "2.82",
        "catalog_name": "Glucose [Mass/volume] in Serum or Plasma", "effective_at": f"{day}T08:00:00Z",
        "status": status, "measurement_policy_id": "fixture-serum-glucose-v1",
        "panel_id": f"draw-{episode_slot + 1}", "result": result,
    }
    if normalized != [expected_observation]:
        raise ValueError("Absent-repeat observation or typed result differs from the independent schedule")
    expected_label = {
        "observation_id": observation, "loinc": "2345-7", "test_name": "Glucosa", "value": literal,
        "unit": unit, "reference_range": "", "flag": None, "panel": f"Muestra {episode_slot + 1}",
    }
    if profile is None and labels != [expected_label]:
        raise ValueError("Absent-repeat visible label differs from the independent projection")
    state.observed.update({"episodes": 1, f"{result['kind']}_rows": 1})


def _lib(name):
    """Import a project module without the producer: the auditor uses only the policy, observations and checker."""
    from importlib import import_module

    return import_module(f".lib.{name}", __package__) if __package__ else import_module(f"lib.{name}")


def _coherent_uuid(namespace, *parts):
    return str(uuid5(namespace, json.dumps(parts, separators=(",", ":"))))


def _d3_day(visit):
    """The documented D3 visit calendar: visit v is collected 28·v days after 2 January 2030, at 08:00 UTC."""
    return f"{(_COHERENT_FIRST_DAY + timedelta(days=_COHERENT_VISIT_DAYS * visit)).isoformat()}T08:00:00Z"


def _previous_rows(data, labels):
    """Join each printed row to its previous-visit observation by ID and return those observations in printed order.

    Every printed row names exactly one previous observation of its own code, and each is named exactly once.
    """
    content = _object(data)
    rows = content.get("previous_results")
    if set(content) != {"results", "previous_results"} or not isinstance(rows, list):
        raise ValueError("Coherent-previous normalized labels must hold exactly results and previous_results")
    by_id = {}
    for row in rows:
        identity = row.get("observation_id") if isinstance(row, dict) else None
        if not isinstance(identity, str) or not identity or identity in by_id:
            raise ValueError("Invalid or repeated observation_id in previous_results")
        if any(not isinstance(row.get(name), str) or not row[name]
               for name in ("loinc", "specimen_id", "effective_at")):
            raise ValueError("Missing v3 code, specimen or observation time in previous_results")
        by_id[identity] = row
    named = []
    for printed in labels:
        identity = printed.get("previous_observation_id")
        if not isinstance(printed.get("previous_value"), str) or not isinstance(identity, str):
            raise ValueError(f"Visible row lacks its previous value or identity: {printed['observation_id']}")
        if identity not in by_id:
            raise ValueError(f"Visible previous_observation_id names no previous observation: {identity}")
        named.append(identity)
    reused = sorted(identity for identity, count in Counter(named).items() if count > 1)
    if reused:
        raise ValueError(f"Previous observation {reused[0]} is named by more than one printed row")
    orphans = sorted(by_id.keys() - set(named))
    if orphans:
        raise ValueError(f"Previous observation {orphans[0]} is not named by any printed row")
    for printed, identity in zip(labels, named, strict=True):
        if by_id[identity]["loinc"] != printed["loinc"]:
            raise ValueError("Visible previous_observation_id names a previous observation of another code: "
                             f"{printed['observation_id']}")
    return [by_id[identity] for identity in named]


def _check_d3_rows(policy, model_namespace, case_id, rows, visits, absent, which=None):
    """Check rows (in printed order) against the D3 visits, panel order, model identities and absence schedule.

    `absent` maps a visit to its measured codes that were not performed; calculated codes are justified later from
    the printed sources. `which` is None for coherent-routine-v1, whose messages are unchanged, and names the
    "current" or "previous" visit of a coherent-previous-v1 report otherwise.
    """
    dates = {visit: _d3_day(visit) for visit in visits}
    expected = [(visit, panel, code) for visit in visits for panel in _COHERENT_PANELS
                for code in policy.data["panels"][panel]]
    if which is None:
        scenario, schedule = "Coherent", "Coherent report does not follow the visit schedule"
        order = "Coherent rows are not in the panel order"
        identity = "Coherent observation or specimen identity differs"
    else:
        scenario = "Coherent-previous"
        schedule = f"Coherent-previous {which} rows do not follow visit {visits[0]} of the schedule"
        order = f"Coherent-previous {which} rows are not in the panel order"
        identity = f"Coherent-previous {which} observation or specimen identity differs from visit {visits[0]}"
    if len(rows) != len(expected) or {row.get("effective_at") for row in rows} != set(dates.values()):
        raise ValueError(schedule)
    if ([(row["effective_at"], row.get("panel_id"), row["loinc"]) for row in rows]
            != [(dates[visit], panel, code) for visit, panel, code in expected]):
        raise ValueError(order)
    for row, (visit, panel, code) in zip(rows, expected):
        if (row["observation_id"] != _coherent_uuid(model_namespace, "observation", case_id, visit, code)
                or row["specimen_id"] != _coherent_uuid(model_namespace, "specimen", case_id, visit, panel)):
            raise ValueError(f"{identity}: {row['observation_id']}")
        not_performed = isinstance(row.get("result"), dict) and row["result"].get("kind") == "absent"
        if policy.analytes[code]["role"] != "derived" and not_performed != (code in absent.get(visit, ())):
            raise ValueError(f"{scenario} absences do not follow the absence schedule: {code} on visit {visit}")


def _audit_coherent_report(state, meta, record, index, profile, labels, normalized, previous=None):
    """Re-derive one coherent report's identities, visit and absence schedule, order and header from the policy.

    Normalized rows are linked to printed rows by observation ID, so the schedule is checked in printed order.
    A coherent-previous-v1 report passes `previous`, the visit-0 observations joined to the printed rows: its
    current rows are the case's visit 1 and its previous rows the same case's visit 0.
    Inherent limit: a consistent swap of the two visits' result values that keeps IDs, dates and statuses passes this
    audit, because no rule links the visits and the auditor never runs the sampler; the native validator catches it
    by recomputing both visits from the seed.
    """
    by_id = {row["observation_id"]: row for row in normalized}
    normalized = [by_id[row["observation_id"]] for row in labels]
    policy = _lib("panel_models").load_policy()
    root_id = f"{policy.data['model_id']}-r{policy.data['model_revision']}"
    model_namespace = uuid5(NAMESPACE_URL, _PROJECT_URL + root_id)
    namespace = _COHERENT_NAMESPACE if previous is None else _PREVIOUS_NAMESPACE
    case_id = _coherent_uuid(namespace, "case", meta["case_namespace"], meta["seed"], index)
    if (record.get("case_id"), record.get("episode_id")) != (case_id, _coherent_uuid(namespace, "episode",
                                                                                         case_id, 0)):
        raise ValueError("Coherent case or episode identity differs from the declared population")
    if previous is None:
        visits = (0, 1) if index % 3 == 2 else (0,)
        _check_d3_rows(policy, model_namespace, case_id, normalized, visits, {0: _COHERENT_ABSENCES.get(index % 6, ())})
    else:
        absent_visit, absent_codes = _PREVIOUS_ABSENCES.get(index % 6, (None, ()))
        for which, rows, visit in (("current", normalized, _CURRENT_VISIT), ("previous", previous, _PREVIOUS_VISIT)):
            _check_d3_rows(policy, model_namespace, case_id, rows, (visit,), {absent_visit: absent_codes}, which)
    # The documented cohort draw (sex, then age) from the case's own stream, restated from the model description.
    stream = Random(int.from_bytes(hashlib.sha256(json.dumps(
        [root_id, meta["seed"], "cohort", index], separators=(",", ":")).encode()).digest()[:16], "big"))
    sex = ("female", "male")[stream.randrange(2)]
    low, high = policy.data["scope"]["age_years"]
    terms = json.loads(_COHERENT_GLOSSARY.read_bytes())["profiles"][profile.profile_id]
    state.coherent_header = (stream.randint(low, high), terms["sex_labels"][sex])
    _audit_coherent_labels(state, profile, labels, normalized, policy, previous=previous)
    state.coherent_counts.update(row["loinc"] for row in normalized)


def _coherent_literal(terms, profile, observation):
    """Project one coherent observation's printed literal and unit from the glossary file."""
    identity = observation["observation_id"]
    result = observation.get("result")
    if not isinstance(result, dict) or observation.get("panel_id") not in terms["panel_titles"]:
        raise ValueError(f"Invalid coherent observation: {identity}")
    if result.get("kind") == "quantity":
        decimal, unit = result.get("decimal"), result.get("ucum")
        if not isinstance(decimal, str) or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", decimal):
            raise ValueError(f"Invalid coherent quantity: {identity}")
        return decimal.replace(".", profile.decimal_separator), unit
    if result.get("kind") == "absent" and result.get("reason_system") == _DATA_ABSENT_REASON:
        return terms["absent_literals"][result["reason"]], ""
    raise ValueError(f"Unsupported coherent result kind: {identity}")


def _audit_coherent_labels(state, profile, labels, normalized, policy, previous=None):
    """Project every printed row from the glossary file and recheck the D3 hard rules per visit.

    With `previous` (coherent-previous-v1, in printed order) each row also prints the visit-0 literal and names its
    observation. The unit column belongs to the row: the current quantity's unit, else the previous quantity's,
    else blank.
    """
    terms = json.loads(_COHERENT_GLOSSARY.read_bytes())["profiles"][profile.profile_id]
    observations = {row["observation_id"]: row for row in normalized}
    dates = sorted({row["effective_at"] for row in normalized})
    for number, printed in enumerate(labels):
        identity = printed["observation_id"]
        observation = observations[identity]
        value, unit = _coherent_literal(terms, profile, observation)
        title = terms["panel_titles"][observation["panel_id"]]
        if len(dates) > 1:
            title = f"{title} ({profile.format_date(observation['effective_at'][:10])})"
        expected = {"observation_id": identity, "loinc": observation["loinc"],
                    "test_name": terms["assay_labels"][observation["loinc"]], "value": value, "unit": unit,
                    "reference_range": "", "flag": None, "panel": title}
        if previous is not None:
            earlier = previous[number]
            previous_value, previous_unit = _coherent_literal(terms, profile, earlier)
            if observation["result"].get("kind") != "quantity":
                expected["unit"] = previous_unit if earlier["result"].get("kind") == "quantity" else ""
            expected.update(previous_value=previous_value, previous_observation_id=earlier["observation_id"])
        if printed != expected:
            field = next((key for key, item in expected.items() if key not in printed or printed[key] != item), "fields")
            raise ValueError(f"Visible {field} differs from the coherent glossary for {profile.profile_id}: {identity}")
    invariants = _lib("panel_invariants")
    parse = _lib("observations").parse_observation_v3
    if previous is None:
        groups = [("", [row for row in normalized if row["effective_at"] == day]) for day in dates]
    else:
        groups = [(f" on visit {visit}", rows) for visit, rows in ((_CURRENT_VISIT, normalized),
                                                                     (_PREVIOUS_VISIT, previous))]
    for where, rows in groups:  # parse each visit only when its turn comes, so earlier visits are checked first
        visit = [parse(row) for row in rows]
        violations = invariants.check_visit(policy, visit) + invariants.check_printed_absences(policy, visit)
        if violations:
            raise ValueError(f"D3 hard rule {violations[0].rule} fails for {violations[0].code}{where}")
        state.observed["d3_visits_checked"] += 1


def _audit_profile_labels(profile, labels, normalized):
    observations = {row["observation_id"]: row for row in normalized}
    for printed in labels:
        identity = printed["observation_id"]
        observation = observations[identity]
        result = observation.get("result")
        panel = re.fullmatch(r"draw-([12])", observation.get("panel_id", ""))
        if not isinstance(result, dict) or not panel:
            raise ValueError(f"Invalid observation for report profile {profile.profile_id}: {identity}")
        kind = result.get("kind")
        if kind == "absent":
            value, unit = profile.absent_literal, ""
        elif kind in ("quantity", "censored"):
            decimal = result.get("decimal" if kind == "quantity" else "limit_decimal")
            unit = result.get("ucum")
            if (not isinstance(decimal, str) or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", decimal)
                    or unit != "mg/dL"):
                raise ValueError(f"Invalid quantity for report profile {profile.profile_id}: {identity}")
            comparator = "" if kind == "quantity" else {"<": "<", "<=": "≤", ">": ">", ">=": "≥"}.get(
                result.get("comparator"))
            if comparator is None:
                raise ValueError(f"Invalid comparator for report profile {profile.profile_id}: {identity}")
            value = comparator + decimal.replace(".", profile.decimal_separator)
        else:
            raise ValueError(f"Unsupported result kind for report profile {profile.profile_id}: {identity}")
        expected = {"observation_id": identity, "loinc": observation["loinc"],
                    "test_name": profile.assay_label(observation["loinc"]), "value": value, "unit": unit,
                    "reference_range": "", "flag": None, "panel": profile.panel_title(int(panel[1]))}
        if printed != expected:
            field = next((key for key, expected_value in expected.items()
                          if key not in printed or printed[key] != expected_value), "fields")
            raise ValueError(f"Visible {field} differs from report profile {profile.profile_id}: {identity}")


def _audit_absent_repeat_header(state, report_id, page, index):
    episode_slot = index % 2
    lines = [tuple(word.text or "" for word in line.findall(_XML + "word"))
             for line in page.iter(_XML + "line")]
    identity = [(line[1] if len(line) > 1 else None) for line in lines if line[:1] == ("ID:",)]
    dates = [(line[1] if len(line) > 1 else None) for line in lines if line[:1] == ("Fecha:",)]
    notice = "Segunda toma: resultado final" if episode_slot else "Primera toma: prueba no realizada"
    expected = {
        "patient_id": identity == [f"RPT_{index - episode_slot:06d}"],
        "date": dates == [f"0{episode_slot + 2}/01/2030"],
        "notice": lines.count(tuple(notice.split())) == 1,
    }
    for name, matched in expected.items():
        state.observed["pdf_header_fields_checked"] += 1
        if not matched:
            state.fail("pdf_cells", "Printed absent-repeat header differs from the independent schedule",
                       report_id=report_id, page=1, field=name)


def _box(raw, width, height):
    if (not isinstance(raw, list) or len(raw) != 4
            or any(type(v) not in (int, float) or not -_EPS <= v <= max(width, height) + _EPS for v in raw)):
        raise ValueError("Invalid coordinate rectangle")
    x0, y0, x1, y1 = raw
    if not (-_EPS <= x0 < x1 <= width + _EPS and -_EPS <= y0 < y1 <= height + _EPS):
        raise ValueError("Coordinate rectangle leaves the page")
    return tuple(raw)


def _check_stacked_cells(cells, row, fields, width, height):
    """Check the shared primary band and disjoint, contained secondary cells."""
    left, top, right, bottom = row
    boxes = [_box(cells[field], width, height) for field in fields]
    if any(x0 < left - _EPS or y0 < top - _EPS or x1 > right + _EPS or y1 > bottom + _EPS
           for x0, y0, x1, y1 in boxes):
        raise ValueError("Stacked coordinate cells leave their observation block")
    split = boxes[0][3]
    if (len(boxes) == 3 and abs(split - bottom) > _EPS
            or any(abs(y0 - top) > _EPS or abs(y1 - split) > _EPS for _, y0, _, y1 in boxes[:3])
            or any(y0 < split - _EPS for _, y0, _, _ in boxes[3:])):
        raise ValueError("Stacked coordinate cells differ from the layout bands")
    primary_edges = [left + (right - left) * fraction for fraction in (0, .58, .82, 1)]
    if any(abs(x0 - edge) > _EPS or abs(x1 - end) > _EPS
           for (x0, _, x1, _), edge, end in zip(boxes[:3], primary_edges, primary_edges[1:])):
        raise ValueError("Stacked primary cells differ from the registered 58/24/18 widths")
    if any(prior[2] > next_box[0] + _EPS for prior, next_box in zip(boxes[3:], boxes[4:])):
        raise ValueError("Stacked secondary cells overlap or are out of order")


def _check_named_cells(cells, row, layout, width, height):
    """Named-column cells follow the resource's column order and split the row by its registered widths."""
    left, _, right, _ = row
    boxes = {name: _box(cells[name], width, height) for name in layout.fields}
    if sorted(layout.fields, key=lambda name: boxes[name][0]) != list(layout.fields):
        raise ValueError(f"Coordinate cells differ from the registered {_PREVIOUS_FAMILY} column order")
    total = sum(layout.widths)
    if any(abs((boxes[name][2] - boxes[name][0]) - (right - left) * share / total) > _EPS
           for name, share in zip(layout.fields, layout.widths, strict=True)):
        raise ValueError(f"Coordinate cells differ from the registered {_PREVIOUS_FAMILY} column widths")


def _coordinate_pages(record, data, labels, schema, images, *, paper=_A4, paper_name="A4", stacked=False, layout=None):
    geometry = _object(data[record["coordinates"]])
    expected_version = 2 if schema == 3 else 1
    if (type(geometry.get("schema_version")) is not int or geometry["schema_version"] != expected_version
            or geometry.get("report_id") != record["report_id"] or geometry.get("coordinate_space") != "pdf_points_top_left"
            or geometry.get("ground_truth_sha256") != record["sha256"][record["ground_truth"]]):
        raise ValueError("Coordinate schema, report identity, frame or label digest differs")
    pages = geometry.get("pages")
    if not isinstance(pages, list) or len(pages) != record["pages"]:
        raise ValueError("Coordinate page count differs from the manifest")
    index = 0
    fields = _FIELDS[:record["column_count"]] if layout is None else layout.fields
    for number, page in enumerate(pages, 1):
        if not isinstance(page, dict) or type(page.get("page")) is not int or page["page"] != number:
            raise ValueError("Invalid coordinate page order")
        width, height = page.get("width"), page.get("height")
        if any(type(v) not in (int, float) or not ref - _EPS <= v <= ref + _EPS
               for v, ref in zip((width, height), paper)):
            raise ValueError(f"Coordinate page dimensions differ from {paper_name}")
        if images:
            size = page.get("image")
            actual = images[number - 1]
            if (not isinstance(size, dict) or size.get("path") != record["images"][number - 1]
                    or any(type(size.get(key)) is not int or size[key] != value
                           for key, value in zip(("width", "height"), actual))):
                raise ValueError("Coordinate image path or size differs from decoded media")
        elif "image" in page:
            raise ValueError("Unexpected image in PDF-only coordinates")
        rows = page.get("rows")
        if not isinstance(rows, list):
            raise ValueError("Invalid coordinate row list")
        previous_bottom = 0.0
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("result_index")) is not int
                    or row["result_index"] != index or index >= len(labels)
                    or row.get("loinc") != labels[index]["loinc"]
                    or (schema == 3 and row.get("observation_id") != labels[index]["observation_id"])):
                raise ValueError("Coordinate row order or identity differs from visible labels")
            row_box = _box(row.get("bbox"), width, height)
            left, top, right, bottom = row_box
            if top < previous_bottom - _EPS:
                raise ValueError("Coordinate rows overlap or are out of order")
            cells = row.get("cells")
            if not isinstance(cells, dict) or set(cells) != set(fields):
                raise ValueError("Coordinate cells differ from the declared columns")
            if stacked:
                _check_stacked_cells(cells, row_box, fields, width, height)
            else:
                if layout is not None:
                    _check_named_cells(cells, row_box, layout, width, height)
                edge = left
                for field in fields:
                    x0, y0, x1, y1 = _box(cells[field], width, height)
                    if (abs(x0 - edge) > _EPS or abs(y0 - top) > _EPS or abs(y1 - bottom) > _EPS
                            or x1 > right + _EPS):
                        raise ValueError("Coordinate cells do not partition the row")
                    edge = x1
                if abs(edge - right) > _EPS:
                    raise ValueError("Coordinate cells do not cover the row")
            previous_bottom = bottom
            index += 1
    if index != len(labels):
        raise ValueError("Coordinate rows do not cover all visible labels")
    return pages


def _matches_lines(expected, lines):
    remaining = normalize("NFC", expected)
    for index, line in enumerate(lines):
        line = normalize("NFC", line)
        if not remaining.startswith(line):
            return False
        remaining = remaining[len(line):]
        if index + 1 < len(lines):
            remaining = remaining.removeprefix(" ")
    return not remaining


def _word_box(word):
    box = tuple(float(word.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax"))
    x0, y0, x1, y1 = box
    if not all(math.isfinite(v) for v in box) or x0 > x1 or y0 > y1:
        raise ValueError("Invalid Poppler word bounds")
    return box


def _audit_page_cells(state, report_id, page, coords, labels, fields, *, paper=_A4, paper_name="A4", stacked=False):
    width, height = (float(page.attrib[key]) for key in ("width", "height"))
    if not all(math.isfinite(v) and abs(v - ref) <= _EPS for v, ref in zip((width, height), paper)):
        raise ValueError(f"Poppler text frame differs from {paper_name}")
    rows = coords["rows"]
    bottoms = [row["bbox"][3] for row in rows]
    edges = None if stacked else [[row["cells"][field][2] for field in fields] for row in rows]
    observed = defaultdict(lambda: defaultdict(list))
    for line_index, line in enumerate(page.iter(_XML + "line")):
        for word in line.findall(_XML + "word"):
            x0, y0, x1, y1 = _word_box(word)
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            r = bisect_right(bottoms, y)
            if r == len(rows) or not rows[r]["bbox"][1] <= y or not rows[r]["bbox"][0] <= x < rows[r]["bbox"][2]:
                continue
            text = word.text or ""
            if stacked:
                matches = [index for index, field in enumerate(fields)
                           if (box := rows[r]["cells"][field])[0] <= x < box[2] and box[1] <= y < box[3]]
                if len(matches) != 1:
                    state.ambiguous_words += 1
                    state.fail("pdf_cells", "Poppler word has no unique stacked result cell", report_id=report_id,
                               page=coords["page"], result_index=rows[r]["result_index"], word=text)
                    continue
                c = matches[0]
            else:
                c = bisect_right(edges[r], x)
                if c == len(fields):
                    continue
            # A word spanning a cell edge may have been coalesced by Poppler.
            # Only require horizontal containment because vertical font bounds
            # can protrude beyond a correctly assigned row.
            left, _, right, _ = rows[r]["cells"][fields[c]]
            if x0 < left - _EPS or x1 > right + _EPS:
                state.ambiguous_words += 1
                state.fail("pdf_cells", "Poppler word crosses a result cell boundary", report_id=report_id,
                           page=coords["page"], result_index=rows[r]["result_index"], field=fields[c], word=text)
            observed[r, c][line_index].append((x0, y0, text))
    for r, row in enumerate(rows):
        index = row["result_index"]
        for c, field in enumerate(fields):
            physical_lines = sorted(observed[r, c].values(), key=lambda words: min(y for _, y, _ in words))
            lines = [" ".join(text for _, _, text in sorted(words)) for words in physical_lines]
            expected = labels[index].get(field)
            if expected is None and field in ("flag", "method"):
                expected = ""
            if not isinstance(expected, str) or not _matches_lines(expected, lines):
                state.pdf_cell_mismatches += 1
                state.fail("pdf_cells", "Printed cell text differs from the visible label", report_id=report_id,
                           page=coords["page"], result_index=index, field=field, expected=expected, observed_lines=lines)
            state.observed["pdf_cells_checked"] += 1
            if field == "previous_value":
                state.observed["previous_cells_checked"] += 1


def _region_lines(lines, left, top, right, bottom):
    selected = []
    for line in lines:
        words = [(box, text) for box, text in line
                 if left <= (box[0] + box[2]) / 2 < right and top <= (box[1] + box[3]) / 2 < bottom]
        if words:
            value = normalize("NFC", " ".join(text for _, text in sorted(words)))
            selected.append((min(box[1] for box, _ in words), min(box[0] for box, _ in words), value))
    return sorted(selected)


def _profile_pdf_assert(state, record, number, field, expected, observed, matches):
    state.observed["pdf_profile_fields_checked"] += 1
    if not matches:
        state.fail("pdf_cells", "Printed text or position differs from the trusted report profile",
                   report_id=record["report_id"], page=number, field=field, expected=expected, observed_lines=observed)


def _check_profile_literals(state, record, number, expected, observed):
    for name, text in expected.items():
        _profile_pdf_assert(state, record, number, name, text, observed, observed.count(text) == 1)
    extras = sorted(set(observed) - set(expected.values()))
    if extras:
        state.fail("pdf_cells", "Unexpected text in the report profile region", report_id=record["report_id"],
                   page=number, observed_lines=extras)


def _profile_first_page(profile, record, scenario, report_index, normalized, drawn=None):
    if scenario in _D3_SCENARIOS:
        fields = profile.header_labels
        age, sex = drawn
        # A coherent-previous report is dated with its current visit; Day 16 with its latest printed visit.
        day = _d3_day(_CURRENT_VISIT) if scenario == _PREVIOUS else max(row["effective_at"] for row in normalized)
        return {
            "laboratory": profile.lab_name, "issue_notice": profile.issue_notice(),
            "patient": f"{fields['patient']}: {profile.case_name(report_index + 1)}",
            "patient_id": f"ID: {record['report_id']}",
            "date": f"{fields['date']}: {profile.format_date(day[:10])}",
            "age": f"{fields['age']}: {age} {fields['age_many']}",
            "sex": f"{fields['sex']}: {sex}",
            "clinician": f"{fields['clinician']}: {profile.clinician_name}",
        }
    repeat_episode = report_index % 2 if scenario == _ABSENT_REPEAT else None
    corrected = scenario == _CORRECTION and record["report_version"] == 2
    if repeat_episode is not None:
        case_number = report_index // 2
        patient_id = f"RPT_{report_index - repeat_episode:06d}"
    elif corrected:
        case_number, patient_id = 0, record["replaces_report_id"]
    else:
        case_number, patient_id = report_index, record["report_id"]
    fields = profile.header_labels
    collected = profile.format_date(normalized[0]["effective_at"][:10])
    return {
        "laboratory": profile.lab_name,
        "issue_notice": profile.issue_notice(corrected=corrected, report_id=record["report_id"],
                                            repeat_episode=repeat_episode),
        "patient": f"{fields['patient']}: {profile.case_name(case_number + 1)}",
        "patient_id": f"ID: {patient_id}",
        "date": f"{fields['date']}: {collected}",
        "age": f"{fields['age']}: 45 {fields['age_many']}",
        "sex": f"{fields['sex']}: —",
        "clinician": f"{fields['clinician']}: {profile.clinician_name}",
    }


def _audit_profile_pdf_page(state, record, page, coords, labels, normalized, selection, report_index):
    profile, family = selection
    number, width, height = coords["page"], *profile.paper_points
    rows = coords["rows"]
    lines = [[(_word_box(word), word.text or "") for word in line.findall(_XML + "word")]
             for line in page.iter(_XML + "line")]
    header_end = _PROFILE_HEADER_LIMIT if number == 1 else 0
    if number == 1:
        header = [value for _, _, value in _region_lines(lines, 0, 0, width, header_end)]
        expected = _profile_first_page(profile, record, state.scenario, report_index, normalized,
                                       drawn=state.coherent_header)
        _check_profile_literals(state, record, number, expected, header)
        if state.scenario == _ABSENT_REPEAT:
            state.observed["pdf_header_fields_checked"] += 3
    footer = [value for _, _, value in _region_lines(lines, 0, height - _PROFILE_FOOTER_DEPTH, width, height)]
    _check_profile_literals(state, record, number,
                            {"page_caption": f"{profile.page_label} {number}", "training_notice": profile.page_notice},
                            footer)

    top = header_end
    previous_panel = None
    for row_number, row in enumerate(rows):
        panel = labels[row["result_index"]]["panel"]
        gap = _region_lines(lines, 0, top, width, row["bbox"][1])
        if panel != previous_panel:
            positions = [y for y, _, value in gap if value == panel]
            _profile_pdf_assert(state, record, number, "panel", panel, [value for _, _, value in gap],
                                len(positions) == 1)
            if row_number == 0 and family.family_id in ("sectioned-table", _PREVIOUS_FAMILY):
                end = positions[0] if positions else row["bbox"][1]
                for field, title in _column_titles(profile, family, state.layout):
                    left, _, right, _ = row["cells"][field]
                    observed = [value for _, _, value in _region_lines(lines, left, top, right, end)]
                    _profile_pdf_assert(state, record, number, field, title, observed, _matches_lines(title, observed))
            elif len(gap) != 1 and positions:
                state.fail("pdf_cells", "Unexpected text in the report profile panel region",
                           report_id=record["report_id"], page=number, observed_lines=[value for _, _, value in gap])
        top, previous_panel = row["bbox"][3], panel


def _audit_report(root, record, index, meta, state, inventory, pdfinfo, pdftotext, selection=None):
    check = "manifest"
    report_id = record.get("report_id")
    fmt = meta["format"]
    coordinates = meta["coordinates"]
    expected_id = f"RPT_{index:06d}"
    if meta.get("scenario") == _CORRECTION and index == meta["count"] - 1:
        expected_id = "RPT_000000_v2"
    profile, family = selection if selection else (None, None)
    paper, paper_name = (profile.paper_points, profile.paper_size) if profile else (_A4, "A4")
    stacked = family is not None and family.family_id == "stacked-panel"
    try:
        if report_id != expected_id:
            raise ValueError(f"Unexpected report ID: expected {expected_id}")
        paths, pdf, images = _report_paths(record, report_id, fmt, coordinates)
        pages, rows = record["pages"], record["result_count"]
        columns = record.get("column_count")
        if coordinates and (type(columns) is not int or not 3 <= columns <= len(_FIELDS)):
            raise ValueError("Invalid coordinate column declaration")
        if profile is not None:
            if (any(record.get(name) != meta[name] for name in _PRESENTATION_FIELDS)
                    or type(record["layout_revision"]) is not int or columns != family.column_count
                    or state.layout is not None and columns != len(state.layout.fields)):
                raise ValueError("Manifest presentation differs from the trusted report profile and layout")
        elif state.schema == 3 and not record.keys().isdisjoint(_PRESENTATION_FIELDS):
            raise ValueError("Manifest presentation lacks corresponding run metadata")
        counts = dict(pages=pages, pdfs=int(pdf is not None), pdf_pages=pages if pdf else 0,
                      jpeg_images=len(images), visible_labels=1, normalized_labels=1,
                      visible_rows=rows, normalized_rows=rows, coordinate_files=int(coordinates),
                      coordinate_pages=pages if coordinates else 0, coordinate_rows=rows if coordinates else 0,
                      cells=rows * columns if coordinates else 0)
        state.declared.update(counts)
        data = _report_bytes(root, record, paths, inventory)
        state.completed["manifest"] += 1

        check = "labels"
        labels, normalized = _labels(record, data, state.schema)
        state.observed.update(visible_labels=1, normalized_labels=1, visible_rows=len(labels), normalized_rows=len(labels))
        if state.schema == 3:
            if state.scenario == _ABSENT_REPEAT:
                _audit_absent_repeat(state, meta, record, index, labels, normalized, profile=profile)
            _v3_lineage(state, meta, record, index, normalized)
            if profile is not None and state.scenario in _D3_SCENARIOS:
                state.coherent_header = None
                previous = (_previous_rows(data[record["normalized_ground_truth"]], labels)
                            if state.scenario == _PREVIOUS else None)
                _audit_coherent_report(state, meta, record, index, profile, labels, normalized, previous=previous)
            elif profile is not None:
                _audit_profile_labels(profile, labels, normalized)
        state.completed["labels"] += 1

        check = "media"
        if pdf:
            actual_pages = _pdf_page_count(data[pdf], pdfinfo, pages, paper, paper_name)
            if "pdf" not in state.decoders:
                state.decoders["pdf"] = (state.oracle["pdfinfo"] if pdfinfo
                                         else f"pypdfium2 {version('pypdfium2')}")
            state.observed.update(pdfs=1, pdf_pages=actual_pages, pages=actual_pages)
            if actual_pages != pages:
                raise ValueError(f"PDF page count {actual_pages} differs from the declared {pages}")
        dimensions = []
        for image in images:
            size = _jpg_size(data[image])
            if "jpeg" not in state.decoders:
                state.decoders["jpeg"] = f"Pillow {version('Pillow')}"
            state.observed["jpeg_images"] += 1
            dpi = meta.get("dpi")
            if type(dpi) is int and 72 <= dpi <= 600:
                for points, pixels in zip(_A4, size, strict=True):
                    scale = points * dpi / 72
                    if not math.ceil(scale - _EPS) <= pixels <= math.ceil(scale + _EPS):
                        raise ValueError(f"JPEG dimensions differ from declared DPI: {image}")
            dimensions.append(size)
        if not pdf:
            state.observed["pages"] += len(dimensions)
        state.completed["media"] += 1

        if coordinates:
            check = "geometry"
            geometry = _coordinate_pages(record, data, labels, state.schema, dimensions,
                                         paper=paper, paper_name=paper_name, stacked=stacked, layout=state.layout)
            if profile is not None and any(not page["rows"] for page in geometry):
                raise ValueError("A profiled PDF page must contain at least one linked observation")
            state.observed.update(coordinate_files=1, coordinate_pages=len(geometry),
                                  coordinate_rows=len(labels), cells=len(labels) * columns)
            state.completed["geometry"] += 1
            if pdftotext:
                check = "pdf_cells"
                xhtml = _run(pdftotext, ["-bbox-layout", "-enc", "UTF-8", "-", "-"], data[pdf]).stdout
                oracle_pages = ElementTree.fromstring(xhtml).findall(".//" + _XML + "page")
                if len(oracle_pages) != len(geometry):
                    raise ValueError("Poppler word output page count differs from the sidecar")
                fields = _FIELDS[:columns] if state.layout is None else state.layout.fields
                for page, coords in zip(oracle_pages, geometry, strict=True):
                    _audit_page_cells(state, report_id, page, coords, labels, fields,
                                      paper=paper, paper_name=paper_name, stacked=stacked)
                    if selection is not None:
                        _audit_profile_pdf_page(state, record, page, coords, labels, normalized, selection, index)
                if state.scenario == _ABSENT_REPEAT and selection is None:
                    _audit_absent_repeat_header(state, report_id, oracle_pages[0], index)
                state.completed["pdf_cells"] += 1
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, ImportError, ElementTree.ParseError) as exc:
        state.fail(check, str(exc), report_id=report_id)


def audit_dataset(dataset: Path, *, expected_count: int, pdf_oracle: str | None = None,
                  require_registration: bool = False) -> dict:
    """Read one retained dataset independently and return a versioned receipt."""
    state = _Audit(expected_count)
    state.unavailable["registration"] = "no_supported_view_registration"
    if require_registration:
        state.fail("registration", "Requested view registration audit is unavailable")
    if pdf_oracle is None:
        state.unavailable["pdf_cells"] = "not_requested"
    pdfinfo = pdftotext = None
    try:
        if type(expected_count) is not int or expected_count < 1:
            raise ValueError("Expected report count must be a positive integer")
        root = dataset.resolve(strict=True)
        data = _entry(root, "metadata.json").read_bytes()
        state.source["metadata_sha256"] = hashlib.sha256(data).hexdigest()
        meta = _object(data)
        schema, count, fmt = meta.get("schema_version"), meta.get("count"), meta.get("format")
        if (type(schema) is not int or schema not in (2, 3) or type(count) is not int or count < 1
                or fmt not in ("pdf", "jpg", "both") or (schema == 3 and fmt != "pdf")):
            raise ValueError("Unsupported dataset schema, count or format")
        if schema == 3 and (meta.get("scenario") not in _V3_SCENARIOS
                            or not isinstance(meta.get("case_namespace"), str) or not meta["case_namespace"]
                            or (meta["scenario"] == _CORRECTION and count < 2)
                            or (meta["scenario"] in _D3_SCENARIOS and (
                                type(meta.get("seed")) is not int or "report_profile" not in meta
                                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", meta["case_namespace"])))
                            or (meta["scenario"] == _ABSENT_REPEAT and (
                                count % 2 or type(meta.get("seed")) is not int or type(meta.get("european")) is not bool
                                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", meta["case_namespace"])
                            ))):
            raise ValueError("Unsupported schema-v3 scenario, case namespace or count")
        if "dpi" in meta and (type(meta["dpi"]) is not int or not 72 <= meta["dpi"] <= 600):
            raise ValueError("Invalid declared DPI")
        state.schema, state.declared["reports"] = schema, count
        state.scenario = meta.get("scenario") if schema == 3 else None
        if state.scenario in _D3_SCENARIOS:
            digests = dict(_COHERENT_DIGESTS)
            if state.scenario == _PREVIOUS:
                digests["extended_layouts_sha256"] = _EXTENDED_LAYOUTS.name
            for key, name in digests.items():
                if meta.get(key) != hashlib.sha256((_COHERENT_RESOURCES / name).read_bytes()).hexdigest():
                    raise ValueError(f"Coherent metadata {key} differs from the trusted resource")
            minimum = meta.get("min_loinc_coverage")
            if type(minimum) is not int or not 0 <= minimum <= count:
                raise ValueError("Coherent minimum coverage must lie between 0 and the report count")
        if schema == 3 and state.scenario != _PREVIOUS and "extended_layouts_sha256" in meta:
            raise ValueError(f"Only {_PREVIOUS} binds the extended layout resource")
        selection = _profile_selection(meta) if schema == 3 else None
        if selection is not None:
            state.profile = selection[0].profile_id
            if state.scenario == _PREVIOUS:
                state.layout = _named_layout(state.profile)
                if (meta["template_family_id"], meta["layout_id"], meta["layout_revision"]) != (
                        _PREVIOUS_FAMILY, state.layout.layout_id, state.layout.layout_revision):
                    raise ValueError(f"{_PREVIOUS} requires the {_PREVIOUS_FAMILY} layout of the extended resource")
            elif selection[1].family_id == _PREVIOUS_FAMILY:
                raise ValueError(f"The {_PREVIOUS_FAMILY} family requires {_PREVIOUS}")
        if count != expected_count:
            state.fail("manifest", f"Metadata declares {count} reports, expected {expected_count}")
        coordinates = meta.get("coordinates", schema == 3)
        if type(coordinates) is not bool or (schema == 3 and not coordinates):
            raise ValueError("Invalid coordinate declaration")
        meta["coordinates"] = coordinates
        if not coordinates:
            state.unavailable["geometry"] = "no_coordinates"
        if pdf_oracle == "poppler":
            if fmt == "jpg" or not coordinates:
                state.unavailable["pdf_cells"] = "requires_pdf_and_coordinates"
                state.fail("pdf_cells", "Requested PDF cell audit requires retained PDFs and coordinates")
            else:
                pdfinfo, pdftotext = shutil.which("pdfinfo"), shutil.which("pdftotext")
                missing = [name for name, tool in (("pdfinfo", pdfinfo), ("pdftotext", pdftotext)) if not tool]
                if missing:
                    state.unavailable["pdf_cells"] = "missing_poppler_tools"
                    state.fail("pdf_cells", "Missing requested Poppler tools: " + ", ".join(missing))
                    pdfinfo = pdftotext = None
                else:
                    state.oracle = {"name": "poppler", "pdfinfo": _tool_version(pdfinfo),
                                    "pdftotext": _tool_version(pdftotext)}
        elif pdf_oracle is not None:
            raise ValueError("Unsupported PDF oracle")
        inventory = {name: {path.name for path in _entry(root, name, directory=True).iterdir()}
                     if (root / name).exists() or (root / name).is_symlink() else set() for name in _MANAGED}
        digest = hashlib.sha256()
        with _entry(root, "reports.jsonl").open("rb") as stream:
            for index, line in enumerate(stream):
                digest.update(line)
                try:
                    record = _object(line)
                except (ValueError, UnicodeError) as exc:
                    state.fail("manifest", f"Invalid reports.jsonl line {index + 1}: {exc}")
                    continue
                state.observed["reports"] += 1
                _audit_report(root, record, index, meta, state, inventory, pdfinfo, pdftotext, selection=selection)
        state.source["reports_sha256"] = digest.hexdigest()
        if state.scenario in _D3_SCENARIOS:  # recounted from the current rows: previous values are not targets
            recorded = _object(_entry(root, "coverage_report.json").read_bytes())
            counted = {"total_reports": count, "total_pages": state.declared["pages"],
                       "loinc_counts": dict(sorted(state.coherent_counts.items()))}
            if recorded != counted:
                state.fail("manifest", "Coverage report differs from the rows and pages counted in the dataset")
        if state.observed["reports"] != count:
            state.fail("manifest", f"Observed {state.observed['reports']} reports, metadata declares {count}")
        for directory, remaining in inventory.items():
            if remaining:
                state.fail("manifest", f"{len(remaining)} unmatched entries in {directory}: {min(remaining)}")
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, ImportError) as exc:
        state.fail("manifest", str(exc))
    return state.receipt()


def _print_receipt(receipt, **options):
    """Write a JSON receipt to stdout as LF UTF-8 bytes on every platform, as score_lab_rows.py writes its result."""
    sys.stdout.flush()
    sys.stdout.buffer.write((json.dumps(receipt, indent=2, ensure_ascii=False, **options) + "\n").encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset", help="Audit an on-disk schema-v2 or schema-v3 dataset")
    dataset.add_argument("--dataset", type=Path, required=True)
    dataset.add_argument("--expected-count", type=int, required=True)
    dataset.add_argument("--pdf-oracle", choices=("poppler",))
    dataset.add_argument("--require-registration", action="store_true")
    replay = commands.add_parser("replay", help="Replay scores for a frozen benchmark")
    replay.add_argument("--baselines", type=Path, required=True)
    replay.add_argument("--baseline", required=True)
    replay.add_argument("--asset", type=Path)
    inventory = commands.add_parser("inventory", help="Audit the source release ledger and allowlist")
    inventory.add_argument("--source", type=Path, required=True)
    release = commands.add_parser("release", help="Audit a source ZIP against the verified checkout")
    release.add_argument("--archive", type=Path, required=True)
    release.add_argument("--source", type=Path, required=True)
    release.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ("inventory", "release"):
        if __package__:
            from .lib.evaluation_release import audit_inventory, audit_release
        else:
            from lib.evaluation_release import audit_inventory, audit_release

        try:
            if args.command == "inventory":
                receipt = audit_inventory(args.source)
            else:
                receipt = audit_release(args.archive, args.source, args.report)
        except (OSError, ValueError) as exc:
            print(f"{args.command}: {exc}", file=sys.stderr)
            return 2
        _print_receipt(receipt, allow_nan=False)
        return 0
    if args.command == "replay":
        if __package__:
            from .replay_evaluation_baselines import replay_baseline
        else:
            from replay_evaluation_baselines import replay_baseline

        receipt = replay_baseline(args.baselines, args.baseline, args.asset)
        if not receipt["passed"]:
            for check, result in receipt["checks"].items():
                if result["status"] == "fail" or result.get("reason") not in (None, "not_run", "not_an_archive"):
                    print(f"{args.baseline}: {check}: {result['reason']}", file=sys.stderr)
        _print_receipt(receipt, allow_nan=False)
        return 0 if receipt["passed"] else 2
    receipt = audit_dataset(args.dataset, expected_count=args.expected_count,
                            pdf_oracle=args.pdf_oracle, require_registration=args.require_registration)
    for finding in receipt["failures"]:
        prefix = f"{finding['report_id']}: " if finding.get("report_id") else ""
        print(f"{prefix}{finding['message']}", file=sys.stderr)
    _print_receipt(receipt)
    return 0 if receipt["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
