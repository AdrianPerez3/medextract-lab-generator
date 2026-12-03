"""Produce the opt-in schema-v3 PDF scenarios."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import partial
from importlib.metadata import version
from itertools import chain
import json
from pathlib import Path
from random import Random
import re
import sys
from uuid import NAMESPACE_URL, uuid5

from .dataset_output import file_sha256
from .observations import Absent, Censored, Observation, Quantity, observation_to_json
from .report_profiles import (
    EXTENDED_FAMILY_IDS, REPORT_PROFILES_PATH, LayoutFamily, ReportProfile, family_template_columns,
    get_layout_family, get_report_profile, presentation_ids, presentation_metadata,
)


SCENARIO = "glucose-repeat-draw-v1"
CORRECTION_SCENARIO = "glucose-repeat-draw-correction-v1"
ABSENT_REPEAT_SCENARIO = "glucose-absent-repeat-v1"
LOINC = "2345-7"
PDF_BOTTOM_MARGIN = 50
ORIGINAL_ISSUED_AT = "2030-01-02T10:00:00Z"
CORRECTION_ISSUED_AT = "2030-01-02T10:30:00Z"
ORIGINAL_NOTICE = "Ejemplo de informe en español"
_PROJECT_URL = "https://github.com/AdrianPerez3/medextract-lab-generator/"
_NAMESPACE = uuid5(NAMESPACE_URL, _PROJECT_URL + SCENARIO)
_ABSENT_REPEAT_NAMESPACE = uuid5(NAMESPACE_URL, _PROJECT_URL + ABSENT_REPEAT_SCENARIO)
_CASE_NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_CATALOG_NAME = "Glucose [Mass/volume] in Serum or Plasma"
_MEASUREMENT_POLICY = "fixture-serum-glucose-v1"
_ABSENT_REPEAT_DAYS = ("2030-01-02", "2030-01-03")
_NOT_PERFORMED = Absent("not-performed", "http://terminology.hl7.org/CodeSystem/data-absent-reason")


def check_case_namespace(namespace):
    if not isinstance(namespace, str) or not _CASE_NAMESPACE.fullmatch(namespace):
        raise ValueError("--case-namespace must be 1–128 ASCII letters, digits, dots, underscores or hyphens "
                         "and start with a letter or digit")


def _identity(kind, *parts, root=_NAMESPACE):
    return str(uuid5(root, json.dumps([kind, *parts], separators=(",", ":"))))


def _glucose_quantity(case_id):
    cents = Random(case_id).randrange(8000, 11000)
    return Quantity(Decimal(f"{cents // 100}.{cents % 100:02d}"), "mg/dL")


def case_observations(namespace, seed, index, *, corrected=False):
    """Generate two observations from explicit draw slots before presentation."""
    case_id = _identity("case", namespace, seed, index)
    episode_id = _identity("episode", case_id, 0)
    results = (
        _glucose_quantity(case_id),
        Censored("<" if corrected else "<=", Decimal("0.050"), "mg/dL", "fixture-glucose-reportable-limit-v1"),
    )
    observations = tuple(
        Observation(
            observation_id=_identity("observation", episode_id, slot, 0),
            specimen_id=_identity("specimen", episode_id, slot),
            loinc=LOINC, loinc_version="2.82", catalog_name=_CATALOG_NAME,
            effective_at=f"2030-01-02T{8 + slot:02d}:00:00Z",
            status="corrected" if corrected and slot == 1 else "final",
            measurement_policy_id=_MEASUREMENT_POLICY, result=result, panel_id=f"draw-{slot + 1}",
        )
        for slot, result in enumerate(results)
    )
    return case_id, episode_id, observations


def report_identifier(case_index, *, corrected=False):
    base = f"RPT_{case_index:06d}"
    return base + "_v2" if corrected else base


def absent_repeat_observations(namespace, seed, index, episode):
    """Generate one observation per draw, sharing only the case across episodes."""
    identity = partial(_identity, root=_ABSENT_REPEAT_NAMESPACE)
    case_id = identity("case", namespace, seed, index)
    episode_id = identity("episode", case_id, episode)
    day = _ABSENT_REPEAT_DAYS[episode]
    observation = Observation(
        observation_id=identity("observation", episode_id, 0, 0),
        specimen_id=identity("specimen", episode_id, 0),
        loinc=LOINC, loinc_version="2.82", catalog_name=_CATALOG_NAME,
        effective_at=f"{day}T08:00:00Z", status="final" if episode else "cancelled",
        measurement_policy_id=_MEASUREMENT_POLICY,
        result=_glucose_quantity(case_id) if episode else _NOT_PERFORMED,
        panel_id=f"draw-{episode + 1}",
    )
    return case_id, episode_id, (observation,)


def absent_repeat_report_identifier(index, episode):
    return report_identifier(2 * index + episode)


def absent_repeat_issued_at(episode):
    return f"{_ABSENT_REPEAT_DAYS[episode]}T10:00:00Z"


def absent_repeat_collection_date(episode):
    return date.fromisoformat(_ABSENT_REPEAT_DAYS[episode]).strftime("%d/%m/%Y")


def absent_repeat_notice(episode):
    return ("Primera toma: prueba no realizada", "Segunda toma: resultado final")[episode]


def correction_notice(report_id):
    return f"Informe corregido (versión 2) · {report_id}"


def visible_row(observation, european, *, profile: ReportProfile | None = None):
    result = observation.result
    separator = profile.decimal_separator if profile else ("," if european else ".")
    if isinstance(result, (Quantity, Censored)):
        if isinstance(result, Quantity):
            comparator, decimal = "", result.decimal
        else:
            comparator = {"<=": "≤", ">=": "≥"}.get(result.comparator, result.comparator)
            decimal = result.limit_decimal
        value, unit = comparator + format(decimal, "f").replace(".", separator), result.ucum
    elif result == _NOT_PERFORMED:
        value, unit = profile.absent_literal if profile else "No realizado", ""
    else:
        raise ValueError("The PDF preview supports quantity, censored quantity and not-performed results")
    slot = observation.panel_id.removeprefix("draw-")
    return {
        "observation_id": observation.observation_id, "loinc": observation.loinc,
        "test_name": profile.assay_label(observation.loinc) if profile else "Glucosa", "value": value, "unit": unit,
        "reference_range": "", "flag": None, "panel": profile.panel_title(int(slot)) if profile else f"Muestra {slot}",
    }


def generator_sources(*, profiled=False, coherent=False, previous=False):
    from generate_complete_synthetic import GENERATOR_SOURCES

    sources = {**GENERATOR_SOURCES,
               "scripts/lib/observations.py": Path(__file__).with_name("observations.py"),
               "scripts/lib/pdf_dataset_v3.py": Path(__file__)}
    if profiled:
        sources.update({"scripts/lib/report_profiles.py": Path(__file__).with_name("report_profiles.py"),
                        "scripts/lib/resources/report_profiles.json": REPORT_PROFILES_PATH})
    if coherent:
        from .coherent_reports_v3 import source_files

        sources.update(source_files())
    if previous:  # Day 16's coherent sources, then the previous-result module and the extended layout registry
        from .coherent_previous_v3 import source_files as previous_source_files

        sources.update(previous_source_files())
    return sources


@dataclass(frozen=True, slots=True)
class _RenderJob:
    root: Path
    namespace: str
    seed: int
    index: int
    european: bool
    report_version: int | None = None
    absent_repeat_episode: int | None = None
    profile: ReportProfile | None = None
    family: LayoutFamily | None = None
    coherent: bool = False
    previous: bool = False


def _coherent_content(job):
    from .coherent_reports_v3 import SCENARIO as COHERENT, case_report, visible_rows

    case, case_id, episode_id, observations = case_report(job.namespace, job.seed, job.index)
    labels = visible_rows(observations, job.profile)
    report_id, report = _d3_report(job, case, observations[-1], labels, COHERENT)
    return report_id, case_id, episode_id, observations, labels, report


def _previous_content(job):
    """Visit 1 as the current result and visit 0 in the previous column; the header date is the current one."""
    from . import coherent_previous_v3 as previous_scenario

    case, case_id, episode_id, observations, previous = previous_scenario.case_report(
        job.namespace, job.seed, job.index)
    labels = previous_scenario.visible_rows(observations, previous, job.profile)
    report_id, report = _d3_report(job, case, observations[-1], labels, previous_scenario.SCENARIO)
    return report_id, case_id, episode_id, observations, previous, labels, report


def _d3_report(job, case, last, labels, scenario):
    """Compose one profiled D3 report from its printed rows, grouped by consecutive panel title."""
    from .coherent_reports_v3 import header_values
    from .report_composer import ReportContent, ReportTest

    profile = job.profile
    panels = []
    for row in labels:
        test = ReportTest(loinc=row["loinc"], display_name=row["test_name"], value=row["value"], unit=row["unit"],
                          ref_range="", flag=None, panel_name=row["panel"], is_numeric=bool(row["unit"]),
                          previous_value=row.get("previous_value"))
        if panels and panels[-1][0] == row["panel"]:
            panels[-1][1].append(test)
        else:
            panels.append((row["panel"], [test]))
    report_id = report_identifier(job.index)
    age, sex = header_values(case, profile)
    report = ReportContent(
        report_id=report_id, patient_name=profile.case_name(job.index + 1), patient_age=age, patient_sex=sex,
        patient_id=report_id, collection_date=profile.format_date(last.effective_at[:10]),
        lab_name=profile.lab_name, lab_address=profile.original_issue_notice, doctor_name=profile.clinician_name,
        panels=panels, profile_name=scenario, region="spain", ground_truth={},
    )
    return report_id, report


def _render_report(job):
    from .report_composer import ReportContent, ReportTest

    corrected = job.report_version == 2
    episode = job.absent_repeat_episode
    previous = None
    if job.previous:
        report_id, case_id, episode_id, observations, previous, labels, report = _previous_content(job)
        profile, family = job.profile, job.family
    elif job.coherent:
        report_id, case_id, episode_id, observations, labels, report = _coherent_content(job)
        profile, family = job.profile, job.family
    else:
        report_id, case_id, episode_id, observations, labels, report, profile, family = _glucose_content(
            job, corrected, episode, ReportContent, ReportTest)
    return _emit(job, report_id, case_id, episode_id, observations, labels, report, profile, family, corrected,
                 previous=previous)


def _glucose_content(job, corrected, episode, ReportContent, ReportTest):
    if episode is None:
        patient_id = report_identifier(job.index)
        report_id = report_identifier(job.index, corrected=corrected)
        case_id, episode_id, observations = case_observations(job.namespace, job.seed, job.index, corrected=corrected)
        collection_date = "02/01/2030"
        notice = correction_notice(report_id) if corrected else ORIGINAL_NOTICE
        scenario = SCENARIO
    else:
        patient_id = absent_repeat_report_identifier(job.index, 0)
        report_id = absent_repeat_report_identifier(job.index, episode)
        case_id, episode_id, observations = absent_repeat_observations(job.namespace, job.seed, job.index, episode)
        collection_date = absent_repeat_collection_date(episode)
        notice = absent_repeat_notice(episode)
        scenario = ABSENT_REPEAT_SCENARIO
    profile, family = job.profile, job.family
    labels = [visible_row(obs, job.european, profile=profile) for obs in observations]
    panels = [(row["panel"], [ReportTest(
        loinc=row["loinc"], display_name=row["test_name"], value=row["value"], unit=row["unit"],
        ref_range="", flag=None, panel_name=row["panel"], is_numeric=bool(row["unit"]),
    )]) for row in labels]
    display_number = job.index + 1
    case_name = f"Caso sintético {display_number}"
    lab_name = "Laboratorio sintético"
    clinician_name = "Equipo de simulación"
    if profile is not None:
        collection_date = profile.format_date(observations[0].effective_at[:10])
        notice = profile.issue_notice(corrected=corrected, report_id=report_id, repeat_episode=episode)
        case_name = profile.case_name(display_number)
        lab_name = profile.lab_name
        clinician_name = profile.clinician_name
    report = ReportContent(
        report_id=report_id, patient_name=case_name, patient_age=45,
        patient_sex="—", patient_id=patient_id, collection_date=collection_date,
        lab_name=lab_name, lab_address=notice,
        doctor_name=clinician_name, panels=panels, profile_name=scenario, region="spain", ground_truth={},
    )
    return report_id, case_id, episode_id, observations, labels, report, profile, family


def _template(family, profile, previous_date):
    """The schema-v3 producer's template: the family's named columns (legacy dicts for old families)."""
    from .template_engine import _cols_3

    columns = (family_template_columns(family, profile, previous_date=previous_date) if family is not None
               else _cols_3())
    return {"columns": columns, "template_text_revision": 2,
            "margins": {"top": 60, "bottom": PDF_BOTTOM_MARGIN, "left": 60, "right": 50}}


def _check_previous_cells(report, family):
    """A previous-column row always prints a literal (an absence prints the glossary literal, never a blank);
    a family without the column must not be handed a previous value it would silently drop."""
    printed = family is not None and "previous_value" in family.columns
    for _, tests in report.panels:
        for test in tests:
            if printed and (not isinstance(test.previous_value, str) or not test.previous_value.split()):
                raise ValueError(f"{report.report_id}: every {family.family_id} row needs a printed previous_value "
                                 f"({test.loinc})")
            if not printed and test.previous_value is not None:
                name = family.family_id if family is not None else "An unprofiled report"
                raise ValueError(f"{report.report_id}: {name} has no previous column for {test.loinc}")


def _emit(job, report_id, case_id, episode_id, observations, labels, report, profile, family, corrected, *,
          previous=None):
    from generate_complete_synthetic import render_simple_pdf, _write_json_artifact

    pdf = f"pdfs/{report_id}.pdf"
    visible = f"ground_truth/{report_id}.json"
    normalized = f"normalized_ground_truth/{report_id}.json"
    coordinates = f"coordinates/{report_id}.json"
    geometry, headings = [], []
    column_count = family.column_count if family is not None else 3
    presentation = {"profile": profile, "template_family": family.family_id} if profile is not None else {}
    earlier = None
    if previous is not None:
        from .coherent_previous_v3 import previous_date

        earlier = previous_date(previous)
    _check_previous_cells(report, family)
    pages = render_simple_pdf(
        report, _template(family, profile, earlier), job.root / pdf,
        coordinate_pages=geometry, heading_pages=headings, **presentation,
    )
    for page in geometry:
        for row in page["rows"]:
            row["observation_id"] = labels[row["result_index"]]["observation_id"]
    typed = {"results": [observation_to_json(obs) for obs in observations]}
    if previous is not None:  # both lists in printed order; the previous visit is a distractor, not a target
        typed["previous_results"] = [observation_to_json(obs) for obs in previous]
    # Schema 3 was never published with native newlines: LF everywhere keeps label digests, reports.jsonl and the
    # identifiers derived from it the same on every platform.
    digests = {
        pdf: file_sha256(job.root / pdf),
        visible: _write_json_artifact(job.root / visible, {"results": labels}, newline="\n", indent=2),
        normalized: _write_json_artifact(job.root / normalized, typed, newline="\n", indent=2),
    }
    digests[coordinates] = _write_json_artifact(job.root / coordinates, {
        "schema_version": 2, "report_id": report_id, "coordinate_space": "pdf_points_top_left",
        "ground_truth_sha256": digests[visible], "pages": geometry,
    }, newline="\n", allow_nan=False)
    record = {
        "report_id": report_id, "case_id": case_id, "episode_id": episode_id,
        "pages": pages, "result_count": len(labels), "column_count": column_count, "pdf": pdf,
        "ground_truth": visible, "normalized_ground_truth": normalized, "coordinates": coordinates,
        "heading_layout": {"report_id": report_id, "pages": headings}, "sha256": digests,
    }
    if profile is not None:
        record.update(presentation_ids(profile, family))
    if job.report_version is not None:
        record.update(
            report_version=job.report_version, report_status="corrected" if corrected else "final",
            replaces_report_id=report_identifier(job.index) if corrected else None,
            issued_at=(absent_repeat_issued_at(job.absent_repeat_episode) if job.absent_repeat_episode is not None
                       else CORRECTION_ISSUED_AT if corrected else ORIGINAL_ISSUED_AT),
        )
    return record


def coverage(count, pages, *, rows_per_report=2):
    return {"total_reports": count, "total_pages": pages, "loinc_counts": {LOINC: rows_per_report * count}}


def generate_pdf_run(args, output):
    from generate_complete_synthetic import _rendered_reports, _write_json_artifact
    from . import coherent_previous_v3 as previous_scenario
    from .coherent_reports_v3 import SCENARIO as COHERENT, coverage as coherent_coverage, provenance

    coherent = args.scenario == COHERENT
    previous = args.scenario == previous_scenario.SCENARIO
    d3 = coherent or previous
    if args.min_loinc_coverage > (args.count if d3 else 2 * args.count):
        raise ValueError(f"Minimum coverage of {args.min_loinc_coverage} exceeds the preview's distinct draw count")
    if d3 and not args.report_profile:
        raise ValueError(f"{args.scenario} requires a report profile")
    template_family = args.template_family
    if previous:
        template_family = template_family or previous_scenario.FAMILY  # the scenario's own layout by default
        if template_family != previous_scenario.FAMILY:
            raise ValueError(f"{previous_scenario.SCENARIO} requires the {previous_scenario.FAMILY} family")
    elif template_family in EXTENDED_FAMILY_IDS:
        raise ValueError(f"The {template_family} family requires {previous_scenario.SCENARIO}")
    trusted_provenance = previous_scenario.provenance if previous else provenance
    trusted = trusted_provenance() if d3 else {}
    profile = get_report_profile(args.report_profile) if args.report_profile else None
    family = get_layout_family(template_family) if profile else None
    presentation = presentation_metadata(profile, family) if profile else {}
    render_job = partial(_RenderJob, root=output, namespace=args.case_namespace, seed=args.seed,
                         european=args.european, profile=profile, family=family)
    for directory in ("pdfs", "ground_truth", "normalized_ground_truth", "coordinates"):
        (output / directory).mkdir()
    if previous:
        scenario, count, rows_per_report = previous_scenario.SCENARIO, args.count, None
        jobs = (render_job(index=index, previous=True) for index in range(args.count))
    elif coherent:
        scenario, count, rows_per_report = COHERENT, args.count, None
        jobs = (render_job(index=index, coherent=True) for index in range(args.count))
    elif args.scenario == ABSENT_REPEAT_SCENARIO:
        scenario, count, rows_per_report = ABSENT_REPEAT_SCENARIO, 2 * args.count, 1
        jobs = (render_job(index=index, report_version=1, absent_repeat_episode=episode)
                for index in range(args.count) for episode in (0, 1))
    else:
        originals = (render_job(index=index, report_version=1 if args.include_correction else None)
                     for index in range(args.count))
        jobs, count, rows_per_report, scenario = originals, args.count, 2, SCENARIO
        if args.include_correction:
            jobs = chain(originals, (render_job(index=0, report_version=2),))
            count += 1
            scenario = CORRECTION_SCENARIO
    page_count = 0
    workers = min(args.workers, count)
    with (output / "reports.jsonl").open("x", encoding="utf-8", newline="\n") as manifest:
        for record in _rendered_reports(jobs, workers, render_images=False, render=_render_report):
            page_count += record["pages"]
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    _write_json_artifact(output / "coverage_report.json",
                         previous_scenario.coverage(args.case_namespace, args.seed, count, page_count) if previous else
                         coherent_coverage(args.case_namespace, args.seed, count, page_count) if coherent else
                         coverage(count, page_count, rows_per_report=rows_per_report), newline="\n", indent=2)
    sources = {name: file_sha256(path) for name, path in generator_sources(
        profiled=bool(profile), coherent=coherent, previous=previous).items()}
    if profile and sources["scripts/lib/resources/report_profiles.json"] != presentation["report_profiles_sha256"]:
        raise ValueError("Report profile registry changed while rendering")
    if previous and (sources["scripts/lib/resources/report_layouts_extended.json"]
                     != presentation["extended_layouts_sha256"]):
        raise ValueError("Extended layout registry changed while rendering")
    if d3 and trusted_provenance() != trusted:
        raise ValueError("Panel policy, calibration or glossary changed while rendering")
    _write_json_artifact(output / "metadata.json", {
        "schema_version": 3, "scenario": scenario,
        "format": "pdf", "count": count,
        "case_namespace": args.case_namespace, "seed": args.seed, "european": args.european,
        "min_loinc_coverage": args.min_loinc_coverage, "python_version": sys.version,
        "runtime_versions": {"reportlab": version("reportlab"), "numpy": version("numpy")},
        "source_sha256": sources, **presentation, **trusted,
    }, newline="\n", indent=2)
