"""Independently read schema-v3 PDF artifacts and verify their row links."""

from contextlib import closing
from datetime import date
import hashlib
from math import isfinite
from pathlib import Path

from .dataset_integrity import (
    PDFTextGeometryError, _check_a4_dimensions, _check_coordinate_pages, _check_generator_sources,
    _check_coordinate_pdf_text, _check_heading_layout, _check_pdf_headings,
    _check_runtime_metadata, _checked_json, _dataset_entry, _pdf_glyphs, _pdf_text_has_normal_fill,
    json_lines, read_json,
)
from .observations import Absent, Quantity, join_visible_observations, observation_to_json, parse_observation_v3
from .pdf_dataset_v3 import (
    ABSENT_REPEAT_SCENARIO, CORRECTION_ISSUED_AT, CORRECTION_SCENARIO, ORIGINAL_ISSUED_AT, ORIGINAL_NOTICE,
    PDF_BOTTOM_MARGIN, SCENARIO, absent_repeat_issued_at, absent_repeat_notice,
    absent_repeat_observations, absent_repeat_report_identifier,
    case_observations, check_case_namespace, correction_notice, coverage, generator_sources, report_identifier,
    visible_row,
)
from .report_profiles import (
    EXTENDED_FAMILY_IDS, PRESENTATION_ID_FIELDS, get_layout_family, get_report_profile, presentation_metadata,
    previous_column_title,
)
from . import coherent_previous_v3 as previous_scenario
from . import coherent_reports_v3 as coherent


_ARTIFACTS = {"pdf": ("pdfs", ".pdf"), "ground_truth": ("ground_truth", ".json"),
              "normalized_ground_truth": ("normalized_ground_truth", ".json"),
              "coordinates": ("coordinates", ".json")}
_RECORD_FIELDS = {*_ARTIFACTS, "report_id", "case_id", "episode_id", "column_count",
                  "pages", "result_count", "heading_layout", "sha256"}
_LINEAGE_FIELDS = {"report_version", "report_status", "replaces_report_id", "issued_at"}
_METADATA_FIELDS = {"schema_version", "scenario", "format", "count", "case_namespace", "seed",
                    "european", "min_loinc_coverage", "python_version", "runtime_versions", "source_sha256"}
_PROFILE_METADATA = {*PRESENTATION_ID_FIELDS, "terminology_profile", "paper_points",
                     "report_profiles_sha256", "font_metrics_sha256"}
_COHERENT_METADATA = {"panel_policy_sha256", "panel_calibration_sha256", "coherent_glossary_sha256"}
# Families outside the pinned profile registry also bind the extended layout registry's digest.
_EXTENDED_METADATA = {"extended_layouts_sha256"}
# A profile's column_titles name these fields, in this order.
_TITLED_FIELDS = ("test_name", "value", "unit", "reference_range", "flag")


def _results(path, relative, digests):
    payload = _checked_json(path, relative, digests)
    if not isinstance(payload, dict) or set(payload) != {"results"} or not isinstance(payload["results"], list):
        raise ValueError(f"Invalid results object in {relative}")
    return payload["results"]


def _visit_results(path, relative, digests):
    """The previous-result scenario's normalized file: the current results and the previous visit's results."""
    payload = _checked_json(path, relative, digests)
    if (not isinstance(payload, dict) or set(payload) != {"results", "previous_results"}
            or not all(isinstance(payload[key], list) for key in payload)):
        raise ValueError(f"Invalid results and previous_results object in {relative}")
    return payload["results"], payload["previous_results"]


def _join_previous(labels, previous, current):
    """Link every printed row's previous_observation_id to exactly one previous observation with the row's code.

    The link is by identity, so the stored order of previous_results is free; the result follows the printed rows.
    Every previous observation must be printed exactly once and keep an identity of its own.
    """
    by_id = {}
    for observation in previous:
        if observation.observation_id in by_id:
            raise ValueError(f"Duplicate observation_id {observation.observation_id!r} in previous_results")
        by_id[observation.observation_id] = observation
    ordered, linked = [], set()
    for row in labels:
        identifier = row.get("previous_observation_id")
        if not isinstance(identifier, str) or identifier not in by_id:
            raise ValueError(f"Unknown previous_observation_id {identifier!r} "
                             f"for observation_id {row.get('observation_id')!r}")
        if identifier in linked:
            raise ValueError(f"Reused previous_observation_id {identifier!r}")
        observation = by_id[identifier]
        if observation.loinc != row.get("loinc"):
            raise ValueError(f"previous_observation_id {identifier!r} reports {observation.loinc}, "
                             f"not {row.get('loinc')}")
        linked.add(identifier)
        ordered.append(observation)
    if orphans := by_id.keys() - linked:
        raise ValueError(f"Orphaned previous observation: {', '.join(sorted(orphans))}")
    if reused := linked & {observation.observation_id for observation in current}:
        raise ValueError(f"Previous observation reuses current observation_id {', '.join(sorted(reused))}")
    return tuple(ordered)


def _named_titles(profile, family, previous_iso_date):
    """One title per named column, in the family's column order; the previous column's title carries its date."""
    titles = dict(zip(_TITLED_FIELDS, profile.column_titles, strict=True))
    return tuple(previous_column_title(profile, previous_iso_date) if field == "previous_value" else titles[field]
                 for field in family.columns)


def _registered_widths(family):
    """Each named column's share of the row width, as the producer's extended layout registry declares it."""
    from .report_profiles import _extended_registry

    return {column["field"]: column["width_pct"] for column in _extended_registry()[1][family.family_id]}


def _check_training_notice(page, text, number):
    from pypdfium2 import raw

    width = page.get_width()
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]):
        left, bottom, right, top = obj.get_bounds()
        if 0 <= bottom < top < PDF_BOTTOM_MARGIN and 0 <= left < right <= width:
            obj.textpage = text
            if (obj.extract().strip() == "DOCUMENTO SINTÉTICO DE ENTRENAMIENTO"
                    and _pdf_text_has_normal_fill(obj, rgb=(128, 128, 128))):
                return
    raise PDFTextGeometryError(f"Missing or hidden synthetic training notice on PDF page {number}")


def _header_literals(page, text):
    from pypdfium2 import raw

    width, height = page.get_size()
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]):
        x0, y0, x1, y1 = obj.get_bounds()
        if 0 <= x0 < x1 <= width and height - 150 <= y0 < y1 <= height:
            obj.textpage = text
            yield obj, obj.extract().strip()


def _check_issue_header(page, text, record):
    corrected = record["report_version"] == 2
    patient_id = record["replaces_report_id"] if corrected else record["report_id"]
    notice = correction_notice(record["report_id"]) if corrected else ORIGINAL_NOTICE
    field = "correction notice" if corrected else "original issue notice"
    expected = {notice, f"ID: {patient_id}"}
    for obj, literal in _header_literals(page, text):
        if literal != notice and (literal == ORIGINAL_NOTICE or literal.startswith("Informe corregido (versión ")):
            raise PDFTextGeometryError(f"Conflicting {field} on PDF page 1")
        if literal in expected and _pdf_text_has_normal_fill(obj, rgb=(0, 0, 0)):
            expected.remove(literal)
    if expected:
        raise PDFTextGeometryError(f"Missing or hidden {field} or patient identifier on PDF page 1")


def _check_repeat_header(page, text, case_index, episode, effective_at):
    collection_date = date.fromisoformat(effective_at[:10]).strftime("%d/%m/%Y")
    expected = {"issue notice": absent_repeat_notice(episode),
                "patient ID": f"ID: {absent_repeat_report_identifier(case_index, 0)}",
                "collection date": f"Fecha: {collection_date}"}
    expected_prefixes = (("issue notice", ("Primera toma:", "Segunda toma:", "Informe corregido (versión ")),
                         ("patient ID", ("ID:",)), ("collection date", ("Fecha:",)))
    for obj, literal in _header_literals(page, text):
        field = "issue notice" if literal == ORIGINAL_NOTICE else next(
            (name for name, prefixes in expected_prefixes if literal.startswith(prefixes)), None)
        if field is None:
            continue
        if literal != expected.get(field) or not _pdf_text_has_normal_fill(obj, rgb=(0, 0, 0)):
            raise PDFTextGeometryError(f"Incorrect, duplicate or hidden {field} on PDF page 1")
        del expected[field]
    if expected:
        raise PDFTextGeometryError(f"Missing {' or '.join(expected)} on PDF page 1")


def _check_result_area(glyphs, rows, headings, height, number):
    if not rows:
        raise PDFTextGeometryError(f"No linked results on PDF page {number}")
    boxes = [row["bbox"] for row in rows] + [box for _, box in headings]
    start = min(box[1] for box in boxes)
    for _, char, (left, bottom, right, top) in glyphs:
        x, y = (left + right) / 2, height - (bottom + top) / 2
        if (not char.isspace() and start <= y < height - PDF_BOTTOM_MARGIN
                and not any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in boxes)):
            raise PDFTextGeometryError(f"Unlinked text in the PDF result area on page {number}")


def _check_locale_frame(page, expected, number):
    targets = (0, 0, *expected)
    if page.get_rotation() != 0:
        raise ValueError(f"PDF page {number} rotates the selected profile frame")
    for name, box in (("MediaBox", page.get_mediabox()), ("CropBox", page.get_cropbox())):
        if len(box) != 4 or any(not isfinite(value) or abs(value - target) > 0.001
                                for value, target in zip(box, targets, strict=True)):
            raise ValueError(f"PDF page {number} {name} disagrees with the selected profile paper")


def _locale_header(record, profile, context):
    case_index, episode, effective_at, *override = context
    patient_id = (absent_repeat_report_identifier(case_index, 0) if episode is not None else
                  record.get("replaces_report_id") or record["report_id"])
    notice = profile.issue_notice(corrected=record.get("report_version") == 2, report_id=record["report_id"],
                                  repeat_episode=episode)
    age, sex = 45, "—"
    if override:
        age, sex = override[0]
    labels = profile.header_labels
    age_unit = labels["age_one" if age == 1 else "age_many"]
    return {profile.lab_name: (51, 51, 51), notice: (0, 0, 0),
            f"{labels['patient']}: {profile.case_name(case_index + 1)}": (0, 0, 0),
            f"{labels['age']}: {age} {age_unit}": (0, 0, 0), f"ID: {patient_id}": (0, 0, 0),
            f"{labels['sex']}: {sex}": (0, 0, 0),
            f"{labels['date']}: {profile.format_date(effective_at[:10])}": (0, 0, 0),
            f"{labels['clinician']}: {profile.clinician_name}": (0, 0, 0)}


def _check_locale_pdf_text(page, text, number, rows, headings, record, profile, family, context, column_titles=None):
    """Check the localized header, footer and column titles. A named-column family passes its per-report titles,
    one per name in family.columns; the other families take the positional prefix of the profile's titles."""
    from pypdfium2 import raw

    width, height = page.get_size()
    footer = {f"{profile.page_label} {number}", profile.page_notice}
    header = _locale_header(record, profile, context) if number == 1 else {}
    if column_titles is not None:
        titles = column_titles
    else:
        titles = profile.column_titles[:record["column_count"]] if family.family_id == "sectioned-table" else ()
    row = rows[0]
    start = min([row["bbox"][1], *(box[1] for _, box in headings)])
    found_titles = []
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]):
        left, bottom, right, top = obj.get_bounds()
        if not (0 <= left < right <= width and 0 <= bottom < top <= height):
            continue
        obj.textpage = text
        literal = obj.extract().strip()
        if literal in footer and top < PDF_BOTTOM_MARGIN:
            if _pdf_text_has_normal_fill(obj, rgb=(128, 128, 128)):
                footer.remove(literal)
        elif literal in header and bottom >= height - 150:
            if _pdf_text_has_normal_fill(obj, rgb=header[literal]):
                header.pop(literal)
        elif literal in titles and height - bottom <= start + 0.001:
            if _pdf_text_has_normal_fill(obj, rgb=(51, 51, 51)):
                found_titles.append((left, literal))
    if header or footer:
        raise PDFTextGeometryError(f"Missing or hidden localized header or footer on PDF page {number}")
    if column_titles is not None:
        fields = family.columns
    else:
        fields = ("test_name", "value", "unit", "reference_range", "flag")[:len(titles)]
    found_titles.sort()
    if (tuple(literal for _, literal in found_titles) != titles
            or any(not row["cells"][field][0] <= left < row["cells"][field][2]
                   for (left, _), field in zip(found_titles, fields, strict=True))):
        raise PDFTextGeometryError(f"Localized column titles differ on PDF page {number}")


def _check_pdf(data, record, labels, geometry, observations, *, repeat_header=None, presentation=None,
               locale_context=None, column_titles=None):
    """`column_titles` selects a named-column family: its cells are family.columns and these are its titles."""
    import pypdfium2

    with closing(pypdfium2.PdfDocument(data)) as doc:
        if len(doc) != record["pages"]:
            raise ValueError("PDF page count differs from the manifest")
        sizes = [doc.get_page_size(index) for index in range(len(doc))]
        if presentation is None:
            for number, size in enumerate(sizes, 1):
                _check_a4_dimensions(size, number, "canvas")
        else:
            profile, family = presentation
        stacked = presentation is not None and family.family_id == "stacked-panel"
        fields = family.columns if column_titles is not None else None  # None: the positional prefix
        widths = _registered_widths(family) if fields is not None else None
        _check_coordinate_pages(geometry, record, labels, sizes, [], schema_version=2, stacked=stacked, fields=fields,
                                widths=widths)
        headings = _check_heading_layout(
            record["heading_layout"], record["report_id"], len(doc), labels, [], geometry,
            panel_order=[obs.panel_id for obs in observations],
        )
        for index, entry in enumerate(geometry["pages"]):
            with closing(doc[index]) as page, closing(page.get_textpage()) as text:
                if presentation is not None:
                    _check_locale_frame(page, profile.paper_points, index + 1)
                    if not entry["rows"]:
                        raise PDFTextGeometryError(f"No linked results on PDF page {index + 1}")
                    _check_locale_pdf_text(page, text, index + 1, entry["rows"], headings[index]["headings"],
                                           record, profile, family, locale_context, column_titles)
                else:
                    medium = page.get_mediabox(fallback_ok=False)
                    if medium is not None:
                        x0, y0, x1, y1 = medium
                        _check_a4_dimensions((abs(x1 - x0), abs(y1 - y0)), index + 1, "MediaBox")
                    _check_training_notice(page, text, index + 1)
                    if index == 0:
                        if repeat_header is not None:
                            _check_repeat_header(page, text, *repeat_header)
                        elif "report_version" in record:
                            _check_issue_header(page, text, record)
                glyphs = tuple(_pdf_glyphs(text))
                _check_coordinate_pdf_text(page, text, glyphs, entry, labels, require_paint=True, stacked=stacked,
                                           fields=fields)
                try:
                    _check_pdf_headings(page, text, glyphs, headings[index], labels, index + 1, entry["rows"])
                except ValueError as exc:
                    raise PDFTextGeometryError(str(exc)) from exc
                _check_result_area(glyphs, entry["rows"], headings[index]["headings"], page.get_height(), index + 1)


def _check_lineage(record, original, corrected):
    version = 2 if corrected else 1
    if type(record["report_version"]) is not int or record["report_version"] != version:
        raise ValueError(f"Invalid report version: expected {version}")
    status = "corrected" if corrected else "final"
    if record["report_status"] != status:
        raise ValueError(f"Invalid report status: expected {status}")
    previous = record["replaces_report_id"]
    if corrected:
        if previous == record["report_id"]:
            raise ValueError("A corrected report cannot replace itself")
        if (original is None or previous != original["report_id"]
                or (record["case_id"], record["episode_id"]) != (original["case_id"], original["episode_id"])):
            raise ValueError("Correction predecessor must be the earlier original in the same case and episode")
        if not isinstance(record["issued_at"], str) or record["issued_at"] <= original["issued_at"]:
            raise ValueError("A correction must be issued after its predecessor")
    elif previous is not None:
        raise ValueError("An original report cannot replace another report")
    if record["issued_at"] != (CORRECTION_ISSUED_AT if corrected else ORIGINAL_ISSUED_AT):
        raise ValueError("Report issue time differs from the correction scenario")


def _check_repeat_observation(record, observation, label, episode, profile=None):
    if (type(record["report_version"]) is not int or record["report_version"] != 1
            or record["report_status"] != "final" or record["replaces_report_id"] is not None
            or record["issued_at"] != absent_repeat_issued_at(episode)):
        raise ValueError("The new episode has an invalid report version, status, predecessor or issue time")
    if observation.effective_at >= record["issued_at"]:
        raise ValueError("An observation must precede its report issue")
    if episode == 0:
        reason = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
        if observation.status != "cancelled" or observation.result != Absent("not-performed", reason):
            raise ValueError("The first episode requires the declared not-performed observation")
        absent_text = "No realizado" if profile is None else profile.absent_literal
        if (label.get("value"), label.get("unit"), label.get("reference_range")) != (absent_text, "", ""):
            raise ValueError(f"The absent result must print {absent_text} with blank unit and reference fields")
    elif observation.status != "final" or not isinstance(observation.result, Quantity):
        raise ValueError("The follow-up episode requires a new final measured quantity")


def _check_report(root, record, case_index, meta, inventory, *, corrected=False, original=None, repeat_episode=None,
                  presentation=None, coherent_case=None, previous_case=None):
    report_id = (report_identifier(case_index, corrected=corrected) if repeat_episode is None else
                 absent_repeat_report_identifier(case_index, repeat_episode))
    if record.get("report_id") != report_id:
        raise ValueError(f"Unexpected report ID {record.get('report_id')!r}")
    with_lineage = meta["scenario"] == CORRECTION_SCENARIO
    fields = _RECORD_FIELDS | _LINEAGE_FIELDS if with_lineage or repeat_episode is not None else _RECORD_FIELDS
    profile = None
    columns = 3
    if presentation is not None:
        profile, family = presentation
        columns = family.column_count
        fields = fields.union(PRESENTATION_ID_FIELDS)
        if (any(record.get(field) != meta[field] for field in PRESENTATION_ID_FIELDS)
                or type(record.get("layout_revision")) is not int):
            raise ValueError("Report presentation fields disagree with run metadata")
    identity = (meta["case_namespace"], meta["seed"], case_index)
    expected_previous = None
    if coherent_case is not None:
        case, case_id, episode_id, expected = coherent_case
    elif previous_case is not None:
        case, case_id, episode_id, expected, expected_previous = previous_case
    else:
        case_id, episode_id, expected = (case_observations(*identity, corrected=corrected) if repeat_episode is None
                                         else absent_repeat_observations(*identity, repeat_episode))
    if (set(record) != fields or type(record["pages"]) is not int or record["pages"] < 1
            or type(record["result_count"]) is not int or record["result_count"] != len(expected)
            or type(record["column_count"]) is not int or record["column_count"] != columns):
        raise ValueError("Invalid schema-v3 report fields")
    if with_lineage:
        _check_lineage(record, original, corrected)
    if (record["case_id"], record["episode_id"]) != (case_id, episode_id):
        raise ValueError("Case or episode identity differs from the declared population")
    paths = {}
    for field, (directory, suffix) in _ARTIFACTS.items():
        filename = report_id + suffix
        relative = f"{directory}/{filename}"
        if record[field] != relative or filename not in inventory[directory]:
            raise ValueError(f"Missing or unexpected artifact {field}: {relative}")
        paths[field] = _dataset_entry(root, relative)
        inventory[directory].remove(filename)
    digests = record["sha256"]
    if not isinstance(digests, dict) or set(digests) != {record[field] for field in paths}:
        raise ValueError("Digest inventory differs from the report files")
    labels = _results(paths["ground_truth"], record["ground_truth"], digests)
    if expected_previous is None:
        normalized = [
            parse_observation_v3(row)
            for row in _results(paths["normalized_ground_truth"], record["normalized_ground_truth"], digests)
        ]
    else:
        current_rows, previous_rows = _visit_results(paths["normalized_ground_truth"],
                                                     record["normalized_ground_truth"], digests)
        normalized = [parse_observation_v3(row) for row in current_rows]
        earlier = [parse_observation_v3(row) for row in previous_rows]
    ordered = join_visible_observations(labels, normalized)
    if repeat_episode is not None:
        if len(ordered) != 1:
            raise ValueError("Each episode must contain exactly one linked observation")
        _check_repeat_observation(record, ordered[0], labels[0], repeat_episode, profile)
    if ({obs.observation_id: observation_to_json(obs) for obs in ordered}
            != {obs.observation_id: observation_to_json(obs) for obs in expected}):
        raise ValueError("Normalized observations disagree with the declared scenario")
    column_titles = None
    if coherent_case is not None:
        from .panel_invariants import check_printed_absences, check_visit
        from .panel_models import load_policy

        if [obs.observation_id for obs in ordered] != [obs.observation_id for obs in expected]:
            raise ValueError("Visible result order differs from the declared coherent report")
        visits = {}
        for observation in ordered:
            visits.setdefault(observation.effective_at, []).append(observation)
        for visit in visits.values():
            policy = load_policy()
            violations = check_visit(policy, visit) + check_printed_absences(policy, visit)
            if violations:
                raise ValueError(f"D3 hard rule {violations[0].rule} fails for {violations[0].code}")
        projections = coherent.visible_rows(ordered, profile)
    elif expected_previous is not None:
        from .panel_invariants import check_printed_absences, check_visit
        from .panel_models import load_policy

        ordered_previous = _join_previous(labels, earlier, ordered)
        if ({obs.observation_id: observation_to_json(obs) for obs in ordered_previous}
                != {obs.observation_id: observation_to_json(obs) for obs in expected_previous}):
            raise ValueError("Normalized previous observations disagree with the declared scenario")
        # The printed order. Each previous value is linked to its row's code, so it follows the same order.
        if [obs.observation_id for obs in ordered] != [obs.observation_id for obs in expected]:
            raise ValueError("Visible result order differs from the declared previous-result report")
        policy = load_policy()
        for visit in (ordered, ordered_previous):  # the current visit, then the previous one printed beside it
            violations = check_visit(policy, visit) + check_printed_absences(policy, visit)
            if violations:
                raise ValueError(f"D3 hard rule {violations[0].rule} fails for {violations[0].code}")
        projections = previous_scenario.visible_rows(ordered, ordered_previous, profile)
        column_titles = _named_titles(profile, family, previous_scenario.previous_date(ordered_previous))
    else:
        projections = [visible_row(observation, meta["european"], profile=profile) for observation in ordered]
    for row, observation, projected in zip(labels, ordered, projections, strict=True):
        if row != projected:
            changed = next((field for field, value in projected.items() if field not in row or row[field] != value),
                           "fields")
            raise ValueError(f"Visible {changed} differs for observation_id {observation.observation_id}")
    geometry = _checked_json(paths["coordinates"], record["coordinates"], digests)
    pdf = paths["pdf"].read_bytes()
    if hashlib.sha256(pdf).hexdigest() != digests[record["pdf"]]:
        raise ValueError(f"File digest differs for {record['pdf']}")
    repeat_header = None if repeat_episode is None else (case_index, repeat_episode, ordered[0].effective_at)
    locale_context = (case_index, repeat_episode, ordered[0].effective_at) if profile is not None else None
    if coherent_case is not None or previous_case is not None:  # the header date is the (current) collection date
        locale_context = (case_index, None, ordered[-1].effective_at, coherent.header_values(case, profile))
    _check_pdf(pdf, record, labels, geometry, ordered, repeat_header=repeat_header,
               presentation=presentation, locale_context=locale_context, column_titles=column_titles)
    return ordered


def _check_repeat_pair(record, observation, episode, first, identities):
    if episode == 0:
        if record["case_id"] in identities["case_id"]:
            raise ValueError("An absent-repeat case cannot be reused for another pair")
        identities["case_id"].add(record["case_id"])
    elif record["case_id"] != first["case_id"] or observation.effective_at <= first["issued_at"]:
        raise ValueError("The follow-up must be collected after the first issue in the same case")
    for field, value in (("episode_id", record["episode_id"]), ("specimen_id", observation.specimen_id),
                         ("observation_id", observation.observation_id)):
        if value in identities[field]:
            raise ValueError(f"Each draw requires a distinct {field}")
        identities[field].add(value)


def check_pdf_run(root: Path, minimum: int, verify_source: bool, *, include_receipt: bool):
    root = root.resolve(strict=True)
    meta = read_json(_dataset_entry(root, "metadata.json"))
    if not isinstance(meta, dict):
        raise ValueError("Invalid schema-v3 PDF metadata")
    count = meta.get("count")
    scenario = meta.get("scenario")
    with_correction = scenario == CORRECTION_SCENARIO
    with_repeat = scenario == ABSENT_REPEAT_SCENARIO
    with_coherent = scenario == coherent.SCENARIO
    with_previous = scenario == previous_scenario.SCENARIO
    d3 = with_coherent or with_previous  # both print D3 cases through a locale profile
    profiled = "report_profile" in meta
    expected_fields = _METADATA_FIELDS | _PROFILE_METADATA if profiled else _METADATA_FIELDS
    if d3:
        expected_fields = expected_fields | _COHERENT_METADATA
    if with_previous:
        expected_fields = expected_fields | _EXTENDED_METADATA
    if (set(meta) != expected_fields or (d3 and not profiled)
            or (with_previous and meta.get("template_family_id") != previous_scenario.FAMILY)
            or type(meta.get("schema_version")) is not int or meta["schema_version"] != 3
            or meta.get("format") != "pdf"
            or scenario not in (SCENARIO, CORRECTION_SCENARIO, ABSENT_REPEAT_SCENARIO, coherent.SCENARIO,
                                previous_scenario.SCENARIO)
            or type(count) is not int or not (2 if with_correction or with_repeat else 1) <= count <= 2**53
            or (with_repeat and count % 2 != 0)
            or type(meta.get("seed")) is not int or type(meta.get("european")) is not bool):
        raise ValueError("Invalid schema-v3 PDF metadata")
    presentation = None
    if profiled:
        profile = get_report_profile(meta["report_profile"])
        family = get_layout_family(meta["template_family_id"])
        if family.family_id in EXTENDED_FAMILY_IDS and not with_previous:
            raise ValueError(f"Template family {family.family_id} requires scenario {previous_scenario.SCENARIO}")
        keys = _PROFILE_METADATA | _EXTENDED_METADATA if with_previous else _PROFILE_METADATA
        if ({key: meta[key] for key in keys} != presentation_metadata(profile, family)
                or type(meta["layout_revision"]) is not int
                or meta["european"] != (profile.decimal_separator == ",")):
            raise ValueError("Dataset presentation metadata differs from trusted profile policy")
        presentation = profile, family
    trusted = previous_scenario.provenance if with_previous else coherent.provenance
    if d3 and {key: meta[key] for key in _COHERENT_METADATA} != trusted():
        raise ValueError("Dataset D3 policy, calibration or glossary differs from the trusted versions")
    check_case_namespace(meta.get("case_namespace"))
    _check_runtime_metadata(meta, "pdf")
    recorded_minimum = meta.get("min_loinc_coverage")
    if type(recorded_minimum) is not int or recorded_minimum < 0:
        raise ValueError("Invalid minimum coverage in metadata")
    case_count = count // 2 if with_repeat else count - int(with_correction)
    rows_per_report = 1 if with_repeat else 2
    if max(minimum, recorded_minimum) > (case_count if d3 else 2 * case_count):
        raise ValueError("Minimum coverage exceeds the preview's distinct draw count")
    recorded_sources = meta.get("source_sha256")
    sources = generator_sources(profiled=profiled, coherent=with_coherent, previous=with_previous)
    if profiled and (not isinstance(recorded_sources, dict) or recorded_sources.keys() != sources.keys()):
        raise ValueError("Invalid schema-v3 generator source inventory")
    _check_generator_sources(recorded_sources, sources, verify_source, prefix="schema-v3 ")
    for unexpected in ("images", "sft_train.jsonl", "dpo_train.jsonl", "grpo_train.jsonl", "pdf_headings.jsonl"):
        if (root / unexpected).exists() or (root / unexpected).is_symlink():
            raise ValueError(f"Unexpected schema-v3 PDF artifact: {unexpected}")
    inventory = {folder: {p.name for p in _dataset_entry(root, folder, directory=True).iterdir()}
                 for folder, _ in _ARTIFACTS.values()}
    reports_path = _dataset_entry(root, "reports.jsonl")
    reports_digest = hashlib.sha256() if include_receipt else None
    seen = pages = results = absent = previous_results = ties = 0
    original = None
    first = None
    identities = {field: set() for field in ("case_id", "episode_id", "specimen_id", "observation_id")}
    for index, record in enumerate(json_lines(reports_path, digest=reports_digest)):
        if index >= count:
            raise ValueError("Manifest contains more reports than declared")
        corrected = with_correction and index == case_count
        if with_repeat:
            case_index, repeat_episode = divmod(index, 2)
            report_id = absent_repeat_report_identifier(case_index, repeat_episode)
        else:
            case_index, repeat_episode = (0 if corrected else index), None
            report_id = report_identifier(case_index, corrected=corrected)
        try:
            coherent_case = (coherent.case_report(meta["case_namespace"], meta["seed"], case_index)
                             if with_coherent else None)
            previous_case = (previous_scenario.case_report(meta["case_namespace"], meta["seed"], case_index)
                             if with_previous else None)
            observations = _check_report(root, record, case_index, meta, inventory, corrected=corrected,
                                         original=original, repeat_episode=repeat_episode, presentation=presentation,
                                         coherent_case=coherent_case, previous_case=previous_case)
            results += len(observations)
            absent += sum(isinstance(item.result, Absent) for item in observations)
            if with_previous:  # the printed labels equal these verified rows
                current, earlier = previous_case[3], previous_case[4]
                previous_results += len(earlier)
                ties += sum(row["value"] == row["previous_value"]
                            for row in previous_scenario.visible_rows(current, earlier, profile))
            if with_repeat:
                _check_repeat_pair(record, observations[0], repeat_episode, first, identities)
                first = record if repeat_episode == 0 else None
        except PDFTextGeometryError as exc:
            raise PDFTextGeometryError(f"{report_id}: {exc}") from exc
        except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
            raise ValueError(f"{report_id}: {exc}") from exc
        if with_correction and index == 0:
            original = record
        seen += 1
        pages += record["pages"]
    if seen != count or any(inventory.values()):
        raise ValueError("Schema-v3 report count or artifact inventory differs from the manifest")
    recorded_coverage = read_json(_dataset_entry(root, "coverage_report.json"))
    if with_previous:  # the current rows only: the previous values are distractors, not targets
        expected_coverage = previous_scenario.coverage(meta["case_namespace"], meta["seed"], count, pages)
    else:
        expected_coverage = (coherent.coverage(meta["case_namespace"], meta["seed"], count, pages) if with_coherent
                             else coverage(count, pages, rows_per_report=rows_per_report))
    if (recorded_coverage != expected_coverage
            or type(recorded_coverage["total_reports"]) is not int
            or type(recorded_coverage["total_pages"]) is not int
            or any(type(value) is not int for value in recorded_coverage["loinc_counts"].values())):
        raise ValueError("coverage_report.json differs from the schema-v3 observations")
    report = {"passed": True, "reports": count, "pages": pages, "images": 0,
              "results": results, "unique_loincs": len(recorded_coverage["loinc_counts"]), "exports": [],
              "pdf_section_headings": "verified"}
    if with_coherent:
        report.update(cases=count, absent_observations=absent, d3_hard_rules="verified per visit")
    if with_previous:
        report.update(cases=count, absent_observations=absent, previous_results=previous_results, ties=ties,
                      d3_hard_rules="verified per visit (current and previous)")
    if with_correction:
        report.update(cases=case_count, corrected_reports=1, unique_observations=2 * case_count)
    if with_repeat:
        report.update(cases=len(identities["case_id"]), episodes=len(identities["episode_id"]),
                      unique_observations=len(identities["observation_id"]), absent_observations=case_count,
                      quantity_observations=case_count)
    if profiled:
        report.update({key: meta[key] for key in PRESENTATION_ID_FIELDS},
                      cells=family.column_count * report["results"])
    if include_receipt:
        report["reports_sha256"] = reports_digest.hexdigest()
        report["checks"] = {"artifact_integrity": {"status": "pass"}, "pdf_text_geometry": {"status": "pass"}}
    return report
