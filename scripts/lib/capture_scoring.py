"""Translate verified R3.2 projections into E3 protocol-v1 inputs with a digest-bound page crosswalk.

E3 keys pages by ``(report_id, view_id, page)``. Here ``view_id`` is the report-level
``report_view_id`` so that every page of one report under one capture condition forms one
report view, while each page keeps its own image identity in the crosswalk. Paired conditions
group by ``source_report_group_id`` and must agree on every ``(page, result_index,
observation_id, loinc)`` row before a manifest is written.

With ``status_contract=True`` (opt-in) each manifest row also carries its ``result_kind`` and, for an absent result,
its HL7 data-absent-reason ``status`` code, and the protocol declares ``status_contract: 1`` with the
``status_lexicon``: every printed absence literal of each report profile in the manifest, with its code. Without it
every output is unchanged.
"""

from hashlib import sha256
from pathlib import Path

from .capture_bundle import (
    _source_snapshot, detached_destination, encoded, read_projection_bundle, validate_capture_views,
)
from .capture_geometry import GEOMETRY_POLICY_ID, canonical_json
from .dataset_output import staged_output
from .lab_row_scoring import fold_status_text


CAPTURE_SCORING_SCHEMA_VERSION = 1
PAIRING_RULE = "medextract-report-view-pairing-v1"
E3_FIELDS = {"test_name": "test_name", "value": "value", "unit": "unit", "reference": "reference_range"}
DISTRACTOR_ROLES = ("flag", "previous_value")
VISIBILITY_MAP = {
    "complete+printed": "visible", "complete+blank": "blank", "partial+blank": "blank with surviving polygon",
    "partial+printed": "clipped with surviving polygon", "outside": "clipped without polygon",
    "degenerate": "clipped without polygon", "no source cell": "absent",
}
_IMAGE_RULE = "medextract-scoring-image-v1"
_COHERENT_SCENARIOS = ("coherent-routine-v1", "coherent-previous-v1")
# The glucose scenarios print one typed absence; without a report profile it reads as pdf_dataset_v3.visible_row.
_GLUCOSE_ABSENT_CODE = "not-performed"
_LEGACY_ABSENT_LITERAL = "No realizado"


def status_lexicon(scenario, profiles) -> list:
    """Every printed absence literal of the given report profiles, with its HL7 code, sorted and de-duplicated.

    The coherent scenarios print the six glossary literals; the glucose scenarios print the profile's absent literal.
    """
    from .report_profiles import get_report_profile

    entries = set()
    for profile in profiles:
        if scenario in _COHERENT_SCENARIOS:
            from .coherent_reports_v3 import load_glossary

            glossary = load_glossary()
            if profile not in glossary:
                raise ValueError(f"No coherent glossary for report profile {profile!r}")
            literals = glossary[profile]["absent_literals"]
        else:
            literal = _LEGACY_ABSENT_LITERAL if profile is None else get_report_profile(profile).absent_literal
            literals = {_GLUCOSE_ABSENT_CODE: literal}
        entries.update((literal, code) for code, literal in literals.items())
    folded = {}
    for literal, code in entries:
        if folded.setdefault(fold_status_text(literal), code) != code:
            raise ValueError(f"Status literal {literal!r} has two codes across the scored profiles")
    return [{"literal": literal, "code": code} for literal, code in sorted(entries)]


def _status_fields(row, result, printed, literals):
    """The row's result kind, its absent status code, and a check that the printed value agrees with the lexicon."""
    from .panel_invariants import DATA_ABSENT_REASON

    kind = row["result_kind"]
    if result["kind"] != kind:
        raise ValueError(f"Result kind of {row['observation_id']} differs between projection and labels")
    fields = {"result_kind": kind}
    if kind == "absent":
        if result["reason_system"] != DATA_ABSENT_REASON:
            raise ValueError(f"Absent result {row['observation_id']} has no HL7 data-absent-reason code")
        fields["status"] = result["reason"]
    if literals.get(fold_status_text(printed or "")) != fields.get("status"):
        raise ValueError(f"Printed value of {row['observation_id']} disagrees with the status lexicon")
    return fields


def _e3_cell(cell, text):
    if cell is None:
        return {"visibility": "absent"}
    state = cell["geometry_state"]
    if state in ("complete", "partial") and cell["content"] == "blank":
        # Nothing was printed, so any surviving area remains a visible empty cell.
        return {"visibility": "blank", "text": "", "polygon": cell["polygon"]}
    if state == "complete":
        return {"visibility": "visible", "text": text, "polygon": cell["polygon"]}
    if state == "partial":
        return {"visibility": "clipped", "polygon": cell["polygon"]}
    return {"visibility": "clipped"}


def _image_name(record):
    """An input file name that reveals neither the recipe nor the condition label."""
    key = [_IMAGE_RULE, record["report_view_id"], record["page"]]
    return f"images/p-{sha256(canonical_json(key)).hexdigest()[:32]}.jpg"


def _strata(record, label):
    tier = record["recipe"]["resolved_tier"]
    return {"view": label, "recipe": record["recipe"]["recipe_id"], "dpi": str(record["raster"]["dpi"]),
            "resolved_tier": "none" if tier is None else str(tier),
            "profile": record.get("report_profile", "legacy"), "layout": record.get("layout_id", "legacy")}


def _e3_page(record, labels, label, paired, status=None):
    """One manifest page; ``status`` is ``(normalized results by observation ID, folded lexicon)`` or None."""
    rows, distractors = [], []
    for row in record["rows"]:
        visible = labels[row["result_index"]]
        entry = {"observation_id": row["observation_id"],
                 "cells": {field: _e3_cell(row["cells"].get(role), visible[role])
                           for field, role in E3_FIELDS.items()}}
        if status is not None:
            results, literals = status
            entry.update(_status_fields(row, results[row["observation_id"]], visible["value"], literals))
        rows.append(entry)
        for role in DISTRACTOR_ROLES:
            cell = row["cells"].get(role)
            if cell is not None and cell["polygon"]:
                distractors.append({"column": role, "polygon": cell["polygon"]})
    page = {"schema_version": 3, "report_id": record["report_id"], "view_id": record["report_view_id"],
            "page": record["page"], "image_sha256": record["image"]["sha256"],
            "image_size": record["image"]["size"], "rows": rows, "strata": _strata(record, label)}
    if distractors:
        page["distractors"] = distractors
    if paired:
        page.update(pair_id=record["source_report_group_id"], condition=label)
    return page


def _inventory(records):
    groups = {}
    for record in records:
        rows = tuple((row["result_index"], row["observation_id"], row["loinc"]) for row in record["rows"])
        presentation = tuple(record.get(field) for field in ("report_profile", "layout_id", "layout_revision"))
        groups.setdefault(record["source_report_group_id"], []).append(
            (record["report_id"], record["page"], record["page_count"], presentation, rows))
    return groups


def prepare_capture_scoring(dataset: Path, views, output: Path, *, verify_raster=False,
                            status_contract=False) -> dict:
    """Validate each (label, captures, projection) view and publish one E3 scoring package.

    ``status_contract`` opts into the E3 status contract: row result kinds and absent status codes in the manifest,
    and ``status_contract: 1`` with the profiles' ``status_lexicon`` in the protocol.
    """
    from .evaluation_source import checked_labels

    views = list(views)
    labels = [label for label, _, _ in views]
    if not 1 <= len(views) <= 2 or len(set(labels)) != len(labels) or not all(
            isinstance(label, str) and label.strip() == label and label for label in labels):
        raise ValueError("Provide one or two views with distinct nonempty labels")
    paired = len(views) == 2
    prepared = []
    for label, captures, projection in views:
        kept = {}
        receipt = validate_capture_views(dataset, captures, projection=projection, verify_raster=verify_raster,
                                         _keep=kept)
        if not receipt["passed"]:
            failed = next(f"{name}: {check.get('reason')}" for name, check in receipt["checks"].items()
                          if check["status"] != "pass" and not (name == "raster_replay" and not verify_raster))
            raise ValueError(f"View {label} did not validate ({failed})")
        stored = read_projection_bundle(projection)
        if (stored.manifest_bytes != b"".join(encoded(record) + b"\n" for record in kept["computed"])
                or sha256(stored.metadata_bytes).hexdigest() != receipt["inputs"]["projection"]["metadata_sha256"]):
            raise ValueError(f"View {label} projection changed after validation")
        prepared.append((label, kept, stored, receipt))
    source = prepared[0][1]["source"]
    if any(item[1]["source"].source != source.source for item in prepared):
        raise ValueError("Scored views must come from the same source dataset")
    if paired:
        if prepared[0][1]["bundle"].metadata_sha256 == prepared[1][1]["bundle"].metadata_sha256:
            raise ValueError("Paired conditions need two different capture bundles")
        views_by_condition = [{record["report_view_id"] for record in item[1]["computed"]} for item in prepared]
        if views_by_condition[0] & views_by_condition[1]:
            raise ValueError("Paired conditions need different capture settings (recipe, revision, DPI or "
                             "requested tier); these bundles share report views")
        first, second = (_inventory(item[1]["computed"]) for item in prepared)
        if first != second:
            raise ValueError("Paired conditions disagree on report groups, pages or observation rows")
    roots = [root for _, kept, stored, _ in prepared for root in (kept["bundle"].root, stored.root)]
    destination = detached_destination(output, source.root, *roots)
    texts = {record["report_id"]: checked_labels(source.root, record, "ground_truth")["results"]
             for record in source.records()}
    lexicon, status = None, {}
    if status_contract:
        profiles = {record.get("report_profile") for _, kept, _, _ in prepared for record in kept["computed"]}
        lexicon = status_lexicon(source.meta["scenario"], sorted(profiles, key=lambda profile: profile or ""))
        literals = {fold_status_text(entry["literal"]): entry["code"] for entry in lexicon}
        for record in source.records():
            results = checked_labels(source.root, record, "normalized_ground_truth")["results"]
            status[record["report_id"]] = ({item["observation_id"]: item["result"] for item in results}, literals)
    manifest, inputs, crosswalk, summaries = [], [], [], []
    with staged_output(destination) as stage:
        # The OCR runner treats the folder of inputs.jsonl as its whole input root, so answers stay outside it.
        (stage / "inputs" / "images").mkdir(parents=True)
        for label, kept, stored, receipt in prepared:
            bundle = kept["bundle"]
            for record, line in zip(kept["computed"], stored.lines, strict=True):
                manifest.append(_e3_page(record, texts[record["report_id"]], label, paired,
                                         status.get(record["report_id"])))
                image = _image_name(record)
                with (stage / "inputs" / image).open("xb") as handle:
                    handle.write(bundle.image_bytes(record["view_id"]))
                frame = {"schema_version": 3, "report_id": record["report_id"], "view_id": record["report_view_id"],
                         "page": record["page"], "image_sha256": record["image"]["sha256"],
                         "image_size": record["image"]["size"]}
                inputs.append({**frame, "image_path": image})
                crosswalk.append({
                    "report_id": record["report_id"], "report_view_id": record["report_view_id"],
                    "page": record["page"], "condition": label, "view_id": record["view_id"],
                    "source_report_group_id": record["source_report_group_id"], "image_path": f"inputs/{image}",
                    "image_sha256": record["image"]["sha256"], "image_size": record["image"]["size"],
                    "capture_record_sha256": record["capture_record_sha256"],
                    "projection_record_sha256": sha256(line.rstrip(b"\n")).hexdigest(),
                    "source_coordinates_sha256": record["source"]["coordinates_sha256"],
                })
            summaries.append({"label": label, "recipe": receipt["recipe"], "captures": receipt["inputs"]["captures"],
                              "projection": receipt["inputs"]["projection"], "counts": receipt["counts"],
                              "checks": receipt["checks"]})
        files = {}
        for name, items in (("manifest.jsonl", manifest), ("inputs/inputs.jsonl", inputs),
                            ("crosswalk.jsonl", crosswalk)):
            data = b"".join(encoded(item) + b"\n" for item in items)
            (stage / name).write_bytes(data)
            files[name] = sha256(data).hexdigest()
        protocol = {"protocol_schema_version": 1, "track": "anchored", "coordinate_space": "image-pixels",
                    "manifest_sha256": files["manifest.jsonl"]}
        if paired:
            protocol["paired_conditions"] = labels
        if lexicon is not None:
            protocol.update(status_contract=1, status_lexicon=lexicon)
        data = encoded(protocol) + b"\n"
        (stage / "protocol.json").write_bytes(data)
        files["protocol.json"] = sha256(data).hexdigest()
        _source_snapshot(source, prepared[0][1]["coverage"])
        meta = {"capture_scoring_schema_version": CAPTURE_SCORING_SCHEMA_VERSION, "pairing_rule": PAIRING_RULE,
                "geometry_policy_id": GEOMETRY_POLICY_ID, "e3_visibility_map": VISIBILITY_MAP,
                "source": source.source, "views": summaries, "pages": len(manifest), "files": files}
        (stage / "metadata.json").write_bytes(encoded(meta) + b"\n")
    return meta
