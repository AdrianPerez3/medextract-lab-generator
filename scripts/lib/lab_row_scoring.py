"""Score versioned registered-page predictions without loading an OCR engine."""

from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from itertools import pairwise
import math
from pathlib import Path
import re

from ..audit_evaluation_artifacts import _object as decode_object
from ..score_paired_ocr import significant_digits
from .lab_row_geometry import build_geometry


_FIELDS = ("test_name", "value", "unit", "reference")
_VISIBILITY = ("visible", "blank", "absent", "unreadable", "clipped")
_ENGINE = ("completed", "skipped", "timeout", "failed")
_FRAME_FIELDS = {"schema_version", "report_id", "view_id", "page", "image_sha256", "image_size"}
_DIGEST = re.compile(r"[0-9a-f]{64}")
_LOINC = re.compile(r"[0-9]+-[0-9]")
_NUMBER = re.compile(r"(<=|>=|<|>|≤|≥)?([+\-−]?[0-9]+(?:[.,][0-9]+)?)")
_COMPARATORS = {"≤": "<=", "≥": ">="}
_GEOMETRY_ERRORS = ("wrong_row", "wrong_column", "outside_page", "boundary", "outside_cell", "missing_anchor")
_PRECEDENCE = (*_GEOMETRY_ERRORS, "fabricated_unavailable", "ambiguous", "lost_comparator", "wrong_inequality",
               "sign_and_power_of_ten", "sign", "power_of_ten", "wrong_value", "wrong_unit", "wrong_test_name",
               "wrong_reference", "missing_text", "format_only")
# The opt-in status contract (protocol "status_contract": 1): schema-v3 result kinds, row outcomes and status classes.
_RESULT_KINDS = ("quantity", "censored", "coded", "titre", "absent")
_STATUS_OUTCOMES = ("exact", "misread", "mislocated", "missing", "review", "ambiguous", "unavailable")
_STATUS_CLASSES = ("status_as_value", "value_as_status", "wrong_status")
_MISLOCATION = frozenset(("wrong_row", "wrong_column", "boundary", "outside_cell"))


def fold_status_text(text: str) -> str:
    """Whitespace-fold a printed or submitted literal before it is compared with the status lexicon."""
    return " ".join(text.split())


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _integer(value, minimum):
    return type(value) is int and value >= minimum


def _sha(value):
    return isinstance(value, str) and bool(_DIGEST.fullmatch(value))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _shape(record, required, optional, label):
    if not isinstance(record, dict) or not required <= record.keys() or record.keys() - required - optional:
        raise ValueError(f"Invalid {label} fields")


def _objects(path, data):
    for number, line in enumerate(BytesIO(data), 1):
        try:
            yield decode_object(line)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc


def _read_file(path):
    if not path.is_file():
        raise ValueError(f"Expected a regular input file: {path.name}")
    return path.read_bytes()


def _frame(record):
    size = record["image_size"]
    if (type(record["schema_version"]) is not int or record["schema_version"] != 3
            or not _string(record["report_id"]) or not _string(record["view_id"]) or not _integer(record["page"], 1)
            or not _sha(record["image_sha256"]) or not isinstance(size, list) or len(size) != 2
            or not all(_integer(value, 1) for value in size)):
        raise ValueError("Invalid schema-v3 page identity, image hash or dimensions")
    return record["report_id"], record["view_id"], record["page"]


def _status_lexicon(entries):
    """Map each whitespace-folded lexicon literal to its status code."""
    if (not isinstance(entries, list) or not entries
            or not all(isinstance(entry, dict) and entry.keys() == {"literal", "code"}
                       and _string(entry["literal"]) and _string(entry["code"]) for entry in entries)
            or any((first["literal"], first["code"]) >= (second["literal"], second["code"])
                   for first, second in pairwise(entries))):
        raise ValueError("The status contract needs a nonempty, sorted and unique status lexicon of literal and "
                         "code strings")
    literals = {}
    for entry in entries:
        if literals.setdefault(fold_status_text(entry["literal"]), entry["code"]) != entry["code"]:
            raise ValueError("The status lexicon maps one folded literal to two codes")
    return literals


def _protocol(data, manifest_sha):
    settings = decode_object(data)
    # The status keys are declared only by an exact integer contract version; otherwise they stay undeclared keys.
    contract = type(settings.get("status_contract")) is int and settings["status_contract"] == 1
    _shape(settings, {"protocol_schema_version", "track", "coordinate_space"},
           {"loinc_version", "manifest_sha256", "assignment_sha256", "paired_conditions",
            *(("status_contract", "status_lexicon") if contract else ())}, "protocol")
    if (type(settings["protocol_schema_version"]) is not int or settings["protocol_schema_version"] != 1
            or settings["track"] not in ("anchored", "transcription") or settings["coordinate_space"] != "image-pixels"):
        raise ValueError("Expected protocol version 1 and top-left image-pixels")
    if "manifest_sha256" in settings and settings["manifest_sha256"] != manifest_sha:
        raise ValueError("Protocol manifest SHA-256 differs from source bytes")
    if "assignment_sha256" in settings and not _sha(settings["assignment_sha256"]):
        raise ValueError("Invalid recorded split assignment SHA-256")
    if "loinc_version" in settings and not _string(settings["loinc_version"]):
        raise ValueError("LOINC version must be a nonempty string")
    if "paired_conditions" in settings:
        conditions = settings["paired_conditions"]
        if (settings["track"] != "anchored" or not isinstance(conditions, list) or len(conditions) != 2
                or not all(_string(item) for item in conditions) or conditions[0] == conditions[1]):
            raise ValueError("Paired conditions require two distinct labels and anchored scoring")
    if contract:
        if settings["track"] != "anchored":
            raise ValueError("The status contract requires anchored scoring")
        # Parsed once; a private key, since every declared protocol key has been checked above.
        settings["_status_literals"] = _status_lexicon(settings.get("status_lexicon"))
    return settings


def _prepare_cell(cell, cells, field, index):
    _shape(cell, {"visibility"}, {"text", "polygon"}, "reference cell")
    status = cell["visibility"]
    if status not in _VISIBILITY:
        raise ValueError("Unknown cell visibility")
    if status in ("visible", "blank"):
        if ("polygon" not in cell or "text" not in cell
                or (status == "visible" and not _string(cell["text"]))
                or (status == "blank" and cell["text"] != "")):
            raise ValueError("Visible cells require a polygon and explicit printed text")
    elif "text" in cell or (status == "absent" and "polygon" in cell):
        raise ValueError("Unavailable cells cannot carry scored text")
    if "polygon" in cell:
        cells.append((index, field, cell["polygon"]))


def _status_row(row, literals, key):
    """A contract row declares its result kind, and its lexicon status code exactly when the result is absent."""
    kind, code = row.get("result_kind"), row.get("status")
    if (not isinstance(kind, str) or kind not in _RESULT_KINDS or ("status" in row) != (kind == "absent")
            or ("status" in row and code not in literals.values())):
        raise ValueError(f"Status contract rows need a known result kind, and a lexicon status code exactly when "
                         f"the result is absent, at {key}")
    cell = row["cells"]["value"]
    # A printed status is a lexicon literal of its own code, and a printed value is no lexicon literal at all.
    if cell["visibility"] == "visible" and literals.get(fold_status_text(cell["text"])) != code:
        raise ValueError(f"Printed value disagrees with the status lexicon at {key}")


def _prepare_truth(records, settings):
    pages, keys, occurrences = [], set(), set()
    literals = settings.get("_status_literals")
    row_fields = {"terminology", "result_kind", "status"} if literals is not None else {"terminology"}
    for truth in records:
        _shape(truth, _FRAME_FIELDS | {"rows"}, {"strata", "distractors", "loinc_version", "pair_id", "condition"},
               "manifest page")
        key = _frame(truth)
        if key in keys or not isinstance(truth["rows"], list):
            raise ValueError(f"Duplicate or malformed manifest page: {key}")
        keys.add(key)
        strata = truth.get("strata", {})
        if not isinstance(strata, dict) or not all(_string(k) and _string(v) for k, v in strata.items()):
            raise ValueError(f"Invalid strata at {key}")
        strata = dict(strata)
        pair = truth.get("pair_id")
        condition = truth.get("condition")
        if (("pair_id" in truth and (not _string(pair) or not _string(condition)))
                or ("condition" in truth and not _string(condition))
                or (condition is not None and strata.get("condition", condition) != condition)):
            raise ValueError(f"Invalid pair or condition at {key}")
        if condition is not None:
            strata["condition"] = condition
        if "loinc_version" in truth and (not _string(truth["loinc_version"])
                                         or truth["loinc_version"] != settings.get("loinc_version")):
            raise ValueError(f"Manifest LOINC version differs from protocol at {key}")
        cells = []
        for index, row in enumerate(truth["rows"]):
            _shape(row, {"observation_id", "cells"}, row_fields, "reference row")
            obs = row["observation_id"]
            if not _string(obs) or (*key[:2], obs) in occurrences:
                raise ValueError(f"Missing or repeated observation ID within report/view at {key}")
            occurrences.add((*key[:2], obs))
            _shape(row["cells"], set(_FIELDS), set(), "reference row cells")
            for field, cell in row["cells"].items():
                _prepare_cell(cell, cells, field, index)
            if literals is not None:
                _status_row(row, literals, key)
            if "terminology" in row:
                term = row["terminology"]
                _shape(term, {"code", "eligible"}, {"ambiguous_alias", "reason"}, "terminology")
                if (not _string(settings.get("loinc_version")) or truth.get("loinc_version") != settings["loinc_version"]
                        or not _string(term["code"]) or not _LOINC.fullmatch(term["code"])
                        or type(term["eligible"]) is not bool or type(term.get("ambiguous_alias", False)) is not bool
                        or (not term["eligible"] and not _string(term.get("reason")))
                        or ("reason" in term and not _string(term["reason"]))):
                    raise ValueError(f"Invalid scoped terminology label at {key}")
        distractors = truth.get("distractors", [])
        if not isinstance(distractors, list):
            raise ValueError("Distractors must be a list")
        for item in distractors:
            _shape(item, {"column", "polygon"}, set(), "distractor")
            if not _string(item["column"]) or item["column"] in _FIELDS:
                raise ValueError("Distractor column must be distinct from scored fields")
            cells.append((None, item["column"], item["polygon"]))
        pages.append((key, truth, strata, build_geometry(truth["image_size"], cells)))
    if not pages:
        raise ValueError("Manifest needs at least one page")
    return pages


def _predictions(record, truth, settings):
    _shape(record, _FRAME_FIELDS | {"engine_status", "predictions", "decisions"}, {"loinc_version"}, "prediction page")
    if (_frame(record) != _frame(truth) or record["image_sha256"] != truth["image_sha256"]
            or record["image_size"] != truth["image_size"]):
        raise ValueError("Prediction page key, image SHA-256 or image dimensions differ from manifest")
    if "loinc_version" in record and (not _string(record["loinc_version"])
                                       or record["loinc_version"] != settings.get("loinc_version")):
        raise ValueError("Prediction LOINC version differs from protocol")
    engine = record["engine_status"]
    items, decisions = record["predictions"], record["decisions"]
    if (engine not in _ENGINE or not isinstance(items, list) or not isinstance(decisions, list)
            or (engine != "completed" and (items or decisions))):
        raise ValueError("Invalid engine status or nonempty output from an unavailable engine")
    by_id = {}
    contract = "_status_literals" in settings
    candidate_fields = {"canonical_code", "confidence", "status"} if contract else {"canonical_code", "confidence"}
    for item in items:
        _shape(item, {"prediction_id", "anchors", "fields"}, candidate_fields, "candidate")
        name = item["prediction_id"]
        if not _string(name) or name in by_id:
            raise ValueError("Missing or duplicate candidate prediction_id")
        anchors, fields = item["anchors"], item["fields"]
        _shape(anchors, set(), set(_FIELDS), "anchors")
        _shape(fields, set(), set(_FIELDS), "literal fields")
        if (settings["track"] == "transcription" and anchors
                or not all(isinstance(value, list) and len(value) == 2 and all(_finite(x) for x in value)
                           for value in anchors.values())
                or not all(isinstance(text, str) for text in fields.values())):
            raise ValueError("Invalid prediction anchors or literal strings")
        if "canonical_code" in item:
            code = item["canonical_code"]
            if (settings["track"] != "anchored" or not _string(code) or not _LOINC.fullmatch(code)
                    or not _string(record.get("loinc_version"))):
                raise ValueError("Predicted canonical code requires anchored scoring and a pinned LOINC version")
        if "confidence" in item and (not _finite(item["confidence"]) or not 0 <= item["confidence"] <= 1):
            raise ValueError("Confidence must be a finite number between zero and one")
        if "status" in item and not _string(item["status"]):
            raise ValueError("Candidate status must be a nonempty status code")
        by_id[name] = item

    used, accepted, reviews = set(), [], []
    for decision in decisions:
        _shape(decision, {"candidate_ids", "status", "reason", "image_sha256"}, {"selected_id"}, "decision")
        names = decision["candidate_ids"]
        if (not _string(decision["reason"]) or decision["image_sha256"] != truth["image_sha256"]
                or not isinstance(names, list) or not names or not all(_string(name) for name in names)
                or len(set(names)) != len(names) or set(names) & used or not set(names) <= by_id.keys()):
            raise ValueError("Decision uses invalid, unknown or repeated candidates, reason or image identity")
        used.update(names)
        if decision["status"] == "accepted" and decision.get("selected_id") in names:
            accepted.append(by_id[decision["selected_id"]])
        elif decision["status"] == "review" and "selected_id" not in decision:
            reviews.append((decision["reason"], [by_id[name] for name in names]))
        else:
            raise ValueError("Accepted decisions need a selected candidate and reviews must have none")
    if used != by_id.keys():
        raise ValueError("Every candidate must belong to exactly one decision")
    return engine, accepted, reviews, len(items)


def _eligible(row):
    return all(row["cells"][field]["visibility"] == "visible" for field in ("test_name", "value"))


def _literal(fields):
    return tuple(fields.get(field, "") for field in _FIELDS)


def _number_flags(expected, emitted):
    a, b = _NUMBER.fullmatch(expected), _NUMBER.fullmatch(emitted)
    if not a or not b:
        return {"wrong_value"}
    comparator_a, raw_a = a.groups()
    comparator_b, raw_b = b.groups()
    comparator_a = _COMPARATORS.get(comparator_a, comparator_a)
    comparator_b = _COMPARATORS.get(comparator_b, comparator_b)
    number_a, number_b = (Decimal(raw.replace("−", "-").replace(",", ".")) for raw in (raw_a, raw_b))
    flags = set()
    if comparator_a != comparator_b:
        flags.add("lost_comparator" if comparator_a and not comparator_b else "wrong_inequality")
    sign = number_a.is_signed() != number_b.is_signed() and not (number_a.is_zero() and number_b.is_zero())
    magnitude = number_a.copy_abs() != number_b.copy_abs()
    power = (magnitude and not (number_a.is_zero() or number_b.is_zero())
             and significant_digits(number_a) == significant_digits(number_b))
    if sign:
        flags.add("sign")
    if magnitude:
        flags.add("power_of_ten" if power else "wrong_value")
    if sign and power:
        flags.add("sign_and_power_of_ten")
    if not flags:
        flags.add("format_only")
    mark_a = "," if "," in raw_a else "." if "." in raw_a else None
    mark_b = "," if "," in raw_b else "." if "." in raw_b else None
    if mark_a != mark_b:
        flags.add("decimal_mark")
    if number_a.as_tuple().exponent != number_b.as_tuple().exponent:
        flags.add("fractional_precision")
    return flags


def _anchor(geometry, candidate, field):
    point = candidate["anchors"].get(field)
    if point is None:
        return None, None, "missing_anchor"
    return geometry.locate(point)


def _location(geometry, item):
    hits = {field: _anchor(geometry, item, field) for field in _FIELDS}
    core = [hits[field] for field in ("test_name", "value")]
    typed = [index for field, (index, column, status) in zip(("test_name", "value"), core)
             if status == "inside" and column == field]
    flags = set()
    for field, (_, column, status) in zip(("test_name", "value"), core):
        if status != "inside":
            flags.add(status)
        elif column != field:
            flags.add("wrong_column")
    offset = None
    if len(typed) == 2 and typed[0] != typed[1]:
        flags.add("wrong_row")
        offset = typed[1] - typed[0]
    selected = typed[0] if not flags else None
    hint = typed[0] if typed and len(set(typed)) == 1 else None
    return hits, selected, hint, flags, offset


def _get_metrics(matched, expected, submitted):
    return {"matched": matched, "expected": expected, "submitted": submitted,
            "precision": matched / submitted if submitted else None, "recall": matched / expected if expected else None,
            "f1": 2 * matched / (expected + submitted) if expected + submitted else None}


def _tally(stats, key, *, matched=0, expected=0, submitted=0):
    stats[key].update(matched=matched, expected=expected, submitted=submitted)


def _as_metric(stats, key):
    return _get_metrics(*(stats[key][name] for name in ("matched", "expected", "submitted")))


def _text_track(stats, rows, accepted):
    expected = Counter(tuple(row["cells"][field].get("text", "") for field in _FIELDS)
                       for row in rows if _eligible(row))
    emitted = Counter(_literal(item["fields"]) for item in accepted)
    _tally(stats, "transcription", matched=sum((expected & emitted).values()),
           expected=expected.total(), submitted=emitted.total())
    for field in _FIELDS:
        gold = Counter(row["cells"][field]["text"] for row in rows if row["cells"][field]["visibility"] == "visible")
        read = Counter(item["fields"][field] for item in accepted if item["fields"].get(field))
        _tally(stats, f"text:{field}", matched=sum((gold & read).values()),
               expected=gold.total(), submitted=read.total())


def _code_count(stats, code, *, matched=0, expected=0, submitted=0):
    stats["code_matched"][code] += matched
    stats["code_expected"][code] += expected
    stats["code_submitted"][code] += submitted


def _candidate_flags(row, row_index, item, hits, flags):
    any_bad = False
    for field, cell in row["cells"].items():
        text = item["fields"].get(field, "")
        status = cell["visibility"]
        if status != "visible":
            any_bad |= bool(text)
            continue
        index, column, outcome = hits[field]
        if outcome != "inside":
            flags.add(outcome)
        elif column != field:
            flags.add("wrong_column")
        elif index != row_index:
            flags.add("wrong_row")
        if text != cell["text"] and outcome == "inside" and column == field and index == row_index:
            flags.update({"missing_text"} if not text else
                         _number_flags(cell["text"], text) if field == "value" else {f"wrong_{field}"})
        any_bad |= outcome != "inside" or column != field or index != row_index or text != cell["text"]
    return not any_bad


def _status_claim(stats, item, hits, index, flags, mislocated, status_codes):
    """Record a failed association whose value anchor lies in a row's own cell, and any submitted status code."""
    if index is None and flags & _MISLOCATION:
        # The value anchor's row index; None (never a row) unless it lies strictly inside a scored cell of that row.
        mislocated.add(hits["value"][0])
    if "status" in item:
        stats["status_code"]["submitted"] += 1
        if index is not None:  # agreement needs an associated row; an unassociated code is only submitted
            status_codes[index].add(item["status"])


def _status_agreement(stats, row, codes):
    """At most one code credit per non-ambiguous row, as for terminology: agree only when every code is the row's."""
    if codes:
        stats["status_code"]["agree" if codes == {row.get("status")} else "disagree"] += 1


def _status_class(row, value, literals):
    """Classify a misread row's submitted value against what the row printed, by whitespace-folded literals."""
    text = fold_status_text(value)
    if row["result_kind"] != "absent":
        return "value_as_status" if text in literals else None
    if text not in literals:
        return "status_as_value" if text else None
    return "wrong_status" if text != fold_status_text(row["cells"]["value"]["text"]) else None


def _status_outcome(stats, row, state, scoped, mislocated, literals):
    """One row-level outcome per row and result kind; a status class only for a misread row."""
    outcome = "misread" if state == "wrong" else "mislocated" if state == "missing" and mislocated else state
    status_class = None
    if state == "wrong":  # one distinct accepted tuple, since the row is not ambiguous
        (_, value, _, _), _, _ = scoped[0]
        status_class = _status_class(row, value, literals)
        if status_class is not None:
            stats["status_classes"][status_class] += 1
    stats["status_rows"][row["result_kind"], outcome] += 1
    return {"result_kind": row["result_kind"], "outcome": outcome, "status_class": status_class}


def _score_anchored(stats, truth, geometry, accepted, reviews, settings):
    rows = truth["rows"]
    eligible = [_eligible(row) for row in rows]
    assignments, row_reviews, claims, codes = defaultdict(list), defaultdict(int), defaultdict(set), defaultdict(set)
    status_codes = defaultdict(set)
    proposals = []
    code_enabled = "loinc_version" in settings
    literals = settings.get("_status_literals")
    mislocated = set()
    for index, row in enumerate(rows):
        for field, cell in row["cells"].items():
            if cell["visibility"] == "visible":
                _tally(stats, f"field:{field}", expected=1)
        term = row.get("terminology")
        if term:
            if term["eligible"]:
                _code_count(stats, term["code"], expected=1)
                if term.get("ambiguous_alias"):
                    stats["terminology"]["ambiguous_alias_expected"] += 1
            else:
                stats["excluded_gold_by_reason"][term["reason"]] += 1
    for item in accepted:
        hits, index, hint, flags, offset = _location(geometry, item)
        if literals is not None:  # before later flags are added to this candidate's location flags
            _status_claim(stats, item, hits, index, flags, mislocated, status_codes)
        if offset is not None:
            stats["wrong_row_offsets"][str(offset)] += 1
        core_outcome = next((flag for flag in _GEOMETRY_ERRORS if flag in flags), "same_row")
        stats["geometry"][core_outcome] += 1
        for field, emitted in item["fields"].items():
            if not emitted:
                continue
            _tally(stats, f"field:{field}", submitted=1)
            at, column, outcome = hits[field]
            fabricated = None
            if outcome == "inside" and field == column:
                visibility = rows[at]["cells"][field]["visibility"]
                if visibility == "visible":
                    claims[at, field].add(emitted)
                else:
                    fabricated = visibility
            if fabricated is None and hint is not None and rows[hint]["cells"][field]["visibility"] != "visible":
                fabricated = rows[hint]["cells"][field]["visibility"]
            if fabricated:
                stats["fabricated_fields"][fabricated] += 1
                flags.add("fabricated_unavailable")
        exact = _candidate_flags(rows[hint], hint, item, hits, flags) if hint is not None else False
        exact &= "fabricated_unavailable" not in flags
        code = item.get("canonical_code")
        term = rows[index].get("terminology") if index is not None else None
        if code_enabled and code:
            if term is not None and not term["eligible"]:
                stats["terminology"]["excluded_submissions"] += 1
            else:
                _code_count(stats, code, submitted=1)
                if term and term["eligible"]:
                    codes[index].add(code)
        evidence = {"prediction_id": item["prediction_id"], "geometry": core_outcome,
                    "observation_id": rows[index]["observation_id"] if index is not None else None,
                    "fields": item["fields"], "anchors": item["anchors"]}
        evidence.update({key: item[key] for key in ("canonical_code", "confidence", "status") if key in item})
        if offset is not None:
            evidence["row_offset"] = offset
        proposals.append((evidence, flags))
        if index is not None:
            assignments[index].append((_literal(item["fields"]), exact, flags))
    review_evidence = []
    for reason, proposals_for_review in reviews:
        locations = {_location(geometry, candidate)[1] for candidate in proposals_for_review}
        selected = next(iter(locations)) if len(locations) == 1 else None
        if selected is None:
            stats["review"]["unassigned_proposals"] += 1
        else:
            row_reviews[selected] += 1
        review_evidence.append({"reason": reason, "candidate_ids": sorted(p["prediction_id"] for p in proposals_for_review),
                                "observation_id": rows[selected]["observation_id"] if selected is not None else None})
    stats["review"]["distinct_rows"] += len(row_reviews)
    _tally(stats, "association", expected=sum(eligible), submitted=len(accepted))
    _tally(stats, "tuple", expected=sum(eligible), submitted=len(accepted))
    evidence_rows = []
    for index, row in enumerate(rows):
        scoped = assignments[index]
        ambiguous = len({fields for fields, _, _ in scoped}) > 1
        if scoped and not ambiguous:
            stats["counts"]["identical_duplicate_extras"] += len(scoped) - 1
        if ambiguous:
            for _, _, flags in scoped:
                flags.add("ambiguous")
        if eligible[index] and scoped:
            _tally(stats, "association", matched=1)
        if not eligible[index]:
            state = "unavailable"
        elif ambiguous:
            state = "ambiguous"
        elif scoped:
            state = "exact" if any(exact for _, exact, _ in scoped) else "wrong"
        else:
            state = "review" if index in row_reviews else "missing"
        if state == "exact":
            _tally(stats, "tuple", matched=1)
        if not ambiguous:
            for field in _FIELDS:
                cell = row["cells"][field]
                if cell["visibility"] == "visible" and claims[index, field] == {cell["text"]}:
                    _tally(stats, f"field:{field}", matched=1)
            term = row.get("terminology")
            if term and term["eligible"] and codes[index] == {term["code"]}:
                _code_count(stats, term["code"], matched=1)
                if term.get("ambiguous_alias"):
                    stats["terminology"]["ambiguous_alias_matched"] += 1
        stats["row_states"][state] += 1
        evidence = {"observation_id": row["observation_id"], "state": state,
                    "accepted": len(scoped), "reviews": row_reviews[index]}
        if literals is not None:
            if not ambiguous:  # an ambiguous row receives no code credit, as for literals and terminology
                _status_agreement(stats, row, status_codes[index])
            evidence.update(_status_outcome(stats, row, state, scoped, index in mislocated, literals))
        evidence_rows.append(evidence)
    accepted_evidence = []
    for proposal, flags in proposals:
        headline = next((kind for kind in _PRECEDENCE if kind in flags), None)
        if headline is not None:
            stats["headline_errors"][headline] += 1
        stats["error_flags"].update(flags)
        accepted_evidence.append({**proposal, "flags": sorted(flags), "headline_error": headline})
    return evidence_rows, sorted(accepted_evidence, key=lambda item: item["prediction_id"]), sorted(
        review_evidence, key=lambda item: item["candidate_ids"])


def _merge(target, source):
    for key, counts in source.items():
        target[key].update(counts)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _status_summary(stats):
    """Row recall by result kind (unplaced candidates have no kind), status classes and status-code agreement."""
    rows = stats["status_rows"]
    return {"rows_by_result_kind": {kind: {outcome: rows[kind, outcome] for outcome in _STATUS_OUTCOMES}
                                    for kind in sorted({kind for kind, _ in rows})},
            "status_classes": {name: stats["status_classes"][name] for name in _STATUS_CLASSES},
            "status_code": {name: stats["status_code"][name] for name in ("submitted", "agree", "disagree")}}


def _summary(stats, settings):
    anchored = settings["track"] == "anchored"
    expected = stats["counts"]["expected_rows"]
    matched = stats["tuple"]["matched"]
    associated = stats["association"]["matched"]
    terminology = None
    if anchored and "loinc_version" in settings:
        code_ids = stats["code_expected"].keys() | stats["code_submitted"].keys()
        by_code = {code: _get_metrics(stats["code_matched"][code], stats["code_expected"][code],
                                      stats["code_submitted"][code]) for code in sorted(code_ids)}
        macro = {}
        gold_codes = [code for code in by_code if by_code[code]["expected"]]
        for dimension in ("precision", "recall", "f1"):
            values = [by_code[code][dimension] for code in gold_codes if by_code[code][dimension] is not None]
            macro[dimension] = _ratio(sum(values), len(values))
        terminology = {
            "loinc_version": settings["loinc_version"], "by_code": by_code, "macro": macro,
            "macro_gold_classes": len(gold_codes),
            "predicted_only_code_submissions": sum(item["submitted"] for item in by_code.values()
                                                   if not item["expected"]),
            "micro": _get_metrics(*(stats[key].total() for key in ("code_matched", "code_expected", "code_submitted"))),
            "excluded_gold_by_reason": dict(stats["excluded_gold_by_reason"]),
            "excluded_submissions": stats["terminology"]["excluded_submissions"],
            "ambiguous_alias": {"matched": stats["terminology"]["ambiguous_alias_matched"],
                                "expected": stats["terminology"]["ambiguous_alias_expected"]},
        }
    summary = {
        "reports": len(stats["reports"]), "report_views": len(stats["report_views"]), "pages": stats["engine"].total(),
        "all_rows": expected, "eligible_tuple_rows": stats["counts"]["eligible_rows"],
        "candidates": stats["counts"]["candidates"], "accepted_submissions": stats["counts"]["accepted"],
        "association": _as_metric(stats, "association") if anchored else None,
        "tuple": _as_metric(stats, "tuple") if anchored else None,
        "fields": {field: _as_metric(stats, f"field:{field}") for field in _FIELDS} if anchored else None,
        "transcription": None if anchored else {"tuple": _as_metric(stats, "transcription"),
                                                "fields": {f: _as_metric(stats, f"text:{f}") for f in _FIELDS}},
        "review": {"proposals": stats["review"]["proposals"],
                   "distinct_rows": stats["review"]["distinct_rows"] if anchored else None,
                   "unassigned_proposals": stats["review"]["unassigned_proposals"] if anchored else None},
        "selective": {"associated_row_coverage": _ratio(associated, stats["counts"]["eligible_rows"]),
                      "associated_row_error_rate": _ratio(associated - matched, associated),
                      "uncredited_accepted_fraction": _ratio(stats["counts"]["accepted"] - matched,
                                                             stats["counts"]["accepted"])} if anchored else None,
        "row_states": dict(stats["row_states"]) if anchored else None,
        "geometry": dict(stats["geometry"]) if anchored else None,
        "visible_cells": dict(stats["visibility"]),
        "fabricated_fields": dict(stats["fabricated_fields"]) if anchored else None,
        "identical_duplicate_extras": stats["counts"]["identical_duplicate_extras"] if anchored else None,
        "wrong_row_offsets": dict(stats["wrong_row_offsets"]) if anchored else None,
        "headline_errors": dict(stats["headline_errors"]) if anchored else None,
        "error_flags": dict(stats["error_flags"]) if anchored else None,
        "terminology": terminology,
    }
    if "_status_literals" in settings:  # the contract requires anchored scoring
        summary["status"] = _status_summary(stats)
    return summary


def _score_run(pages, records, settings):
    total = defaultdict(Counter)
    strata_totals = defaultdict(lambda: defaultdict(Counter))
    detail = []
    try:
        for (key, truth, strata, geometry), record in zip(pages, records, strict=True):
            try:
                engine, accepted, reviews, candidate_count = _predictions(record, truth, settings)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
            stats = defaultdict(Counter)
            stats["engine"][engine] += 1
            stats["reports"][key[0]] = 1
            stats["report_views"][key[:2]] = 1
            stats["counts"].update(expected_rows=len(truth["rows"]), eligible_rows=sum(map(_eligible, truth["rows"])),
                                   candidates=candidate_count, accepted=len(accepted))
            stats["review"]["proposals"] += len(reviews)
            stats["visibility"].update(cell["visibility"] for row in truth["rows"] for cell in row["cells"].values())
            if settings["track"] == "anchored":
                rows, selected, reviewed = _score_anchored(stats, truth, geometry, accepted, reviews, settings)
            else:
                _text_track(stats, truth["rows"], accepted)
                rows, selected, reviewed = None, None, None
            detail.append({"report_id": key[0], "view_id": key[1], "page": key[2], "engine_status": engine,
                           "rows": rows, "accepted": selected, "reviews": reviewed})
            _merge(total, stats)
            for axis, value in strata.items():
                _merge(strata_totals[axis, value], stats)
    except ValueError as exc:
        if str(exc).startswith("zip()"):
            raise ValueError("Prediction stream must cover every ordered manifest page exactly once") from exc
        raise
    groups = defaultdict(dict)
    for (axis, value), stats in sorted(strata_totals.items()):
        groups[axis][value] = _summary(stats, settings)
    return {
        "metrics": _summary(total, settings),
        "coverage": {"expected_pages": len(pages), "submitted_pages": len(detail),
                     "completed_fraction": total["engine"]["completed"] / len(pages),
                     "engine_status": dict(total["engine"])},
        "strata": dict(groups),
        "pages": detail,
    }


def _transitions(before, after):
    totals = defaultdict(Counter)
    for first, second in zip(before, after, strict=True):
        totals[first][second] += 1
    return {"rows": sum(sum(items.values()) for items in totals.values()),
            "matrix": {state: dict(values) for state, values in totals.items()}}


def _states(scored):
    return [row["state"] for page in scored["pages"] for row in page["rows"]]


def _view_transitions(pages, scored, conditions):
    pairs = defaultdict(lambda: defaultdict(dict))
    members = {}
    view_pairs = {}
    for ((report, view, _), truth, _, _), detail in zip(pages, scored["pages"], strict=True):
        pair, condition = truth.get("pair_id"), truth.get("condition")
        if pair is None or condition not in conditions:
            raise ValueError("Paired scoring requires a declared pair and condition on every page")
        if members.setdefault((pair, condition), (report, view)) != (report, view):
            raise ValueError("A pair condition must identify one report view")
        if view_pairs.setdefault((report, view), (pair, condition)) != (pair, condition):
            raise ValueError("A report view cannot belong to multiple pairs or conditions")
        mapping = pairs[pair][condition]
        for row, state in zip(truth["rows"], detail["rows"], strict=True):
            obs = row["observation_id"]
            if obs in mapping:
                raise ValueError("Duplicate occurrence within paired condition")
            mapping[obs] = row, state["state"]
    before, after = [], []
    for pair, views in sorted(pairs.items()):
        if set(views) != set(conditions) or views[conditions[0]].keys() != views[conditions[1]].keys():
            raise ValueError(f"Pair {pair} lacks matching observation occurrences")
        for obs in sorted(views[conditions[0]]):
            first, before_state = views[conditions[0]][obs]
            second, after_state = views[conditions[1]][obs]
            cells = zip((first["cells"][field] for field in _FIELDS),
                        (second["cells"][field] for field in _FIELDS), strict=True)
            if (any(first.get(key) != second.get(key) for key in ("terminology", "result_kind", "status")) or any(
                    (left["visibility"] == "absent") != (right["visibility"] == "absent")
                    or ("text" in left and "text" in right and left["text"] != right["text"]) for left, right in cells)):
                raise ValueError(f"Pair {pair} disagrees on the underlying printed observation {obs}")
            before.append(before_state)
            after.append(after_state)
    return {"from": conditions[0], "to": conditions[1], "pairs": len(pairs), **_transitions(before, after)}


def score_evaluation(manifest: Path, predictions: Path, *, protocol: Path, baseline: Path | None = None) -> dict:
    """Validate and score one frozen population plus an optional baseline on the same pages."""
    manifest_data, prediction_data, protocol_data = (_read_file(path) for path in (manifest, predictions, protocol))
    hashes = {name: sha256(data).hexdigest() for name, data in (
        ("manifest", manifest_data), ("predictions", prediction_data), ("protocol", protocol_data))}
    settings = _protocol(protocol_data, hashes["manifest"])
    if baseline is not None and settings["track"] != "anchored":
        raise ValueError("Baseline row-state transitions require anchored scoring")
    pages = _prepare_truth(_objects(manifest, manifest_data), settings)
    scored = _score_run(pages, _objects(predictions, prediction_data), settings)
    transitions = {}
    if "paired_conditions" in settings:
        transitions["registered_views"] = _view_transitions(pages, scored, settings["paired_conditions"])
    if baseline is not None:
        source = _read_file(baseline)
        hashes["baseline"] = sha256(source).hexdigest()
        baseline_result = _score_run(pages, _objects(baseline, source), settings)
        transitions["baseline_to_current"] = _transitions(_states(baseline_result), _states(scored))
    return {"score_schema_version": 1, "protocol_schema_version": 1, "track": settings["track"],
            "input_sha256": hashes, "recorded_assignment_sha256": settings.get("assignment_sha256"),
            "transitions": transitions, **scored}
