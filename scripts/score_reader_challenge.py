#!/usr/bin/env python3
"""Grade saved Core extract predictions against the original reader challenge's source cells."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re
import sys
import unicodedata

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_reader_challenge import SCHEMA, digest, write_jsonl
from scripts.lib.dataset_output import staged_output
from scripts.lib.report_geometry import build_projection


NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?: [0-9]{3})+)(?:,[0-9]+)?")
UNIT_GLYPHS = str.maketrans("µμ×", "uux")
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
PRINTED_EXPONENT = re.compile(r"(?<=10)(?:[\^*](?=[0-9])|([⁰¹²³⁴⁵⁶⁷⁸⁹]+))")
EXPECTED_MEMBERS = {"tasks.jsonl", "key-pages.jsonl", "key-rows.jsonl", "views.jsonl"}


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def folded(text):
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def number(text):
    literal = folded(text).replace("−", "-")
    return Decimal(literal.replace(" ", "").replace(",", ".")) if NUMBER.fullmatch(literal) else None


def units(text):
    text = folded(text).translate(UNIT_GLYPHS).replace(" ", "")
    return PRINTED_EXPONENT.sub(lambda match: "^" + (match[1] or "").translate(SUPERSCRIPT), text)


def center(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def within(point, box, margin=0):
    x, y = point
    left, top, right, bottom = box
    return left - margin <= x <= right + margin and top - margin <= y <= bottom + margin


def anchored(field, box, words, projection, *, margin=2):
    if not field or not box or not field.get("word_ids"):
        return False
    if not all(word_id in words for word_id in field["word_ids"]):
        return False
    boxes = [field["box"], *(words[word_id]["box"] for word_id in field["word_ids"])]
    points = [projection.inverse(center(candidate)) for candidate in boxes]
    return all(point is not None and within(point, box, margin) for point in points)


def match_rows(predictions, gold, words, projection):
    """Match mutually unique source-name positions without consulting recognition text."""
    candidates = defaultdict(list)
    for index, row in enumerate(predictions):
        name = row["fields"].get("name")
        if not name or not name.get("word_ids") or name["word_ids"][0] not in words:
            continue
        # The first word can still locate a name whose OCR span swallowed the note marker.
        origin = words[name["word_ids"][0]]["box"]
        point = projection.inverse(center(origin))
        if point is None:
            continue
        for expected in gold:
            if within(point, expected["cells"]["name"]["box"], margin=3):
                candidates[expected["id"]].append(index)
    uses = Counter(index for indexes in candidates.values() for index in indexes)
    return {key: predictions[indexes[0]] for key, indexes in candidates.items()
            if len(indexes) == 1 and uses[indexes[0]] == 1}


def original_members(pack):
    receipt = json.loads((pack / "receipt.json").read_bytes())
    if receipt["schema"] != SCHEMA or set(receipt["members"]) != EXPECTED_MEMBERS:
        raise ValueError("Unexpected reader challenge receipt")
    records = {}
    for member, expected in receipt["members"].items():
        path = pack / member
        if digest(path.read_bytes()) != expected["sha256"]:
            raise ValueError(f"{member} changed after generation")
        records[member] = lines(path)
        if len(records[member]) != expected["count"]:
            raise ValueError(f"{member} inventory mismatch")
    return records, receipt


def edition(row, value, unit, expected, words, projection):
    cells = row["cells"]
    value_cell = cells[expected["value_cell"]]
    amount = number(value["text"]) if value else None
    expected_amount = Decimal(expected["amount"]) if expected["amount"] is not None else None
    amount_exact = amount is not None and amount == expected_amount
    literal_exact = folded(value["text"]) == folded(value_cell["literal"]) if value else False
    value_position = anchored(value, value_cell["box"], words, projection)
    expected_unit = expected["unit"]
    unit_cell = cells.get(expected["unit_cell"])
    unit_exact = units(unit["text"] if unit else None) == units(expected_unit)
    unit_position = (anchored(unit, unit_cell["box"], words, projection) if expected_unit
                     else unit is None)
    return {
        "amount_exact": amount_exact, "literal_exact": literal_exact, "value_position": value_position,
        "unit_exact": unit_exact, "unit_position": unit_position,
        "joint": amount_exact and value_position and unit_exact and unit_position,
    }


def calendar_date(value):
    for form in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, form).date().isoformat()
        except (ValueError, TypeError):
            continue
    return None


def grade_row(expected, predicted, words, projection, task, page, source_page, observed,
              normalized=None, page_proposals=0):
    rows = expected["editions"]
    # A standalone image lacks the earlier page that can attest to the column roles.
    standalone = task["condition"] != "pdf" and "headingless-continuation" in expected["features"]
    table_unconfirmed = expected["review"] == "unconfirmed_table" or standalone
    result = {"partition": task["partition"], "condition": task["condition"], "task_id": task["id"],
              "source_page": expected["page"], "gold_id": expected["id"], "features": expected["features"],
              "quantity_expected": not table_unconfirmed and rows[0]["amount"] is not None,
              "history_expected": 0 if table_unconfirmed else sum(item["representation"] == "prior" for item in rows),
              "alternate_expected": any(item["representation"] == "alternate" for item in rows),
              "method_expected": "method_note" in expected["cells"], "page_status": page.get("status"),
              "annotation_truth": {"printed_flag": expected["explicit_flag"],
                                   "typographic_bold": expected["bold"] if expected["outside_reference"] is not None else None,
                                   "outside_reference": expected["outside_reference"]}}
    if not observed:
        return {**result, "outcome": "input_unassessed"}
    if table_unconfirmed:
        outcome = "unsafe_table_proposal" if page_proposals else "safe_table_refusal"
        return {**result, "outcome": outcome}
    if not predicted:
        return {**result, "outcome": "missing_row"}
    fields = predicted["fields"]
    name, value, unit = (fields.get(field) for field in ("name", "value", "unit"))
    name_ok = folded(name["text"]).casefold() == folded(expected["name"]).casefold()
    name_anchored = anchored(name, expected["cells"]["name"]["box"], words, projection)
    current = rows[0]
    assert current["representation"] == "current"
    scores = edition(expected, value, unit, current, words, projection)
    prior_cells = [expected["cells"][item["value_cell"]] for item in rows if item["representation"] == "prior"]
    prior_borrowed = any(anchored(value, cell["box"], words, projection) for cell in prior_cells)
    previous = predicted.get("printed_history", [])
    history_results = []
    for item in (item for item in rows if item["representation"] == "prior"):
        candidates = [entry for entry in previous if calendar_date(entry.get("date")) == item["date"]]
        if len(candidates) != 1:
            history_results.append({"expected_date": item["date"], "joint": False, "date_match": False})
            continue
        candidate = candidates[0]
        historical = edition(expected, candidate.get("value"), candidate.get("unit"), item, words, projection)
        heading = source_page["headers"].get(item["date_heading"])
        heading_position = anchored(candidate.get("heading"), heading["box"], words, projection) if heading else None
        history_results.append({"expected_date": item["date"], "date_match": True,
                                "date_position": heading_position, **historical})
    alternate_results = []
    for item in (item for item in rows if item["representation"] == "alternate"):
        alternate = predicted.get("alternate_result") or {}
        alternate_results.append(edition(expected, alternate.get("value"), alternate.get("unit"),
                                         item, words, projection))
    note = predicted.get("method_note") or {}
    method_ok = (all(note.get(key) and
                     folded(note[key]["text"]) == folded(expected["cells"][f"method_{key}"]["literal"]) and
                     anchored(note[key], expected["cells"][f"method_{key}"]["box"], words, projection)
                     for key in ("marker", "note")) if result["method_expected"] else not note)
    amount = number(value["text"]) if value else None
    status = expected["status"]
    if status:
        good_status = bool(value and folded(value["text"]).casefold() == status.casefold() and scores["value_position"])
        outcome = "typed_status_preserved" if good_status else "typed_status_lost"
        if amount is not None:
            outcome = "false_numeric_current"
    elif expected["review"] == "blank_current":
        outcome = "blank_row_preserved" if value is None and unit is None and name_ok and name_anchored else "blank_row_lost"
        if amount is not None:
            outcome = "false_numeric_current"
    elif prior_borrowed:
        outcome = "prior_as_current"
    elif not name_ok or not name_anchored:
        outcome = "wrong_name"
    elif scores["joint"]:
        outcome = "exact_current"
    else:
        outcome = "wrong_current"
    result.update(scores, outcome=outcome, proposal_id=predicted["id"], name_exact=name_ok,
                  name_position=name_anchored, history=history_results,
                  extra_history=max(0, len(previous) - sum(item["date_match"] for item in history_results)),
                  alternate=alternate_results, method_correct=method_ok, current_is_prior=prior_borrowed,
                  expected_review=expected["review"], printed_current=value["text"] if value else None,
                  printed_unit=unit["text"] if unit else None)
    flag = predicted.get("printed_flag")
    flag_cell = expected["cells"].get("explicit_flag")
    result["printed_flag_anchored"] = (
        flag is not None and folded(flag["text"]) == expected["explicit_flag"] and
        anchored(flag, flag_cell["box"], words, projection)
    ) if flag_cell else None
    if normalized is not None:
        result["normalization"] = {key: normalized.get(key) for key in ("loinc", "specimen", "result", "reasons")}
    return result


def read_predictions(path, task):
    if not path.is_file():
        return {}, {}, "not_run"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    if raw["task"] != task:
        raise ValueError(f"Prediction task differs from pack task {task['id']}")
    if raw["state"] != "observed":
        return {}, {}, raw["state"]
    predictions = raw["predictions"]
    if predictions["source_sha256"] != task["sha256"] or raw["input_sha256"] != task["sha256"]:
        raise ValueError(f"Prediction input digest differs for {task['id']}")
    normalization = {row["id"]: row for row in raw.get("normalized_rows", [])}
    return predictions, normalization, "observed"


def count(counters, item):
    counters["rows"] += 1
    counters["quantity_expected"] += int(item["quantity_expected"])
    counters[item["outcome"]] += 1
    if item.get("joint"):
        counters["joint_value_unit_cell"] += 1
    counters["history_expected"] += item["history_expected"]
    counters["history_date_matched"] += sum(row["date_match"] for row in item.get("history", []))
    counters["history_joint"] += sum(row["joint"] for row in item.get("history", []))
    counters["history_joint_with_date_heading"] += sum(
        row["joint"] and row.get("date_position") is True for row in item.get("history", []))
    counters["history_extra"] += item.get("extra_history", 0)
    counters["alternate_expected"] += int(item["alternate_expected"])
    counters["alternate_joint"] += sum(row["joint"] for row in item.get("alternate", []))
    counters["method_expected"] += int(item["method_expected"])
    counters["method_correct"] += int(item["method_expected"] and item.get("method_correct", False))
    for annotation, expected in item["annotation_truth"].items():
        if expected is not None:
            counters[f"{annotation}_expected"] += 1
            if annotation == "printed_flag" and item.get("printed_flag_anchored"):
                counters["printed_flag_anchored"] += 1
            else:
                counters[f"{annotation}_unassessed"] += 1
    if item.get("normalization") is not None:
        counters["normalization_observed"] += 1
        if item.get("expected_review") in {"missing_current_unit", "ambiguous_specimen"}:
            counters["withheld_identity" if item["normalization"]["loinc"] is None else "unsafe_identity"] += 1


def score(pack, run):
    records, receipt = original_members(pack)
    gold = defaultdict(list)
    for row in records["key-rows.jsonl"]:
        gold[row["report_id"], row["page"]].append(row)
    page_keys = {(key["report_id"], key["page"]): key for key in records["key-pages.jsonl"]}
    views = {record["task_id"]: record for record in records["views.jsonl"]}
    groups = defaultdict(Counter)
    details = []
    for task in records["tasks.jsonl"]:
        counters = groups[f"{task['partition']}/{task['condition']}"]
        counters["tasks"] += 1
        predictions, normalization, state = read_predictions(run / "predictions" / f"{task['id']}.json.gz", task)
        counters[f"input:{state}"] += 1
        pages = {page["number"]: page for page in predictions.get("pages", [])}
        for source_page in ([task["page"]] if "page" in task else range(1, task["pages"] + 1)):
            page = pages.get(1 if "page" in task else source_page, {})
            coordinates = page_keys[task["report_id"], source_page]
            targets = gold[task["report_id"], source_page]
            counters["pages"] += 1
            counters[f"page:{page.get('status') or 'unassessed'}"] += 1
            if page:
                if "page" in task:
                    view = views[task["id"]]
                    if [page["width"], page["height"]] != view["image_size"]:
                        raise ValueError(f"Reader changed the coordinate frame for {task['id']}")
                    stages = tuple((item["matrix"], item["canvas"]) for item in view["geometry_stages"])
                    projection = build_projection(coordinates["size_points"], view["clean_size"], stages)
                else:
                    projection = build_projection(coordinates["size_points"], (page["width"], page["height"]))
                proposals = [row for row in predictions["rows"] if row["page"] == page["number"]]
                words = {word["id"]: word for word in page.get("words", [])}
                matched = match_rows(proposals, targets, words, projection)
                counters["unmatched_proposals"] += len(proposals) - len(matched)
            else:
                proposals, matched, words, projection = [], {}, {}, None
            for target in targets:
                proposal = matched.get(target["id"])
                normalized = normalization.get(proposal["id"]) if proposal else None
                item = grade_row(target, proposal, words, projection, task, page, coordinates, bool(page),
                                 normalized, len(proposals))
                count(counters, item)
                for feature in item["features"]:
                    count(groups[f"{task['partition']}/{task['condition']}/{feature}"], item)
                details.append(item)
    return {"schema": SCHEMA, "pack_members": receipt["members"], "groups": groups}, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt, details = score(args.pack, args.run)
    with staged_output(args.output) as stage:
        detail_path = stage / "row-scores.jsonl"
        write_jsonl(detail_path, details)
        receipt["row_scores_sha256"] = digest(detail_path.read_bytes())
        (stage / "score.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
