"""Probe the absent/repeat contract through the independent E1 CLI."""

from hashlib import sha256
import json
from random import Random
import shutil
from uuid import NAMESPACE_URL, uuid5

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from scripts.audit_evaluation_artifacts import main


_SCENARIO = "glucose-absent-repeat-v1"
_NAMESPACE = uuid5(NAMESPACE_URL, f"https://github.com/AdrianPerez3/medextract-lab-generator/{_SCENARIO}")
_SYSTEM = "http://terminology.hl7.org/CodeSystem/data-absent-reason"


def identifier(*parts):
    return str(uuid5(_NAMESPACE, json.dumps(list(parts), separators=(",", ":"))))


def write(path, obj):
    data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def write_manifest(root, records):
    data = "".join(json.dumps(record) + "\n" for record in records)
    (root / "reports.jsonl").write_bytes(data.encode("utf-8"))


def paint(path, row, *, patient_id="RPT_000000", date="02/01/2030", notice="Primera toma: prueba no realizada"):
    canvas = Canvas(str(path), pagesize=A4, invariant=True)
    height = A4[1]
    canvas.drawString(60, height - 60, notice)
    canvas.drawString(60, height - 102, f"ID: {patient_id}")
    canvas.drawString(60, height - 120, f"Fecha: {date}")
    for field, left in (("test_name", 70), ("value", 240), ("unit", 410)):
        if row[field]:
            canvas.drawString(left, height - 224, row[field])
    canvas.showPage()
    canvas.save()


@pytest.fixture
def handwritten(tmp_path):
    """Reference cases made without the writer, RNG helpers or its label projector."""
    if not all(shutil.which(name) for name in ("pdfinfo", "pdftotext")):
        pytest.skip("Poppler tools are required for independent PDF readback")
    root = tmp_path / "independent-corpus"
    root.mkdir()
    for folder in ("pdfs", "ground_truth", "normalized_ground_truth", "coordinates"):
        (root / folder).mkdir()
    write(root / "metadata.json", {
        "schema_version": 3, "scenario": _SCENARIO, "case_namespace": "handwritten",
        "seed": 42, "european": True, "format": "pdf", "count": 2,
    })
    records = []
    case = identifier("case", "handwritten", 42, 0)
    cents = Random(case).randrange(8000, 11000)
    literal = f"{cents // 100}.{cents % 100:02d}"
    for episode in range(2):
        number = f"RPT_{episode:06d}"
        episode_id = identifier("episode", case, episode)
        observation = identifier("observation", episode_id, 0, 0)
        specimen = identifier("specimen", episode_id, 0)
        day = episode + 2
        result = ({"kind": "absent", "reason": "not-performed", "reason_system": _SYSTEM} if episode == 0 else
                  {"kind": "quantity", "decimal": literal, "ucum": "mg/dL"})
        normalized = {
            "observation_id": observation, "specimen_id": specimen,
            "loinc": "2345-7", "loinc_version": "2.82", "catalog_name": "Glucose [Mass/volume] in Serum or Plasma",
            "effective_at": f"2030-01-{day:02}T08:00:00Z", "status": "final" if episode else "cancelled",
            "measurement_policy_id": "fixture-serum-glucose-v1", "result": result, "panel_id": f"draw-{episode + 1}",
        }
        visible = {"observation_id": observation, "loinc": "2345-7", "test_name": "Glucosa",
                   "value": literal.replace(".", ",") if episode else "No realizado", "unit": "mg/dL" if episode else "",
                   "reference_range": "", "flag": None, "panel": f"Muestra {episode + 1}"}
        record = {"report_id": number, "case_id": case, "episode_id": episode_id, "report_version": 1,
                  "report_status": "final", "replaces_report_id": None, "issued_at": f"2030-01-{day:02}T10:00:00Z",
                  "pages": 1, "result_count": 1, "column_count": 3, "pdf": f"pdfs/{number}.pdf"}
        for role in ("ground_truth", "normalized_ground_truth", "coordinates"):
            record[role] = f"{role}/{number}.json"
        record["sha256"] = {}
        replace_artifact(root, record, "ground_truth", {"results": [visible]})
        replace_artifact(root, record, "normalized_ground_truth", {"results": [normalized]})
        replace_artifact(root, record, "coordinates", {
            "schema_version": 2, "report_id": number, "coordinate_space": "pdf_points_top_left",
            "ground_truth_sha256": record["sha256"][record["ground_truth"]],
            "pages": [{"page": 1, "width": A4[0], "height": A4[1], "rows": [{
                "observation_id": observation, "result_index": 0, "loinc": "2345-7", "bbox": [60, 204, 520, 235],
                "cells": {"test_name": [60, 204, 230, 235], "value": [230, 204, 400, 235], "unit": [400, 204, 520, 235]},
            }]}],
        })
        notice = "Segunda toma: resultado final" if episode else "Primera toma: prueba no realizada"
        paint(root / record["pdf"], visible, date=f"{day:02}/01/2030", notice=notice)
        record["sha256"][record["pdf"]] = sha256((root / record["pdf"]).read_bytes()).hexdigest()
        records.append(record)
    write_manifest(root, records)
    return root


def replace_artifact(root, record, role, data):
    path = record[role]
    record["sha256"][path] = write(root / path, data)


def run_audit(root, capsys, expected=0):
    status = main(["dataset", "--dataset", str(root), "--expected-count", "2", "--pdf-oracle", "poppler"])
    receipt = json.loads(capsys.readouterr().out)
    assert status == expected, receipt["failures"]
    assert receipt["passed"] is (status == 0)
    return receipt


def test_handwritten_absence_and_repeat_have_independent_counts(handwritten, capsys):
    receipt = run_audit(handwritten, capsys)
    assert receipt["checks"]["pdf_cells"]["status"] == "pass"
    counts = receipt["observed"]
    assert {name: counts[name] for name in ("reports", "pages", "cases", "episodes", "unique_observations",
                                           "absent_rows", "quantity_rows", "pdf_cells_checked")} == {
        "reports": 2, "pages": 2, "cases": 1, "episodes": 2, "unique_observations": 2,
        "absent_rows": 1, "quantity_rows": 1, "pdf_cells_checked": 6,
    }


@pytest.mark.parametrize(("mutation", "message"), [
    ("absent_as_zero", "Absent-repeat observation or typed result"),
    ("absent_and_unit", "Absent-repeat observation or typed result"),
    ("bad_reason", "Absent-repeat observation or typed result"),
    ("wrong_observation_status", "Absent-repeat observation or typed result"),
    ("reused_specimen", "Absent-repeat observation or typed result"),
    ("reused_observation", "Absent-repeat observation or typed result"),
    ("wrong_effective_time", "Absent-repeat observation or typed result"),
    ("wrong_decimal", "Absent-repeat observation or typed result"),
    ("forged_visible_zero", "Absent-repeat visible label"),
    ("reused_episode", "Absent-repeat case or episode identity"),
    ("foreign_case", "Absent-repeat case or episode identity"),
    ("wrong_issue_time", "Absent-repeat report issue"),
    ("boolean_issue_version", "Absent-repeat report issue"),
    ("correction_link", "Absent-repeat report issue"),
    ("odd_count", "Unsupported schema-v3 scenario"),
])
def test_rehashed_semantic_mutations_fail_before_pdf_credit(handwritten, capsys, mutation, message):
    records = manifest(handwritten)
    first, followup = records
    target = followup if mutation in ("reused_specimen", "reused_observation", "wrong_decimal", "wrong_effective_time") else first
    data = read(handwritten / target["normalized_ground_truth"])
    row = data["results"][0]
    if mutation == "absent_as_zero":
        row["result"] = {"kind": "quantity", "decimal": "0.00", "ucum": "mg/dL"}
    elif mutation == "absent_and_unit":
        row["result"]["ucum"] = "mg/dL"
    elif mutation == "bad_reason":
        row["result"]["reason"] = "temp-unknown"
    elif mutation == "wrong_observation_status":
        row["status"] = "final"
    elif mutation == "reused_specimen":
        row["specimen_id"] = read(handwritten / first["normalized_ground_truth"])["results"][0]["specimen_id"]
    elif mutation == "reused_observation":
        reused = read(handwritten / first["normalized_ground_truth"])["results"][0]["observation_id"]
        row["observation_id"] = reused
        visible = read(handwritten / followup["ground_truth"])
        visible["results"][0]["observation_id"] = reused
        replace_artifact(handwritten, followup, "ground_truth", visible)
        geometry = read(handwritten / followup["coordinates"])
        geometry["ground_truth_sha256"] = followup["sha256"][followup["ground_truth"]]
        geometry["pages"][0]["rows"][0]["observation_id"] = reused
        replace_artifact(handwritten, followup, "coordinates", geometry)
    elif mutation == "wrong_effective_time":
        row["effective_at"] = "2030-01-02T08:00:00Z"
    elif mutation == "wrong_decimal":
        row["result"]["decimal"] = "0.00"
    elif mutation == "forged_visible_zero":
        visible = read(handwritten / first["ground_truth"])
        visible["results"][0]["value"] = "0,00"
        replace_artifact(handwritten, first, "ground_truth", visible)
        geometry = read(handwritten / first["coordinates"])
        geometry["ground_truth_sha256"] = first["sha256"][first["ground_truth"]]
        replace_artifact(handwritten, first, "coordinates", geometry)
    elif mutation == "reused_episode":
        followup["episode_id"] = first["episode_id"]
    elif mutation == "foreign_case":
        followup["case_id"] = identifier("case", "handwritten", 42, 1)
    elif mutation == "wrong_issue_time":
        followup["issued_at"] = first["issued_at"]
    elif mutation == "boolean_issue_version":
        followup["report_version"] = True
    elif mutation == "correction_link":
        followup["replaces_report_id"] = first["report_id"]
    else:
        metadata = read(handwritten / "metadata.json")
        metadata["count"] = 3
        write(handwritten / "metadata.json", metadata)
    if mutation in ("absent_as_zero", "absent_and_unit", "bad_reason", "wrong_observation_status",
                    "reused_specimen", "reused_observation", "wrong_effective_time", "wrong_decimal"):
        replace_artifact(handwritten, target, "normalized_ground_truth", data)
    write_manifest(handwritten, records)

    receipt = run_audit(handwritten, capsys, expected=2)
    assert any(failure["check"] == ("manifest" if mutation == "odd_count" else "labels")
               and message in failure["message"] for failure in receipt["failures"])


@pytest.mark.parametrize(("field", "wrong"), [
    ("value", "0,00"), ("unit", "mg/dL"), ("date", "03/01/2030"),
    ("patient_id", "RPT_000001"), ("notice", "Segunda toma: resultado final"),
])
def test_rehashed_pdf_itself_is_checked_by_poppler(handwritten, capsys, field, wrong):
    records = manifest(handwritten)
    first = records[0]
    row = read(handwritten / first["ground_truth"])["results"][0]
    kwargs = {}
    if field in ("value", "unit"):
        row[field] = wrong
    else:
        kwargs[field] = wrong
    pdf = handwritten / first["pdf"]
    paint(pdf, row, **kwargs)
    first["sha256"][first["pdf"]] = sha256(pdf.read_bytes()).hexdigest()
    write_manifest(handwritten, records)

    receipt = run_audit(handwritten, capsys, expected=2)
    assert receipt["checks"]["labels"]["status"] == receipt["checks"]["media"]["status"] == "pass"
    assert receipt["checks"]["pdf_cells"]["status"] == "fail"
    assert any(item["report_id"] == first["report_id"] and item["field"] == field for item in receipt["failures"])
