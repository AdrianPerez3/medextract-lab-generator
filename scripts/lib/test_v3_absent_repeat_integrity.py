"""Audit the printable absence and its separately collected follow-up draw."""

from contextlib import closing
from ctypes import cast, create_string_buffer
from hashlib import sha256
import json
import shutil

import pypdfium2 as pdfium
import pytest

import generate_complete_synthetic as generator
from scripts.validate_synthetic_dataset import main as validate


_SCENARIO = "glucose-absent-repeat-v1"
_URI = "http://terminology.hl7.org/CodeSystem/data-absent-reason"


def _load(path):
    return json.loads(path.read_bytes())


def _write(path, value):
    data = (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _records(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def _write_records(root, records):
    (root / "reports.jsonl").write_bytes(
        b"".join((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8") for record in records))


def _rebind(root, record, field, payload):
    name = record[field]
    record["sha256"][name] = _write(root / name, payload)


def _receipt(root, capsys, expected_status):
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == expected_status
    return json.loads(capsys.readouterr().out)


@pytest.fixture(scope="module")
def repeated_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("v3-absent-repeat") / "run"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--scenario", _SCENARIO,
                           "--count", "2", "--workers", "1", "--seed", "19",
                           "--case-namespace", "absent-repeat-test", "--output", str(root)]) == 0
    return root


def test_absent_and_followup_pass_with_distinct_observations(repeated_dataset, capsys):
    records = _records(repeated_dataset)
    metadata = _load(repeated_dataset / "metadata.json")
    assert metadata["count"] == 4 and metadata["scenario"] == _SCENARIO
    assert [record["report_id"] for record in records] == [f"RPT_{i:06d}" for i in range(4)]
    assert len({record["episode_id"] for record in records}) == 4
    assert records[0]["case_id"] != records[2]["case_id"]
    observations = set()
    specimens = set()
    for first, second in zip(records[::2], records[1::2], strict=True):
        assert first["case_id"] == second["case_id"]
        for record, day in ((first, "02"), (second, "03")):
            assert (record["report_version"], record["report_status"], record["replaces_report_id"]) == (1, "final", None)
            assert record["issued_at"] == f"2030-01-{day}T10:00:00Z"
            assert record["result_count"] == 1
            (row,) = _load(repeated_dataset / record["ground_truth"])["results"]
            (observation,) = _load(repeated_dataset / record["normalized_ground_truth"])["results"]
            assert row["loinc"] == observation["loinc"] == "2345-7"
            assert row["observation_id"] == observation["observation_id"]
            assert observation["effective_at"] == f"2030-01-{day}T08:00:00Z"
            observations.add(observation["observation_id"])
            specimens.add(observation["specimen_id"])
            if day == "02":
                assert observation["status"] == "cancelled"
                assert observation["result"] == {"kind": "absent", "reason": "not-performed", "reason_system": _URI}
                assert (row["value"], row["unit"], row["reference_range"]) == ("No realizado", "", "")
            else:
                assert observation["status"] == "final" and observation["result"]["kind"] == "quantity"
                assert observation["result"]["ucum"] == row["unit"] == "mg/dL"
    assert len(observations) == len(specimens) == 4
    receipt = _receipt(repeated_dataset, capsys, 0)
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "pass"
    assert {field: receipt[field] for field in (
        "reports", "cases", "episodes", "unique_observations", "absent_observations", "quantity_observations", "results",
    )} == {"reports": 4, "cases": 2, "episodes": 4, "unique_observations": 4,
           "absent_observations": 2, "quantity_observations": 2, "results": 4}


@pytest.mark.parametrize("mutation", ("wrong-case", "same-episode", "same-specimen", "same-observation", "observed-time",
                                      "issued-time", "predecessor", "absent-unit", "absent-reference", "absent-reason"))
def test_absent_repeat_rejects_inconsistent_lineage_after_rehash(repeated_dataset, capsys, tmp_path, mutation):
    root = tmp_path / "run"
    shutil.copytree(repeated_dataset, root)
    records = _records(root)
    first, second, other, _ = records
    first_observation = _load(root / first["normalized_ground_truth"])["results"][0]
    if mutation in {"wrong-case", "same-episode", "issued-time", "predecessor"}:
        field, value = {
            "wrong-case": ("case_id", other["case_id"]), "same-episode": ("episode_id", first["episode_id"]),
            "issued-time": ("issued_at", first["issued_at"]), "predecessor": ("replaces_report_id", first["report_id"]),
        }[mutation]
        second[field] = value
    elif mutation in {"same-specimen", "same-observation", "observed-time"}:
        field = {"same-specimen": "specimen_id", "same-observation": "observation_id", "observed-time": "effective_at"}[mutation]
        normalized = _load(root / second["normalized_ground_truth"])
        normalized["results"][0][field] = first_observation[field]
        _rebind(root, second, "normalized_ground_truth", normalized)
        if mutation == "same-observation":
            visible = _load(root / second["ground_truth"])
            visible["results"][0][field] = first_observation[field]
            geometry = _load(root / second["coordinates"])
            geometry["pages"][0]["rows"][0][field] = first_observation[field]
            _rebind(root, second, "ground_truth", visible)
            geometry["ground_truth_sha256"] = second["sha256"][second["ground_truth"]]
            _rebind(root, second, "coordinates", geometry)
    elif mutation == "absent-reason":
        normalized = _load(root / first["normalized_ground_truth"])
        normalized["results"][0]["result"]["reason"] = "unknown"
        _rebind(root, first, "normalized_ground_truth", normalized)
    else:
        visible = _load(root / first["ground_truth"])
        field = "unit" if mutation == "absent-unit" else "reference_range"
        visible["results"][0][field] = "mg/dL" if mutation == "absent-unit" else "100–120"
        _rebind(root, first, "ground_truth", visible)
        geometry = _load(root / first["coordinates"])
        geometry["ground_truth_sha256"] = first["sha256"][first["ground_truth"]]
        _rebind(root, first, "coordinates", geometry)
    _write_records(root, records)
    receipt = _receipt(root, capsys, 1)
    assert receipt["checks"]["artifact_integrity"]["status"] == "fail"
    assert (first if mutation.startswith("absent-") else second)["report_id"] in receipt["error"]


@pytest.mark.parametrize("index, original, replacement, diagnostic", (
    (0, "No realizado", "No admitido", "value cell"),
    (0, "No realizado", None, "value cell"),
    (1, "Fecha: 03/01/2030", "Fecha: 02/01/2030", "collection date"),
    (1, "ID: RPT_000000", "ID: RPT_000001", "patient ID"),
    (1, "Segunda toma: resultado final", None, "issue notice"),
))
def test_absent_repeat_pdf_checks_actual_literal_and_header(repeated_dataset, tmp_path, capsys,
                                                            index, original, replacement, diagnostic):
    root = tmp_path / "run"
    shutil.copytree(repeated_dataset, root)
    records = _records(root)
    record = records[index]
    path = root / record["pdf"]
    changed = tmp_path / "modified.pdf"
    with closing(pdfium.PdfDocument(path)) as doc, closing(doc[0]) as page:
        with closing(page.get_textpage()) as text:
            matches = []
            for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT]):
                obj.textpage = text
                if obj.extract().strip() == original:
                    matches.append(obj)
            (obj,) = matches
            if replacement is None:
                assert pdfium.raw.FPDFTextObj_SetTextRenderMode(obj.raw, 3)
            else:
                encoded = create_string_buffer(replacement.encode("utf-16-le") + b"\0\0")
                assert pdfium.raw.FPDFText_SetText(obj, cast(encoded, pdfium.raw.FPDF_WIDESTRING))
        page.gen_content()
        doc.save(changed)
    data = changed.read_bytes()
    path.write_bytes(data)
    record["sha256"][record["pdf"]] = sha256(data).hexdigest()
    _write_records(root, records)
    receipt = _receipt(root, capsys, 1)
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "fail"
    assert record["report_id"] in receipt["error"] and diagnostic in receipt["error"]
