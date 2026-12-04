"""Read back the authored fixtures and test cell-aware score controls."""

from contextlib import closing
import ctypes
import gzip
import json

import pypdfium2 as pdfium
import pytest

from scripts.generate_reader_challenge import generate
from scripts.lib.report_geometry import build_projection
from scripts.score_reader_challenge import anchored, edition, folded, number, original_members, score, units


@pytest.fixture(scope="module")
def challenge(tmp_path_factory):
    path = tmp_path_factory.mktemp("reader-challenge") / "fixtures"
    generate(path)
    return path


def test_independent_pdf_text_and_typography_reader(challenge):
    members, _ = original_members(challenge)
    read = 0
    fonts = set()
    for path in (challenge / "pdf").glob("*.pdf"):
        with closing(pdfium.PdfDocument(path)) as document:
            assert len(document) == 5
            for index in range(len(document)):
                with closing(document[index]) as page, closing(page.get_textpage()) as text:
                    height = page.get_height()
                    notice = "DOCUMENTO SINTÉTICO SIN USO CLÍNICO"
                    assert notice in text.get_text_bounded()
                    rows = [item for item in members["key-rows.jsonl"]
                            if item["report_id"] == path.stem and item["page"] == index + 1]
                    headings = [item for item in members["key-pages.jsonl"]
                                if item["report_id"] == path.stem and item["page"] == index + 1]
                    source_cells = [cell for item in rows for cell in item["cells"].values()]
                    source_cells.extend(cell for item in headings for cell in item["headers"].values())
                    for cell in source_cells:
                        if cell["box"] is None:
                            continue
                        x0, y0, x1, y1 = cell["box"]
                        observed = text.get_text_bounded(left=x0 - 0.3, top=height - y0 + 0.3,
                                                         right=x1 + 0.3, bottom=height - y1 - 0.3)
                        assert folded(observed) == folded(cell["literal"])
                        read += 1
                    for row in (item for item in rows if item["outside_reference"] is not None):
                        x0, y0, x1, y1 = row["cells"]["current_value"]["box"]
                        observed = set()
                        for index in range(text.count_chars()):
                            left, bottom, right, top = text.get_charbox(index)
                            if not (x0 < (left + right) / 2 < x1 and height - y1 < (bottom + top) / 2 < height - y0):
                                continue
                            buffer = ctypes.create_string_buffer(256)
                            flags = ctypes.c_int()
                            if pdfium.raw.FPDFText_GetFontInfo(text.raw, index, buffer, len(buffer), ctypes.byref(flags)):
                                observed.add(buffer.value.decode())
                        assert observed == ({"Helvetica-Bold"} if row["bold"] else {"Helvetica"})
                        fonts.update(observed)
    assert read > 200
    assert fonts == {"Helvetica-Bold", "Helvetica"}


def test_paired_capture_rebuild_and_partition_isolation(challenge, tmp_path):
    rebuilt = tmp_path / "recreated"
    generate(rebuilt)
    first, first_receipt = original_members(challenge)
    second, second_receipt = original_members(rebuilt)
    first_tasks = first.pop("tasks.jsonl")
    second_tasks = second.pop("tasks.jsonl")
    assert [{k: v for k, v in task.items() if k != "path"} for task in first_tasks] == [
        {k: v for k, v in task.items() if k != "path"} for task in second_tasks]
    assert first == second
    assert len(first_tasks) == 32
    assert {view["recipe"] for view in first["views.jsonl"]} == {"clean-v2", "photocopy-v1", "camera-v2"}
    assert all(view["geometry_stages"] for view in first["views.jsonl"] if view["recipe"] == "camera-v2")
    assert all(not view["geometry_stages"] for view in first["views.jsonl"] if view["recipe"] != "camera-v2")
    assert {task["report_id"] for task in first_tasks if task["partition"] == "development"} == {"cedro"}
    assert {task["report_id"] for task in first_tasks if task["partition"] == "holdout"} == {"almez"}
    for report in ("cedro", "almez"):
        assert (challenge / "pdf" / f"{report}.pdf").read_bytes() == (rebuilt / "pdf" / f"{report}.pdf").read_bytes()
    for capture in (challenge / "images").glob("*.jpg"):
        assert capture.read_bytes() == (rebuilt / "images" / capture.name).read_bytes()
    assert first_receipt["schema"] == second_receipt["schema"]


def field(text, box, word_id):
    return {"text": text, "box": box, "word_ids": [word_id]}


def test_same_literal_in_prior_cell_is_a_wrong_current(challenge):
    members, _ = original_members(challenge)
    row = next(item for item in members["key-rows.jsonl"] if item["id"] == "cedro-creatinine-history")
    current, _, earlier = row["editions"]
    value = field("0,83", row["cells"][earlier["value_cell"]]["box"], "w1")
    unit = field("mg/dL", row["cells"][current["unit_cell"]]["box"], "w2")
    words = {"w1": value, "w2": unit}
    projection = build_projection((744, 595), (744, 595))
    assert edition(row, value, unit, current, words, projection) == {
        "amount_exact": True, "literal_exact": True, "value_position": False,
        "unit_exact": True, "unit_position": True, "joint": False,
    }
    value["box"] = row["cells"][current["value_cell"]]["box"]
    assert edition(row, value, unit, current, words, projection)["joint"]
    assert not anchored(value, row["cells"][current["value_cell"]]["box"], {"w2": unit}, projection)


def test_grouping_number_trap_and_no_context(challenge, tmp_path):
    members, _ = original_members(challenge)
    result = tmp_path / "predictions"
    result.mkdir()
    task = next(item for item in members["tasks.jsonl"] if item["id"] == "cedro-p3-clean-v2")
    view = next(item for item in members["views.jsonl"] if item["task_id"] == task["id"])
    path = result / f"{task['id']}.json.gz"
    page = {"number": 1, "width": view["image_size"][0], "height": view["image_size"][1],
            "status": "failed", "reason": "TABLE_HEADER_NOT_FOUND", "words": []}
    with gzip.open(path, "wt", encoding="utf-8") as file:
        json.dump({"task": task, "state": "observed", "input_sha256": task["sha256"],
                   "predictions": {"source_sha256": task["sha256"], "pages": [page], "rows": []}}, file)
    scores, items = score(challenge, tmp_path)
    assert scores["groups"]["development/clean-v2/headingless-continuation"]["safe_table_refusal"] == 3
    assert any(item["outcome"] == "input_unassessed" for item in items)
    assert number("18 650") == 18650
    assert number("18 65") is None

def test_unit_score_preserves_explicit_exponent_boundary():
    assert units("x10^3/µL") == units("×10³/μL") == units("x10*3/uL")
    assert units("x103/uL") != units("x10^3/µL")
    assert units("103/uL") != units("10^3/µL")
