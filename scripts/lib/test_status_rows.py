"""Day 17 Task 5: the status-aware Tesseract adapter proposes printed status-only rows, as read.

Each `Page` is a frozen excerpt of the pinned Tesseract 5.5.2 TSV (`spa+eng`, `--oem 1 --psm 6`, the
`tesseract-native-v1` settings) of one fictional generated page. The pages are coherent reports (seed 42), captured
`clean-v2` at 144 DPI. Each line of a block is one OCR line, and each word is `left top right bottom text` in native
pixels. The expected status rows come from each report's ground truth: every absent result printed in the current-result
column, and nothing printed in the previous-result column.
"""

from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from scripts.lib import fresh_ocr_evaluation as fresh
from scripts.lib.tesseract_evaluation import TesseractAdapter


ROOT = Path(__file__).resolve().parents[2]
STATUS_ID = "tesseract-native-status-v1"
NOT_PERFORMED = "not-performed"
_DIGEST = "a" * 64
_TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
_EXISTING_SOURCES = {"run_ocr_evaluation.py", "extract_ocr_rows.py", "lib/fresh_ocr_evaluation.py", "lib/ocr_rows.py",
                     "audit_evaluation_artifacts.py", "lib/dataset_output.py", "lib/tesseract_evaluation.py"}


def _glossary_lexicon():
    """Every printed absence literal of every coherent profile, with its HL7 data-absent-reason code."""
    profiles = json.loads((ROOT / "scripts/lib/resources/coherent_report_glossary.json").read_bytes())["profiles"]
    entries = {(literal, code) for profile in profiles.values() for code, literal in profile["absent_literals"].items()}
    return [{"literal": literal, "code": code} for literal, code in sorted(entries)]


LEXICON = _glossary_lexicon()


class Page:
    def __init__(self, source, width, height, block):
        self.source, self.width, self.height = source, width, height
        self.words = [(text, [int(left), int(top), int(right), int(bottom)])
                      for line in block.strip().splitlines() for word in line.split(" | ")
                      for left, top, right, bottom, text in [word.split(" ", 4)]]

    @property
    def frame(self):
        return {"schema_version": 3, "report_id": self.source, "view_id": "clean-v2", "page": 1,
                "image_sha256": _DIGEST, "image_size": [self.width, self.height]}

    def tsv(self, words=None):
        rows = [_TSV_HEADER, f"1\t1\t0\t0\t0\t0\t0\t0\t{self.width}\t{self.height}\t-1\t\n"]
        for number, (text, (left, top, right, bottom)) in enumerate(self.words if words is None else words, 1):
            rows.append(f"5\t1\t1\t1\t1\t{number}\t{left}\t{top}\t{right - left}\t{bottom - top}\t96\t{text}\n")
        return "".join(rows).encode("utf-8")

    def edited(self, **texts):
        """Replace the text of the words whose `left_top` is given, keeping each OCR box."""
        words = [(texts.pop(f"at_{box[0]}_{box[1]}", text), box) for text, box in self.words]
        assert not texts, texts
        return words

    def without(self, keep):
        return [(text, box) for text, box in self.words if keep(box)]


# coherent-routine-v1, en-US, sectioned-table, RPT_000004. The header band is garbled by OCR, so no heading is found.
EN_SECTIONED = Page("routine-en-US-RPT_000004", 1224, 1584, """
116 295 155 328 e | 253 295 380 328 Os | 421 295 424 328 $ | 426 295 537 328 $CD—HResut | 619 295 680 328 6iúmit | 748 295 952 328 Referenceinterval_ | 990 295 1071 328 Flag
125 330 214 349 Complete | 222 331 274 345 blood | 281 331 335 345 count
124 361 165 374 WBC | 583 361 617 374 7.77 | 628 361 688 374 10*3/uL
125 389 161 402 RBC | 504 389 531 402 Not | 537 389 617 406 performed
125 414 219 439 Hemoglobin | 585 418 617 431 11.0 | 626 418 661 435 g/dL
125 447 164 460 MCV | 583 447 617 460 81.0 | 626 447 641 460 fL
125 472 211 497 Hematocrit | 504 476 531 489 Not | 537 476 617 493 performed
125 505 163 518 MCH | 504 505 531 518 Not | 537 505 617 522 performed
125 533 177 546 MCHC | 504 533 531 546 Not | 537 533 617 550 performed
125 562 167 575 RDW | 584 562 617 575 144 | 627 562 641 575 %
125 591 184 604 Platelet | 190 591 233 604 count | 588 591 615 604 291 | 628 591 688 604 10*3/uL
""")

# coherent-routine-v1, es-MX, sectioned-table, RPT_000004. A "Resultado" heading is read; one test name wraps.
MX_SECTIONED = Page("routine-es-MX-RPT_000004", 1224, 1584, """
116 295 202 328 Estudio | 215 295 347 328 ____ | 410 295 562 328 Resultado | 605 295 716 328 Unidad | 748 295 955 328 Intervalodereferencia | 979 295 1128 328 Alerta
125 330 215 345 Biometría | 223 330 308 345 hemática
125 357 209 384 Leucocitos | 583 361 617 374 3.14 | 628 361 688 374 10*3/uL
121 385 203 412 Eritrocitos | 518 389 539 402 No | 546 389 617 402 realizado
125 414 229 439 Hemoglobina | 585 418 617 431 13.5 | 626 418 661 435 g/dL
124 447 194 460 Volumen | 200 447 293 464 corpuscular | 299 447 347 460 medio | 353 447 404 464 (VCM) | 583 447 617 460 85.7 | 626 447 641 460 fL
125 472 220 499 Hematocrito | 518 476 539 489 No | 546 476 617 489 realizado
125 505 229 522 Hemoglobina | 236 505 328 522 corpuscular | 334 505 381 518 media | 388 505 440 522 (HCM) | 518 505 539 518 No | 546 505 617 518 realizado
125 533 239 546 Concentración | 246 533 293 546 media | 299 533 318 546 de | 325 533 426 550 hemoglobina | 518 533 539 546 No | 546 533 617 546 realizado
125 562 217 579 corpuscular | 223 562 288 579 (CMHC)
124 591 175 604 Ancho | 180 591 199 604 de | 205 591 295 604 distribución | 301 591 389 604 eritrocitaria | 396 591 444 608 (ADE) | 584 591 617 604 13.4 | 627 591 641 604 %
""")

# coherent-routine-v1, es-ES, stacked-panel, RPT_000004. This layout prints no column headings.
ES_STACKED = Page("stacked-es-ES-RPT_000004", 1191, 1684, """
125 298 239 316 Hemograma
125 324 209 351 Leucocitos | 878 328 911 343 5,04 | 922 328 982 341 10*3/uL
125 353 200 380 Hematies | 812 357 834 370 No | 840 357 912 370 realizado
125 381 229 406 Hemoglobina | 879 385 911 400 15,4 | 920 385 955 402 g/dL
124 414 194 427 Volumen | 200 414 293 431 corpuscular | 299 414 347 427 medio | 353 414 404 431 (VCM) | 878 414 911 429 83,9 | 920 414 935 427 fL
125 439 220 466 Hematocrito | 812 443 834 456 No | 840 443 911 456 realizado
125 472 229 489 Hemoglobina | 236 472 328 489 corpuscular | 334 472 381 485 media | 388 472 440 489 (HCM) | 812 472 834 485 No | 840 472 912 485 realizado
125 501 239 514 Concentración | 245 501 264 514 de | 271 501 372 518 hemoglobina | 379 501 471 518 corpuscular | 477 501 525 514 media | 531 501 596 518 (CHCM) | 812 501 834 514 No | 840 501 911 514 realizado
124 529 193 546 Amplitud | 199 529 218 542 de | 224 529 314 542 distribución | 320 529 408 542 eritrocitaria | 415 529 463 546 (ADE) | 879 529 911 544 11,8 | 921 529 935 542 %
""")

# coherent-previous-v1, en-US, cumulative-table, RPT_000005: glucose 78 now, "Not performed" at the previous visit.
EN_PREVIOUS = Page("prev-en-US-RPT_000005", 1224, 1584, """
124 299 161 312 Test | 396 295 450 322 Result | 517 299 591 312 Previous | 597 299 692 317 (01/02/2030) | 718 299 751 312 Unit | 828 299 913 312 Reference | 920 299 982 312 interval | 1039 299 1073 317 Flag
125 763 176 777 Basic | 184 763 275 777 metabolic | 283 763 333 781 panel
125 793 189 806 Glucose | 488 793 507 806 78 | 594 793 621 806 Not | 627 793 707 810 performed | 717 793 766 810 mg/dL
125 821 161 834 BUN | 489 821 504 834 11 | 690 821 708 834 10 | 717 821 766 838 mg/dL
125 846 205 871 Creatinine | 474 850 507 863 1.25 | 675 850 708 863 1.08 | 717 850 766 867 mg/dL
479 879 507 892 139 | 680 879 708 892 140 | 717 879 775 892 mmol/L
""")

# coherent-previous-v1, es-ES, cumulative-table, RPT_000005: glucosa 105 now, "No realizado" at the previous visit.
ES_PREVIOUS = Page("prev-es-ES-RPT_000005", 1191, 1684, """
116 295 246 328 Prueba | 358 295 479 328 Resultado | 495 295 686 328 Anterior(02/01/2030) | 696 295 763 328 Unidad | 787 295 875 328 Intervalo | 883 295 900 328 de | 908 295 999 328 referencia | 1007 295 1095 328 Alerta
125 877 231 896 Bioquimica | 239 877 299 892 basica
125 904 189 929 Glucosa | 466 908 494 921 105 | 589 908 610 921 No | 617 908 688 921 realizado | 698 908 746 925 mg/dL
125 937 202 954 Nitrégeno | 208 937 256 950 ureico | 262 937 311 954 (BUN) | 476 937 494 950 12 | 670 937 688 950 10 | 698 937 746 954 mg/dL
125 962 205 987 Creatinina | 461 966 494 981 1,12 | 656 966 688 981 1,03 | 698 966 746 983 mg/dL
""")

# coherent-previous-v1, en-US, cumulative-table, RPT_000004: "Not performed" wraps in the narrow current column.
EN_WRAPPED = Page("prev-en-US-RPT_000004", 1224, 1584, """
124 299 161 312 Test | 396 295 450 322 Result | 517 299 591 312 Previous | 597 299 692 317 (01/02/2030) | 718 299 751 312 Unit | 828 299 913 312 Reference | 920 299 982 312 interval | 1039 299 1073 317 Flag
125 330 214 349 Complete | 222 331 274 345 blood | 281 331 335 345 count
124 361 165 374 WBC | 472 361 507 374 4.87 | 674 361 708 374 5.60 | 718 361 778 374 10*3/uL
125 389 161 402 RBC | 480 385 507 411 Not | 673 389 708 402 4.32 | 718 389 778 402 10*6/uL
426 418 506 435 performed
125 443 219 468 Hemoglobin | 474 447 507 460 11.0 | 675 447 708 460 11.4 | 717 447 751 464 g/dL
125 476 164 489 MCV | 473 476 504 489 82.1 | 674 476 705 489 83.1 | 716 476 731 489 fL
125 501 211 528 Hematocrit | 480 501 507 528 Not | 674 505 708 518 35.9 | 717 505 731 518 %
426 533 506 550 performed
125 562 163 575 MCH | 480 558 507 583 Not | 673 562 708 575 26.4 | 717 565 735 579 pg
426 591 506 608 performed
125 620 177 633 MCHC | 481 616 507 642 Not | 674 620 708 633 31.8 | 717 620 751 637 g/dL
426 649 506 666 performed
125 677 167 690 RDW | 474 677 507 690 14.5 | 675 677 708 690 14.3 | 717 677 731 690 %
""")

PAGES = (EN_SECTIONED, MX_SECTIONED, ES_STACKED, EN_PREVIOUS, ES_PREVIOUS, EN_WRAPPED)


def _outside_previous_column(box):
    """Hand-built from EN_WRAPPED: drop the previous-result heading and column (x 510-712) and keep the rest."""
    return not (510 <= box[0] and box[2] <= 712)


def project(page, words=None, lexicon=LEXICON):
    return fresh.parse_tsv_page(page.frame, page.tsv(words), status_lexicon=lexicon)


def status_rows(record):
    return [(item["fields"]["test_name"], item["fields"]["value"], item["status"])
            for item in record["predictions"] if "status" in item]


def numeric_part(record):
    items = [item for item in record["predictions"] if "status" not in item]
    names = {item["prediction_id"] for item in items}
    return items, [decision for decision in record["decisions"] if decision["candidate_ids"][0] in names]


def _box_at(words, point):
    (box,) = {tuple(box) for _, box in words if [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] == point}
    return box


def _same_line(a, b):
    """The frozen projection's own line test, restated for boxes."""
    return abs((a[1] + a[3]) - (b[1] + b[3])) / 2 <= 0.65 * max(a[3] - a[1], b[3] - b[1])


def _rows(*names, value="No realizado"):
    return [(name, value, NOT_PERFORMED) for name in names]


@pytest.mark.parametrize(("page", "expected"), [
    (EN_SECTIONED, _rows("RBC", "Hematocrit", "MCH", "MCHC", value="Not performed")),
    # A wrapped test name keeps its first printed line, as the numeric projection does.
    (MX_SECTIONED, _rows("Eritrocitos", "Hematocrito", "Hemoglobina corpuscular media (HCM)",
                         "Concentración media de hemoglobina")),
    (ES_STACKED, _rows("Hematies", "Hematocrito", "Hemoglobina corpuscular media (HCM)",
                       "Concentración de hemoglobina corpuscular media (CHCM)")),
], ids=lambda value: value.source if isinstance(value, Page) else None)
def test_status_only_rows_are_proposed(page, expected):
    baseline = project(page, lexicon=None)  # the numeric projection drops every status-only row
    assert not any(item["fields"]["value"].casefold().startswith("no") for item in baseline["predictions"])
    record = project(page)
    assert status_rows(record) == expected
    decisions = {decision["selected_id"]: decision for decision in record["decisions"] if "selected_id" in decision}
    for item in record["predictions"]:
        if "status" not in item:
            continue
        decision = decisions[item["prediction_id"]]
        assert decision == {"status": "accepted", "candidate_ids": [item["prediction_id"]], "image_sha256": _DIGEST,
                            "reason": "status_literal", "selected_id": item["prediction_id"]}
        assert set(item) == {"prediction_id", "fields", "anchors", "status"}
        assert set(item["fields"]) == set(item["anchors"]) == {"test_name", "value"}  # no unit is printed
        # Each anchor is the centre of a word read on that line: the first test-name word and the first status word.
        label, value = _box_at(page.words, item["anchors"]["test_name"]), _box_at(page.words, item["anchors"]["value"])
        assert label[0] < 220 and value[0] > 500 and abs((label[1] + label[3]) - (value[1] + value[3])) <= 10
        assert item["fields"]["value"].startswith(next(text for text, box in page.words if tuple(box) == value))


def test_wrapped_and_misread_literals_are_proposed_as_read():
    words = EN_WRAPPED.without(_outside_previous_column)
    record = project(EN_WRAPPED, words)
    # Every status cell wraps: "Not" on the test's line and "performed" below it, in the same column.
    assert status_rows(record) == [(name, "Not performed", NOT_PERFORMED) for name in ("RBC", "Hematocrit", "MCH", "MCHC")]
    units = [item["fields"].get("unit") for item in record["predictions"] if "status" in item]
    assert units == ["10*6/uL", "%", "pg", "g/dL"]  # printed beside the status, as the ground truth has it
    rbc = next(item for item in record["predictions"] if item.get("status"))
    assert rbc["anchors"]["value"] == [493.5, 398.0]  # the first status word, on the test's own line
    # Hand-built: the test name wraps too, so its second line precedes the status's second line.
    both = [*words, ("(total)", [125, 418, 180, 435])]
    assert status_rows(project(EN_WRAPPED, both))[0] == ("RBC", "Not performed", NOT_PERFORMED)

    edits = {(480, 501): "N0t",                           # Hematocrit: one misread letter on the first line
             (426, 591): "perforrned",                    # MCH: "m" read as "rn" on the wrapped line (distance 2)
             (481, 616): "Nat", (426, 649): "perfarmad"}  # MCHC: three misread letters, beyond the tolerance
    misread = [(edits.get((box[0], box[1]), text), box) for text, box in words]
    assert status_rows(project(EN_WRAPPED, misread)) == [
        ("RBC", "Not performed", NOT_PERFORMED), ("Hematocrit", "N0t performed", NOT_PERFORMED),
        ("MCH", "Not perforrned", NOT_PERFORMED)]

    # One-line literals: case, accents, a misread letter and a lost space are tolerated, and kept as read.
    stacked = ES_STACKED.edited(at_840_357="REALIZADO", at_840_443="realizádo", at_840_472="rea1izado")
    assert [value for _, value, _ in status_rows(project(ES_STACKED, stacked))] == [
        "No REALIZADO", "No realizádo", "No rea1izado", "No realizado"]
    joined = [(text, box) for text, box in EN_SECTIONED.words if box[:2] != [537, 389]]
    joined = [("Notperformed", [504, 389, 617, 406]) if box[:2] == [504, 389] else (text, box) for text, box in joined]
    assert status_rows(project(EN_SECTIONED, joined))[0] == ("RBC", "Notperformed", NOT_PERFORMED)


def test_status_cell_ends_before_an_adjoining_unit():
    # Hand-built: a unit printed 9 px after the status, closer than a column gap, as numeric rows print theirs.
    words = [*EN_SECTIONED.words, ("10*6/uL", [626, 389, 686, 402])]
    (rbc, *_) = [item for item in project(EN_SECTIONED, words)["predictions"] if "status" in item]
    assert rbc["fields"] == {"test_name": "RBC", "value": "Not performed", "unit": "10*6/uL"}
    assert rbc["anchors"]["unit"] == [656.0, 395.5]


def test_status_needs_a_result_column_and_an_unambiguous_literal():
    from scripts.lib.status_rows import fold, status_candidates

    heading = [("Test", [100, 100, 140, 113]), ("Result", [400, 100, 450, 113]), ("Unit", [600, 100, 640, 113])]
    row = [("Alpha", [100, 130, 150, 143]), ("No", [400, 130, 420, 143]), ("hacho", [426, 130, 470, 143])]

    def proposed(words, *codes):
        lexicon = [{"literal": "No hecho", "code": codes[0]}, {"literal": "No hacha", "code": codes[1]}]
        return [(item["fields"]["value"], item["status"])
                for item in status_candidates(words, [], lexicon, width=800, height=600)]

    assert proposed(heading + row, "a", "a") == [("No hacho", "a")]
    assert proposed(heading + row, "a", "b") == []  # one edit from two literals with different codes
    assert proposed(row, "a", "a") == []  # neither a heading nor a numeric column locates the result column
    assert proposed(heading + [("1.", [100, 130, 112, 143]), *row[1:]], "a", "a") == []  # no test name is read
    assert fold(" Error  de\tCÁLCULO ") == "error de calculo" == fold("Error de cálculo")


_SPECKS = ("|", "—", "-", ".", "*", "'", "x")


def _status_wbc(words):
    """Hand-built from EN_SECTIONED: WBC prints "Not performed" in its result cell, as RBC does."""
    words = [(text, box) for text, box in words if box[:2] not in ([583, 361], [628, 361])]
    return [*words, ("Not", [504, 361, 531, 374]), ("performed", [537, 361, 617, 378])]


@pytest.mark.parametrize("speck", _SPECKS)
@pytest.mark.parametrize("case", ("speck-on-panel-title", "speck-replaces-a-status", "alpha-beta", "alpha-beta-en"))
def test_a_status_is_never_joined_to_the_next_rows_status(case, speck):
    # One OCR speck in the result column of a line, directly above another row's printed status: every status
    # belongs to its own row's test name, and an unreadable cell yields no status.
    sectioned = ("RBC", "Hematocrit", "MCH", "MCHC")
    if case == "speck-on-panel-title":  # the "Complete blood count" title line, above WBC
        words = [*_status_wbc(EN_SECTIONED.words), (speck, [600, 333, 606, 346])]
        expected = _rows("WBC", *sectioned, value="Not performed")
    elif case == "speck-replaces-a-status":  # Hematocrit's status is unreadable, MCH's follows on the next line
        words = [(text, box) for text, box in EN_SECTIONED.words if box[:2] not in ([504, 476], [537, 476])]
        words.append((speck, [600, 476, 606, 489]))
        expected = _rows("RBC", "MCH", "MCHC", value="Not performed")
    else:
        heading = [("Test", [124, 299, 161, 312]), ("Result", [396, 295, 450, 322]), ("Unit", [718, 299, 751, 312])]
        literal = ("No", "realizado") if case == "alpha-beta" else ("Not", "available")
        words = [*heading, ("Alpha", [125, 389, 175, 402]), (speck, [430, 389, 440, 402]),
                 ("Beta", [125, 418, 165, 431]), (literal[0], [400, 418, 422, 431]), (literal[1], [428, 418, 500, 431])]
        expected = [("Beta", " ".join(literal), NOT_PERFORMED if case == "alpha-beta" else "unsupported")]
    assert status_rows(project(EN_SECTIONED, words)) == expected


@pytest.mark.parametrize("speck", _SPECKS)
def test_a_speck_is_never_completed_by_the_next_rows_partial_status(speck):
    # Hand-built: Beta's "No" is lost, so "realizado" alone is 3 edits from its literal and Beta gets nothing; a
    # one-character speck in Alpha's cell must not complete it ("x realizado" is 2 edits from "no realizado").
    heading = [("Test", [124, 299, 161, 312]), ("Result", [396, 295, 450, 322]), ("Unit", [718, 299, 751, 312])]
    words = [*heading, ("Alpha", [125, 389, 175, 402]), (speck, [430, 389, 440, 402]),
             ("Beta", [125, 418, 165, 431]), ("realizado", [428, 418, 500, 431])]
    assert status_rows(project(EN_SECTIONED, words)) == []


def test_a_next_rows_complete_status_is_never_wrapped_into_the_row_above():
    from scripts.lib.status_rows import status_candidates

    # Hand-built, with a lexicon where one literal ends another: Alpha's cell reads "No" and Beta's cell, on the next
    # line, reads its own complete status "Pendiente". Joined they would read "No Pendiente", a different literal.
    heading = [("Test", [100, 100, 140, 113]), ("Result", [400, 100, 450, 113]), ("Unit", [600, 100, 640, 113])]
    words = [*heading, ("Alpha", [100, 130, 150, 143]), ("No", [400, 130, 422, 143]),
             ("Beta", [100, 158, 140, 171]), ("Pendiente", [400, 158, 475, 171])]
    lexicon = [{"literal": "Pendiente", "code": "pending"}, {"literal": "No pendiente", "code": "not-pending"}]
    found = status_candidates(words, [], lexicon, width=800, height=600)
    assert [(item["fields"]["test_name"], item["fields"]["value"], item["status"]) for item in found] == [
        ("Beta", "Pendiente", "pending")]


def test_each_ocr_word_belongs_to_one_status_at_most():
    from scripts.lib.status_rows import status_candidates

    # Hand-built, with a lexicon where one literal's last word starts another: "realizado" may wrap from Alpha's
    # line or start Beta's cell, but it is claimed once, by the first row that completes a literal with it.
    heading = [("Test", [100, 100, 140, 113]), ("Result", [400, 100, 450, 113]), ("Unit", [600, 100, 640, 113])]
    words = [*heading, ("Alpha", [100, 130, 150, 143]), ("No", [400, 130, 422, 143]),
             ("Beta", [100, 158, 140, 171]), ("realizado", [400, 158, 470, 171]),
             ("Gamma", [100, 186, 150, 199]), ("hoy", [400, 186, 430, 199])]
    lexicon = [{"literal": "No realizado", "code": "a"}, {"literal": "realizado hoy", "code": "b"}]
    found = status_candidates(words, [], lexicon, width=800, height=600)
    assert [(item["fields"]["test_name"], item["fields"]["value"], item["status"]) for item in found] == [
        ("Alpha", "No realizado", "a")]


def test_the_wrap_is_the_next_lines_first_result_column_cell():
    from scripts.lib.status_rows import status_candidates

    # Hand-built: a speck sits high in the result column, right of the wrapped "realizado", so it is the topmost
    # word of that line; the wrapped text is still the line's first result-column cell.
    heading = [("Test", [100, 100, 140, 113]), ("Result", [400, 100, 450, 113]), ("Unit", [600, 100, 640, 113])]
    words = [*heading, ("Alpha", [100, 130, 150, 143]), ("No", [400, 130, 422, 143]),
             ("realizado", [400, 158, 470, 172]), ("'", [520, 155, 524, 163])]
    found = status_candidates(words, [], LEXICON, width=800, height=600)
    assert [(item["fields"]["test_name"], item["fields"]["value"]) for item in found] == [("Alpha", "No realizado")]


def test_a_continuation_comes_only_from_the_next_text_line():
    # Hand-built, dense rows (22 px apart, text 13 px high): Alpha's cell holds only "No", the next line holds only a
    # wrapped test name, and "realizado" two lines below is Gamma's. Nothing is joined across a line.
    heading = [("Test", [124, 299, 161, 312]), ("Result", [396, 295, 450, 322]), ("Unit", [718, 299, 751, 312])]
    words = [*heading, ("Alpha", [125, 389, 175, 402]), ("No", [400, 389, 422, 402]),
             ("(serum)", [125, 411, 180, 424]),
             ("Gamma", [125, 433, 180, 446]), ("realizado", [400, 433, 470, 446])]
    assert status_rows(project(EN_SECTIONED, words)) == []
    words[-3] = ("realizado", [400, 411, 470, 424])  # the same fragment on the very next line is a wrap
    assert status_rows(project(EN_SECTIONED, words)) == [("Alpha", "No realizado", NOT_PERFORMED)]


def test_a_wrapped_line_with_a_numeric_proposal_is_not_joined():
    from scripts.lib.status_rows import status_candidates

    heading = [("Test", [100, 100, 140, 113]), ("Result", [400, 100, 450, 113]), ("Unit", [600, 100, 640, 113])]
    first = [("Alpha", [100, 130, 150, 143]), ("No", [430, 130, 452, 143])]
    second = [("Beta", [100, 158, 140, 171]), ("realizado", [400, 158, 470, 171])]
    lexicon = [{"literal": "No realizado", "code": NOT_PERFORMED}]

    def proposed(*proposals):
        return [item["fields"]["value"] for item in
                status_candidates(heading + first + second, list(proposals), lexicon, width=800, height=600)]

    assert proposed() == ["No realizado"]
    # The numeric projection's proposal (as predict_page points it) puts the second line in another row.
    assert proposed({"test_point": [120.0, 164.5], "value_point": [435.0, 164.5]}) == []


@pytest.mark.parametrize("page", (EN_PREVIOUS, ES_PREVIOUS), ids=lambda page: page.source)
@pytest.mark.parametrize("variant", ("as-read", "headerless", "previous-heading-lost", "blank-current",
                                     "headerless-blank-current", "previous-heading-lost-blank-current",
                                     "headerless-two-blank-current", "current-column-blank"))
def test_previous_column_status_is_never_proposed(page, variant):
    words = page.words
    # Hand-built degradations of the real excerpt: the heading line, or only the previous-result heading, is lost
    # (as in a degraded capture), and current values are not printed beside the previous ones.
    if "headerless" in variant:
        words = [(text, box) for text, box in words if box[1] > 330]
    if "previous-heading-lost" in variant:
        words = [(text, box) for text, box in words if box[1] > 330 or not 495 <= box[0] < 696]
    if "blank" in variant:  # the glucose row's current value; with "two", the next row's as well
        blank = ("78", "105", "11", "12") if "two" in variant else ("78", "105")
        words = [(text, box) for text, box in words if text not in blank]
    if variant == "current-column-blank":  # previous values are then the first numbers after each test name
        words = [(text, box) for text, box in words if box[1] < 330 or not (455 <= box[0] and box[2] <= 510)]
    plain = project(page, words, lexicon=None)
    # The numeric projection proposes nothing on the glucose line, so only the column rule can stop a proposal.
    glucose = next(box for text, box in words if text.startswith("Gluc"))
    assert not any(glucose[1] <= point[1] <= glucose[3]
                   for item in plain["predictions"] for point in item["anchors"].values())
    record = project(page, words)
    assert status_rows(record) == []
    assert record == plain


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.source)
def test_numeric_rows_are_not_duplicated(page):
    plain, record = project(page, lexicon=None), project(page)
    items, decisions = numeric_part(record)
    assert (items, decisions) == (plain["predictions"], plain["decisions"])
    assert record["predictions"][:len(items)] == items  # status candidates only follow the numeric ones
    numeric_lines = [_box_at(page.words, item["anchors"][field]) for item in items for field in ("test_name", "value")]
    status_lines = [_box_at(page.words, item["anchors"]["test_name"])
                    for item in record["predictions"] if "status" in item]
    assert len(set(status_lines)) == len(status_lines)
    for label in status_lines:
        assert not any(_same_line(label, box) for box in numeric_lines)
    if page is EN_WRAPPED:
        # The frozen projection takes this cumulative table's previous-result column as its result column, so it
        # already proposes a (mislocated) number on every status line; nothing more may be proposed there.
        assert status_rows(record) == []
        assert {item["fields"]["value"] for item in items} >= {"4.32", "35.9", "26.4", "31.8"}


_E3B_DEMO_FRAME = {"schema_version": 3, "report_id": "RPT_000000", "view_id": "public-demo", "page": 1,
                   "image_sha256": "fd81b1f272cec424ab9ee52b1de9913378a47f7250618858d2172cbb11fcd678",
                   "image_size": [1191, 1684]}
# SHA-256 of predictions.jsonl saved by the E3b fresh run `tesseract-demo` (adapter tesseract-native-v1), whose raw
# TSV is byte-identical to examples/image-to-row/report.tsv.
_E3B_DEMO_PREDICTIONS = "f6bb093394002d4ebc40f1ff082a8f4e2c4ccae997651115e584dfc7128448d8"
_E3B_ENV = "MEDEXTRACT_E3B_EVIDENCE"


class Replayed:
    """Stand in for the pinned engine: return saved native output and record nothing else."""

    provenance = {"adapter_id": "tesseract-native-v1", "engine": "saved native TSV"}

    def __init__(self, raw):
        self.raw = raw

    def recognize(self, data):
        assert isinstance(data, bytes) and data
        return self.raw

    def verify_assets(self):
        return None


def _pinned_config():
    return {"adapter_id": "tesseract-native-v1", "executable": "tesseract", "executable_sha256": "b" * 64,
            "version": "5.5.2", "tessdata_dir": "tessdata", "traineddata_sha256": {"spa": "c" * 64, "eng": "d" * 64},
            "timeout_seconds": 20}


@pytest.fixture
def replay_engine(monkeypatch):
    calls = []

    def install(raw):
        def from_config(cls, config, directory):
            calls.append(config)
            return Replayed(raw)

        monkeypatch.setattr(TesseractAdapter, "from_config", classmethod(from_config))
        return calls

    return install


def _fresh_inputs(tmp_path, config, frame):
    image = tmp_path / "inputs" / "page.jpg"
    image.parent.mkdir()
    image.write_bytes((ROOT / "examples/report.jpg").read_bytes())
    manifest, adapter = tmp_path / "inputs" / "manifest.jsonl", tmp_path / "adapter.json"
    manifest.write_bytes(fresh._json_bytes({**frame, "image_sha256": sha256(image.read_bytes()).hexdigest(),
                                            "image_path": "page.jpg"}))
    adapter.write_bytes(fresh._json_bytes(config))
    return manifest, adapter


def _saved_runs(root):
    frame_keys = ("schema_version", "report_id", "view_id", "page", "image_sha256", "image_size")
    for run in sorted(path for path in root.iterdir() if (path / "raw").is_dir()):
        kind = json.loads((run / "run_receipt.json").read_bytes())["adapter_id"]
        for ordinal, line in enumerate((run / "predictions.jsonl").read_bytes().splitlines(keepends=True), 1):
            record = json.loads(line)
            if record["engine_status"] == "completed":
                yield kind, {key: record[key] for key in frame_keys}, run / "raw" / f"{ordinal:06d}", line


@pytest.mark.parametrize("source", ("repository-demo", "saved-e3b-runs"))
def test_existing_adapter_outputs_unchanged(tmp_path, replay_engine, source):
    if source == "repository-demo":
        raw = (ROOT / "examples/image-to-row/report.tsv").read_bytes()
        projected = fresh._json_bytes(fresh.parse_tsv_page(_E3B_DEMO_FRAME, raw))
        assert sha256(projected).hexdigest() == _E3B_DEMO_PREDICTIONS
        # The dispatcher hands the existing ID's configuration over unchanged, and the run publishes the same bytes.
        calls = replay_engine(raw)
        config = {**_pinned_config(), "retain_raw": True}
        manifest, adapter = _fresh_inputs(tmp_path, config, _E3B_DEMO_FRAME)
        receipt = fresh.run_fresh(manifest, adapter, tmp_path / "out")
        assert calls == [_pinned_config()]
        assert sha256((tmp_path / "out/predictions.jsonl").read_bytes()).hexdigest() == _E3B_DEMO_PREDICTIONS
        assert receipt["adapter_id"] == "tesseract-native-v1" and "status_rows" not in receipt
        assert set(receipt["source_sha256"]) == _EXISTING_SOURCES
        return
    evidence = os.environ.get(_E3B_ENV)
    if not evidence or not Path(evidence).is_dir():
        pytest.skip(f"Set {_E3B_ENV} to the E3b evidence folder to re-project its saved raw outputs")
    from scripts.lib.paddle_line_assembly import assemble_paddle_words

    counts = {}
    for kind, frame, raw, line in _saved_runs(Path(evidence)):
        if kind == "tesseract-native-v1":
            record = fresh.parse_tsv_page(frame, raw.with_suffix(".tsv").read_bytes())
        else:
            native = json.loads(raw.with_suffix(".json").read_bytes())
            if kind == fresh._PADDLE_ASSEMBLED:
                tokens, _ = assemble_paddle_words(native)
            else:  # the native Paddle words, exactly as the adapter flattens them
                tokens = [(text, box) for texts, boxes in zip(native["text_word"], native["text_word_boxes"])
                          for text, box in zip(texts, boxes) if text.strip()]
            record = fresh.project_words(frame, tokens)
        assert fresh._json_bytes(record) == line, (kind, frame)
        counts[kind] = counts.get(kind, 0) + 1
    assert counts.get("tesseract-native-v1") and counts.get(fresh._PADDLE_NATIVE)


def test_status_adapter_receipt_names_its_lexicon_and_sources(tmp_path, replay_engine):
    calls = replay_engine(ES_STACKED.tsv())
    config = {**_pinned_config(), "adapter_id": STATUS_ID, "status_lexicon": LEXICON, "retain_raw": True}
    manifest, adapter = _fresh_inputs(tmp_path, config, ES_STACKED.frame)
    receipt = fresh.run_fresh(manifest, adapter, tmp_path / "out")

    assert calls == [_pinned_config()]  # the lexicon is stripped and the pinned engine ID is used
    assert receipt["adapter_id"] == STATUS_ID
    assert receipt["adapter"] == Replayed.provenance
    status_source = ROOT / "scripts/lib/status_rows.py"
    assert receipt["source_sha256"] == {**{name: receipt["source_sha256"][name] for name in _EXISTING_SOURCES},
                                        "lib/status_rows.py": sha256(status_source.read_bytes()).hexdigest()}
    assert receipt["status_rows"] == {
        "revision": "status-rows-v1", "lexicon": LEXICON,
        "lexicon_sha256": sha256(fresh._json_bytes(LEXICON)).hexdigest(),
        "pages": [{"ordinal": 1, "status_candidates": 4}]}
    assert receipt["input_sha256"]["adapter_config"] == sha256(adapter.read_bytes()).hexdigest()
    published = (tmp_path / "out/predictions.jsonl").read_bytes()
    assert receipt["output_sha256"]["predictions.jsonl"] == sha256(published).hexdigest()
    record = json.loads(published)
    assert status_rows(record) == _rows("Hematies", "Hematocrito", "Hemoglobina corpuscular media (HCM)",
                                        "Concentración de hemoglobina corpuscular media (CHCM)")
    assert (tmp_path / "out/raw/000001.tsv").read_bytes() == ES_STACKED.tsv()


@pytest.mark.parametrize("change", (
    "missing", "empty", "not-a-list", "extra-key", "missing-code", "blank-literal", "non-string-code",
    "conflicting-codes", "lexicon-under-existing-id",
))
def test_status_adapter_configuration_is_checked_before_the_engine_runs(tmp_path, replay_engine, change):
    config = {**_pinned_config(), "adapter_id": STATUS_ID, "status_lexicon": [dict(entry) for entry in LEXICON]}
    lexicon = config["status_lexicon"]
    if change == "missing":
        del config["status_lexicon"]
    elif change == "empty":
        lexicon.clear()
    elif change == "not-a-list":
        config["status_lexicon"] = {"No realizado": NOT_PERFORMED}
    elif change == "extra-key":
        lexicon[0]["profile"] = "es-ES"
    elif change == "missing-code":
        del lexicon[0]["code"]
    elif change == "blank-literal":
        lexicon[0]["literal"] = "  "
    elif change == "non-string-code":
        lexicon[0]["code"] = 1
    elif change == "conflicting-codes":
        lexicon.append({"literal": "no  REALIZADO", "code": "unknown"})
    else:
        config["adapter_id"] = "tesseract-native-v1"
    calls = [] if change == "lexicon-under-existing-id" else replay_engine(ES_STACKED.tsv())
    manifest, adapter = _fresh_inputs(tmp_path, config, ES_STACKED.frame)
    message = "exact pinned" if change == "lexicon-under-existing-id" else "status_lexicon"
    with pytest.raises(ValueError, match=message):
        fresh.run_fresh(manifest, adapter, tmp_path / "out")
    assert calls == [] and not (tmp_path / "out").exists()
