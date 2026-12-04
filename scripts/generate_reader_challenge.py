#!/usr/bin/env python3
"""Build original fictional reader challenge PDFs, paired captures and a separate key."""

import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pypdfium2 as pdfium
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from scripts.lib.capture_recipes import RasterPage, capture_page, derive_capture_seed, get_capture_recipe
from scripts.lib.dataset_output import staged_output
from scripts.lib.report_geometry import build_projection


SCHEMA = "reader-challenge-v1"
SEED = 34827
DPI = 180
RECIPES = (("clean-v2", None), ("photocopy-v1", None), ("camera-v2", 1))
PAPER = (744, 595)
FONT = "Helvetica"


@dataclass(frozen=True)
class Quantity:
    literal: str
    amount: str
    unit: str | None


@dataclass(frozen=True)
class Row:
    id: str
    name: str
    current: Quantity | None = None
    prior: tuple[Quantity | None, Quantity | None] = (None, None)
    reference: str = ""
    alternate: Quantity | None = None
    status: str | None = None
    review: str | None = None
    method: tuple[str, str] | None = None
    bold: bool = False
    flag: str | None = None
    outside_reference: bool | None = None
    adjacent_number: str | None = None
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class Page:
    rows: tuple[Row, ...]
    specimen: str | None
    heading: bool = True
    continuation: bool = False


@dataclass(frozen=True)
class Report:
    id: str
    partition: str
    title: str
    dates: tuple[str, str, str]
    date_literals: tuple[str, str, str]
    columns: tuple[int, ...]
    pages: tuple[Page, ...]


def q(literal, amount, unit=None):
    return Quantity(literal, amount, unit)


def development_report():
    return Report(
        "cedro", "development", "Cuaderno del Cedro", ("2034-03-07", "2034-02-06", "2034-01-11"),
        ("07/03/2034", "06/02/2034", "11/01/2034"), (36, 173, 229, 282, 388, 492, 596, 707),
        (
            Page((
                Row("neutrophil-relative", "Neutrófilos", q("54,4", "54.4", "%"),
                    reference="40 - 70", features=("same-name-distinct",)),
                Row("neutrophil-absolute", "Neutrófilos", q("3,18", "3.18", "x10^3/µL"),
                    reference="1,8 - 7,7", features=("same-name-distinct", "cbc-unit")),
                Row("wbc-grouped", "Leucocitos", q("18 650", "18650", "/µL"),
                    reference="4 000 - 11 000", features=("grouped-number",)),
                Row("wbc-adjacent", "Leucocitos", q("18", "18", "/µL"),
                    reference="4 000 - 11 000", adjacent_number="650", features=("adjacent-number",)),
            ), "Sangre total"),
            Page((
                Row("creatinine-history", "Creatinina", q("0,83", "0.83", "mg/dL"),
                    (q("75", "75", "µmol/L"), q("0,83", "0.83", "mg/dL")), "0,60 - 1,20",
                    features=("changed-history-unit", "same-current-prior-literal", "repeated-heading")),
                Row("glucose-dual", "Glucosa", q("94", "94", "mg/dL"),
                    (q("91", "91"), q("88", "88")), "70 - 105", alternate=q("0,94", "0.94", "g/L"),
                    features=("alternate-representation", "repeated-heading")),
                Row("iron-method", "Hierro", q("126", "126", "µg/dL"),
                    (q("119", "119"), q("113", "113")), "45 - 150",
                    method=("1", "Método fotométrico validado el 03/04/2034."),
                    features=("dated-method-note", "repeated-heading")),
                Row("zinc-unmarked", "Zinc", q("126", "126", "µg/dL"),
                    (q("115", "115"), q("108", "108")), "60 - 140",
                    features=("unmarked-method-neighbor", "repeated-heading")),
                Row("potassium-blank", "Potasio", None, (q("4,10", "4.10", "mmol/L"), q("4,26", "4.26")),
                    review="blank_current", features=("blank-current-with-prior", "repeated-heading")),
                Row("albumin-pending", "Albúmina", None, (q("3,87", "3.87", "g/dL"), q("3,95", "3.95")),
                    status="Pendiente", review="typed_status",
                    features=("status-with-prior", "repeated-heading")),
            ), "Suero"),
            Page((
                Row("alt-bold-only", "ALT", q("19", "19", "U/L"), (q("18", "18"), q("20", "20")),
                    "10 - 30", bold=True, outside_reference=False,
                    features=("bold-only", "headingless-continuation")),
                Row("ast-computed-only", "AST", q("19", "19", "U/L"), (q("17", "17"), q("23", "23")),
                    "5 - 16", outside_reference=True, features=("computed-only", "headingless-continuation")),
                Row("ggt-explicit", "GGT", q("19", "19", "U/L"), (q("16", "16"), q("22", "22")),
                    "5 - 16", flag="H", outside_reference=True,
                    features=("printed-flag", "headingless-continuation")),
            ), "Suero", heading=False, continuation=True),
            Page((
                Row("alt-unmarked-page", "ALT", q("19", "19", "U/L"), (q("18", "18"), q("20", "20")),
                    "10 - 30", review="unconfirmed_table", features=("unmarked-continuation-control",)),
                Row("ast-unmarked-page", "AST", q("19", "19", "U/L"), (q("17", "17"), q("23", "23")),
                    "5 - 16", review="unconfirmed_table", features=("unmarked-continuation-control",)),
            ), "Suero", heading=False),
            Page((
                Row("sodium-ambiguous", "Sodio", q("139", "139"), (q("136", "136", "mmol/L"), q("138", "138")),
                    review="missing_current_unit", features=("specimen-ambiguous", "missing-current-unit")),
                Row("chloride-control", "Cloruro", q("101", "101", "mmol/L"),
                    (q("102", "102"), q("103", "103")), "96 - 107",
                    review="ambiguous_specimen", features=("specimen-ambiguous", "repeated-heading")),
            ), "Suero / Orina"),
        ),
    )


def holdout_report():
    return Report(
        "almez", "holdout", "Registro del Almez", ("2036-06-08", "2036-04-03", "2036-05-04"),
        ("08/06/2036", "03/04/2036", "04/05/2036"), (48, 185, 252, 299, 398, 496, 601, 714),
        (
            Page((
                Row("lymphocyte-absolute", "Linfocitos", q("2,74", "2.74", "x10^3/µL"),
                    features=("same-name-distinct", "cbc-unit")),
                Row("lymphocyte-relative", "Linfocitos", q("33,1", "33.1", "%"),
                    features=("same-name-distinct",)),
                Row("platelets-adjacent", "Plaquetas", q("214", "214", "/µL"), adjacent_number="080",
                    features=("adjacent-number",)),
                Row("platelets-grouped", "Plaquetas", q("214 080", "214080", "/µL"),
                    features=("grouped-number",)),
            ), "Sangre total"),
            Page((
                Row("calcium-dual", "Calcio", q("9,6", "9.6", "mg/dL"), (q("9,3", "9.3"), q("9,8", "9.8")),
                    "8,0 - 10,5", alternate=q("0,096", "0.096", "g/L"),
                    features=("alternate-representation", "repeated-heading")),
                Row("magnesium-history", "Magnesio", q("2,03", "2.03", "mg/dL"),
                    (q("2,03", "2.03", "mg/dL"), q("0,85", "0.85", "mmol/L")), "1,5 - 2,7",
                    features=("changed-history-unit", "same-current-prior-literal", "repeated-heading")),
                Row("phosphorus-unmarked", "Fósforo", q("3,27", "3.27", "mg/dL"),
                    (q("3,08", "3.08"), q("3,11", "3.11")), "2,5 - 4,5",
                    features=("unmarked-method-neighbor", "repeated-heading")),
                Row("magnesium-method", "Magnesio", q("2,11", "2.11", "mg/dL"),
                    (q("1,99", "1.99"), q("2,02", "2.02")), "1,5 - 2,7",
                    method=("b", "Método colorimétrico revisado el 05/07/2036."),
                    features=("dated-method-note", "repeated-heading")),
                Row("bilirubin-pending", "Bilirrubina total", None,
                    (q("0,51", "0.51", "mg/dL"), q("0,63", "0.63")), status="No realizado",
                    review="typed_status", features=("status-with-prior", "repeated-heading")),
                Row("urea-blank", "Urea", None, (q("31", "31", "mg/dL"), q("34", "34")),
                    review="blank_current", features=("blank-current-with-prior", "repeated-heading")),
            ), "Suero"),
            Page((
                Row("lipase-explicit", "Lipasa", q("47", "47", "U/L"), (q("43", "43"), q("45", "45")),
                    "12 - 40", flag="H", outside_reference=True,
                    features=("printed-flag", "headingless-continuation")),
                Row("alt-computed-only", "ALT", q("47", "47", "U/L"), (q("39", "39"), q("45", "45")),
                    "10 - 45", outside_reference=True, features=("computed-only", "headingless-continuation")),
                Row("ast-bold-only", "AST", q("47", "47", "U/L"), (q("48", "48"), q("46", "46")),
                    "20 - 50", bold=True, outside_reference=False,
                    features=("bold-only", "headingless-continuation")),
            ), "Suero", heading=False, continuation=True),
            Page((
                Row("lipase-unmarked-page", "Lipasa", q("47", "47", "U/L"), (q("43", "43"), q("45", "45")),
                    "12 - 40", review="unconfirmed_table", features=("unmarked-continuation-control",)),
                Row("alt-unmarked-page", "ALT", q("47", "47", "U/L"), (q("39", "39"), q("45", "45")),
                    "10 - 45", review="unconfirmed_table", features=("unmarked-continuation-control",)),
            ), "Suero", heading=False),
            Page((
                Row("calcium-control", "Calcio", q("8,9", "8.9", "mg/dL"), (q("9,1", "9.1"), q("9,3", "9.3")),
                    "8,0 - 10,5", review="ambiguous_specimen", features=("specimen-ambiguous", "repeated-heading")),
                Row("phosphorus-ambiguous", "Fósforo", q("3,8", "3.8"),
                    (q("4,0", "4.0", "mg/dL"), q("3,6", "3.6")), review="missing_current_unit",
                    features=("specimen-ambiguous", "missing-current-unit")),
            ), "Suero / Orina"),
        ),
    )


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def paint(canvas, text, x, y, *, font=FONT, size=11):
    if not text:
        return None
    canvas.setFont(font, size)
    canvas.drawString(x, PAPER[1] - y, text)
    return [x, y - size, x + stringWidth(text, font, size), y + 3]


def paint_row(canvas, row, report, number, ordinal, y):
    positions = report.columns
    cells = {}
    specimen = report.pages[number - 1].specimen
    identifier = f"{report.id}-{row.id}"

    def cell(role, literal, x, *, font=FONT, size=11):
        cells[role] = {"literal": literal, "box": paint(canvas, literal, x, y, font=font, size=size)}
        return cells[role]["box"]

    display = row.current
    name_box = cell("name", row.name, positions[0])
    if row.method:
        mark, _ = row.method
        cells["method_marker"] = {"literal": mark, "box": paint(canvas, mark, name_box[2] + 4, y - 4, size=9)}
    amount_box = cell("current_value", display.literal if display else row.status, positions[1],
                      font="Helvetica-Bold" if row.bold else FONT)
    if row.adjacent_number:
        other = positions[1] + 28
        for left, right in ((positions[1] - 4, other - 4), (other - 4, positions[2] - 3)):
            canvas.setStrokeColorRGB(0.65, 0.65, 0.65)
            canvas.setLineWidth(0.5)
            canvas.rect(left, PAPER[1] - (y + 4), right - left, 16, stroke=1, fill=0)
        cell("adjacent_number", row.adjacent_number, other)
    cell("current_unit", display.unit if display else None, positions[2])
    if row.flag:
        cell("explicit_flag", row.flag, amount_box[2] + 9)
    cell("reference", row.reference, positions[3])
    editions = [{
        "observation_id": identifier, "representation": "current", "date": report.dates[0],
        "amount": display.amount if display else None, "unit": display.unit if display else None,
        "value_cell": "current_value", "unit_cell": "current_unit",
    }]
    for index, measure in enumerate(row.prior, 1):
        role = f"prior_{index}"
        cell(f"{role}_value", measure.literal if measure else None, positions[3 + index])
        if measure and measure.unit:
            unit_x = cells[f"{role}_value"]["box"][2] + 5
            cell(f"{role}_unit", measure.unit, unit_x)
        if measure:
            editions.append({
                "observation_id": f"{identifier}-{report.dates[index]}", "representation": "prior",
                "date": report.dates[index], "amount": measure.amount, "unit": measure.unit,
                "value_cell": f"{role}_value", "unit_cell": f"{role}_unit" if measure.unit else None,
                "date_heading": f"column_{index + 4}",
            })
    if row.alternate:
        alternate_box = cell("alternate_value", row.alternate.literal, positions[6])
        cell("alternate_unit", row.alternate.unit, alternate_box[2] + 5)
        editions.append({
            "observation_id": identifier, "representation": "alternate", "date": report.dates[0],
            "amount": row.alternate.amount, "unit": row.alternate.unit,
            "value_cell": "alternate_value", "unit_cell": "alternate_unit",
        })
    # Empty current bands keep the missing role physically distinguishable.
    for role, index in (("current_value", 1), ("current_unit", 2)):
        if cells[role]["box"] is None:
            cells[role]["box"] = [positions[index] - 1, y - 11, positions[index + 1] - 5, y + 3]
    return {
        "id": identifier, "report_id": report.id, "partition": report.partition, "page": number, "row": ordinal,
        "name": row.name, "specimen": specimen, "cells": cells, "editions": editions, "review": row.review,
        "status": row.status, "explicit_flag": row.flag, "bold": row.bold,
        "outside_reference": row.outside_reference, "features": row.features,
    }


def render(report, path):
    canvas = Canvas(str(path), pagesize=PAPER, invariant=True, pageCompression=True)
    canvas.setTitle(f"{report.title} | documento sintético")
    row_keys = []
    page_keys = []
    for number, page in enumerate(report.pages, 1):
        left = report.columns[0]
        if number == 1:
            paint(canvas, report.title, left, 42, font="Helvetica-Bold", size=16)
        current_header = "Fecha de toma: " + report.date_literals[0] if number == 1 else None
        headers = {"current_date": {
            "literal": current_header, "box": paint(canvas, current_header, left, 67, size=10),
            "date": report.dates[0],
        }}
        if page.continuation:
            headers["continuation"] = {"literal": "Continuación del informe",
                                       "box": paint(canvas, "Continuación del informe", left, 49, size=14)}
        if page.specimen:
            cue = f"Muestra: {page.specimen}"
            headers["specimen"] = {"literal": cue, "box": paint(canvas, cue, left, 91, size=11)}
        if page.heading:
            titles = ("Prueba", "Resultado", "Unidades", "Valores de referencia",
                      *(f"Anterior ({date})" for date in report.date_literals[1:]), "Resultado alternativo")
            visible_columns = set(range(1, 5))
            if any(row.prior != (None, None) for row in page.rows):
                visible_columns.update((5, 6))
            if any(row.alternate is not None for row in page.rows):
                visible_columns.add(7)
            for index, (title, x) in enumerate(zip(titles, report.columns), 1):
                if index in visible_columns:
                    headers[f"column_{index}"] = {
                        "literal": title, "box": paint(canvas, title, x, 127, font="Helvetica-Bold", size=9),
                    }
            for index, date in enumerate(report.dates[1:], 5):
                if index in visible_columns:
                    headers[f"column_{index}"]["date"] = date
            canvas.setStrokeColorRGB(0.35, 0.35, 0.35)
            canvas.setLineWidth(0.6)
            canvas.line(left, PAPER[1] - 134, report.columns[-1], PAPER[1] - 134)
        for ordinal, row in enumerate(page.rows, 1):
            box = paint_row(canvas, row, report, number, ordinal, 158 + (ordinal - 1) * 24)
            if row.method:
                mark, note = row.method
                literal = f"Nota {mark}: {note}"
                box["cells"]["method_note"] = {"literal": literal, "box": []}
            row_keys.append(box)
        for order, box in enumerate(item for item in row_keys if item["page"] == number and
                                    "method_note" in item["cells"]):
            note = box["cells"]["method_note"]
            note["box"] = paint(canvas, note["literal"], left, 338 + 20 * order, size=10)
        paint(canvas, f"DOCUMENTO SINTÉTICO SIN USO CLÍNICO   |   Página {number} de {len(report.pages)}",
              left, 557, size=9)
        page_keys.append({"report_id": report.id, "partition": report.partition, "page": number,
                          "size_points": PAPER, "heading": page.heading, "continuation": page.continuation,
                          "headers": headers})
        canvas.showPage()
    canvas.save()
    return row_keys, page_keys


def get_tasks(report, pdf_path, stage, destination):
    data = pdf_path.read_bytes()
    pdf_hash = digest(data)
    tasks = [{"id": f"{report.id}-pdf", "report_id": report.id, "partition": report.partition,
              "locale": "es-ES", "condition": "pdf", "pages": len(report.pages),
              "path": str(destination / pdf_path.relative_to(stage)), "sha256": pdf_hash}]
    views = []
    with closing(pdfium.PdfDocument(data)) as doc:
        for index in range(len(doc)):
            number = index + 1
            with closing(doc[index]) as page, closing(page.render(scale=DPI / 72)) as bitmap:
                with bitmap.to_pil().convert("RGB") as image:
                    pixels = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
                raster = RasterPage(pixels, pdf_hash, number, DPI, page.get_size())
            for recipe_id, tier in RECIPES:
                recipe = get_capture_recipe(recipe_id)
                identifier = f"{report.id}-p{number}-{recipe_id}"
                seed = derive_capture_seed(SEED, report.id, number, identifier, recipe.revision)
                result = capture_page(raster, recipe, seed, camera_tier=tier)
                path = Path("images") / f"{identifier}.jpg"
                (stage / path).write_bytes(result.image_bytes)
                tasks.append({"id": identifier, "report_id": report.id, "partition": report.partition,
                              "locale": "es-ES", "condition": recipe_id, "page": number, "pages": 1,
                              "path": str(destination / path), "sha256": result.sha256})
                stages = tuple((item["matrix"], item["canvas"]) for item in result.geometry_stages)
                projection = build_projection(raster.pdf_size, (raster.width, raster.height), stages)
                if tuple(stages[-1][1] if stages else (raster.width, raster.height)) != (result.width, result.height):
                    raise ValueError(f"Geometry canvas mismatch for {identifier}")
                if projection.forward((PAPER[0] / 2, PAPER[1] / 2)) is None:
                    raise ValueError(f"Central landmark clipped for {identifier}")
                views.append({"task_id": identifier, "report_id": report.id, "page": number,
                              "source_pdf_sha256": pdf_hash, "source_raster_sha256": result.source_raster_sha256,
                              "image_sha256": result.sha256, "dpi": DPI, "page_size": raster.pdf_size,
                              "clean_size": [raster.width, raster.height], "image_size": [result.width, result.height],
                              "recipe": recipe_id, "revision": recipe.revision, "tier": result.resolved_tier,
                              "seed": result.seed_hex, "geometry_stages": result.geometry_stages})
    return tasks, views


def generate(output, *, pdf_only=False):
    output = output.resolve()
    rows, pages, tasks, views = [], [], [], []
    with staged_output(output) as stage:
        (stage / "pdf").mkdir()
        (stage / "images").mkdir()
        for report in (development_report(), holdout_report()):
            path = stage / "pdf" / f"{report.id}.pdf"
            report_rows, report_pages = render(report, path)
            rows.extend(report_rows)
            pages.extend(report_pages)
            if pdf_only:
                tasks.append({"id": f"{report.id}-pdf", "report_id": report.id, "partition": report.partition,
                              "locale": "es-ES", "condition": "pdf", "pages": len(report.pages),
                              "path": str(output / path.relative_to(stage)), "sha256": digest(path.read_bytes())})
            else:
                report_tasks, report_views = get_tasks(report, path, stage, output)
                tasks.extend(report_tasks)
                views.extend(report_views)
        members = {"tasks.jsonl": tasks, "views.jsonl": views, "key-rows.jsonl": rows, "key-pages.jsonl": pages}
        for filename, records in members.items():
            write_jsonl(stage / filename, records)
        receipt = {"schema": SCHEMA, "source_coordinate_space": "pdf-points-top-left",
                   "view_coordinate_space": "image-pixel-edges", "locale": "es-ES", "decimal_mark": ",",
                   "date_order": "day-month-year", "members": {key: {"count": len(value),
                   "sha256": digest((stage / key).read_bytes())} for key, value in members.items()}}
        (stage / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pdf-only", action="store_true", help="Skip the three paired capture recipes")
    args = parser.parse_args()
    generate(args.output, pdf_only=args.pdf_only)


if __name__ == "__main__":
    main()
