"""Paint measured pages and encode the existing PDF geometry sidecars."""

from pathlib import Path
from typing import Any

from .report_composer import ReportContent
from .report_layout import PageLayout, RenderSpec, RowLayout, measure_report, paginate


def _paint_first_page(canvas, spec):
    header = spec.header
    canvas.setFont(spec.bold_font, spec.header_size)
    canvas.setFillColorRGB(*spec.primary)
    canvas.drawString(spec.left, spec.top, header.lab_name)
    canvas.setFont(spec.font, max(spec.body_size - 1, 6))
    canvas.setFillColorRGB(*spec.text_color)
    canvas.drawString(spec.left, header.address_baseline, header.lab_address)
    canvas.setStrokeColorRGB(*spec.primary)
    canvas.setLineWidth(1)
    canvas.line(spec.left, header.upper_rule, spec.right, header.upper_rule)
    canvas.setFont(spec.font, spec.body_size)
    for x, y, text in header.patient_fields:
        canvas.drawString(x, y, text)
    canvas.line(spec.left, header.lower_rule, spec.right, header.lower_rule)


def _paint_table_header(canvas, spec, page):
    canvas.setFillColorRGB(*spec.primary)
    for column in spec.columns:
        canvas.setFont(spec.bold_font, column.header_size)
        for index, line in enumerate(column.header_lines):
            canvas.drawString(column.left + 2, page.table_header_baseline - index * spec.row_height, line)
    canvas.setStrokeColorRGB(*spec.primary)
    canvas.line(spec.left, page.table_rule, spec.right, page.table_rule)


def _paint_result(canvas, spec: RenderSpec, placement: RowLayout):
    row = placement.measured
    section = placement.section
    if section is not None:
        canvas.setFont(spec.bold_font, spec.section_size)
        canvas.setFillColorRGB(*spec.primary)
        for index, line in enumerate(section.lines):
            canvas.drawString(spec.left + 2, section.baseline - index * spec.section_leading, line)
    if spec.stacked:
        left, top, right, bottom = placement.bbox
        canvas.setStrokeColorRGB(0.75, 0.75, 0.75)
        canvas.setLineWidth(0.5)
        canvas.setFillColorRGB(*spec.alt_row_color)
        canvas.rect(left, spec.paper[1] - bottom, right - left, bottom - top,
                    stroke=1, fill=int(placement.shaded))
    elif placement.shaded:
        canvas.setFillColorRGB(*spec.alt_row_color)
        canvas.rect(
            spec.left, placement.baseline - (row.line_count - 0.7) * spec.row_height,
            spec.right - spec.left, row.line_count * spec.row_height, fill=1, stroke=0,
        )
    canvas.setFont(spec.font, spec.body_size)
    for index, (column, lines) in enumerate(zip(spec.columns, row.cells)):
        color = (0.8, 0.0, 0.0) if column.field == "flag" and row.flagged else spec.text_color
        canvas.setFillColorRGB(*color)
        if column.align == "right":
            draw, x = canvas.drawRightString, column.left + column.width - 2
        elif column.align == "center":
            draw, x = canvas.drawCentredString, column.left + column.width / 2
        else:
            draw, x = canvas.drawString, column.left + 2
        baseline = placement.baseline
        if spec.stacked and index >= 3:
            baseline -= row.first_band_lines * spec.row_height
        for index, line in enumerate(lines):
            draw(x, baseline - index * spec.row_height, line)


def render_pdf(spec: RenderSpec, pages: tuple[PageLayout, ...], destination: Path) -> None:
    """Paint premeasured content without wrapping or deciding page breaks."""
    from reportlab.pdfgen.canvas import Canvas

    canvas = Canvas(str(destination), pagesize=spec.paper, invariant=1)
    for page in pages:
        if page.number == 1:
            _paint_first_page(canvas, spec)
        else:
            canvas.showPage()
        if page.table_header_baseline is not None:
            _paint_table_header(canvas, spec, page)
        for row in page.rows:
            _paint_result(canvas, spec, row)
        canvas.setFont(spec.font, 7)
        canvas.setFillColorRGB(0.5, 0.5, 0.5)
        canvas.drawString(spec.left, spec.bottom - 15, f"{spec.page_label} {page.number}")
        canvas.drawRightString(spec.right, spec.bottom - 15, spec.page_notice)
    canvas.save()


def render_simple_pdf(
    report: ReportContent,
    template_config: dict[str, Any],
    output_path: Path,
    *,
    coordinate_pages: list[dict[str, Any]] | None = None,
    heading_pages: list[dict[str, Any]] | None = None,
    profile=None,
    template_family="sectioned-table",
) -> int:
    """Measure, paginate and paint the current report with optional geometry."""
    spec = measure_report(report, template_config, profile=profile, template_family=template_family)
    pages = paginate(spec)
    render_pdf(spec, pages, output_path)
    for page in pages:
        if coordinate_pages is not None:
            coordinate_pages.append({
                "page": page.number, "width": spec.paper[0], "height": spec.paper[1],
                "rows": [
                    {
                        "result_index": row.measured.result_index, "loinc": row.measured.loinc,
                        "bbox": list(row.bbox),
                        "cells": _cell_boxes(spec, row),
                    } for row in page.rows
                ],
            })
        if heading_pages is not None:
            heading_pages.append({
                "first_result": page.first_result,
                "headings": [
                    [row.measured.result_index, list(row.section.box)]
                    for row in page.rows if row.section is not None
                ],
            })
    return len(pages)


def _cell_boxes(spec, row):
    top, bottom = row.bbox[1], row.bbox[3]
    split = top + row.measured.first_band_lines * spec.row_height if spec.stacked else bottom
    if len(row.measured.cells) <= 3:
        split = bottom
    return {
        col.field: [col.left, top if not spec.stacked or index < 3 else split,
                    col.left + col.width, split if not spec.stacked or index < 3 else bottom]
        for index, col in enumerate(spec.columns[:len(row.measured.cells)])
    }
