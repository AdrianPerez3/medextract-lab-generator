"""Measure and paginate the current A4 report without a PDF canvas."""

from dataclasses import dataclass
from typing import Any

from .report_composer import ReportContent, ReportTest
from .template_engine import ROUTINE_ES_COLUMN_TITLES, printed_panel_name


def _bold_font(family: str) -> str:
    """Return the bold variant name for a ReportLab built-in font."""
    _BOLD_MAP = {
        "Helvetica": "Helvetica-Bold",
        "Times-Roman": "Times-Bold",
        "Courier": "Courier-Bold",
    }
    return _BOLD_MAP.get(family, f"{family}-Bold")


def _table_columns(template: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    from scripts.lib.template_engine import _cols_5

    return tuple(template.get("columns") or _cols_5())


def _printed_row(test: ReportTest, panel: str, column_count: int, template_text_revision: int) -> dict[str, Any]:
    """LOINC is the semantic target. All other fields transcribe visible cells."""
    def text(value: str) -> str:
        return " ".join(value.split())

    row = {"test_name": text(test.display_name), "value": text(test.value)}
    if test.previous_value is not None:  # Rows without an earlier value keep their original keys
        row["previous_value"] = text(test.previous_value)
    row.update({
        "unit": text(test.unit),
        "reference_range": text(test.ref_range) if column_count >= 4 else "",
        "flag": test.flag if column_count >= 5 else None,
        "loinc": test.loinc,
        "panel": printed_panel_name(panel, template_text_revision),
    })
    return row


def visible_ground_truth(report: ReportContent, template_config: dict[str, Any]) -> dict[str, Any]:
    """Follow the table's panel/row order and the selected layout's visible fields."""
    column_count = len(_table_columns(template_config))
    revision = template_config.get("template_text_revision", 1)
    sections = template_config.get("show_sections", True)
    return {"results": [
        _printed_row(test, panel if sections else "", column_count, revision)
        for panel, tests in report.panels for test in tests
    ]}


def _check_glyphs(value: str, font_name: str, field: str) -> None:
    if value.isascii() and (not value or value.isprintable()):
        return
    from reportlab.pdfbase import pdfmetrics

    font = pdfmetrics.getFont(font_name)
    # The renderer supports base fonts and their Symbol fallback. ReportLab
    # signals an unencodable character by substituting the ZapfDingbats square.
    for used_font, _ in pdfmetrics.unicode2T1(value, [font, *font.substitutionFonts]):
        if used_font.fontName == "ZapfDingbats":
            for character in value:
                if pdfmetrics.unicode2T1(character, [font, *font.substitutionFonts])[0][0] is used_font:
                    raise ValueError(f"{field}: Unsupported glyph U+{ord(character):04X}")
            raise ValueError(f"Unsupported glyph in {field}")


def _wrap_cell(value: str, width: float, font_name: str, size: float, *, field: str = "table cell") -> list[str]:
    if not value:
        return [""]
    from reportlab.lib.textsplit import wordSplit
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfbase import pdfmetrics

    _check_glyphs(value, font_name, field)
    # Canonical cells that already fit need no word-by-word measuring.
    if value == " ".join(value.split()) and pdfmetrics.stringWidth(value, font_name, size) < width:
        return [value]
    lines = []
    for line in simpleSplit(value, font_name, size, width):
        if pdfmetrics.stringWidth(line, font_name, size) <= width:
            lines.append(line)
        else:
            pieces = wordSplit(line, width, font_name, size)
            if all(pdfmetrics.stringWidth(part, font_name, size) <= width + 1e-6 for _, part in pieces):
                lines.extend(part for _, part in pieces)
                continue
            # ReportLab permits hanging punctuation at a line end. In a table
            # that can place a literal colon from the assay in the value cell.
            # Reflow only the overlong token for which its normal wrapping fails.
            start, used = 0, 0.0
            for index, char in enumerate(line):
                advance = pdfmetrics.stringWidth(char, font_name, size)
                if advance > width + 1e-6:
                    raise ValueError(f"Table cell too narrow for glyph {char!r}")
                if used + advance > width + 1e-6:
                    lines.append(line[start:index])
                    start, used = index, 0.0
                used += advance
            lines.append(line[start:])
    return lines or [""]


_FIELDS = ("test_name", "value", "unit", "reference_range", "flag", "method")
# Restates report_profiles.ALL_TEMPLATE_FAMILY_IDS. Unprofiled runs do not record report_profiles.py as a source.
_LAYOUT_FAMILIES = ("sectioned-table", "stacked-panel", "cumulative-table")
Box = tuple[float, float, float, float]
Color = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    field: str
    left: float
    width: float
    align: str
    header_size: float
    header_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MeasuredRow:
    result_index: int
    loinc: str
    cells: tuple[tuple[str, ...], ...]
    line_count: int
    flagged: bool
    starts_section: bool
    section_title: str
    section_lines: tuple[str, ...]
    first_band_lines: int


@dataclass(frozen=True, slots=True)
class ReportHeader:
    lab_name: str
    lab_address: str
    address_baseline: float
    upper_rule: float
    patient_fields: tuple[tuple[float, float, str], ...]
    lower_rule: float
    table_start: float


@dataclass(frozen=True, slots=True)
class RenderSpec:
    """Measured report presentation, independent of the PDF canvas."""

    paper: tuple[float, float]
    left: float
    right: float
    top: float
    bottom: float
    primary: Color
    text_color: Color
    alt_row_color: Color
    font: str
    bold_font: str
    header_size: float
    body_size: float
    row_height: float
    above_baseline: float
    section_size: float
    section_ascent: float
    section_leading: float
    striped: bool
    page_label: str
    page_notice: str
    header: ReportHeader
    columns: tuple[ColumnSpec, ...]
    rows: tuple[MeasuredRow, ...]
    stacked: bool


@dataclass(frozen=True, slots=True)
class SectionLayout:
    baseline: float
    box: Box
    lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RowLayout:
    measured: MeasuredRow
    baseline: float
    bbox: Box
    section: SectionLayout | None
    shaded: bool


@dataclass(frozen=True, slots=True)
class PageLayout:
    number: int
    first_result: int
    table_header_baseline: float | None
    table_rule: float | None
    rows: tuple[RowLayout, ...]


def _report_header(report, revision, left, usable_width, top, header_size, body_size, font, bold_font, profile):
    age_unit = ("año" if report.patient_age == 1 else "años") if revision == 2 else "anos"
    labels = {"patient": "Paciente", "age": "Edad", "sex": "Sexo", "date": "Fecha", "clinician": "Dr."}
    if profile is not None:
        labels = profile.header_labels
        age_unit = labels["age_one" if report.patient_age == 1 else "age_many"]
    address_baseline = top - (header_size + 2)
    upper_rule = address_baseline - (body_size + 4)
    y = upper_rule - 14
    detail_x = left + usable_width * 0.55
    fields = []
    for name, text, detail_name, detail in (
        ("patient name", f"{labels['patient']}: {report.patient_name}", "patient age",
         f"{labels['age']}: {report.patient_age} {age_unit}"),
        ("patient ID", f"ID: {report.patient_id}", "patient sex", f"{labels['sex']}: {report.patient_sex}"),
        ("collection date", f"{labels['date']}: {report.collection_date}",
         "doctor name", f"{labels['clinician']}: {report.doctor_name}"),
    ):
        _check_glyphs(text, font, f"{report.report_id} {name}")
        _check_glyphs(detail, font, f"{report.report_id} {detail_name}")
        fields.extend(((left, y, text), (detail_x, y, detail)))
        y -= body_size + 2
    # The legacy lower rule uses a different space after the final detail row.
    lower_rule = fields[-1][1] - (body_size + 10)
    _check_glyphs(report.lab_name, bold_font, f"{report.report_id} lab name")
    _check_glyphs(report.lab_address, font, f"{report.report_id} lab address")
    return ReportHeader(
        report.lab_name, report.lab_address, address_baseline, upper_rule, tuple(fields), lower_rule, lower_rule - 12,
    )


def _measure_columns(report, columns, revision, left, usable_width, bold_font, body_size, profile, stacked):
    from reportlab.pdfbase.pdfmetrics import stringWidth

    measured = []
    x = left
    if stacked and not 3 <= len(columns) <= 5:
        raise ValueError("Stacked panels require three to five result fields")
    widths = (0.58, 0.24, 0.18, 1.0 if len(columns) == 4 else 0.68, 0.32) if stacked else ()
    for index, col in enumerate(columns):
        # Named-column families say which field each column prints. Older templates map by position.
        if "field" in col:
            field = col["field"]
        elif index < len(_FIELDS):
            field = _FIELDS[index]
        else:
            break
        if stacked and index == 3:
            x = left
        width = (widths[index] if stacked else col["width_pct"]) * usable_width
        available = width - 4
        name = col.get("title")
        if name is None:
            name = col["name"]
            if profile is not None:
                name = profile.column_titles[index]
            elif revision == 2:
                name = ROUTINE_ES_COLUMN_TITLES.get(name, name)
                if col["name"] == "Flag" and stringWidth(name, bold_font, 6) > available + 1e-6:
                    name = "Al."
        _check_glyphs(name, bold_font, f"{report.report_id} column heading {name!r}")
        advance = stringWidth(name, bold_font, body_size)
        size = max(6, min(body_size, body_size * available / advance)) if advance else body_size
        lines = (name,) if stringWidth(name, bold_font, size) <= available + 1e-6 else tuple(
            _wrap_cell(name, available, bold_font, size)
        )
        measured.append(ColumnSpec(field, x, width, col.get("align", "left"), size, lines))
        x += width
    return tuple(measured)


def measure_report(report: ReportContent, template_config: dict[str, Any], *,
                   profile=None, template_family="sectioned-table") -> RenderSpec:
    """Resolve the existing report literals and measure columns, rows and sections."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase.pdfmetrics import getAscentDescent

    if template_family not in _LAYOUT_FAMILIES:
        raise ValueError(f"Unsupported template family: {template_family}")
    stacked = template_family == "stacked-panel"
    paper = A4 if profile is None else profile.paper_points
    width, height = paper
    margins = template_config.get("margins", {"top": 60, "bottom": 50, "left": 60, "right": 50})
    left, right = margins["left"], width - margins["right"]
    top, bottom = height - margins["top"], margins["bottom"]
    usable_width = right - left

    fonts = template_config.get("font_config", {})
    font = fonts.get("family", "Helvetica")
    bold_font = _bold_font(font)
    header_size, body_size = fonts.get("header_size", 14), fonts.get("body_size", 9)
    row_height = body_size * template_config.get("row_height_factor", 1.6)
    ascent, descent = getAscentDescent(font, body_size)
    above_baseline = (row_height + ascent + descent) / 2
    section_size = body_size + 1
    section_ascent, section_descent = getAscentDescent(bold_font, section_size)
    section_leading = max(row_height, section_ascent - section_descent)
    if profile is not None:
        # Tall rows grow down the page. Keep the first heading's box near its
        # painted baseline so it cannot reach back into the patient header.
        above_baseline = min(above_baseline, max(ascent, section_ascent) + 2)

    revision = template_config.get("template_text_revision", 1)
    header = _report_header(report, revision, left, usable_width, top, header_size, body_size, font, bold_font, profile)
    columns = _measure_columns(
        report, _table_columns(template_config), revision, left, usable_width, bold_font, body_size, profile, stacked,
    )
    rows = []
    for panel_name, tests in report.panels:
        panel = panel_name if template_config.get("show_sections", True) else ""
        title = printed_panel_name(panel, revision) if profile is None else panel
        section_lines = tuple(_wrap_cell(
            title, usable_width - 4, bold_font, section_size, field=f"{report.report_id} section heading",
        )) if title and tests else ()
        for panel_index, test in enumerate(tests):
            row = _printed_row(test, panel, len(columns), revision)
            occupied = (columns[:3] if stacked and not any(row.get(c.field) for c in columns[3:]) else columns)
            cells = tuple(tuple(_wrap_cell(
                row.get(column.field) or "", column.width - 4, font, body_size,
            )) for column in occupied)
            first_band = max(map(len, cells[:3] if stacked else cells))
            second_band = max(map(len, cells[3:]), default=0) if stacked else 0
            rows.append(MeasuredRow(
                len(rows), test.loinc, cells, first_band + second_band, bool(row["flag"]),
                panel_index == 0, title, section_lines, first_band,
            ))

    page_notice = "DOCUMENTO SINTÉTICO DE ENTRENAMIENTO" if profile is None else profile.page_notice
    if template_config.get("reference_policy") == "simulated":
        warning = "INTERVALOS Y ALERTAS SIMULADOS" if profile is None else profile.simulation_notice
        page_notice += f" · {warning}"
    page_label = ("Página" if revision == 2 else "Pagina") if profile is None else profile.page_label
    _check_glyphs(page_label, font, f"{report.report_id} page number")
    _check_glyphs(page_notice, font, f"{report.report_id} training notice")
    colors = template_config.get("color_scheme", {})
    return RenderSpec(
        paper, left, right, top, bottom,
        tuple(colors.get("primary", (0.2, 0.2, 0.2))), tuple(colors.get("text", (0.0, 0.0, 0.0))),
        tuple(colors.get("alt_row", (0.96, 0.96, 0.96))),
        font, bold_font, header_size, body_size, row_height, above_baseline,
        section_size, section_ascent, section_leading,
        template_config.get("table_style", "alternating") in ("alternating", "striped"),
        page_label, page_notice, header, columns, tuple(rows), stacked,
    )


def paginate(spec: RenderSpec) -> tuple[PageLayout, ...]:
    """Place measured rows with their section headings and repeated column headers."""
    pages = []
    rows = []
    first_result = 0
    y = spec.header.table_start
    table_header_baseline = table_rule = None
    stripe_index = 0
    max_header_lines = max(len(column.header_lines) for column in spec.columns)
    header_height = 0 if spec.stacked else max_header_lines * spec.row_height + 2
    height = spec.paper[1]
    last_column = spec.columns[2] if spec.stacked else spec.columns[-1]
    row_right = last_column.left + last_column.width
    for row in spec.rows:
        row_height = row.line_count * spec.row_height
        section_height = len(row.section_lines) * spec.section_leading
        heading = section_height if row.starts_section else 0
        if y - (row_height + heading + (header_height if table_header_baseline is None else 0)) < spec.bottom:
            pages.append(PageLayout(
                len(pages) + 1, first_result, table_header_baseline, table_rule, tuple(rows),
            ))
            first_result = row.result_index
            rows = []
            y = spec.top
            table_header_baseline = table_rule = None
            heading = section_height
        if y - (row_height + heading + (header_height if table_header_baseline is None else 0)) < spec.bottom:
            if heading:
                raise ValueError(
                    f"Section heading and result row exceed the printable page for {row.section_title[:80]!r}"
                )
            raise ValueError("Table row exceeds the printable height of one page")
        if table_header_baseline is None and not spec.stacked:
            table_header_baseline = y
            table_rule = y - ((max_header_lines - 1) * spec.row_height + 2)
            y = table_rule - spec.row_height
        section = None
        if heading:
            above_section = max(spec.section_ascent, spec.above_baseline)
            section_baseline = y
            if rows and above_section > spec.above_baseline:
                # The heading's taller bold ascent must fit below the preceding row's exact bottom edge.
                section_baseline -= above_section - spec.above_baseline
                above_section = spec.above_baseline
            section = SectionLayout(section_baseline, (
                spec.left, height - (y + above_section), spec.right,
                height - ((y - heading) + spec.above_baseline),
            ), row.section_lines)
            y -= heading
            stripe_index = 0
        top = height - (y + spec.above_baseline)
        # The bottom is the expression the next row's top evaluates (y drops by row_height), so adjacent rows meet at
        # one exact edge in every layout. top + row_height can differ from that top by one float ULP; below it on the
        # page, the row scorer, which compares cell interiors exactly, sees overlapping cells.
        bottom = height - ((y - row_height) + spec.above_baseline)
        rows.append(RowLayout(
            row, y, (spec.left, top, row_right, bottom), section,
            spec.striped and stripe_index % 2 == 1,
        ))
        y -= row_height
        stripe_index += 1
    pages.append(PageLayout(len(pages) + 1, first_result, table_header_baseline, table_rule, tuple(rows)))
    return tuple(pages)
