"""Exercise measured pagination on real ReportLab pages."""

from contextlib import closing
from types import SimpleNamespace

import pypdfium2
import pytest

from .pdf_renderer import render_pdf, render_simple_pdf
from .report_composer import ReportContent, ReportTest
from .report_layout import measure_report, paginate
from .template_engine import _cols_3, _cols_4, _cols_5, _cols_6


def _fixture(title, count=38):
    tests = [
        ReportTest(
            "2345-7", f"Ácido α y β con descripción extensa de ensayo y marcador X{i:03d}",
            f"{i:03d},52", "µg/dL", "0,20 – 0,80", "H" if i % 2 else None, title, True,
        )
        for i in range(count)
    ]
    return ReportContent(
        "RPT_R21", "SIM-CASO", 40, "F", "SIM-ID", "01/01/2026", "Centro SIM",
        "Dirección SIM", "SIM-CLIN", [(title, tests)], "normal_adult", "spain", {},
    )


@pytest.mark.parametrize(
    ("columns", "rows_per_page"),
    [(_cols_3, [20, 18]), (_cols_4, [20, 18]), (_cols_5, [20, 18]), (_cols_6, [13, 16, 9])],
)
def test_wrapped_heading_is_painted_with_its_rows_within_each_page(
    tmp_path, columns, rows_per_page,
):
    title = "Panel medido " + ("descripción sintética de la sección y continuación " * 7).strip()
    spec = measure_report(_fixture(title), {
        "columns": columns(), "font_config": {"family": "Times-Roman", "body_size": 10},
        "row_height_factor": 1.35,
    })
    pages = paginate(spec)
    assert [len(page.rows) for page in pages] == rows_per_page
    assert [page.number for page in pages] == list(range(1, len(pages) + 1))
    path = tmp_path / "report.pdf"
    render_pdf(spec, pages, path)

    with closing(pypdfium2.PdfDocument(path)) as doc:
        assert len(doc) == len(pages)
        seen_indices = []
        for page, planned in zip(doc, pages, strict=True):
            with closing(page), closing(page.get_textpage()) as text:
                printed = " ".join(text.get_text_range().split())
                assert ("Centro SIM" in printed) == (planned.number == 1)
                assert title in printed
                height = page.get_height()
                for row in planned.rows:
                    assert row.bbox[3] <= height - spec.bottom
                    index = row.measured.result_index
                    marker = f"X{index:03d}"
                    with closing(text.search(marker, match_case=True)) as search:
                        hit = search.get_next()
                        assert hit is not None
                        assert search.get_next() is None
                    for character in range(hit[0], hit[0] + hit[1]):
                        _, bottom, _, top = text.get_charbox(character)
                        point = height - (bottom + top) / 2
                        assert row.bbox[1] <= point < row.bbox[3]
                    seen_indices.append(index)
                assert printed.index("Panel medido") < printed.index(f"X{planned.first_result:03d}")
        assert seen_indices == list(range(38))


def test_heading_fits_between_adjacent_result_rows_with_compact_spacing(tmp_path):
    report = _fixture("Primer panel", count=1)
    report.panels.extend(_fixture("Segundo panel", count=1).panels)
    coordinates, headings = [], []
    path = tmp_path / "compact.pdf"
    assert render_simple_pdf(report, {
        "columns": _cols_5(), "font_config": {"family": "Times-Roman", "body_size": 10},
        "row_height_factor": 1.0,
    }, path, coordinate_pages=coordinates, heading_pages=headings) == 1

    previous, current = coordinates[0]["rows"]
    _, (index, box) = headings[0]["headings"]
    assert index == current["result_index"]
    assert previous["bbox"][3] <= box[1] < box[3] <= current["bbox"][1]


def test_pagination_rejects_heading_and_row_taller_than_a_continuation_page():
    report = _fixture("Campo de sección sintético " * 700, count=1)
    spec = measure_report(report, {"columns": _cols_3()})
    with pytest.raises(ValueError, match="Section heading and result row exceed the printable page"):
        paginate(spec)


def _letter_profile():
    return SimpleNamespace(
        paper_points=(612, 792),
        column_titles=("Test", "Result", "Unit", "Reference interval", "Flag"),
        header_labels={"patient": "Patient", "age": "Age", "sex": "Sex", "date": "Date",
                       "clinician": "Clinician", "age_one": "year", "age_many": "years"},
        page_label="Page", page_notice="SYNTHETIC TRAINING DOCUMENT",
        simulation_notice="SIMULATED INTERVALS AND FLAGS",
    )


def test_profile_titles_are_literal_on_letter_continuations(tmp_path):
    path = tmp_path / "letter.pdf"
    geometry = []
    assert render_simple_pdf(_fixture("Measured report section"), {
        "columns": _cols_5(), "template_text_revision": 2,
    }, path, coordinate_pages=geometry, profile=_letter_profile()) > 1
    with closing(pypdfium2.PdfDocument(path)) as doc:
        for index, page in enumerate(doc):
            with closing(page), closing(page.get_textpage()) as text:
                assert page.get_size() == (612, 792)
                printed = " ".join(text.get_text_range().split())
                assert "Test Result Unit Reference interval Flag" in printed
                assert f"Page {index + 1} SYNTHETIC TRAINING DOCUMENT" in printed
    assert [row["result_index"] for page in geometry for row in page["rows"]] == list(range(38))


def test_stacked_reference_and_flag_have_separate_second_band(tmp_path):
    report = _fixture("Measured report section", count=2)
    report.panels[0][1][1].ref_range = ""
    path = tmp_path / "stacked.pdf"
    geometry = []
    render_simple_pdf(report, {"columns": _cols_5()}, path, coordinate_pages=geometry,
                      profile=_letter_profile(), template_family="stacked-panel")
    rows = geometry[0]["rows"]
    assert set(rows[0]["cells"]) == {"test_name", "value", "unit", "reference_range", "flag"}
    first = rows[0]["cells"]
    assert first["value"][3] == first["reference_range"][1]
    assert first["reference_range"][3] == rows[0]["bbox"][3]
    assert set(rows[1]["cells"]) == {"test_name", "value", "unit", "reference_range", "flag"}
    report.panels[0][1][1].flag = None
    spec = measure_report(report, {"columns": _cols_5()}, profile=_letter_profile(),
                          template_family="stacked-panel")
    assert len(paginate(spec)[0].rows[1].measured.cells) == 3
