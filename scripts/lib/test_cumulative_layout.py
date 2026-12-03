"""Check named-column layout families and the extended cumulative-table registry."""

import hashlib
from types import SimpleNamespace

import pytest

from . import report_profiles
from .pdf_renderer import _cell_boxes
from .report_composer import ReportContent, ReportTest
from .report_layout import _LAYOUT_FAMILIES, _measure_columns, _printed_row, measure_report, paginate
from .report_profiles import (
    ALL_TEMPLATE_FAMILY_IDS, EXTENDED_FAMILY_IDS, EXTENDED_LAYOUTS_PATH, PRESENTATION_ID_FIELDS,
    REPORT_PROFILES_PATH, TEMPLATE_FAMILY_IDS, family_template_columns, get_layout_family, get_report_profile,
    presentation_metadata, previous_column_title,
)
from .template_engine import _cols_3, _cols_5

_CUMULATIVE_COLUMNS = ("test_name", "value", "previous_value", "unit", "reference_range", "flag")
_LEGACY_METADATA_KEYS = {*PRESENTATION_ID_FIELDS, "terminology_profile", "paper_points",
                         "report_profiles_sha256", "font_metrics_sha256"}


def _clear_registry_caches():
    report_profiles._registry.cache_clear()
    report_profiles._extended_registry.cache_clear()


@pytest.fixture
def fresh_registry():
    _clear_registry_caches()
    yield
    _clear_registry_caches()


def test_family_id_constants():
    assert EXTENDED_FAMILY_IDS == ("cumulative-table",)
    assert ALL_TEMPLATE_FAMILY_IDS == TEMPLATE_FAMILY_IDS + EXTENDED_FAMILY_IDS == _LAYOUT_FAMILIES


def test_old_family_metadata_and_columns_unchanged():
    for fid, cols in (("sectioned-table", 5), ("stacked-panel", 3)):
        family = get_layout_family(fid)
        assert family.columns == ("test_name", "value", "unit", "reference_range", "flag")[:cols]
        assert family.column_count == cols
        meta = presentation_metadata(get_report_profile("es-ES"), family)
        assert "extended_layouts_sha256" not in meta
        assert set(meta) == _LEGACY_METADATA_KEYS
        assert family_template_columns(family, get_report_profile("es-ES"), previous_date=None) == (
            _cols_5() if cols == 5 else _cols_3())


def test_cumulative_family_loads_from_the_extended_resource():
    family = get_layout_family("cumulative-table")
    assert (family.layout_id, family.layout_revision, family.column_count) == ("cumulative-table-standard", 1, 6)
    assert family.columns == _CUMULATIVE_COLUMNS
    assert family.columns[2] == "previous_value"
    meta = presentation_metadata(get_report_profile("en-US"), family)
    assert meta["extended_layouts_sha256"] == hashlib.sha256(EXTENDED_LAYOUTS_PATH.read_bytes()).hexdigest()
    assert meta["report_profiles_sha256"] == hashlib.sha256(REPORT_PROFILES_PATH.read_bytes()).hexdigest()
    assert set(meta) == _LEGACY_METADATA_KEYS | {"extended_layouts_sha256"}
    assert meta["template_family_id"] == "cumulative-table"


@pytest.mark.parametrize("pid, title", (("es-ES", "Anterior (02/01/2030)"), ("es-MX", "Previo (02/01/2030)"),
                                        ("en-US", "Previous (01/02/2030)")))
def test_previous_title_is_label_and_dated_parentheses(pid, title):
    assert previous_column_title(get_report_profile(pid), "2030-01-02") == title


@pytest.mark.parametrize("pid, titles", (
    ("es-ES", ("Prueba", "Resultado", "Anterior (02/01/2030)", "Unidad", "Intervalo de referencia", "Alerta")),
    ("es-MX", ("Estudio", "Resultado", "Previo (02/01/2030)", "Unidad", "Intervalo de referencia", "Alerta")),
    ("en-US", ("Test", "Result", "Previous (01/02/2030)", "Unit", "Reference interval", "Flag")),
))
def test_cumulative_template_columns_resolve_widths_and_titles(pid, titles):
    columns = family_template_columns(
        get_layout_family("cumulative-table"), get_report_profile(pid), previous_date="2030-01-02",
    )
    assert [list(column) for column in columns] == [["name", "field", "width_pct", "align", "title"]] * 6
    assert tuple(column["field"] for column in columns) == _CUMULATIVE_COLUMNS
    assert [column["width_pct"] for column in columns] == [0.27, 0.12, 0.20, 0.11, 0.21, 0.09]
    assert [column["align"] for column in columns] == ["left", "right", "right", "left", "left", "center"]
    assert tuple(column["title"] for column in columns) == titles


@pytest.mark.parametrize("previous_date", (None, "02/01/2030", "2030-02-30", ""))
def test_cumulative_template_columns_require_an_iso_previous_date(previous_date):
    with pytest.raises(ValueError, match="previous"):
        family_template_columns(
            get_layout_family("cumulative-table"), get_report_profile("es-ES"), previous_date=previous_date,
        )


@pytest.mark.parametrize("pid", ("es-ES", "es-MX", "en-US"))
def test_every_cumulative_title_fits_one_line_at_body_size(pid):
    profile = get_report_profile(pid)
    family = get_layout_family("cumulative-table")
    columns = family_template_columns(family, profile, previous_date="2030-01-02")
    left, right = 60, 50  # the schema-v3 producer's margins
    measured = _measure_columns(
        SimpleNamespace(report_id="RPT_T1"), columns, 2, left, profile.paper_points[0] - left - right,
        "Helvetica-Bold", 9, profile, False,
    )
    assert tuple(column.field for column in measured) == family.columns
    assert [column.header_lines for column in measured] == [(column["title"],) for column in columns]
    assert all(column.header_size == 9 for column in measured)


def test_report_profiles_json_is_byte_identical_to_base():
    assert hashlib.sha256(REPORT_PROFILES_PATH.read_bytes()).hexdigest() == (
        "817f98bed4cac84fc3b8e4b2581e6a30b02d970266aefd68b27b59c308962c0d")


@pytest.mark.parametrize("content", (b"{not json", b'{"schema_version": 2, "families": {}}'))
def test_broken_extended_resource_never_affects_old_families(tmp_path, monkeypatch, fresh_registry, content):
    expected = {fid: presentation_metadata(get_report_profile("es-MX"), get_layout_family(fid))
                for fid in TEMPLATE_FAMILY_IDS}
    broken = tmp_path / "report_layouts_extended.json"
    broken.write_bytes(content)
    monkeypatch.setattr(report_profiles, "EXTENDED_LAYOUTS_PATH", broken)
    _clear_registry_caches()
    for fid in TEMPLATE_FAMILY_IDS:
        assert presentation_metadata(get_report_profile("es-MX"), get_layout_family(fid)) == expected[fid]
    with pytest.raises(ValueError):
        get_layout_family("cumulative-table")


def test_unknown_family_is_still_rejected():
    with pytest.raises(ValueError, match="Unsupported template family"):
        get_layout_family("cumulative-grid")


def _test(previous_value=None):
    return ReportTest("2345-7", "Glucosa", "5,2", "mmol/L", "", None, "Bioquímica", True,
                      **({} if previous_value is None else {"previous_value": previous_value}))


def test_printed_row_adds_previous_value_only_when_the_test_carries_one():
    legacy = _printed_row(_test(), "Bioquímica", 5, 2)
    assert list(legacy) == ["test_name", "value", "unit", "reference_range", "flag", "loinc", "panel"]
    assert _test().previous_value is None
    row = _printed_row(_test("  4,9 \n"), "Bioquímica", 6, 2)
    assert list(row) == ["test_name", "value", "previous_value", "unit", "reference_range", "flag", "loinc", "panel"]
    assert row["previous_value"] == "4,9"
    assert {key: value for key, value in row.items() if key != "previous_value"} == legacy


def test_cumulative_cells_and_boxes_are_keyed_by_named_field():
    profile = get_report_profile("es-ES")
    family = get_layout_family("cumulative-table")
    report = ReportContent(
        "RPT_T1", "Caso sintético 1", 45, "—", "SIM-ID", "30/01/2030", "Laboratorio sintético",
        "Ejemplo de informe sintético", "Equipo de simulación",
        [("Bioquímica", [_test("4,9"), _test()])], "coherent-previous-v1", "spain", {},
    )
    spec = measure_report(report, {
        "columns": family_template_columns(family, profile, previous_date="2030-01-02"),
        "template_text_revision": 2,
    }, profile=profile, template_family="cumulative-table")
    assert tuple(column.field for column in spec.columns) == family.columns
    assert spec.columns[2].header_lines == ("Anterior (02/01/2030)",)
    assert [row.cells[2] for row in spec.rows] == [("4,9",), ("",)]
    assert [row.cells[1] for row in spec.rows] == [("5,2",), ("5,2",)]
    (page,) = paginate(spec)
    assert all(tuple(_cell_boxes(spec, row)) == family.columns for row in page.rows)
