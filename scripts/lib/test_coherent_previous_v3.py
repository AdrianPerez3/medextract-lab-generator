"""Day 16b: coherent-previous-v1 prints D3 visit 1 as the current result and visit 0 in a previous-result column."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import sys
from uuid import NAMESPACE_URL, uuid5

import pypdfium2 as pdfium
import pytest

import generate_complete_synthetic as generator
from scripts.lib.observations import Absent, Quantity, observation_to_json
from scripts.lib.report_profiles import (
    EXTENDED_LAYOUTS_PATH, family_template_columns, get_layout_family, get_report_profile, previous_column_title,
)

from .test_coherent_previous_scoring import _canonical_coordinates_tree, _canonical_reports

PROFILES = ("es-ES", "es-MX", "en-US")
NAMESPACE = "d16b"
DAR = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
ROW_KEYS = ["observation_id", "loinc", "test_name", "value", "unit", "reference_range", "flag", "panel",
            "previous_value", "previous_observation_id"]
NEW_SOURCES = ["scripts/lib/coherent_previous_v3.py", "scripts/lib/resources/report_layouts_extended.json"]


def _run(output, *flags):
    return generator.main(["--schema-version", "3", "--format", "pdf", "--seed", "42", "--case-namespace", NAMESPACE,
                           "--workers", "1", *flags, "--output", str(output)])


def _read(path):
    return json.loads(path.read_bytes())


def _manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def _absent_codes(observations):
    return {observation.loinc for observation in observations if isinstance(observation.result, Absent)}


def test_scenario_constants():
    from scripts.lib import coherent_previous_v3 as previous

    assert (previous.SCENARIO, previous.FAMILY) == ("coherent-previous-v1", "cumulative-table")
    assert previous.ABSENCE_SCHEDULE == {4: (1, ("789-8",)), 5: (0, ("2345-7",))}


def test_case_report_pairs_visit1_current_with_visit0_previous():
    from scripts.lib.coherent_previous_v3 import case_report, previous_date
    from scripts.lib.coherent_reports_v3 import PANEL_ORDER, _simulator
    from scripts.lib.panel_simulation import PanelOrder

    case, case_id, episode_id, current, previous = case_report(NAMESPACE, 42, 0)
    root = uuid5(NAMESPACE_URL, "https://github.com/AdrianPerez3/medextract-lab-generator/coherent-previous-v1")
    assert case_id == case.case_id == str(uuid5(root, json.dumps(["case", NAMESPACE, 42, 0], separators=(",", ":"))))
    assert episode_id == str(uuid5(root, json.dumps(["episode", case_id, 0], separators=(",", ":"))))
    assert len(current) == len(previous) == 26
    assert [o.loinc for o in current] == [o.loinc for o in previous]
    assert {o.effective_at for o in current} == {"2030-01-30T08:00:00Z"}
    assert {o.effective_at for o in previous} == {"2030-01-02T08:00:00Z"}
    assert previous_date(previous) == "2030-01-02"
    for field in ("observation_id", "specimen_id"):
        assert {getattr(o, field) for o in current}.isdisjoint(getattr(o, field) for o in previous)
    assert len({o.observation_id for o in (*current, *previous)}) == 52
    # The pair is exactly the D3 model's visits 1 and 0 of this case, in the panel policy order.
    simulator = _simulator(42)
    for visit, observations in ((1, current), (0, previous)):
        order = PanelOrder.for_panels(simulator.policy, *PANEL_ORDER, visit=visit)
        assert simulator.simulate(case, order).observations == observations
    assert case_report(NAMESPACE, 42, 0) == (case, case_id, episode_id, current, previous)


def test_absence_schedule_hits_current_rbc_and_previous_glucose():
    from scripts.lib.coherent_previous_v3 import case_report

    _, _, _, current, previous = case_report(NAMESPACE, 42, 4)
    by_code = {o.loinc: o for o in current}
    assert by_code["789-8"].result == Absent("not-performed", DAR) and by_code["789-8"].status == "cancelled"
    assert _absent_codes(current) == {"789-8", "4544-3", "785-6", "786-4"}
    for code in ("4544-3", "785-6", "786-4"):  # HCT, MCH and MCHC are calculated from the missing RBC count
        assert by_code[code].measurement_policy_id.endswith("/calculated")
    assert _absent_codes(previous) == set()
    _, _, _, current, previous = case_report(NAMESPACE, 42, 5)
    assert _absent_codes(previous) == {"2345-7"} and _absent_codes(current) == set()
    assert isinstance(next(o for o in current if o.loinc == "2345-7").result, Quantity)
    for index in range(12):  # the schedule repeats modulo 6 and touches no other report
        _, _, _, current, previous = case_report(NAMESPACE, 42, index)
        expected = {4: ({"789-8", "4544-3", "785-6", "786-4"}, set()), 5: (set(), {"2345-7"})}
        assert (_absent_codes(current), _absent_codes(previous)) == expected.get(index % 6, (set(), set())), index


def test_visible_rows_carry_previous_literal_and_identity():
    from scripts.lib.coherent_previous_v3 import case_report, visible_rows
    from scripts.lib.coherent_reports_v3 import load_glossary

    _, _, _, current, previous = case_report(NAMESPACE, 42, 5)
    rows = {profile: visible_rows(current, previous, get_report_profile(profile)) for profile in PROFILES}
    for profile, printed in rows.items():
        assert [list(row) for row in printed] == [ROW_KEYS] * 26, profile
        assert [row["observation_id"] for row in printed] == [o.observation_id for o in current]
        assert [row["previous_observation_id"] for row in printed] == [o.observation_id for o in previous]
        assert all(row["reference_range"] == "" and row["flag"] is None for row in printed)
        assert all("(" not in row["panel"] for row in printed)  # the panel titles are undated
    hemoglobin = next(index for index, o in enumerate(current) if o.loinc == "718-7")
    now, before = current[hemoglobin].result.decimal, previous[hemoglobin].result.decimal
    spain, us = rows["es-ES"][hemoglobin], rows["en-US"][hemoglobin]
    assert (spain["value"], spain["previous_value"]) == (format(now, "f").replace(".", ","),
                                                         format(before, "f").replace(".", ","))
    assert "," in spain["value"] and "," in spain["previous_value"]
    assert (us["value"], us["previous_value"]) == (format(now, "f"), format(before, "f"))
    glucose = next(index for index, o in enumerate(current) if o.loinc == "2345-7")
    for profile in PROFILES:  # glucose was not performed at visit 0; the current glucose is measured
        row = rows[profile][glucose]
        assert row["previous_value"] == load_glossary()[profile]["absent_literals"]["not-performed"]
        assert row["previous_observation_id"] == previous[glucose].observation_id
        assert row["unit"] == current[glucose].result.ucum and row["value"][0].isdigit()


_RBC_AND_CALCULATED = ("789-8", "4544-3", "785-6", "786-4")


def _absent_previous(index, current, previous, codes=_RBC_AND_CALCULATED):
    """Mark `codes` not performed at visit 0 of report 4 too, so both visits of those rows are absent."""
    if index != 4:
        return previous
    return tuple(replace(o, result=Absent("not-performed", DAR), status="cancelled") if o.loinc in codes else o
                 for o in previous)


def test_unit_prints_when_only_the_previous_value_is_measured(tmp_path, monkeypatch):
    # Controller ruling: the unit belongs to the printed row, so a previous number never prints without its unit.
    from scripts.lib import coherent_previous_v3 as module
    from scripts.lib.coherent_reports_v3 import _simulator

    units = {code: entry["unit"] for code, entry in _simulator(42).policy.analytes.items()}
    _, _, _, current, previous = module.case_report(NAMESPACE, 42, 4)
    for profile in PROFILES:
        rows = {row["loinc"]: row for row in module.visible_rows(current, previous, get_report_profile(profile))}
        for code in _RBC_AND_CALCULATED:  # absent now, measured at visit 0
            assert rows[code]["unit"] == units[code] == previous[[o.loinc for o in previous].index(code)].result.ucum
            assert rows[code]["previous_value"][0].isdigit() and not rows[code]["value"][0].isdigit()
        assert all(row["unit"] == units[code] for code, row in rows.items())  # every row has a measured visit
        both_absent = {row["loinc"]: row for row in module.visible_rows(
            current, _absent_previous(4, current, previous), get_report_profile(profile))}
        assert all(both_absent[code]["unit"] == "" for code in _RBC_AND_CALCULATED)
    # The same rows through the producer: printed units in the labels, sidecar and PDF; blank when both are absent.
    original = module.case_report

    def both_visits_absent(namespace, seed, index):
        case, case_id, episode_id, current, previous = original(namespace, seed, index)
        return case, case_id, episode_id, current, _absent_previous(index, current, previous)

    root = tmp_path / "measured-previous"
    assert _run(root, "--scenario", "coherent-previous-v1", "--report-profile", "en-US", "--count", "5") == 0
    monkeypatch.setattr(module, "case_report", both_visits_absent)
    blank = tmp_path / "both-absent"
    assert _run(blank, "--scenario", "coherent-previous-v1", "--report-profile", "en-US", "--count", "5") == 0
    for output, expected in ((root, units), (blank, dict.fromkeys(_RBC_AND_CALCULATED, ""))):
        labels = {row["loinc"]: row for row in _read(output / "ground_truth" / "RPT_000004.json")["results"]}
        assert all(labels[code]["unit"] == expected[code] for code in _RBC_AND_CALCULATED)
        (geometry,) = _read(output / "coordinates" / "RPT_000004.json")["pages"]
        cells = {row["loinc"]: row["cells"] for row in geometry["rows"]}
        with closing(pdfium.PdfDocument(output / "pdfs" / "RPT_000004.pdf")) as document:
            with closing(document[0]) as page, closing(page.get_textpage()) as text:
                def printed(box):  # sidecar boxes are top-left PDF points; PDFium bounds are bottom-left
                    left, top, right, bottom = box
                    height = page.get_height()
                    return " ".join(text.get_text_bounded(left, height - bottom, right, height - top).split())

                for code in _RBC_AND_CALCULATED:
                    assert printed(cells[code]["unit"]) == expected[code], (output.name, code)
                    assert printed(cells[code]["previous_value"]) == labels[code]["previous_value"]


def test_visible_rows_refuse_visits_out_of_step():
    from scripts.lib.coherent_previous_v3 import case_report, visible_rows

    _, _, _, current, previous = case_report(NAMESPACE, 42, 0)
    profile = get_report_profile("es-ES")
    with pytest.raises(ValueError, match="previous"):
        visible_rows(current, previous[::-1], profile)
    with pytest.raises(ValueError, match="previous"):
        visible_rows(current, previous[:-1], profile)
    with pytest.raises(ValueError, match="previous"):
        visible_rows(current, current, profile)  # the previous visit must be earlier than the current one
    changed = tuple(replace(o, result=Quantity(o.result.decimal, "mmol/L")) if o.loinc == "2345-7" else o
                    for o in previous)
    with pytest.raises(ValueError, match="2345-7 report different units"):
        visible_rows(current, changed, profile)  # one printed unit column cannot serve two units


def test_sources_and_provenance_extend_only_the_new_scenario():
    from scripts.lib import coherent_previous_v3 as previous
    from scripts.lib import coherent_reports_v3 as coherent
    from scripts.lib.pdf_dataset_v3 import generator_sources

    assert list(previous.source_files()) == [*coherent.source_files(), *NEW_SOURCES]
    assert all(path.is_file() for path in previous.source_files().values())
    assert previous.source_files()[NEW_SOURCES[1]] == EXTENDED_LAYOUTS_PATH
    assert list(generator_sources(profiled=True, previous=True)) == [
        *generator_sources(profiled=True, coherent=True), *NEW_SOURCES]
    for flags in ({}, {"profiled": True}, {"coherent": True}, {"profiled": True, "coherent": True}):
        assert set(NEW_SOURCES).isdisjoint(generator_sources(**flags)), flags
    assert previous.provenance() == coherent.provenance()
    assert set(previous.provenance()) == {"panel_policy_sha256", "panel_calibration_sha256", "coherent_glossary_sha256"}


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Each profile once: es-ES from both defaults, es-MX with the family default, en-US fully explicit."""
    flags = {"es-ES": (), "es-MX": ("--report-profile", "es-MX"),
             "en-US": ("--report-profile", "en-US", "--template-family", "cumulative-table")}
    roots = {}
    for profile in PROFILES:
        roots[profile] = tmp_path_factory.mktemp("previous") / profile
        assert _run(roots[profile], "--scenario", "coherent-previous-v1", *flags[profile], "--count", "6") == 0
    return roots


@pytest.mark.parametrize("profile", PROFILES)
def test_each_profile_generates_pdf_labels_normalized_and_previous_cells(generated, profile):
    from scripts.lib.coherent_previous_v3 import provenance

    root, report_profile = generated[profile], get_report_profile(profile)
    family = get_layout_family("cumulative-table")
    meta = _read(root / "metadata.json")
    assert (meta["scenario"], meta["report_profile"], meta["template_family_id"], meta["layout_id"], meta["count"]) == (
        "coherent-previous-v1", profile, "cumulative-table", "cumulative-table-standard", 6)
    assert meta["extended_layouts_sha256"] == sha256(EXTENDED_LAYOUTS_PATH.read_bytes()).hexdigest()
    assert {key: meta[key] for key in provenance()} == provenance()
    assert list(meta["source_sha256"])[-2:] == NEW_SOURCES
    records = _manifest(root)
    assert [record["report_id"] for record in records] == [f"RPT_{index:06d}" for index in range(6)]
    assert all((record["column_count"], record["result_count"], record["pages"]) == (6, 26, 1) for record in records)
    title = previous_column_title(report_profile, "2030-01-02")
    for record in records:
        labels = _read(root / record["ground_truth"])["results"]
        normalized = _read(root / record["normalized_ground_truth"])
        assert [list(row) for row in labels] == [ROW_KEYS] * 26
        assert all(row["previous_value"] for row in labels)
        assert list(normalized) == ["results", "previous_results"]
        assert [o["observation_id"] for o in normalized["results"]] == [row["observation_id"] for row in labels]
        assert [o["observation_id"] for o in normalized["previous_results"]] == [
            row["previous_observation_id"] for row in labels]
        assert {o["effective_at"] for o in normalized["previous_results"]} == {"2030-01-02T08:00:00Z"}
        rows = [row for page in _read(root / record["coordinates"])["pages"] for row in page["rows"]]
        assert [row["observation_id"] for row in rows] == [row["observation_id"] for row in labels]
        assert all(tuple(row["cells"]) == family.columns for row in rows)
        assert all(row["cells"]["value"][2] <= row["cells"]["previous_value"][0] for row in rows)  # adjacent, right
        with closing(pdfium.PdfDocument(root / record["pdf"])) as document:
            with closing(document[0]) as page, closing(page.get_textpage()) as text:
                printed = text.get_text_bounded()
        assert title in printed and report_profile.format_date("2030-01-30") in printed
        assert all(row["previous_value"] in printed for row in labels if row["previous_value"][0].isdigit())
    coverage = _read(root / "coverage_report.json")
    assert (coverage["total_reports"], coverage["total_pages"]) == (6, 6)
    assert len(coverage["loinc_counts"]) == 26 and set(coverage["loinc_counts"].values()) == {6}  # current rows only


def test_normalized_identical_across_profiles(generated):
    from scripts.lib.coherent_previous_v3 import case_report

    for index in range(6):
        name = f"RPT_{index:06d}.json"
        bodies = {(generated[profile] / "normalized_ground_truth" / name).read_bytes() for profile in PROFILES}
        assert len(bodies) == 1, name
        _, _, _, current, previous = case_report(NAMESPACE, 42, index)
        assert json.loads(bodies.pop()) == {"results": [observation_to_json(o) for o in current],
                                            "previous_results": [observation_to_json(o) for o in previous]}
        labels = {(generated[profile] / "ground_truth" / name).read_bytes() for profile in PROFILES}
        assert len(labels) == 3  # the printed literals follow each profile


def test_worker_count_does_not_change_the_reports(generated, tmp_path):
    root = tmp_path / "workers"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--seed", "42", "--case-namespace", NAMESPACE,
                           "--scenario", "coherent-previous-v1", "--count", "3", "--workers", "2",
                           "--output", str(root)]) == 0
    one, two = _manifest(generated["es-ES"])[:3], _manifest(root)
    assert one == two
    for record in two:
        for relative in record["sha256"]:
            assert (root / relative).read_bytes() == (generated["es-ES"] / relative).read_bytes(), relative


@pytest.mark.parametrize("flags, message", (
    (("--template-family", "cumulative-table"), "--template-family cumulative-table requires --scenario"),
    (("--scenario", "glucose-absent-repeat-v1", "--template-family", "cumulative-table"),
     "--template-family cumulative-table requires --scenario"),
    (("--scenario", "coherent-routine-v1", "--template-family", "cumulative-table"),
     "--template-family cumulative-table requires --scenario"),
    (("--scenario", "coherent-previous-v1", "--template-family", "sectioned-table"),
     "--scenario coherent-previous-v1 requires --template-family cumulative-table"),
    (("--scenario", "coherent-previous-v1", "--template-family", "stacked-panel"),
     "--scenario coherent-previous-v1 requires --template-family cumulative-table"),
    (("--scenario", "coherent-previous-v1", "--include-correction"), "cannot be combined with --include-correction"),
), ids=("glucose-repeat-draw", "glucose-absent-repeat", "coherent-routine", "sectioned", "stacked", "correction"))
def test_cli_rejects_mismatched_family_and_scenario(tmp_path, capsys, flags, message):
    root = tmp_path / "run"
    with pytest.raises(SystemExit) as exc:
        _run(root, *flags, "--count", "1")
    assert exc.value.code == 2 and not root.exists()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flags, profile, family", (
    ((), None, None),
    (("--report-profile", "es-MX"), "es-MX", "sectioned-table"),
    (("--scenario", "glucose-absent-repeat-v1", "--report-profile", "en-US"), "en-US", "sectioned-table"),
    (("--scenario", "coherent-routine-v1"), "es-ES", "sectioned-table"),
    (("--scenario", "coherent-previous-v1"), "es-ES", "cumulative-table"),
    (("--scenario", "coherent-previous-v1", "--report-profile", "en-US"), "en-US", "cumulative-table"),
))
def test_cli_defaults_keep_old_scenarios_and_give_the_new_one_its_family(tmp_path, flags, profile, family):
    args = generator.parse_args(["--schema-version", "3", "--format", "pdf", "--case-namespace", NAMESPACE, *flags,
                                 "--output", str(tmp_path / "unused")])
    assert (args.report_profile, args.template_family) == (profile, family)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("blank", (None, "", " \n "))
def test_producer_refuses_a_cumulative_row_without_a_previous_literal(tmp_path, monkeypatch, capsys, blank):
    # Decision 5: an absent previous value prints the glossary's absent literal, never a blank cell.
    from scripts.lib import coherent_previous_v3 as previous

    original = previous.visible_rows

    def blanked(current, earlier, profile):
        rows = original(current, earlier, profile)
        rows[3]["previous_value"] = blank
        return rows

    monkeypatch.setattr(previous, "visible_rows", blanked)
    root = tmp_path / "run"
    assert _run(root, "--scenario", "coherent-previous-v1", "--count", "1") == 1
    assert not root.exists()
    assert "needs a printed previous_value" in capsys.readouterr().err


def test_producer_refuses_a_previous_value_in_a_family_without_the_column():
    from scripts.lib.pdf_dataset_v3 import _check_previous_cells
    from scripts.lib.report_composer import ReportContent, ReportTest

    test = ReportTest("2345-7", "Glucosa", "92", "mg/dL", "", None, "Bioquímica", True, previous_value="88")
    report = ReportContent("RPT_000000", "Caso sintético 1", 45, "—", "RPT_000000", "30/01/2030", "Laboratorio",
                           "Aviso", "Equipo", [("Bioquímica", [test])], "coherent-previous-v1", "spain", {})
    _check_previous_cells(report, get_layout_family("cumulative-table"))
    for family in (get_layout_family("sectioned-table"), get_layout_family("stacked-panel"), None):
        with pytest.raises(ValueError, match="no previous column"):
            _check_previous_cells(report, family)


def test_a_registry_or_policy_change_during_rendering_stops_the_run(tmp_path, monkeypatch, capsys):
    from scripts.lib import coherent_previous_v3 as previous
    from scripts.lib import pdf_dataset_v3

    calls = []
    original = previous.provenance

    def changing():
        calls.append(1)
        return original() if len(calls) == 1 else {**original(), "panel_policy_sha256": "0" * 64}

    monkeypatch.setattr(previous, "provenance", changing)
    assert _run(tmp_path / "policy", "--scenario", "coherent-previous-v1", "--count", "1") == 1
    assert "changed while rendering" in capsys.readouterr().err
    monkeypatch.setattr(previous, "provenance", original)
    metadata = pdf_dataset_v3.presentation_metadata
    monkeypatch.setattr(pdf_dataset_v3, "presentation_metadata",
                        lambda profile, family: {**metadata(profile, family), "extended_layouts_sha256": "0" * 64})
    assert _run(tmp_path / "layouts", "--scenario", "coherent-previous-v1", "--count", "1") == 1
    assert "Extended layout registry changed while rendering" in capsys.readouterr().err
    assert not (tmp_path / "policy").exists() and not (tmp_path / "layouts").exists()


@pytest.mark.parametrize("profile", PROFILES)
def test_forced_continuation_repeats_all_titles(tmp_path, profile):
    # Decision 12: the scenario fits one page, so force a continuation page with the 26 rows printed three times.
    from scripts.lib.coherent_previous_v3 import FAMILY
    from scripts.lib.pdf_dataset_v3 import _RenderJob, _previous_content, _template
    from scripts.lib.pdf_renderer import render_simple_pdf
    from scripts.lib.report_layout import measure_report, paginate

    report_profile, family = get_report_profile(profile), get_layout_family(FAMILY)
    job = _RenderJob(root=tmp_path, namespace=NAMESPACE, seed=42, index=5,
                     european=report_profile.decimal_separator == ",", profile=report_profile, family=family,
                     previous=True)
    report = _previous_content(job)[-1]
    long = replace(report, panels=report.panels * 3)
    template = _template(family, report_profile, "2030-01-02")
    titles = [column["title"] for column in template["columns"]]
    assert titles == [column["title"] for column in family_template_columns(
        family, report_profile, previous_date="2030-01-02")]
    assert titles[2] == previous_column_title(report_profile, "2030-01-02")
    layout = paginate(measure_report(long, template, profile=report_profile, template_family=FAMILY))
    assert len(layout) >= 2 and sum(len(page.rows) for page in layout) == 78
    pdf = tmp_path / "long.pdf"
    assert render_simple_pdf(long, template, pdf, profile=report_profile, template_family=FAMILY) == len(layout)
    with closing(pdfium.PdfDocument(pdf)) as document:
        for page_layout in layout:
            with closing(document[page_layout.number - 1]) as page, closing(page.get_textpage()) as text:
                baseline = page_layout.table_header_baseline
                header = sorted((obj.get_bounds()[0], obj.extract().strip()) for obj in page.get_objects(
                    filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT], textpage=text)
                    if obj.get_bounds()[1] <= baseline <= obj.get_bounds()[3])
            assert [line for _, line in header] == titles, page_layout.number


# --- Anti-goal: existing scenarios keep their bytes, apart from float rounding of coordinates ------------------

_COMPAT_COMMON = ["--schema-version", "3", "--format", "pdf", "--seed", "42", "--case-namespace", "d16b-compat",
                  "--workers", "1"]
# Recorded from commit 7e1269a (Day 16), before Day 16b. Procedure: `git archive 7e1269a | tar -x -C <base>` in a
# scratch directory, then `<python> -B generate_complete_synthetic.py` with _COMPAT_COMMON plus each run's flags, run
# in <base> under this same interpreter. Day 16c (shared row edges in every layout) moved row bottoms by float
# rounding, so on 2026-12-01 the 7e1269a outputs were regenerated that way, first reproduced the earlier whole-file
# pins byte for byte (reports.jsonl 50c3a101…, 82487396…, 92603eaf…), and the digests below were computed from them by
# this _compat_digests.
# Each entry: (flags, file count without metadata.json, canonical reports.jsonl, tree of the byte-identical files,
# canonical coordinates/ tree, metadata).
_COMPAT_RUNS = {
    "absent-repeat-es-MX-stacked": (
        ["--scenario", "glucose-absent-repeat-v1", "--report-profile", "es-MX", "--template-family", "stacked-panel",
         "--count", "2"], 18,
        "0b78cea5a978e16322823db59649369597422f53674e33dd1a119d1c204e4c94",
        "6da8d95f5dbf27e10474e7f4ff48b50c84203977d6684dd9191343607c5a89b9",
        "6075df52feb0f8a0ea50058a5610813a35761aa5f2d2751fb54e836dc80c1afb",
        "9325d9431529fc78147b6e9e0e1bed3c8a0fd863196f5d59719b7021a537dc10"),
    "coherent-routine-en-US-sectioned": (
        ["--scenario", "coherent-routine-v1", "--report-profile", "en-US", "--template-family", "sectioned-table",
         "--count", "6"], 26,
        "18c28a8e4490b0b1328e37a603259aba2b45e6590766fcf2d3c9498432dddaf7",
        "8e899c7460b00bf3a507566326d5c31cb0a5c701c158160e596fedfd6170c394",
        "8821dd707f94422629da9dda78114fb0281905d0a32f7fe27af08f40ac70131a",
        "d413a50439f1b0e7d4be482cf246061c921ffcce47442386dfca93cc54fb23ee"),
    "unprofiled-preview": (
        ["--count", "2"], 10,
        "d99571cbe43676eac38cca304c3635959b25b40bb777308cfe6651eee2b511ce",
        "7f61af4b5761aacb9dfe8e0b5f98613dcd5b5eb06388cec65fc1f155e7854b74",
        "801937320beed89db0a1354e71252aba96aa3041fb6c2a89f94d4c8bc1b9888f",
        "c38193bbaf02f9b0d4ffd5c852d6a8358db01354393aea5ca0c353e890439e8b"),
}


def _compat_digests(root):
    """Digest every output file against 7e1269a.

    PDFs, visible and normalized labels and the coverage report are digested byte for byte. Coordinate sidecars are
    digested with every float rounded to 6 decimals, and reports.jsonl with each coordinate-file digest re-derived from
    its canonical sidecar (test_coherent_previous_scoring._canonical_reports); all its other bytes are kept. In metadata
    the source digests change by design: keep only their names and order. The interpreter and runtime versions are
    checked against this process instead of being pinned."""
    files = {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
             for path in sorted(root.rglob("*")) if path.is_file() and path.name != "metadata.json"}
    exact = {name: digest for name, digest in files.items()
             if name != "reports.jsonl" and not name.startswith("coordinates/")}
    assert {"pdfs", "ground_truth", "normalized_ground_truth"} <= {name.split("/")[0] for name in exact}
    tree = sha256("".join(f"{name}\t{digest}\n" for name, digest in sorted(exact.items())).encode()).hexdigest()
    reports = sha256(_canonical_reports(root)).hexdigest()
    meta = _read(root / "metadata.json")
    meta["source_sha256"] = list(meta["source_sha256"])
    assert meta.pop("python_version") == sys.version
    assert meta.pop("runtime_versions") == {"reportlab": version("reportlab"), "numpy": version("numpy")}
    metadata = sha256(json.dumps(meta, ensure_ascii=False, indent=2).encode()).hexdigest()
    return len(files), reports, tree, _canonical_coordinates_tree(root), metadata, files


@pytest.mark.parametrize("name", sorted(_COMPAT_RUNS))
def test_existing_outputs_unchanged(tmp_path, name):
    flags, *expected = _COMPAT_RUNS[name]
    root = tmp_path / name
    assert generator.main([*_COMPAT_COMMON, *flags, "--output", str(root)]) == 0
    *observed, files = _compat_digests(root)
    for record in _manifest(root):  # every artifact matches the digest its record states
        assert all(files[relative] == digest for relative, digest in record["sha256"].items())
    assert observed == expected, json.dumps(files, indent=2)
