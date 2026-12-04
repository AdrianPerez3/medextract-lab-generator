"""Public demo release checks, independent of the historical training collection."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_demo_integrity_and_generated_files(tmp_path):
    from scripts.lib.report_composer import ReportComposer

    data_dir = ROOT / "src/paddle_ocr/dictionaries/data"
    ranges = json.loads((data_dir / "reference_ranges.json").read_text())
    composer = ReportComposer(str(data_dir))
    assert set(composer.eligible_loincs) == set(ranges)
    assert len(ranges) == 32
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(ROOT / "generate_complete_synthetic.py"),
                    "--count", "8", "--workers", "1", "--tiers", "1,0,0,0,0",
                    "--seed", "29", "--output", str(out)], cwd=tmp_path, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/validate_synthetic_dataset.py"),
                    "--dataset", str(out), "--expected-count", "8"], cwd=tmp_path, check=True)
    reports = [json.loads(line) for line in (out / "reports.jsonl").read_text().splitlines()]
    assert len(reports) == 8
    assert all(r["pages"] == len(r["images"]) >= 1 for r in reports)


def test_demo_lipid_panel_uses_its_supported_ldl_observation():
    from scripts.lib.report_composer import ReportComposer
    from scripts.lib.correlation_engine import DERIVED_FORMULAS

    composer = ReportComposer(str(ROOT / "src/paddle_ocr/dictionaries/data"))
    lipid = composer._enriched_panels["perfil_lipidico"]["loincs"]
    assert set(lipid) == {"2093-3", "2571-8", "2085-9", "2089-1"}
    assert "2089-1" not in {formula.target_loinc for formula in DERIVED_FORMULAS}


def test_demo_reports_use_simulation_identifiers_and_only_select_supported_panels():
    import random
    import re
    from scripts.lib.report_composer import CoverageTracker, ReportComposer

    composer = ReportComposer(str(ROOT / "src/paddle_ocr/dictionaries/data"))
    coverage = CoverageTracker()
    patient_ids = set()
    for index in range(64):
        report = composer.compose(f"RPT_{index:06}", random.Random(index), coverage)
        assert re.fullmatch(r"SIM-CASO-[0-9A-F]{16}", report.patient_name)
        assert report.patient_id == report.patient_name.replace("CASO", "ID")
        assert re.fullmatch(r"SIM-CLIN-[0-9A-F]{16}", report.doctor_name)
        assert report.patient_id not in patient_ids
        patient_ids.add(report.patient_id)
    assert set(coverage.panel_counts) <= set(composer._enriched_panels)


def test_demo_lipid_components_fit_the_reported_total_without_deriving_ldl():
    import random
    from decimal import Decimal
    from scripts.lib.report_composer import ReportComposer

    composer = ReportComposer(str(ROOT / "src/paddle_ocr/dictionaries/data"))
    codes = ["2093-3", "2085-9", "2089-1", "2571-8"]
    distinct_from_calculated = 0
    for seed in range(100):
        _, rows = composer._ce.generate_correlated_report(codes, random.Random(seed))
        assert set(rows) == set(codes)
        total, hdl, ldl, triglycerides = [
            Decimal(rows[code].value_formatted.replace(",", ".")) for code in codes
        ]
        assert hdl + ldl <= total
        distinct_from_calculated += hdl + ldl + triglycerides / 5 != total
        for code in codes:
            row = rows[code]
            assert float(Decimal(row.value_formatted.replace(",", "."))) == row.value
            assert composer._vg.within_simulation_bounds(code, row.value)
            assert row.flag == composer._vg._compute_flag(row.value, row.ref_low, row.ref_high)

    assert distinct_from_calculated >= 95


def test_incompatible_cholesterol_envelopes_omit_an_unfillable_component(tmp_path):
    import random
    from shutil import copytree
    from scripts.lib.report_composer import ReportComposer

    data = copytree(ROOT / "src/paddle_ocr/dictionaries/data", tmp_path / "data")
    path = data / "reference_ranges.json"
    ranges = json.loads(path.read_text())
    # Keep the total and HDL envelopes intact; even the largest allowed total
    # cannot accommodate an LDL lower bound of 400 mg/dL.
    ranges["2089-1"].update(min=400, max=410)
    path.write_text(json.dumps(ranges))
    composer = ReportComposer(str(data))
    for seed in range(10):
        _, rows = composer._ce.generate_correlated_report(
            ["2093-3", "2085-9", "2089-1"], random.Random(seed)
        )
        assert set(rows) == {"2093-3", "2085-9"}
        assert rows["2085-9"].value <= rows["2093-3"].value
        _, single = composer._ce.generate_correlated_report(["2089-1"], random.Random(seed))
        assert 400 <= single["2089-1"].value <= 410


def test_release_inputs_must_be_regular_files(tmp_path, monkeypatch):
    import pytest
    from scripts.lib.platform_support import symlink_or_skip
    from standalone_release import build_source_release as builder

    monkeypatch.setattr(builder, "ROOT", tmp_path)
    regular = tmp_path / "example.txt"
    regular.write_text("public fixture")
    assert builder.source_file("example.txt") == regular
    symlink_or_skip(tmp_path / "alias.txt", regular)
    with pytest.raises(ValueError, match="ordinary release file"):
        builder.source_file("alias.txt")


def test_alias_owners_include_other_codes():
    from scripts.lib.build_terminology import record_owners, remove_ambiguous_names

    owners = {}
    record_owners(owners, ["Sólo ejemplo", "Shared"], "requested")
    record_owners(owners, ["SHARED"], "outside")
    terms = {"requested": {"names": {"en": ["Sólo ejemplo", "Shared"]}}}
    remove_ambiguous_names(terms, owners)
    assert terms == {"requested": {"names": {"en": ["Sólo ejemplo"]}}}


def test_release_builder_refuses_changed_demo_inputs(tmp_path, monkeypatch):
    import pytest
    from standalone_release import build_source_release as builder

    original = builder.source_file
    copy = tmp_path / "ranges.json"
    copy.write_text("{}")
    def source(name):
        if name == builder.DATA_DIR + "/reference_ranges.json":
            return copy
        return original(name)
    monkeypatch.setattr(builder, "source_file", source)
    destination = tmp_path / "candidate.zip"
    with pytest.raises(ValueError, match="Public demo fixture differs"):
        builder.archive(tmp_path, destination)
    assert not destination.exists()


def test_gap_panels_preserve_definition_priority_and_ignore_duplicate_members(tmp_path):
    from shutil import copytree
    from scripts.lib.report_composer import ReportComposer

    data = copytree(ROOT / "src/paddle_ocr/dictionaries/data", tmp_path / "data")
    (data / "panel_definitions.json").write_text(json.dumps({"panels": [
        {"id": "first", "name_en": "First", "members": ["2345-7", "X", "X"]},
        {"id": "second", "name_es": "Second", "members": ["2345-7", "X", "Y"]},
    ]}))
    composer = ReportComposer(str(data))
    # Curated panels precede custom panels; equal coverage preserves file order.
    assert composer._find_best_gap_panel({"2345-7"}, []) == "bioquimica_basica"
    assert composer._find_best_gap_panel({"X"}, []) == "first"
    assert composer._find_best_gap_panel({"X", "Y"}, []) == "second"
    assert composer._find_best_gap_panel({"X", "Y"}, ["second"]) == "first"
    assert composer._find_best_gap_panel({"unknown"}, []) is None
    assert composer._find_panel_name_for_loinc("2345-7") == "Bioquimica Basica"
    assert composer._find_panel_name_for_loinc("X") == "First"
    assert composer._find_panel_name_for_loinc("Y") == "Second"


def test_numeric_reference_text_is_specific_to_each_input_and_locale(tmp_path, monkeypatch):
    import random
    from scripts.lib import value_generator as values

    # The same fictional code has different sampling envelopes in each pack.
    code = "example"
    terms = {code: {"scale": "Qn", "property": "MCnc", "units": ["mg/dL"]}}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    generators = []
    for maximum in (9, 13):
        path = tmp_path / f"{maximum}.json"
        path.write_text(json.dumps({code: {"min": 1, "max": maximum, "unit": "mg/dL"}}))
        generators.append(values.ValueGenerator(str(path), ""))

    for generator, expected in zip(generators, [("3,4 - 6,6", "3.4 - 6.6"),
                                                ("4,6 - 9,4", "4.6 - 9.4")]):
        for make_value in (generator.generate, generator.generate_critical):
            for european, reference in [(True, expected[0]), (False, expected[1]), (True, expected[0])]:
                row = make_value(code, random.Random(42), european_format=european)
                assert row.ref_formatted == reference
                assert (row.ref_low, row.ref_high) == generator.get_ref_range(code)


@pytest.mark.parametrize(("code", "unit", "low", "high", "expected"), [
    ("example", "mg/dL", 1.00001, 1.00002, None),
    ("example", "mg/dL", 1.00001, 1.01001, 1.01),
    ("example", "mg/dL", -1.01001, -1.00001, -1.01),
    ("example", "mg/dL", 999.99, 1000.4, 1000.0),
    ("770-8", "%", 45.009, 45.011, 45.01),
])
def test_rounded_results_fit_custom_numeric_envelopes(tmp_path, monkeypatch, code, unit, low, high, expected):
    from random import Random
    from scripts.lib import value_generator as values

    terms = {code: {"scale": "Qn", "property": "MCnc", "units": [unit]}}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps({code: {"min": low, "max": high, "unit": unit}}))
    generator = values.ValueGenerator(str(path), "")
    # Legacy manifests reconstruct eligibility from the original pack.
    assert generator.has_loinc(code)
    for european in (True, False):
        for draw in (generator.generate, generator.generate_critical):
            for seed in (3, 17, 29):
                if expected is None:
                    with pytest.raises(ValueError, match="No value for example fits"):
                        draw(code, Random(seed), european_format=european)
                else:
                    row = draw(code, Random(seed), european_format=european)
                    printed = row.value_formatted
                    if european:
                        printed = printed.replace(".", "").replace(",", ".")
                    assert float(printed) == expected
                    assert low <= row.value <= high
                    assert row.flag == generator._compute_flag(row.value, row.ref_low, row.ref_high)


def test_derived_target_is_omitted_if_its_rounded_formula_crosses_a_custom_bound(tmp_path, monkeypatch):
    from scripts.lib import value_generator as values
    from scripts.lib.correlation_engine import CorrelationEngine

    # 140 - (100 + 29.96) is within 10.03–10.05, but displays as 10.0.
    target = "10466-1"
    unit = "mmol/L"
    terms = {target: {"scale": "Qn", "property": "SCnc", "units": [unit]}}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps({target: {"min": 10.03, "max": 10.05, "unit": unit}}))
    engine = CorrelationEngine(values.ValueGenerator(str(path), ""))
    source_values = {"2951-2": 140, "2075-0": 100, "1963-8": 29.96}
    rows = {code: values.GeneratedValue(v, str(v), unit, None, None, "", None, True, "Qn")
            for code, v in source_values.items()}
    assert set(engine.apply_derived_values(rows)) == set(source_values)


def _one_code_inputs(tmp_path, envelope):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "reference_ranges.json").write_text(envelope, encoding="utf-8")
    (inputs / "loinc_metadata.json").write_text("{}", encoding="utf-8")
    (inputs / "panel_definitions.json").write_text('{"panels":[]}', encoding="utf-8")
    return inputs


@pytest.mark.parametrize("low, high", [
    ("1.2", "1.4"), ("1.201", "1.210"), ("999.99", "1000.4"), ("9.98", "9.99999999999999999999"),
    ("9007199254740992.9", "9007199254740994.1"),
])
@pytest.mark.parametrize("locale", ["--european", "--no-european"])
def test_custom_matching_unit_keeps_requested_envelope(tmp_path, low, high, locale):
    from decimal import Decimal
    from generate_complete_synthetic import main
    from scripts.lib.dataset_integrity import check_run

    data = _one_code_inputs(tmp_path,
                            f'{{"6690-2":{{"min":{low},"max":{high},"unit":"10*3/uL"}}}}')
    out = tmp_path / "run"
    assert main(["--data-dir", str(data), "--output", str(out), "--format", "pdf",
                 "--count", "1", "--workers", "1", "--seed", "42", locale]) == 0
    for folder in ("ground_truth", "normalized_ground_truth"):
        row, = json.loads((out / folder / "RPT_000000.json").read_bytes())["results"]
        literal = row["value"]
        if folder == "ground_truth" and locale == "--european":
            literal = literal.replace(".", "").replace(",", ".")
        assert Decimal(low) <= Decimal(literal) <= Decimal(high)
    assert check_run(out, data, 0, verify_source=True)["results"] == 1


@pytest.mark.parametrize("envelope, diagnostic", [
    ('"6690-2":{"min":1.201,"max":1.204,"unit":"10*3/uL"}', "numeric precision"),
    ('"6690-2":{"min":1.21000000000000001,"max":1.214,"unit":"10*3/uL"}', "numeric precision"),
    ('"6690-2":{"min":1.2,"max":1.4,"unit":"mg/dL"}', "unit"),
    ('"6690-2":{"min":NaN,"max":1.4,"unit":"10*3/uL"}', "finite"),
    ('"6690-2":{"min":0,"max":1e400,"unit":"10*3/uL"}', "finite"),
    ('"6690-2":{"min":1.2,"max":1.4,"unit":"10*3/uL","source":{}}', "source"),
    ('"6690-2":{"min":1.2,"max":1.4,"unit":"10*3/uL"},'
     '"unknown":{"min":0,"max":10,"unit":"mg/dL"}', "unknown"),
])
def test_invalid_custom_envelope_fails_before_rendering(tmp_path, capsys, monkeypatch, envelope, diagnostic):
    import generate_complete_synthetic as generator

    data = _one_code_inputs(tmp_path, "{" + envelope + "}")
    out = tmp_path / "run"

    def unexpected_render(*args, **kwargs):
        pytest.fail("An invalid input pack reached the PDF renderer")

    monkeypatch.setattr(generator, "render_simple_pdf", unexpected_render)
    assert generator.main(["--data-dir", str(data), "--output", str(out), "--format", "pdf",
                           "--count", "1", "--workers", "1"]) == 1
    stderr = capsys.readouterr().err
    assert diagnostic in stderr
    assert ("unknown" if diagnostic == "unknown" else "6690-2") in stderr
    assert not out.exists()


@pytest.mark.parametrize("minimum", ["20.000000000005", "20.000000000000000000000000000001"])
def test_custom_differential_minima_are_checked_at_print_precision(tmp_path, capsys, minimum):
    from generate_complete_synthetic import main

    codes = ("770-8", "736-9", "5905-5", "713-8", "706-2")
    data = _one_code_inputs(tmp_path, "{" + ",".join(
        f'"{code}":{{"min":{minimum},"max":20.1,"unit":"%"}}' for code in codes
    ) + "}")
    out = tmp_path / "run"
    assert main(["--data-dir", str(data), "--output", str(out), "--format", "pdf",
                 "--count", "1", "--workers", "1", "--seed", "42"]) == 1
    assert "differential bounds" in capsys.readouterr().err
    assert not out.exists()


def test_derived_target_is_omitted_when_any_formula_source_is_missing():
    # D3 finding: a target sampled independently must not be printed under its formula's code when the
    # formula cannot be applied because a source was not selected (for example after the 25-row cap).
    import random
    from scripts.lib.report_composer import ReportComposer

    composer = ReportComposer(str(ROOT / "src/paddle_ocr/dictionaries/data"))
    for seed in range(20):
        _, rows = composer._ce.generate_correlated_report(["718-7", "785-6", "786-4", "787-2"], random.Random(seed))
        assert set(rows) == {"718-7"}  # MCH lacks RBC, MCHC lacks HCT, MCV lacks HCT and RBC
        _, rows = composer._ce.generate_correlated_report(["718-7", "789-8", "785-6", "4544-3"], random.Random(seed))
        # With every source present the targets are calculated (the engine also inserts MCHC and MCV).
        assert {"718-7", "789-8", "785-6", "4544-3"} <= set(rows)


def test_composed_reports_never_print_a_derived_target_without_its_sources():
    from scripts.lib.correlation_engine import DERIVED_FORMULAS
    from scripts.lib.report_composer import ReportComposer

    composer = ReportComposer(str(ROOT / "src/paddle_ocr/dictionaries/data"))
    reports = composer.compose_batch(2000, seed=42)
    seen = 0
    for report in reports:
        codes = {test.loinc for _, tests in report.panels for test in tests}
        for formula in DERIVED_FORMULAS:
            if formula.target_loinc in codes:
                seen += 1
                assert set(formula.source_loincs) <= codes, (report.report_id, formula.target_loinc)
    assert seen > 1000
