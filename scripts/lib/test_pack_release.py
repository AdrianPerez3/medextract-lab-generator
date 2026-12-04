"""D4: the reviewed routine pack route (allowlist -> verified measurement policies -> compiled pack v2)."""

import copy
import csv
import hashlib
import json

import pytest

from scripts.lib import build_terminology

BASE = dict(STATUS="ACTIVE", CLASSTYPE="1", ORDER_OBS="Both", PanelType="", TIME_ASPCT="Pt",
            EXTERNAL_COPYRIGHT_NOTICE="", EXTERNAL_COPYRIGHT_LINK="", SCALE_TYP="Qn", METHOD_TYP="", FORMULA="",
            CLASS="CHEM", SYSTEM="Ser/Plas")
ROWS = [
    dict(LOINC_NUM="2345-7", COMPONENT="Glucose", PROPERTY="MCnc", EXAMPLE_UCUM_UNITS="mg/dL", name="Glucose mass fixture"),
    dict(LOINC_NUM="14749-6", COMPONENT="Glucose", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L",
         name="Glucose substance fixture"),
    dict(LOINC_NUM="3016-3", COMPONENT="Thyrotropin", PROPERTY="ACnc", EXAMPLE_UCUM_UNITS="m[IU]/L", name="TSH fixture"),
    dict(LOINC_NUM="2532-0", COMPONENT="Lactate dehydrogenase", PROPERTY="CCnc", EXAMPLE_UCUM_UNITS="U/L",
         STATUS="DISCOURAGED", name="LDH discouraged fixture"),
    dict(LOINC_NUM="14804-9", COMPONENT="Lactate dehydrogenase", PROPERTY="CCnc", EXAMPLE_UCUM_UNITS="U/L",
         METHOD_TYP="Reaction: lactate to pyruvate", name="LDH fixture"),
    dict(LOINC_NUM="2951-2", COMPONENT="Sodium", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L", name="Sodium fixture"),
    dict(LOINC_NUM="2075-0", COMPONENT="Chloride", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L", name="Chloride fixture"),
    dict(LOINC_NUM="1963-8", COMPONENT="Bicarbonate", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L",
         name="Bicarbonate fixture"),
    dict(LOINC_NUM="10466-1", COMPONENT="Anion gap", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L",
         METHOD_TYP="Calculated.3Ions", name="Anion gap fixture"),
    dict(LOINC_NUM="33037-3", COMPONENT="Anion gap", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L",
         METHOD_TYP="Calculated", name="Anion gap without engine formula fixture"),
    dict(LOINC_NUM="2028-9", COMPONENT="Carbon dioxide", PROPERTY="SCnc", EXAMPLE_UCUM_UNITS="mmol/L",
         ORDER_OBS="Order", name="Order-only fixture"),
    dict(LOINC_NUM="788-0", COMPONENT="Erythrocyte distribution width", PROPERTY="DistWidth", EXAMPLE_UCUM_UNITS="%",
         SYSTEM="RBC", CLASS="HEM/BC", METHOD_TYP="Automated count",
         FORMULA="SD of red cell size distribution/MCV", name="RDW fixture"),
    dict(LOINC_NUM="1558-6", COMPONENT="Glucose", PROPERTY="MCnc", EXAMPLE_UCUM_UNITS="mg/dL",
         name="Canine glucose fixture"),
    dict(LOINC_NUM="5803-2", COMPONENT="pH", PROPERTY="LsCnc", EXAMPLE_UCUM_UNITS="", SCALE_TYP="Ord",
         SYSTEM="Urine", name="Ordinal fixture"),
]
ANSWER_LISTS = [("LL1", "LA1"), ("LL1", "LA2"), ("LL2", "LA3")]
ANSWER_LINKS = [("5803-2", "LL1", "NORMATIVE"), ("5803-2", "LL2", "EXAMPLE")]


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def release(tmp_path, monkeypatch):
    from scripts.lib import routine_pack

    root = tmp_path / "release"
    header = [*BASE, "LOINC_NUM", "COMPONENT", "PROPERTY", "EXAMPLE_UCUM_UNITS", "SHORTNAME", "LONG_COMMON_NAME",
              "DisplayName", "COMMON_TEST_RANK"]
    rows = []
    for row in ROWS:
        name = row["name"]
        rows.append({**BASE, **{k: v for k, v in row.items() if k != "name"}, "SHORTNAME": name,
                     "LONG_COMMON_NAME": name, "DisplayName": name, "COMMON_TEST_RANK": "1"})
    _write_csv(root / build_terminology.TABLE, header, rows)
    for filename in build_terminology.VARIANTS.values():
        _write_csv(root / filename, ["LOINC_NUM"], [])
    _write_csv(root / routine_pack.ANSWER_LIST, ["AnswerListId", "AnswerStringId"],
               [{"AnswerListId": a, "AnswerStringId": b} for a, b in ANSWER_LISTS])
    _write_csv(root / routine_pack.ANSWER_LINK, ["LoincNumber", "AnswerListId", "AnswerListLinkType"],
               [{"LoincNumber": a, "AnswerListId": b, "AnswerListLinkType": c} for a, b, c in ANSWER_LINKS])
    digest = lambda name: hashlib.sha256((root / name).read_bytes()).hexdigest()
    monkeypatch.setattr(build_terminology, "DIGESTS",
                        {name: digest(name) for name in (build_terminology.TABLE, *build_terminology.VARIANTS.values())})
    monkeypatch.setattr(routine_pack, "ANSWER_DIGESTS",
                        {name: digest(name) for name in (routine_pack.ANSWER_LIST, routine_pack.ANSWER_LINK)})
    return root


def _entry(code, ucum, low, high, **extra):
    row = next(r for r in ROWS if r["LOINC_NUM"] == code)
    axes = {"component": row["COMPONENT"], "property": row["PROPERTY"], "time": "Pt",
            "system": row.get("SYSTEM", "Ser/Plas"), "scale": row.get("SCALE_TYP", "Qn"),
            "method": row.get("METHOD_TYP", "")}
    item = {"family": "chemistry", "axes": axes, "result_kind": "quantity", "ucum": ucum,
            "envelope": {"min": low, "max": high}, "thresholds": None, "basis": "test fixture",
            "calculation": None, "review": "engineering"}
    item.update(extra)
    return item


def _allowlist(**changes):
    entries = {
        "2345-7": _entry("2345-7", "mg/dL", "30", "400", thresholds={"ref_low": "70", "ref_high": "105"}),
        "14749-6": _entry("14749-6", "mmol/L", "1.7", "22.0"),
        "3016-3": _entry("3016-3", "m[IU]/L", "0.01", "50"),
        "2951-2": _entry("2951-2", "mmol/L", "120", "160"),
        "2075-0": _entry("2075-0", "mmol/L", "85", "120"),
        "1963-8": _entry("1963-8", "mmol/L", "8", "45"),
        "10466-1": _entry("10466-1", "mmol/L", "0", "40",
                          calculation={"sources": ["2951-2", "2075-0", "1963-8"], "rule": "Na - (Cl + HCO3)"}),
        "14804-9": _entry("14804-9", "U/L", "60", "2000"),
    }
    data = {"allowlist_schema_version": 1, "pack_id": "routine-test", "pack_revision": 1, "loinc_version": "2.82",
            "review_date": "2026-11-30", "status": "test fixture",
            "rights": {"loinc": "LOINC License 5.8", "values": "project-authored synthetic values"},
            "entries": entries,
            "panels": [{"id": "electrolytes", "name_es": "Ionograma", "name_en": "Electrolytes",
                        "members": ["2951-2", "2075-0", "1963-8", "10466-1"], "required": ["2951-2"]}],
            "reviewed_exclusions": {}}
    for key, value in changes.items():
        data[key] = value
    return data


def _build(tmp_path, release, data, name="pack"):
    from scripts.lib import routine_pack

    path = tmp_path / f"{name}-allowlist.json"
    path.write_text(json.dumps(data, indent=1))
    return routine_pack.build_routine_pack(release, path, tmp_path / name)


def _policies(pack):
    return json.loads((pack / "measurement_policies.json").read_bytes())


def test_release_pack_compiles_verified_policies_and_coverage(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    _build(tmp_path, release, _allowlist())
    pack = tmp_path / "pack"
    resolved = resolve_input_pack(pack)
    policies = _policies(pack)
    assert set(policies["admitted"]) == {"2345-7", "14749-6", "3016-3", "2951-2", "2075-0", "1963-8", "10466-1",
                                         "14804-9"} == {d["loinc"] for d in resolved.receipt["decisions"]
                                                        if d["status"] == "admitted"}
    glucose = policies["admitted"]["2345-7"]
    assert glucose["ucum"] == "mg/dL" and glucose["thresholds"] == {"ref_low": "70", "ref_high": "105"}
    assert glucose["axes"]["property"] == "MCnc" and glucose["rounding"] == "magnitude_based"
    assert policies["admitted"]["10466-1"]["calculation"]["engine_formula"] == "Anion gap = Na - (Cl + HCO3)"
    coverage = json.loads((pack / "coverage.json").read_bytes())
    assert coverage["admitted_codes"] == 8 and coverage["calculated"] == 1 and coverage["by_unit"]["mmol/L"] == 5
    assert coverage["distinct_component_specimen_method"] == 7  # glucose mass and substance share one
    assert resolved.values.get_ref_range("2345-7") == (70.0, 105.0)


def test_release_pack_retains_the_exact_official_long_common_name(tmp_path, release):
    data = _allowlist()
    data["entries"]["2345-7"]["LONG_COMMON_NAME"] = "Glucose mass fixture"
    _build(tmp_path, release, data)
    packed = json.loads((tmp_path / "pack" / "routine_allowlist.json").read_bytes())
    assert packed["entries"]["2345-7"]["LONG_COMMON_NAME"] == "Glucose mass fixture"


@pytest.mark.parametrize(("value", "reason"), [
    ("Glucose substance fixture", "must match the pinned release"),
    ("", "must be a non-empty string"),
    (0, "must be a non-empty string"),
])
def test_release_pack_rejects_an_invalid_official_long_common_name(tmp_path, release, value, reason):
    data = _allowlist()
    data["entries"]["2345-7"]["LONG_COMMON_NAME"] = value
    with pytest.raises(ValueError, match=rf"2345-7.*LONG_COMMON_NAME {reason}"):
        _build(tmp_path, release, data)
    assert not (tmp_path / "pack").exists()


def test_release_pack_quarantines_changed_axes_and_inactive_terms(tmp_path, release):
    data = _allowlist()
    entries = data["entries"]
    entries["14749-6"]["axes"]["property"] = "MCnc"           # recorded axis differs from the release
    entries["14804-9"]["axes"]["method"] = "Reaction: pyruvate to lactate"  # method changed across releases
    entries["2532-0"] = _entry("2532-0", "U/L", "60", "2000")  # discouraged in 2.82
    entries["2028-9"] = _entry("2028-9", "mmol/L", "8", "45")  # order-only term used as a result
    _build(tmp_path, release, data)
    excluded = _policies(tmp_path / "pack")["excluded"]
    assert excluded["14749-6"]["reason"] == "axes_changed: property MCnc != release SCnc"
    assert excluded["14804-9"]["reason"].startswith("axes_changed: method")
    assert excluded["2532-0"]["reason"] == "inactive_term: release status DISCOURAGED"
    assert excluded["2028-9"]["reason"] == "order_only_term: ORDER_OBS Order"
    assert {item["stage"] for item in excluded.values()} == {"quarantine"}


def test_release_pack_blocks_ambiguous_or_unlicensed_alias(tmp_path, release):
    data = _allowlist()
    data["entries"]["2345-7"]["aliases"] = [{"text": "Glucosa", "locale": "es", "provenance": "project"}]
    data["entries"]["14749-6"]["aliases"] = [{"text": "glucosa", "locale": "es", "provenance": "project"}]
    with pytest.raises(ValueError, match="ambiguous alias"):
        _build(tmp_path, release, data, "a")
    data = _allowlist()
    data["entries"]["14749-6"]["aliases"] = [{"text": "Glucose mass fixture", "locale": "en", "provenance": "project"}]
    with pytest.raises(ValueError, match="ambiguous alias"):
        _build(tmp_path, release, data, "b")
    data = _allowlist()
    data["entries"]["2345-7"]["aliases"] = [{"text": "Glu", "locale": "es", "provenance": "vendor catalogue"}]
    with pytest.raises(ValueError, match="unlicensed alias"):
        _build(tmp_path, release, data, "c")


def test_release_pack_checks_answer_binding_and_panel_membership(tmp_path, release):
    coded = {**_entry("5803-2", "", "0", "1"), "result_kind": "coded", "envelope": None,
             "answers": {"list": "LL1", "codes": ["LA1", "LA2"]}}
    data = _allowlist()
    data["entries"]["5803-2"] = copy.deepcopy(coded)
    data["entries"]["5803-2"]["answers"]["codes"] = ["LA1", "LA3"]
    with pytest.raises(ValueError, match="not a member"):
        _build(tmp_path, release, data, "a")
    data["entries"]["5803-2"]["answers"] = {"list": "LL2", "codes": ["LA3"]}
    with pytest.raises(ValueError, match="normative"):
        _build(tmp_path, release, data, "b")
    data["entries"]["5803-2"] = copy.deepcopy(coded)
    data["entries"]["1963-8"]["axes"]["system"] = "Bld"  # quarantines a non-required member (and the anion gap)
    data["panels"].append({"id": "lost", "name_es": "Perdido", "name_en": "Lost", "members": ["2951-2", "2028-9"],
                           "required": ["2028-9"]})
    data["entries"]["2028-9"] = _entry("2028-9", "mmol/L", "8", "45")
    _build(tmp_path, release, data, "c")
    policies = _policies(tmp_path / "c")
    assert policies["excluded"]["5803-2"]["reason"] == "unsupported_result_kind: coded results are not emitted by the v2 runtime"
    assert policies["dropped_panels"] == {"lost": "required member 2028-9 excluded"}
    panels = json.loads((tmp_path / "c" / "panel_definitions.json").read_bytes())["panels"]
    assert panels == [{"id": "electrolytes", "name_en": "Electrolytes", "name_es": "Ionograma",
                       "members": ["2951-2", "2075-0"]}]
    data["panels"][0]["members"].append("9999-9")
    with pytest.raises(ValueError, match="unknown code"):
        _build(tmp_path, release, data, "d")


def test_release_pack_digest_replays(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    _build(tmp_path, release, _allowlist(), "first")
    _build(tmp_path, release, _allowlist(), "second")
    first, second = (sorted((p.name, p.read_bytes()) for p in (tmp_path / n).iterdir()) for n in ("first", "second"))
    assert first == second
    pack = tmp_path / "first"
    policies = _policies(pack)
    policies["admitted"]["2345-7"]["ucum"] = "mmol/L"
    (pack / "measurement_policies.json").write_bytes((json.dumps(policies, sort_keys=True, indent=1) + "\n").encode())
    _rehash(pack)
    with pytest.raises(ValueError, match="measurement polic"):
        resolve_input_pack(pack)


def test_glucose_mass_and_substance_concentration_stay_distinct(tmp_path, release):
    _build(tmp_path, release, _allowlist())
    admitted = _policies(tmp_path / "pack")["admitted"]
    assert (admitted["2345-7"]["ucum"], admitted["14749-6"]["ucum"]) == ("mg/dL", "mmol/L")
    assert (admitted["2345-7"]["envelope"], admitted["14749-6"]["envelope"]) == (
        {"min": "30", "max": "400"}, {"min": "1.7", "max": "22.0"})
    data = _allowlist()
    data["entries"]["2345-7"]["ucum"] = "mmol/L"
    with pytest.raises(ValueError, match="incompatible with property MCnc"):
        _build(tmp_path, release, data, "wrong")


def test_arbitrary_unit_conversion_is_forbidden(tmp_path, release):
    data = _allowlist()
    data["entries"]["3016-3"]["ucum"] = "u[IU]/mL"
    with pytest.raises(ValueError, match="arbitrary unit"):
        _build(tmp_path, release, data)


def test_expired_third_party_permission_quarantines_the_entry(tmp_path, release):
    data = _allowlist()
    data["entries"]["3016-3"]["sources"] = [{"name": "Vendor reference", "licence": "permission letter",
                                             "expires": "2026-01-01"}]
    data["entries"]["14804-9"]["sources"] = [{"name": "Vendor reference", "licence": "permission letter",
                                              "expires": "2027-01-01"}]
    _build(tmp_path, release, data)
    policies = _policies(tmp_path / "pack")
    assert policies["excluded"]["3016-3"]["reason"] == "expired_permission: Vendor reference expired 2026-01-01"
    assert "14804-9" in policies["admitted"]


def test_calculated_terms_need_the_engine_formula_and_admitted_sources(tmp_path, release):
    data = _allowlist()
    data["entries"]["33037-3"] = _entry("33037-3", "mmol/L", "0", "40",
                                        calculation={"sources": ["2951-2", "2075-0"], "rule": "no engine formula"})
    data["entries"]["1963-8"]["axes"]["scale"] = "Ord"  # quarantine a source of the anion gap
    _build(tmp_path, release, data)
    excluded = _policies(tmp_path / "pack")["excluded"]
    assert excluded["33037-3"]["reason"] == "calculated_without_engine_formula"
    assert excluded["10466-1"]["reason"] == "calculation_source_excluded: 1963-8"
    data = _allowlist()
    data["entries"]["10466-1"]["calculation"]["sources"] = ["2951-2", "2075-0"]
    with pytest.raises(ValueError, match="engine formula"):
        _build(tmp_path, release, data, "mismatch")
    data = _allowlist()
    data["entries"]["10466-1"]["calculation"] = None
    with pytest.raises(ValueError, match="calculated"):
        _build(tmp_path, release, data, "undeclared")


def test_thresholds_must_lie_inside_the_envelope(tmp_path, release):
    data = _allowlist()
    data["entries"]["2345-7"]["thresholds"] = {"ref_low": "20", "ref_high": "105"}
    with pytest.raises(ValueError, match="threshold"):
        _build(tmp_path, release, data)


def test_allowlist_schema_rejects_unknown_fields_and_conflicts(tmp_path, release):
    data = _allowlist()
    data["entries"]["2345-7"]["conversion"] = {"to": "mmol/L"}
    with pytest.raises(ValueError, match="unexpected"):
        _build(tmp_path, release, data, "a")
    data = _allowlist(reviewed_exclusions={"2345-7": "both admitted and excluded"})
    with pytest.raises(ValueError, match="both"):
        _build(tmp_path, release, data, "b")


def test_routine_pack_generates_and_validates(tmp_path, release):
    import generate_complete_synthetic as generator
    from scripts.validate_synthetic_dataset import main as validate

    _build(tmp_path, release, _allowlist())
    output = tmp_path / "run"
    assert generator.main(["--terminology-pack", str(tmp_path / "pack"), "--count", "2", "--seed", "7",
                           "--workers", "1", "--format", "pdf", "--output", str(output)]) == 0
    assert validate(["--dataset", str(output), "--terminology-pack", str(tmp_path / "pack"),
                     "--expected-count", "2", "--verify-source"]) == 0


def test_cli_profile_routine_builds_the_pack(tmp_path, release):
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps(_allowlist()))
    assert build_terminology.main(["--release", str(release), "--profile", "routine", "--allowlist", str(path),
                                   "--output-pack", str(tmp_path / "cli-pack")]) == 0
    assert (tmp_path / "cli-pack" / "measurement_policies.json").exists()


def test_a_code_refused_at_admission_is_reported_not_lost(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    data = _allowlist()
    data["entries"]["1558-6"] = _entry("1558-6", "mg/dL", "30", "400")
    _build(tmp_path, release, data)
    policies = _policies(tmp_path / "pack")
    assert policies["excluded"]["1558-6"] == {"stage": "admission",
                                              "reason": "Veterinary context excluded by simulation policy"}
    assert "1558-6" not in policies["admitted"]
    resolve_input_pack(tmp_path / "pack")


def test_the_unit_map_covers_every_property_in_the_bundled_allowlist():
    from scripts.lib.routine_pack import PROPERTY_UNITS, load_allowlist

    data, _ = load_allowlist()
    for code, entry in data["entries"].items():
        assert entry["ucum"] in PROPERTY_UNITS.get(entry["axes"]["property"], set()), code


def test_every_bundled_routine_entry_has_an_official_long_common_name():
    from scripts.lib.routine_pack import load_allowlist

    data, _ = load_allowlist()
    assert all(entry["LONG_COMMON_NAME"].strip() for entry in data["entries"].values())


def test_a_release_formula_from_internal_quantities_is_not_a_calculation_from_reported_results(tmp_path, release):
    data = _allowlist()
    data["entries"]["788-0"] = _entry("788-0", "%", "6.0", "24.0")
    _build(tmp_path, release, data)
    assert "788-0" in _policies(tmp_path / "pack")["admitted"]


def test_bundled_panel_names_avoid_accented_capitals_the_renderer_cannot_fit():
    # The PDF renderer sizes a section heading box from the font ascent; an accented capital (Ó in "Fórmula")
    # rises above it and fails the native heading-area check. Built-in panels are written without accents too.
    import unicodedata
    from scripts.lib.routine_pack import load_allowlist

    data, _ = load_allowlist()
    for panel in data["panels"]:
        accented = [ch for ch in panel["name_es"] if ch.isupper() and unicodedata.decomposition(ch)]
        assert not accented, (panel["id"], accented)


def _rehash(pack):
    """Restate SHA256SUMS for edited members, in the pack's own LF format on every platform."""
    members = sorted(pack.iterdir(), key=lambda path: path.name)
    manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in members
                       if p.name != "SHA256SUMS")
    (pack / "SHA256SUMS").write_bytes(manifest.encode("ascii"))


def _retamper(pack, name, data):
    (pack / name).write_bytes((json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    _rehash(pack)


def test_loading_rejects_a_policy_edit_that_leaves_coverage_unchanged(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    _build(tmp_path, release, _allowlist())
    pack = tmp_path / "pack"
    policies = _policies(pack)
    policies["admitted"]["2345-7"]["thresholds"] = {"ref_low": "60", "ref_high": "105"}
    _retamper(pack, "measurement_policies.json", policies)
    with pytest.raises(ValueError, match="disagree with the resolved pack"):
        resolve_input_pack(pack)


def test_loading_rejects_edited_coverage(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    _build(tmp_path, release, _allowlist())
    pack = tmp_path / "pack"
    coverage = json.loads((pack / "coverage.json").read_bytes())
    coverage["admitted_codes"] += 1
    _retamper(pack, "coverage.json", coverage)
    with pytest.raises(ValueError, match="coverage.json differs"):
        resolve_input_pack(pack)


def test_the_value_generator_rejects_thresholds_outside_the_envelope(tmp_path, monkeypatch):
    from scripts.lib import value_generator as values

    terms = {"2345-7": {"scale": "Qn", "property": "MCnc", "units": ["mg/dL"], "names": {"en": ["Glucose fixture"]}}}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    good = {"2345-7": {"unit": "mg/dL", "min": 30, "max": 400, "ref_low": 70, "ref_high": 105}}
    assert values.ValueGenerator("r.json", "", strict_input_ranges=True, terms=terms, ranges=good,
                                 pack_thresholds=True).get_ref_range("2345-7") == (70.0, 105.0)
    for bad in ({"ref_low": 20, "ref_high": 105}, {"ref_low": 105, "ref_high": 70}, {"ref_low": 70}):
        ranges = {"2345-7": {"unit": "mg/dL", "min": 30, "max": 400, **bad}}
        with pytest.raises(ValueError, match="threshold"):
            values.ValueGenerator("r.json", "", strict_input_ranges=True, terms=terms, ranges=ranges,
                                  pack_thresholds=True)


# -- independent review findings (Day 15) ---------------------------------------------------------------

def _tamper_policies(pack, edit):
    from scripts.lib.routine_pack import coverage_of

    policies = _policies(pack)
    edit(policies)
    _retamper(pack, "measurement_policies.json", policies)
    _retamper(pack, "coverage.json", coverage_of(policies))


@pytest.mark.parametrize("label, edit", (
    ("calculation removed", lambda p: p["admitted"]["10466-1"].update(calculation=None)),
    ("family edited", lambda p: p["admitted"]["2345-7"].update(family="hematology")),
    ("basis edited", lambda p: p["admitted"]["2345-7"].update(basis="sourced reference interval")),
    ("extra key", lambda p: p["admitted"]["2345-7"].update(note="anything")),
    ("exclusion deleted", lambda p: p["excluded"].pop("2532-0")),
    ("admitted code listed as excluded", lambda p: p["excluded"].update({"2345-7": {"stage": "quarantine", "reason": "x"}})),
    ("dropped panel invented", lambda p: p["dropped_panels"].update({"electrolytes": "no reason"})),
    ("status edited", lambda p: p.update(status="laboratory reviewed")),
))
def test_loading_recomputes_every_policy_field_from_the_bundled_allowlist(tmp_path, release, label, edit):
    from scripts.lib.input_pack import resolve_input_pack

    data = _allowlist()
    data["entries"]["2532-0"] = _entry("2532-0", "U/L", "60", "2000")
    _build(tmp_path, release, data)
    pack = tmp_path / "pack"
    resolve_input_pack(pack)
    _tamper_policies(pack, edit)
    with pytest.raises(ValueError, match="disagree with the resolved pack"):
        resolve_input_pack(pack)


def test_version_1_packs_ignore_display_thresholds_as_before(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "reference_ranges.json").write_text(
        '{"2345-7":{"unit":"mg/dL","min":30,"max":400,"ref_low":70,"ref_high":105},'
        '"14749-6":{"unit":"mmol/L","min":1.7,"max":22.0,"ref_low":3.0}}')
    (inputs / "loinc_metadata.json").write_text("{}")
    (inputs / "panel_definitions.json").write_text('{"panels":[]}')
    assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                   "--output-pack", str(tmp_path / "v1")]) == 0
    resolved = resolve_input_pack(tmp_path / "v1")
    assert all("simulation_thresholds" not in item for item in resolved.receipt["decisions"])
    assert resolved.values.simulation_thresholds("2345-7") is None


def test_a_calculation_whose_source_is_reviewed_out_or_absent_is_quarantined(tmp_path, release):
    data = _allowlist(reviewed_exclusions={"1963-8": "bicarbonate reviewed out"})
    del data["entries"]["1963-8"]
    data["panels"][0]["members"].remove("1963-8")
    _build(tmp_path, release, data, "reviewed")
    excluded = _policies(tmp_path / "reviewed")["excluded"]
    assert excluded["10466-1"]["reason"] == "calculation_source_excluded: 1963-8"
    data = _allowlist()
    del data["entries"]["1963-8"]
    data["panels"][0]["members"].remove("1963-8")
    _build(tmp_path, release, data, "absent")
    assert _policies(tmp_path / "absent")["excluded"]["10466-1"]["reason"] == "calculation_source_excluded: 1963-8"


def test_duplicate_allowlist_keys_are_rejected(tmp_path, release):
    from scripts.lib import routine_pack

    path = tmp_path / "duplicate.json"
    text = json.dumps(_allowlist())
    path.write_text(text.replace('"entries": {', '"entries": {"2345-7": {}, ', 1))
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        routine_pack.build_routine_pack(release, path, tmp_path / "out")


def test_a_version_2_pack_without_its_routine_files_is_rejected_clearly(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    _build(tmp_path, release, _allowlist())
    pack = tmp_path / "pack"
    for name in ("measurement_policies.json", "coverage.json", "routine_allowlist.json"):
        (pack / name).unlink()
    _retamper(pack, "exclusions.json", {})
    with pytest.raises(ValueError, match="version 2"):
        resolve_input_pack(pack)
    _build(tmp_path, release, _allowlist(), "malformed")
    _retamper(tmp_path / "malformed", "measurement_policies.json", ["not", "an", "object"])
    with pytest.raises(ValueError):
        resolve_input_pack(tmp_path / "malformed")


def test_a_permission_that_expired_since_review_stops_the_build(tmp_path, release):
    from datetime import date
    from scripts.lib import routine_pack

    data = _allowlist()
    data["entries"]["3016-3"]["sources"] = [{"name": "Vendor reference", "licence": "permission letter",
                                             "expires": "2027-01-01"}]
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps(data))
    routine_pack.build_routine_pack(release, path, tmp_path / "ok", today=date(2026, 12, 1))
    with pytest.raises(ValueError, match="expired since review"):
        routine_pack.build_routine_pack(release, path, tmp_path / "late", today=date(2027, 6, 1))


def test_pack_runs_fingerprint_the_routine_pack_module():
    import generate_complete_synthetic as generator

    assert "scripts/lib/routine_pack.py" in generator.PACK_GENERATOR_SOURCES


def test_loading_rejects_an_edited_bundled_allowlist(tmp_path, release):
    from scripts.lib.input_pack import resolve_input_pack

    _build(tmp_path, release, _allowlist())
    pack = tmp_path / "pack"
    allowlist = json.loads((pack / "routine_allowlist.json").read_bytes())
    allowlist["status"] = "laboratory reviewed"
    _retamper(pack, "routine_allowlist.json", allowlist)
    _tamper_policies(pack, lambda p: p.update(status="laboratory reviewed",
                                              allowlist_sha256=hashlib.sha256(
                                                  (pack / "routine_allowlist.json").read_bytes()).hexdigest()))
    with pytest.raises(ValueError, match="differs from the pack policy digest"):
        resolve_input_pack(pack)
