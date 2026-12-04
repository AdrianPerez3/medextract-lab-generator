"""Day 16: coherent routine reports rendered in every locale profile and layout family (schema v3)."""

from decimal import Decimal
import hashlib
import json

import pytest

from scripts.lib.observations import Absent, Quantity

PROFILES = ("es-ES", "es-MX", "en-US")
FAMILIES = ("sectioned-table", "stacked-panel")
DAR = "http://terminology.hl7.org/CodeSystem/data-absent-reason"


def test_the_glossary_covers_every_code_panel_status_and_sex_in_each_profile():
    from scripts.lib.coherent_reports_v3 import ABSENT_REASONS, load_glossary
    from scripts.lib.panel_models import load_policy

    policy = load_policy()
    glossary = load_glossary()
    assert set(glossary) == set(PROFILES)
    for profile, entry in glossary.items():
        assert set(entry["assay_labels"]) == set(policy.analytes), profile
        assert set(entry["panel_titles"]) == set(policy.data["panels"]), profile
        assert set(entry["absent_literals"]) == set(ABSENT_REASONS), profile
        assert set(entry["sex_labels"]) == {"female", "male"}, profile
        for text in (*entry["assay_labels"].values(), *entry["panel_titles"].values(),
                     *entry["absent_literals"].values(), *entry["sex_labels"].values()):
            text.encode("cp1252")  # the base-14 Helvetica encoding has every glyph
    # The Mexican and Spanish profiles use their own terms, not one shared Spanish list.
    assert glossary["es-MX"]["panel_titles"]["cbc"] != glossary["es-ES"]["panel_titles"]["cbc"]


def test_one_case_has_identical_observations_in_every_profile_and_family():
    from scripts.lib.coherent_reports_v3 import case_report

    reports = {profile: case_report("d16", 42, 4) for profile in PROFILES}
    first = reports["es-ES"]
    assert all(report == first for report in reports.values())
    case, case_id, episode_id, observations = first
    assert len(observations) == 26 and case_id != episode_id
    absent = {o.loinc: o.result for o in observations if isinstance(o.result, Absent)}
    assert set(absent) == {"789-8", "4544-3", "785-6", "786-4"}  # index 4 has the RBC count not performed


def test_visible_rows_follow_each_profile_without_changing_the_value():
    from scripts.lib.coherent_reports_v3 import case_report, visible_rows
    from scripts.lib.report_profiles import get_report_profile

    _, _, _, observations = case_report("d16", 42, 0)
    rows = {p: visible_rows(observations, get_report_profile(p)) for p in PROFILES}
    hemoglobin = {p: next(r for r in rows[p] if r["loinc"] == "718-7") for p in PROFILES}
    decimal = next(o for o in observations if o.loinc == "718-7").result.decimal
    assert hemoglobin["es-ES"]["value"] == format(decimal, "f").replace(".", ",")
    assert hemoglobin["es-MX"]["value"] == hemoglobin["en-US"]["value"] == format(decimal, "f")
    assert hemoglobin["es-ES"]["unit"] == "g/dL" and hemoglobin["en-US"]["test_name"] == "Hemoglobin"
    assert {r["panel"] for r in rows["es-MX"]} == {"Biometría hemática", "Química sanguínea", "Perfil de lípidos"}
    assert [r["observation_id"] for r in rows["es-ES"]] == [o.observation_id for o in observations]


@pytest.mark.parametrize("reason, literal", (("not-performed", "Not performed"), ("unknown", "Not determinable"),
                                             ("error", "Calculation error"), ("not-a-number", "Not calculable"),
                                             ("not-applicable", "Not applicable"), ("unsupported", "Not available")))
def test_every_absence_reason_has_its_status_text(reason, literal):
    from scripts.lib.coherent_reports_v3 import case_report, visible_rows
    from scripts.lib.report_profiles import get_report_profile

    _, _, _, observations = case_report("d16", 42, 0)
    edited = [o if o.loinc != "786-4" else type(o)(**{**{f: getattr(o, f) for f in o.__slots__},
                                                      "result": Absent(reason, DAR), "status": "cancelled"})
              for o in observations]
    row = next(r for r in visible_rows(edited, get_report_profile("en-US")) if r["loinc"] == "786-4")
    assert (row["value"], row["unit"]) == (literal, "")


def _generate(tmp_path, profile, family, count=6, name="run"):
    import generate_complete_synthetic as generator

    output = tmp_path / f"{name}-{profile}-{family}"
    assert generator.main(["--schema-version", "3", "--scenario", "coherent-routine-v1", "--report-profile", profile,
                           "--template-family", family, "--count", str(count), "--seed", "42",
                           "--case-namespace", "d16", "--workers", "1", "--format", "pdf", "--output", str(output)]) == 0
    return output


def _validate(root, count):
    from scripts.validate_synthetic_dataset import main as validate

    return validate(["--dataset", str(root), "--expected-count", str(count), "--verify-source"])


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("family", FAMILIES)
def test_each_profile_and_family_renders_and_validates(tmp_path, profile, family):
    root = _generate(tmp_path, profile, family)
    assert _validate(root, 6) == 0
    meta = json.loads((root / "metadata.json").read_bytes())
    assert meta["scenario"] == "coherent-routine-v1" and meta["report_profile"] == profile
    assert {"panel_policy_sha256", "panel_calibration_sha256", "coherent_glossary_sha256"} <= set(meta)


def test_normalized_observations_are_identical_across_all_six_combinations(tmp_path):
    roots = [_generate(tmp_path, profile, family, count=3) for profile in PROFILES for family in FAMILIES]
    for name in ("RPT_000000.json", "RPT_000001.json", "RPT_000002.json"):
        bodies = {(root / "normalized_ground_truth" / name).read_bytes() for root in roots}
        assert len(bodies) == 1, name
    by_profile = {}
    for root, (profile, _) in zip(roots, [(p, f) for p in PROFILES for f in FAMILIES]):
        by_profile.setdefault(profile, set()).add((root / "ground_truth" / "RPT_000000.json").read_bytes())
    # Printed literals depend on the locale profile only: one label set per profile, shared by both layouts.
    assert all(len(bodies) == 1 for bodies in by_profile.values())
    assert len({next(iter(bodies)) for bodies in by_profile.values()}) == 3


@pytest.mark.parametrize("family", FAMILIES)
def test_cumulative_reports_continue_onto_a_second_page_and_others_fit_one(tmp_path, family):
    root = _generate(tmp_path, "en-US", family, count=3)
    records = [json.loads(line) for line in (root / "reports.jsonl").read_text().splitlines()]
    assert [record["result_count"] for record in records] == [26, 26, 52]
    assert records[0]["pages"] == 1 and records[2]["pages"] > 1
    rows = json.loads((root / "ground_truth" / "RPT_000002.json").read_bytes())["results"]
    # Parentheses, not a middle dot: Tesseract read "·" as "-" or ":" on every dated heading.
    assert rows[0]["panel"] == "Complete blood count (01/02/2030)" and rows[-1]["panel"] == "Lipid panel (01/30/2030)"


def test_the_repeat_shows_glucose_measured_after_it_was_not_performed():
    from scripts.lib.coherent_reports_v3 import case_report

    _, _, _, observations = case_report("d16", 42, 5)
    glucose = [o for o in observations if o.loinc == "2345-7"]
    assert [type(o.result).__name__ for o in glucose] == ["Absent", "Quantity"]
    assert glucose[0].effective_at < glucose[1].effective_at and glucose[0].specimen_id != glucose[1].specimen_id


def _rehash(root, relative, data):
    path = root / relative
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = []
    for line in (root / "reports.jsonl").read_text().splitlines():
        record = json.loads(line)
        if relative in record["sha256"]:
            record["sha256"][relative] = digest
        lines.append(json.dumps(record, ensure_ascii=False))
    (root / "reports.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_validator_rejects_a_changed_label_and_a_broken_calculation(tmp_path):
    root = _generate(tmp_path, "es-ES", "sectioned-table", count=2)
    labels = json.loads((root / "ground_truth" / "RPT_000000.json").read_bytes())
    labels["results"][2]["value"] = labels["results"][2]["value"].replace(",", ".")
    _rehash(root, "ground_truth/RPT_000000.json", labels)
    assert _validate(root, 2) != 0
    root = _generate(tmp_path, "en-US", "sectioned-table", count=2, name="calc")
    normalized = json.loads((root / "normalized_ground_truth" / "RPT_000001.json").read_bytes())
    mch = next(item for item in normalized["results"] if item["loinc"] == "785-6")
    mch["result"]["decimal"] = str(Decimal(mch["result"]["decimal"]) + Decimal("1.0"))
    _rehash(root, "normalized_ground_truth/RPT_000001.json", normalized)
    assert _validate(root, 2) != 0


def test_schema_v3_rejects_the_coherent_scenario_with_legacy_options(tmp_path):
    import generate_complete_synthetic as generator

    with pytest.raises(SystemExit):
        generator.main(["--schema-version", "3", "--scenario", "coherent-routine-v1", "--include-correction",
                        "--count", "1", "--case-namespace", "d16", "--format", "pdf", "--output", str(tmp_path / "x")])


def test_the_validator_reruns_the_d3_hard_rules_on_every_visit(tmp_path, monkeypatch):
    # A simulator defect that breaks the MCH formula consistently in producer and validator must still fail.
    from dataclasses import replace
    from scripts.lib import coherent_reports_v3 as coherent

    original = coherent.case_report

    def broken(namespace, seed, index):
        case, case_id, episode_id, observations = original(namespace, seed, index)
        edited = tuple(replace(o, result=Quantity(o.result.decimal + Decimal("2.0"), o.result.ucum))
                       if o.loinc == "785-6" and isinstance(o.result, Quantity) else o for o in observations)
        return case, case_id, episode_id, edited

    monkeypatch.setattr(coherent, "case_report", broken)
    root = _generate(tmp_path, "es-MX", "sectioned-table", count=1)
    from scripts.lib.dataset_integrity_v3 import check_pdf_run

    with pytest.raises(ValueError, match="D3 hard rule derived_formula"):
        check_pdf_run(root, 0, True, include_receipt=False)


@pytest.fixture
def poppler():
    import shutil

    if not shutil.which("pdftotext") or not shutil.which("pdfinfo"):
        pytest.skip("Poppler is not installed")


def _audit(root, count):
    from scripts.audit_evaluation_artifacts import main as audit

    return audit(["dataset", "--dataset", str(root), "--expected-count", str(count), "--pdf-oracle", "poppler"])


@pytest.mark.parametrize("profile, family", (("es-MX", "stacked-panel"), ("en-US", "sectioned-table")))
def test_the_independent_auditor_reads_every_coherent_cell(tmp_path, poppler, capsys, profile, family):
    root = _generate(tmp_path, profile, family, count=3)
    capsys.readouterr()
    assert _audit(root, 3) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checks"]["pdf_cells"]["status"] == "pass" and receipt["observed"]["d3_visits_checked"] == 4
    assert receipt["observed"]["pdf_profile_fields_checked"] > 0


def test_the_independent_auditor_rejects_a_label_outside_the_glossary(tmp_path, poppler, capsys):
    root = _generate(tmp_path, "es-ES", "sectioned-table", count=1)
    labels = json.loads((root / "ground_truth" / "RPT_000000.json").read_bytes())
    labels["results"][1]["test_name"] = "Eritrocitos"  # the Mexican term printed in a Spanish (Spain) report
    _rehash(root, "ground_truth/RPT_000000.json", labels)
    capsys.readouterr()
    assert _audit(root, 1) != 0
    assert "coherent glossary" in capsys.readouterr().out


def test_the_independent_auditor_reruns_the_d3_hard_rules(tmp_path, poppler, capsys):
    # MCH changed consistently in the normalized and printed files: only the hard-rule recheck can see it.
    root = _generate(tmp_path, "en-US", "sectioned-table", count=1)
    normalized = json.loads((root / "normalized_ground_truth" / "RPT_000000.json").read_bytes())
    labels = json.loads((root / "ground_truth" / "RPT_000000.json").read_bytes())
    mch = next(item for item in normalized["results"] if item["loinc"] == "785-6")
    mch["result"]["decimal"] = str(Decimal(mch["result"]["decimal"]) + Decimal("2.0"))
    next(item for item in labels["results"] if item["loinc"] == "785-6")["value"] = mch["result"]["decimal"]
    _rehash(root, "normalized_ground_truth/RPT_000000.json", normalized)
    _rehash(root, "ground_truth/RPT_000000.json", labels)
    capsys.readouterr()
    assert _audit(root, 1) != 0
    assert "D3 hard rule derived_formula" in capsys.readouterr().out


# --- Day 16 review: absences must be justified, and the auditor re-derives the schedule independently ---

def _patched_generate(tmp_path, monkeypatch, edit, profile="en-US", family="sectioned-table", count=3, header=None):
    """Generate with a producer defect injected into case_report (and optionally header_values)."""
    from scripts.lib import coherent_reports_v3 as coherent

    original_case, original_header = coherent.case_report, coherent.header_values

    def case_report(namespace, seed, index):
        case, case_id, episode_id, observations = original_case(namespace, seed, index)
        return case, case_id, episode_id, tuple(edit(index, list(observations)))

    monkeypatch.setattr(coherent, "case_report", case_report)
    if header is not None:
        monkeypatch.setattr(coherent, "header_values", lambda case, profile: header(original_header(case, profile)))
    return _generate(tmp_path, profile, family, count=count)


def _absent(observation, reason):
    from dataclasses import replace

    return replace(observation, result=Absent(reason, DAR), status="cancelled")


def test_the_validator_rejects_an_absence_with_the_wrong_reason(tmp_path, monkeypatch):
    from scripts.lib.dataset_integrity_v3 import check_pdf_run

    def edit(index, observations):  # index 4 has the RBC count not performed; record it as "unknown" instead
        return [_absent(o, "unknown") if index == 4 and o.loinc == "789-8" else o for o in observations]

    root = _patched_generate(tmp_path, monkeypatch, edit, count=5)
    with pytest.raises(ValueError, match="D3 hard rule unjustified_absence fails for 789-8"):
        check_pdf_run(root, 0, True, include_receipt=False)


def _audit_failures(capsys, root, count):
    capsys.readouterr()
    status = _audit(root, count)
    receipt = json.loads(capsys.readouterr().out)
    return status, json.dumps(receipt["failures"], ensure_ascii=False)


def test_the_independent_auditor_rejects_an_unjustified_calculated_absence(tmp_path, monkeypatch, poppler, capsys):
    def edit(index, observations):  # MCHC "not calculable" although HGB and HCT are printed
        return [_absent(o, "not-a-number") if index == 0 and o.loinc == "786-4" else o for o in observations]

    root = _patched_generate(tmp_path, monkeypatch, edit, count=1)
    status, failures = _audit_failures(capsys, root, 1)
    assert status != 0 and "unjustified_absence" in failures and "786-4" in failures


def _drop_second_visit(index, observations):
    return [o for o in observations if o.effective_at == observations[0].effective_at]


def _swap_chemistry(index, observations):
    if index == 0:
        first = next(i for i, o in enumerate(observations) if o.loinc == "2951-2")
        observations[first], observations[first + 1] = observations[first + 1], observations[first]
    return observations


def _unscheduled_absence(index, observations):  # glucose not performed in report 1, outside the declared schedule
    return [_absent(o, "not-performed") if index == 1 and o.loinc == "2345-7" else o for o in observations]


@pytest.mark.parametrize("edit, message", ((_drop_second_visit, "visit schedule"), (_swap_chemistry, "order"),
                                           (_unscheduled_absence, "absence schedule")))
def test_the_independent_auditor_rederives_the_report_schedule(tmp_path, monkeypatch, poppler, capsys, edit, message):
    root = _patched_generate(tmp_path, monkeypatch, edit)
    status, failures = _audit_failures(capsys, root, 3)
    assert status != 0 and message in failures


def test_the_independent_auditor_rederives_the_header_sex_and_age(tmp_path, monkeypatch, poppler, capsys):
    swapped = {"Female": "Male", "Male": "Female"}
    root = _patched_generate(tmp_path, monkeypatch, lambda index, observations: observations, count=1,
                             header=lambda values: (values[0], swapped[values[1]]))
    status, failures = _audit_failures(capsys, root, 1)
    assert status != 0 and '"field": "sex"' in failures


def _edit_json(root, relative, change):
    path = root / relative
    if relative == "reports.jsonl":  # edit the first manifest record only
        lines = path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[0])
        change(record)
        path.write_text("\n".join([json.dumps(record, ensure_ascii=False), *lines[1:]]) + "\n", encoding="utf-8")
        return
    data = json.loads(path.read_bytes())
    change(data)
    if relative.startswith(("ground_truth", "normalized_ground_truth")):
        _rehash(root, relative, data)
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


_DATA_TAMPERS = {
    "policy digest": ("metadata.json", lambda d: d.update(panel_policy_sha256="0" * 64)),
    "glossary digest removed": ("metadata.json", lambda d: d.pop("coherent_glossary_sha256")),
    "coverage": ("coverage_report.json", lambda d: d["loinc_counts"].update({"2345-7": 99})),
    "namespace": ("metadata.json", lambda d: d.update(case_namespace="other")),
    "seed": ("metadata.json", lambda d: d.update(seed=43)),
    "minimum coverage": ("metadata.json", lambda d: d.update(min_loinc_coverage=4)),
    "manifest case id": ("reports.jsonl", lambda d: d.update(case_id="00000000-0000-5000-8000-000000000000")),
    "manifest episode id": ("reports.jsonl", lambda d: d.update(episode_id="00000000-0000-5000-8000-000000000000")),
}


@pytest.mark.parametrize("tamper", sorted(_DATA_TAMPERS))
def test_the_independent_auditor_rejects_data_tampering(tmp_path, poppler, capsys, tamper):
    root = _generate(tmp_path, "es-MX", "stacked-panel", count=3)
    _edit_json(root, *_DATA_TAMPERS[tamper])
    status, failures = _audit_failures(capsys, root, 3)
    assert status != 0, tamper


def test_normalized_rows_are_linked_by_id_so_their_stored_order_is_free(tmp_path, poppler, capsys):
    # The schema-v3 contract (docs/dataset-schema-v3.md): the visible file defines the order and the join is by ID.
    root = _generate(tmp_path, "es-ES", "sectioned-table", count=3)
    for name in ("RPT_000000.json", "RPT_000002.json"):
        _edit_json(root, f"normalized_ground_truth/{name}", lambda d: d["results"].reverse())
    assert _validate(root, 3) == 0
    status, failures = _audit_failures(capsys, root, 3)
    assert status == 0, failures


def test_a_policy_or_glossary_change_during_rendering_stops_the_run(tmp_path, monkeypatch, capsys):
    import generate_complete_synthetic as generator
    from scripts.lib import coherent_reports_v3 as coherent

    calls = []
    original = coherent.provenance

    def changing():
        calls.append(1)
        values = original()
        return values if len(calls) == 1 else {**values, "coherent_glossary_sha256": "0" * 64}

    monkeypatch.setattr(coherent, "provenance", changing)
    status = generator.main(["--schema-version", "3", "--scenario", "coherent-routine-v1", "--report-profile", "es-ES",
                             "--count", "1", "--seed", "42", "--case-namespace", "d16", "--workers", "1",
                             "--format", "pdf", "--output", str(tmp_path / "changed")])
    assert status != 0 and "changed while rendering" in capsys.readouterr().err
