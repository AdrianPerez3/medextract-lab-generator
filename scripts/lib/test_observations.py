"""Exercise schema-v3 result variants and row identity with synthetic fixtures."""

import json
from dataclasses import replace
from decimal import Decimal

import pytest

from scripts.lib.observations import (
    Absent, Censored, Coded, Quantity, Titre, join_visible_observations,
    observation_to_json, parse_observation_v3,
)


QUANTITY = {"kind": "quantity", "decimal": "87.40", "ucum": "mg/dL"}
CENSORED = {"kind": "censored", "comparator": "<=", "limit_decimal": "0.050",
            "ucum": "mg/dL", "limit_policy_id": "fixture-limit-v1"}
CODED = {"kind": "coded", "answer_code": "not-detected", "answer_list_id": "binary",
         "answer_system": "urn:medextract:fixture:answers", "answer_list_version": "1"}
TITRE = {"kind": "titre", "numerator": 1, "denominator": 80,
         "dilution_series_id": "fixture-dilutions", "dilution_series_version": "1"}
ABSENT = {"kind": "absent", "reason": "not-performed",
          "reason_system": "http://terminology.hl7.org/CodeSystem/data-absent-reason"}
SERIES = {("fixture-dilutions", "1"): {(1, 40), (1, 80), (1, 160)}}
GLUCOSE = ("2345-7", "Glucose [Mass/volume] in Serum or Plasma")
TERMS = {
    "coded": ("13876-8", "Beta-2 transferrin [Presence] in Body fluid"),
    "titre": ("17857-4", "Rheumatoid factor [Titer] in Serum"),
}


def record(result=QUANTITY, **overrides):
    loinc, name = TERMS.get(result.get("kind"), GLUCOSE)
    return {
        "observation_id": "obs_a", "specimen_id": "specimen_a", "loinc": loinc,
        "loinc_version": "2.82", "catalog_name": name,
        "effective_at": "2030-01-02T08:15:00+01:00", "status": "final",
        "measurement_policy_id": f"fixture-{loinc}-v1",
        "result": dict(result), **overrides,
    }


@pytest.mark.parametrize(("result", "result_type"), [
    (QUANTITY, Quantity), (CENSORED, Censored), (CODED, Coded), (TITRE, Titre), (ABSENT, Absent),
])
def test_v3_quantity_censor_coded_titre_absent_round_trip(result, result_type):
    raw = record(result, panel_id="fixture-panel")
    observation = parse_observation_v3(json.loads(json.dumps(raw)), dilution_series=SERIES)
    assert isinstance(observation.result, result_type)
    assert observation_to_json(observation) == raw


@pytest.mark.parametrize("literal", ["0.00", "-0.0100", "-0.00", "9007199254740993.20"])
def test_v3_reported_decimal_preserves_precision(literal):
    data = record({**QUANTITY, "decimal": literal})
    observation = parse_observation_v3(data)
    assert type(observation.result.decimal) is Decimal
    assert observation.result.decimal.as_tuple() == Decimal(literal).as_tuple()
    assert observation_to_json(observation) == data


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "1E+2"])
def test_v3_direct_quantity_requires_a_reportable_decimal(literal):
    with pytest.raises(ValueError, match=r"result\.decimal"):
        Quantity(Decimal(literal), "mg/dL")


def test_v3_direct_observations_obey_record_invariants():
    with pytest.raises(ValueError, match=r"result\.denominator"):
        Titre(1, 0, "fixture-dilutions", "1")
    with pytest.raises(ValueError, match="effective_at"):
        replace(parse_observation_v3(record()), effective_at="2030-02-30")


@pytest.mark.parametrize("literal", [0.05, True, None, "0,05", " 0.05", "+0.05", "٠.٠٥", "1e-4", "NaN", "Infinity"])
def test_v3_rejects_noncanonical_decimal(literal):
    with pytest.raises(ValueError, match=r"result\.decimal"):
        parse_observation_v3(record({**QUANTITY, "decimal": literal}))


@pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
def test_v3_censored_comparators_are_distinct(comparator):
    data = record({**CENSORED, "comparator": comparator})
    observation = parse_observation_v3(data)
    assert observation.result.comparator == comparator
    assert observation.result.limit_decimal == Decimal("0.050")
    assert observation_to_json(observation) == data


@pytest.mark.parametrize("result", [
    {**QUANTITY, "comparator": "<"},
    {**CENSORED, "decimal": "0.001"},
    {**ABSENT, "decimal": "0"},
    {**CODED, "numerator": 1},
    {**TITRE, "ucum": "1"},
])
def test_v3_rejects_cross_kind_fields(result):
    with pytest.raises(ValueError, match="Unexpected fields in result"):
        parse_observation_v3(record(result))


def test_v3_unknown_result_kind_is_rejected():
    with pytest.raises(ValueError, match="Unknown result.kind"):
        parse_observation_v3(record({"kind": "untyped", "value": "87.40"}))


@pytest.mark.parametrize("comparator", ["≤", "=", "ad", "", False])
def test_v3_rejects_out_of_contract_comparators(comparator):
    with pytest.raises(ValueError, match=r"result\.comparator"):
        parse_observation_v3(record({**CENSORED, "comparator": comparator}))


@pytest.mark.parametrize("denominator", [True, 0, -80, 80.0, "80"])
def test_v3_titre_requires_positive_integer_components(denominator):
    with pytest.raises(ValueError, match=r"result\.denominator"):
        parse_observation_v3(record({**TITRE, "denominator": denominator}))


def test_v3_titre_must_match_resolved_versioned_series():
    with pytest.raises(ValueError, match="outside the declared dilution series"):
        parse_observation_v3(record({**TITRE, "denominator": 81}), dilution_series=SERIES)
    with pytest.raises(ValueError, match="Unknown dilution series"):
        parse_observation_v3(record({**TITRE, "dilution_series_version": "2"}), dilution_series=SERIES)


@pytest.mark.parametrize("effective_at", ["2030-02-30", "2030-01-02T08:15:00", "2030-01-02T08:15:00+00:60"])
def test_v3_rejects_invalid_effective_dates(effective_at):
    with pytest.raises(ValueError, match="effective_at"):
        parse_observation_v3(record(effective_at=effective_at))


def test_v3_absence_preserves_lifecycle_and_day_precision():
    data = record(ABSENT, status="cancelled", effective_at="2030-01-02")
    assert observation_to_json(parse_observation_v3(data)) == data
    assert parse_observation_v3(record(CODED)).result.kind == "coded"


@pytest.fixture
def repeated_loinc():
    first = parse_observation_v3(record())
    second = parse_observation_v3(record(CENSORED, observation_id="obs_b", specimen_id="specimen_b",
                                        effective_at="2030-01-02T09:15:00+01:00"))
    rows = [
        {"observation_id": "obs_b", "loinc": "2345-7", "value": "≤0,050", "unit": "mg/dL"},
        {"observation_id": "obs_a", "loinc": "2345-7", "value": "87,40", "unit": "mg/dL"},
    ]
    return rows, (first, second)


def test_v3_repeated_loinc_joins_by_observation_id(repeated_loinc):
    rows, normalized = repeated_loinc
    joined = join_visible_observations(rows, normalized)
    assert [item.specimen_id for item in joined] == ["specimen_b", "specimen_a"]
    assert [(row["value"], item.result) for row, item in zip(rows, joined, strict=True)] == [
        ("≤0,050", normalized[1].result), ("87,40", normalized[0].result),
    ]


def test_v3_equal_repeats_have_independent_observation_ids():
    first = parse_observation_v3(record())
    second = parse_observation_v3(record(observation_id="obs_repeat"))
    rows = [{"observation_id": item.observation_id, "loinc": item.loinc} for item in (second, first)]
    assert join_visible_observations(rows, (first, second)) == (second, first)


@pytest.mark.parametrize(("change", "message"), [
    ("duplicate-visible", "Duplicate visible observation_id"),
    ("duplicate-normalized", "Duplicate normalized observation_id"),
    ("unknown", "Unknown visible observation_id"),
    ("omitted", "Missing visible observation_id"),
    ("wrong-code", "Visible LOINC differs"),
    ("blank", "observation_id"),
])
def test_v3_rejects_invalid_visible_observation_joins(repeated_loinc, change, message):
    rows, normalized = repeated_loinc
    if change == "duplicate-visible":
        rows[1] = rows[0].copy()
    elif change == "duplicate-normalized":
        normalized = (normalized[0], normalized[0])
    elif change == "unknown":
        rows[0]["observation_id"] = "obs_other"
    elif change == "omitted":
        rows.pop()
    elif change == "wrong-code":
        rows[0]["loinc"] = "2160-0"
    else:
        rows[0]["observation_id"] = ""
    with pytest.raises(ValueError, match=message):
        join_visible_observations(rows, normalized)
