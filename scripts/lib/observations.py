"""Typed schema-v3 lab observations, independent of report presentation."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from decimal import Decimal
import re
from typing import ClassVar, Literal


@dataclass(frozen=True, slots=True)
class Quantity:
    kind: ClassVar[Literal["quantity"]] = "quantity"
    decimal: Decimal
    ucum: str

    def __post_init__(self):
        _check_decimal(self.decimal, "result.decimal")
        _text(self.ucum, "result.ucum")


@dataclass(frozen=True, slots=True)
class Censored:
    kind: ClassVar[Literal["censored"]] = "censored"
    comparator: Literal["<", "<=", ">", ">="]
    limit_decimal: Decimal
    ucum: str
    limit_policy_id: str

    def __post_init__(self):
        if self.comparator not in ("<", "<=", ">", ">="):
            raise ValueError("result.comparator must be one of <, <=, >, >=")
        _check_decimal(self.limit_decimal, "result.limit_decimal")
        _text(self.ucum, "result.ucum")
        _text(self.limit_policy_id, "result.limit_policy_id")


@dataclass(frozen=True, slots=True)
class Coded:
    kind: ClassVar[Literal["coded"]] = "coded"
    answer_code: str
    answer_list_id: str
    answer_system: str
    answer_list_version: str

    def __post_init__(self):
        _text(self.answer_code, "result.answer_code")
        _text(self.answer_list_id, "result.answer_list_id")
        _text(self.answer_system, "result.answer_system")
        _text(self.answer_list_version, "result.answer_list_version")


@dataclass(frozen=True, slots=True)
class Titre:
    kind: ClassVar[Literal["titre"]] = "titre"
    numerator: int
    denominator: int
    dilution_series_id: str
    dilution_series_version: str

    def __post_init__(self):
        _check_positive_integer(self.numerator, "result.numerator")
        _check_positive_integer(self.denominator, "result.denominator")
        _text(self.dilution_series_id, "result.dilution_series_id")
        _text(self.dilution_series_version, "result.dilution_series_version")


@dataclass(frozen=True, slots=True)
class Absent:
    kind: ClassVar[Literal["absent"]] = "absent"
    reason: str
    reason_system: str

    def __post_init__(self):
        _text(self.reason, "result.reason")
        _text(self.reason_system, "result.reason_system")


Result = Quantity | Censored | Coded | Titre | Absent


@dataclass(frozen=True, slots=True)
class Observation:
    observation_id: str
    specimen_id: str
    loinc: str
    loinc_version: str
    catalog_name: str
    effective_at: str
    status: str
    measurement_policy_id: str
    result: Result
    panel_id: str | None = None

    def __post_init__(self):
        for name in _OBSERVATION_TEXT:
            _text(getattr(self, name), name)
        if self.status not in _STATUSES:
            raise ValueError(f"Unknown observation status: {self.status!r}")
        _check_effective_at(self.effective_at)
        if not isinstance(self.result, Result):
            raise ValueError("result must be a typed observation result")
        if self.panel_id is not None:
            _text(self.panel_id, "panel_id")


_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_EFFECTIVE_AT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:T(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]+)?"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9]))?"
)
_STATUSES = frozenset((
    "registered", "preliminary", "final", "amended", "corrected",
    "cancelled", "entered-in-error", "unknown",
))
_OBSERVATION_TEXT = (
    "observation_id", "specimen_id", "loinc", "loinc_version", "catalog_name",
    "effective_at", "status", "measurement_policy_id",
)
_RESULT_TYPES = {model.kind: model for model in (Quantity, Censored, Coded, Titre, Absent)}
_RESULT_FIELDS = {kind: tuple(field.name for field in fields(model)) for kind, model in _RESULT_TYPES.items()}


def _check_fields(record, required, path, optional=()):
    if not isinstance(record, dict):
        raise ValueError(f"{path} must be a JSON object")
    required = set(required)
    missing = required - record.keys()
    if missing:
        raise ValueError(f"Missing fields in {path}: {', '.join(sorted(missing))}")
    unexpected = record.keys() - required - set(optional)
    if unexpected:
        raise ValueError(f"Unexpected fields in {path}: {', '.join(sorted(map(str, unexpected)))}")


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a nonblank string")
    return value


def _parse_decimal(value, path):
    if not isinstance(value, str) or not _DECIMAL.fullmatch(value):
        raise ValueError(f"{path} must be an ASCII decimal string")
    return Decimal(value)


def _check_decimal(value, path):
    if not isinstance(value, Decimal) or not value.is_finite() or value.as_tuple().exponent > 0:
        raise ValueError(f"{path} must be a finite Decimal at its reported precision")


def _check_positive_integer(value, path):
    if type(value) is not int or value < 1:
        raise ValueError(f"{path} must be a positive integer")


def _check_effective_at(value):
    message = "effective_at must be an ISO date or a timestamp with a UTC offset"
    if not _EFFECTIVE_AT.fullmatch(value):
        raise ValueError(message)
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(message) from exc


def _parse_result(record):
    if not isinstance(record, dict):
        raise ValueError("result must be a JSON object")
    kind = _text(record.get("kind"), "result.kind")
    model = _RESULT_TYPES.get(kind)
    if model is None:
        raise ValueError(f"Unknown result.kind: {kind!r}")
    names = _RESULT_FIELDS[kind]
    _check_fields(record, ("kind", *names), "result")
    values = {name: record[name] for name in names}
    for name in ("decimal", "limit_decimal"):
        if name in values:
            values[name] = _parse_decimal(values[name], f"result.{name}")
    return model(**values)


def parse_observation_v3(
    record: dict,
    *,
    dilution_series: Mapping[tuple[str, str], Collection[tuple[int, int]]] | None = None,
) -> Observation:
    """Parse one normalized result and check titre membership if a registry is supplied."""
    _check_fields(record, (*_OBSERVATION_TEXT, "result"), "observation", ("panel_id",))
    if "panel_id" in record:
        _text(record["panel_id"], "panel_id")
    result = _parse_result(record["result"])
    if isinstance(result, Titre) and dilution_series is not None:
        key = (result.dilution_series_id, result.dilution_series_version)
        allowed = dilution_series.get(key)
        if allowed is None:
            raise ValueError(f"Unknown dilution series {key!r}")
        if (result.numerator, result.denominator) not in allowed:
            raise ValueError(f"Titre is outside the declared dilution series {key!r}")
    return Observation(**(record | {"result": result}))


def observation_to_json(observation: Observation) -> dict:
    """Serialize an observation, retaining the precision of the reported decimal."""
    record = {name: getattr(observation, name) for name in _OBSERVATION_TEXT}
    if observation.panel_id is not None:
        record["panel_id"] = observation.panel_id
    result = observation.result
    payload = {"kind": result.kind}
    for name in _RESULT_FIELDS[result.kind]:
        value = getattr(result, name)
        payload[name] = format(value, "f") if isinstance(value, Decimal) else value
    record["result"] = payload
    return record


def join_visible_observations(
    visible: Sequence[dict], normalized: Sequence[Observation],
) -> tuple[Observation, ...]:
    """Link all visible rows in their physical order by observation identity."""
    by_id = {item.observation_id: item for item in normalized}
    if len(by_id) != len(normalized):
        raise ValueError("Duplicate normalized observation_id")
    seen = set()
    ordered = []
    for row in visible:
        if not isinstance(row, dict):
            raise ValueError("Visible result must be a JSON object")
        identifier = _text(row.get("observation_id"), "Visible observation_id")
        if identifier in seen:
            raise ValueError(f"Duplicate visible observation_id {identifier!r}")
        observation = by_id.get(identifier)
        if observation is None:
            raise ValueError(f"Unknown visible observation_id {identifier!r}")
        if row.get("loinc") != observation.loinc:
            raise ValueError(f"Visible LOINC differs for observation_id {identifier!r}")
        seen.add(identifier)
        ordered.append(observation)
    if len(ordered) != len(by_id):
        raise ValueError(f"Missing visible observation_id: {', '.join(sorted(by_id.keys() - seen))}")
    return tuple(ordered)
