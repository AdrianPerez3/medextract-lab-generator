"""D4: calculated routine results reported only as their formula's result from printed sources."""

import json

import pytest

# (target, unit, sources {code: (unit, value)}, hand-computed exact result)
CASES = [
    ("751-8", "10*3/uL", {"6690-2": ("10*3/uL", 6.79), "770-8": ("%", 55.23)}, 6.79 * 55.23 / 100),
    ("731-0", "10*3/uL", {"6690-2": ("10*3/uL", 6.79), "736-9": ("%", 31.4)}, 6.79 * 31.4 / 100),
    ("742-7", "10*3/uL", {"6690-2": ("10*3/uL", 6.79), "5905-5": ("%", 7.85)}, 6.79 * 7.85 / 100),
    ("711-2", "10*3/uL", {"6690-2": ("10*3/uL", 6.79), "713-8": ("%", 4.12)}, 6.79 * 4.12 / 100),
    ("704-7", "10*3/uL", {"6690-2": ("10*3/uL", 6.79), "706-2": ("%", 0.62)}, 6.79 * 0.62 / 100),
    ("14196-0", "10*3/uL", {"789-8": ("10*6/uL", 4.5), "17849-1": ("%", 1.2)}, 54.0),  # 4.5e6/uL x 1.2 % = 54e3/uL
    ("2501-5", "ug/dL", {"2500-7": ("ug/dL", 300.0), "2498-4": ("ug/dL", 90.0)}, 210.0),
    ("3097-3", "mg/mg{creat}", {"3094-0": ("mg/dL", 14.0), "2160-0": ("mg/dL", 0.9)}, 14.0 / 0.9),
    ("43396-1", "mg/dL", {"2093-3": ("mg/dL", 200.0), "2085-9": ("mg/dL", 50.0)}, 150.0),
    ("9830-1", "{ratio}", {"2093-3": ("mg/dL", 200.0), "2085-9": ("mg/dL", 50.0)}, 4.0),
    ("11054-4", "{ratio}", {"2089-1": ("mg/dL", 120.0), "2085-9": ("mg/dL", 50.0)}, 2.4),
]


def _engine(tmp_path, monkeypatch, units):
    from scripts.lib import value_generator as values
    from scripts.lib.correlation_engine import CorrelationEngine

    terms = {code: {"scale": "Qn", "property": "X", "units": [unit]} for code, unit in units.items()}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps({code: {"min": 0.0001, "max": 100000, "unit": unit} for code, unit in units.items()}))
    return values, CorrelationEngine(values.ValueGenerator(str(path), ""))


def _row(values, value, unit):
    return values.GeneratedValue(value, str(value), unit, None, None, "", None, True, "Qn")


@pytest.mark.parametrize("target, unit, sources, exact", CASES)
def test_calculated_routine_result_matches_its_formula(tmp_path, monkeypatch, target, unit, sources, exact):
    values, engine = _engine(tmp_path, monkeypatch, {target: unit, **{c: u for c, (u, _) in sources.items()}})
    rows = {code: _row(values, value, u) for code, (u, value) in sources.items()}
    rows[target] = _row(values, 99999.0, unit)  # an independent draw that must be replaced
    result = engine.apply_derived_values(rows)
    assert result[target].value == values.ValueGenerator._round_value(exact)


@pytest.mark.parametrize("target, unit, sources, exact", CASES)
def test_calculated_routine_result_is_omitted_without_every_source(tmp_path, monkeypatch, target, unit, sources, exact):
    values, engine = _engine(tmp_path, monkeypatch, {target: unit, **{c: u for c, (u, _) in sources.items()}})
    first = next(iter(sources))
    rows = {code: _row(values, value, u) for code, (u, value) in sources.items() if code != first}
    rows[target] = _row(values, 99999.0, unit)
    assert target not in engine.apply_derived_values(rows)


def test_negative_or_zero_denominators_omit_the_result(tmp_path, monkeypatch):
    values, engine = _engine(tmp_path, monkeypatch, {"2501-5": "ug/dL", "2500-7": "ug/dL", "2498-4": "ug/dL",
                                                     "9830-1": "{ratio}", "2093-3": "mg/dL", "2085-9": "mg/dL"})
    rows = {"2500-7": _row(values, 80.0, "ug/dL"), "2498-4": _row(values, 90.0, "ug/dL"),
            "2501-5": _row(values, 1.0, "ug/dL"), "2093-3": _row(values, 200.0, "mg/dL"),
            "2085-9": _row(values, 0.0, "mg/dL"), "9830-1": _row(values, 1.0, "{ratio}")}
    result = engine.apply_derived_values(rows)
    assert "2501-5" not in result and "9830-1" not in result  # iron above TIBC; HDL of zero


def test_difference_and_ratio_formulas_return_none_outside_their_domain():
    from scripts.lib.correlation_engine import _difference, _ratio

    assert _difference("a", "b")({"a": 80.0, "b": 90.0}) is None
    assert _difference("a", "b")({"a": 90.0, "b": 80.0}) == 10.0
    assert _ratio("a", "b")({"a": 1.0, "b": 0.0}) is None and _ratio("a", "b")({"a": 1.0, "b": -2.0}) is None
