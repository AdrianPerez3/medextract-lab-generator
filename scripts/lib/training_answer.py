"""Project one validated v3 report into a task-specific answer."""

from collections.abc import Sequence
from typing import Literal

from .observations import Observation, join_visible_observations


_PRINTED_FIELDS = ("test_name", "value", "unit", "reference_range", "flag", "panel")


def project_v3_training_answer(
    visible: dict,
    *,
    task: Literal["extraction", "normalization"] = "extraction",
    normalized: Sequence[Observation] | None = None,
) -> dict:
    """Copy the verified visible rows in print order, with LOINC only for normalization."""
    if task not in ("extraction", "normalization"):
        raise ValueError(f"Unknown training task: {task!r}")
    if not isinstance(visible, dict) or not isinstance(visible.get("results"), list) or not visible["results"]:
        raise ValueError("A v3 visible label must contain a nonempty results list")

    results = []
    for index, row in enumerate(visible["results"]):
        if not isinstance(row, dict):
            raise ValueError(f"The visible result at index {index} must be an object")
        projected = {}
        for field in _PRINTED_FIELDS:
            if field not in row:
                raise ValueError(f"Missing {field} in visible result {index}")
            value = row[field]
            if not (isinstance(value, str) or (field == "flag" and value is None)):
                raise ValueError(f"Invalid {field} in visible result {index}: expected printed text")
            if field in ("test_name", "value") and not value.strip():
                raise ValueError(f"Missing printed {field} in visible result {index}")
            projected[field] = value
        results.append(projected)

    if task == "normalization":
        if not isinstance(normalized, Sequence) or not all(isinstance(item, Observation) for item in normalized):
            raise ValueError("Normalization requires typed normalized observations")
        ordered = join_visible_observations(visible["results"], normalized)
        for row, observation in zip(results, ordered, strict=True):
            row["loinc"] = observation.loinc
    return {"results": results}
