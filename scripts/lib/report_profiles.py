"""Trusted display policies for the bounded v3 synthetic glucose preview."""

from dataclasses import dataclass
from datetime import date
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re


REPORT_PROFILE_IDS = ("es-ES", "es-MX", "en-US")
TEMPLATE_FAMILY_IDS = ("sectioned-table", "stacked-panel")
# Families added after the profile registry was pinned live in their own resource, so that registry stays frozen.
EXTENDED_FAMILY_IDS = ("cumulative-table",)
ALL_TEMPLATE_FAMILY_IDS = TEMPLATE_FAMILY_IDS + EXTENDED_FAMILY_IDS
REPORT_PROFILES_PATH = Path(__file__).with_name("resources") / "report_profiles.json"
EXTENDED_LAYOUTS_PATH = Path(__file__).with_name("resources") / "report_layouts_extended.json"
PRESENTATION_ID_FIELDS = ("report_profile", "template_family_id", "layout_id", "layout_revision")
_PAPER_POINTS = {"A4": (210 / 25.4 * 72, 297 / 25.4 * 72), "Letter": (612, 792)}
_DATE_FORMATS = {"dd/MM/yyyy": "%d/%m/%Y", "MM/dd/yyyy": "%m/%d/%Y"}
_FONT_NAMES = ("Helvetica", "Helvetica-Bold", "Symbol")
# A pinned family's column_count selects a prefix of these fields. A profile's column_titles follow the same order.
_STANDARD_COLUMNS = ("test_name", "value", "unit", "reference_range", "flag")
_NAMED_COLUMNS = (*_STANDARD_COLUMNS, "previous_value")
_COLUMN_KEYS = {"field", "width_pct", "align"}
_EXTENDED_FAMILY_KEYS = {"layout_id", "layout_revision", "columns", "previous_labels"}
_PREVIOUS_FAMILY = "cumulative-table"


@dataclass(frozen=True, slots=True)
class ReportProfile:
    profile_id: str
    paper_size: str
    decimal_separator: str
    date_pattern: str
    terminology_profile: str
    column_titles: tuple[str, ...]
    case_title: str
    lab_name: str
    clinician_name: str
    page_label: str
    page_notice: str
    simulation_notice: str
    absent_literal: str
    original_issue_notice: str
    corrected_issue_notice: str
    repeat_issue_notices: tuple[str, str]
    _header_labels: tuple[tuple[str, str], ...]
    _assay_labels: tuple[tuple[str, str], ...]
    _panel_title: str

    @property
    def paper_points(self) -> tuple[float, float]:
        return _PAPER_POINTS[self.paper_size]

    @property
    def header_labels(self) -> dict[str, str]:
        return dict(self._header_labels)

    def format_date(self, iso_day: str) -> str:
        return date.fromisoformat(iso_day).strftime(_DATE_FORMATS[self.date_pattern])

    def assay_label(self, loinc: str) -> str:
        names = dict(self._assay_labels)
        if loinc not in names:
            raise ValueError(f"No name for {loinc} in {self.profile_id}. Supported codes are {', '.join(names)}")
        return names[loinc]

    def case_name(self, number: int) -> str:
        return self.case_title.format(number=number)

    def panel_title(self, slot: int) -> str:
        return self._panel_title.format(slot=slot)

    def issue_notice(self, *, corrected=False, report_id=None, repeat_episode=None) -> str:
        if repeat_episode is not None:
            return self.repeat_issue_notices[repeat_episode]
        if corrected:
            if not report_id:
                raise ValueError("A corrected issue requires its report identifier")
            return self.corrected_issue_notice.format(report_id=report_id)
        return self.original_issue_notice


@dataclass(frozen=True, slots=True)
class LayoutFamily:
    family_id: str
    layout_id: str
    layout_revision: int
    columns: tuple[str, ...]

    @property
    def column_count(self) -> int:
        return len(self.columns)


def _prefix_family(family_id, layout_id, layout_revision, column_count):
    if type(column_count) is not int or not 0 < column_count <= len(_STANDARD_COLUMNS):
        raise ValueError("Invalid report profile registry")
    return LayoutFamily(family_id, layout_id, layout_revision, _STANDARD_COLUMNS[:column_count])


@cache
def _registry():
    data = REPORT_PROFILES_PATH.read_bytes()
    content = json.loads(data)
    if (content.get("schema_version") != 1 or set(content["profiles"]) != set(REPORT_PROFILE_IDS)
            or set(content["families"]) != set(TEMPLATE_FAMILY_IDS)):
        raise ValueError("Invalid report profile registry")
    profiles = {}
    for name, fields in content["profiles"].items():
        fields["column_titles"] = tuple(fields["column_titles"])
        fields["repeat_issue_notices"] = tuple(fields["repeat_issue_notices"])
        profiles[name] = ReportProfile(
            profile_id=name, _header_labels=tuple(fields.pop("header_labels").items()),
            _assay_labels=tuple(fields.pop("assay_labels").items()), _panel_title=fields.pop("panel_title"),
            **fields,
        )
    families = {name: _prefix_family(name, **fields) for name, fields in content["families"].items()}
    return profiles, families, sha256(data).hexdigest(), content["font_metrics_sha256"]


def _extended_family(name, fields):
    specs = tuple(fields["columns"])
    names = tuple(spec["field"] for spec in specs)
    if (set(fields) != _EXTENDED_FAMILY_KEYS or type(fields["layout_revision"]) is not int
            or len(set(names)) != len(names) or not set(names) <= set(_NAMED_COLUMNS)
            or any(set(spec) != _COLUMN_KEYS or spec["align"] not in ("left", "right", "center")
                   or type(spec["width_pct"]) is not float or not 0 < spec["width_pct"] for spec in specs)
            or sum(spec["width_pct"] for spec in specs) > 1 + 1e-9
            or set(fields["previous_labels"]) != set(REPORT_PROFILE_IDS)
            or not all(isinstance(label, str) and label for label in fields["previous_labels"].values())):
        raise ValueError(f"Invalid extended layout family: {name}")
    family = LayoutFamily(name, fields["layout_id"], fields["layout_revision"], names)
    return family, tuple({key: spec[key] for key in ("field", "width_pct", "align")} for spec in specs)


@cache
def _extended_registry():
    """Load families kept outside the pinned registry, only once one of them is requested."""
    data = EXTENDED_LAYOUTS_PATH.read_bytes()
    try:
        content = json.loads(data)
        if content["schema_version"] != 1 or set(content["families"]) != set(EXTENDED_FAMILY_IDS):
            raise ValueError("Invalid extended layout registry")
        families, columns, labels = {}, {}, {}
        for name, fields in content["families"].items():
            families[name], columns[name] = _extended_family(name, fields)
            labels[name] = dict(fields["previous_labels"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid extended layout registry") from exc
    return families, columns, labels, sha256(data).hexdigest()


def get_report_profile(profile_id: str) -> ReportProfile:
    try:
        return _registry()[0][profile_id]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported report profile: {profile_id!r}") from exc


def get_layout_family(family_id: str) -> LayoutFamily:
    try:
        if family_id in EXTENDED_FAMILY_IDS:
            return _extended_registry()[0][family_id]
        return _registry()[1][family_id]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported template family: {family_id!r}") from exc


def font_metrics_sha256() -> dict[str, str]:
    """Fingerprints the Standard-14 metric tables used by the pilot, without embedded fonts."""
    from reportlab.pdfbase import pdfmetrics

    digests = {}
    for name in _FONT_NAMES:
        font = pdfmetrics.getFont(name)
        metrics = {
            "font_name": name, "ascent": font.face.ascent, "descent": font.face.descent,
            "encoding": font.encoding.name, "glyphs": font.encoding.vector, "widths": font.widths,
        }
        digests[name] = sha256(json.dumps(metrics, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return digests


def presentation_ids(profile: ReportProfile, family: LayoutFamily) -> dict:
    return dict(zip(PRESENTATION_ID_FIELDS, (
        profile.profile_id, family.family_id, family.layout_id, family.layout_revision,
    ), strict=True))


def presentation_metadata(profile: ReportProfile, family: LayoutFamily, *, verify_font_metrics=True) -> dict:
    _, _, registry_digest, expected_font_metrics = _registry()
    if verify_font_metrics and font_metrics_sha256() != expected_font_metrics:
        raise ValueError("Resolved ReportLab Base-14 font metrics differ from the report profile pins")
    metadata = {
        **presentation_ids(profile, family),
        "terminology_profile": profile.terminology_profile,
        "paper_points": list(profile.paper_points),
        "report_profiles_sha256": registry_digest,
        "font_metrics_sha256": dict(expected_font_metrics),
    }
    if family.family_id in EXTENDED_FAMILY_IDS:
        metadata["extended_layouts_sha256"] = _extended_registry()[3]
    return metadata


def previous_column_title(profile: ReportProfile, iso_date: str) -> str:
    """Print the previous column's short label with the earlier collection date in parentheses, on one line."""
    try:
        if not isinstance(iso_date, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", iso_date):
            raise ValueError
        day = profile.format_date(iso_date)
    except ValueError as exc:
        raise ValueError(f"The previous column needs an ISO yyyy-mm-dd date, not {iso_date!r}") from exc
    return f"{_extended_registry()[2][_PREVIOUS_FAMILY][profile.profile_id]} ({day})"


def family_template_columns(family: LayoutFamily, profile: ReportProfile, *, previous_date: str | None) -> list[dict]:
    """Return a family's template columns. Pinned families keep their legacy dicts without field or title keys."""
    from .template_engine import _cols_3, _cols_5, _cols_named

    if family.family_id not in EXTENDED_FAMILY_IDS:
        if previous_date is not None:
            raise ValueError(f"{family.family_id} has no previous column for {previous_date!r}")
        return _cols_5() if family.column_count == 5 else _cols_3()
    titles = dict(zip(_STANDARD_COLUMNS, profile.column_titles, strict=True))
    titles["previous_value"] = previous_column_title(profile, previous_date)
    return [{**column, "title": titles[column["field"]]}
            for column in _cols_named(_extended_registry()[1][family.family_id])]
