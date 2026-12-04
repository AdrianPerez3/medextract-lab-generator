"""D4: compile the reviewed routine allowlist into a verified version 2 terminology pack.

Every allowlist entry records the reviewed LOINC release, the exact six axes, result kind, code-bound
UCUM unit, synthetic sampling envelope, optional display thresholds, any calculation and its sources,
aliases, third-party sources and review status. Against the pinned licensed release, an entry is:

* rejected (the build stops) when it conflicts: malformed fields, a unit incompatible with the term's
  property, an arbitrary unit other than the term's example unit, an ambiguous or unlicensed alias,
  a coded answer outside its normative list, a calculation that differs from the engine's formula,
  or a panel naming an unknown code;
* quarantined (excluded with a reason) when it no longer applies: changed axes, an inactive or
  order-only term, an unsupported result kind, an expired permission, a calculation without an
  engine formula or with an excluded source, or a requested range the runtime does not admit.

Admitted entries become a D1 pack plus `measurement_policies.json` and `coverage.json`, which the
loader re-verifies against the independently resolved admission decisions.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import build_terminology

ALLOWLIST_PATH = Path(__file__).with_name("resources") / "routine_pack_allowlist.json"
ALLOWLIST_SCHEMA_VERSION = 1
ANSWER_LIST = "AccessoryFiles/AnswerFile/AnswerList.csv"
ANSWER_LINK = "AccessoryFiles/AnswerFile/LoincAnswerListLink.csv"
ANSWER_DIGESTS = {
    ANSWER_LIST: "994808da80c23ca44fb8355ecfed72ee82b19558755b08816dbdb5e79656545d",
    ANSWER_LINK: "be77d7981c1f538eb522630b5f67e412cda8e67f6b285f2d661daecb5f0f4742",
}
_TOP = {"allowlist_schema_version", "pack_id", "pack_revision", "loinc_version", "review_date", "status", "rights",
        "entries", "panels", "reviewed_exclusions"}
_ENTRY = {"family", "axes", "result_kind", "ucum", "envelope", "thresholds", "basis", "calculation", "review"}
_ENTRY_OPTIONAL = {"aliases", "sources", "answers", "LONG_COMMON_NAME"}
_AXES = ("component", "property", "time", "system", "scale", "method")
_RELEASE_AXES = {"component": "COMPONENT", "property": "PROPERTY", "time": "TIME_ASPCT", "system": "SYSTEM",
                 "scale": "SCALE_TYP", "method": "METHOD_TYP"}
_CATALOG_AXES = {"component": "component", "property": "property", "time": "time", "system": "specimen",
                 "scale": "scale", "method": "method"}
# Dimension families: a quantity's unit must express its LOINC property. Units carrying brackets or
# braces are assay-defined or annotated and are only accepted as the term's own example unit.
PROPERTY_UNITS = {
    "MCnc": {"g/dL", "mg/dL", "ug/dL", "ng/dL", "g/L", "mg/L", "ug/L", "ng/mL", "pg/mL", "ug/mL", "ng/L"},
    "SCnc": {"mol/L", "mmol/L", "umol/L", "nmol/L", "pmol/L"},
    "CCnc": {"U/L", "[IU]/L", "kU/L", "U/mL"},
    "ACnc": {"m[IU]/L", "[IU]/mL", "u[IU]/mL", "[IU]/L", "k[IU]/L", "[arb'U]/mL"},
    "NCnc": {"10*3/uL", "10*6/uL", "10*9/L", "10*12/L", "/uL"},
    "NFr": {"%"}, "MFr": {"%"}, "VFr": {"%"}, "SFr": {"%"},
    "EntMass": {"pg"}, "EntVol": {"fL"}, "EntMeanVol": {"fL"}, "EntMCnc": {"g/dL", "g/L"}, "DistWidth": {"%"},
    "Time": {"s", "min"},
    "RelTime": {"{INR}", "{ratio}"}, "MRto": {"{ratio}", "mg/mg{creat}", "g/g{creat}", "mg/g{creat}"},
    "Osmol": {"mosm/kg"}, "Vel": {"mm/h"}, "Sedimentation Rate": {"mm/h"},  # 2.82 names the ESR property literally
}
_RIGHTS_PROVENANCE = {"project", "loinc"}


# -- small helpers -----------------------------------------------------------------------------------

def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _decimal(text, label) -> Decimal:
    try:
        number = Decimal(text) if isinstance(text, str) else None
    except InvalidOperation:
        number = None
    if number is None or not number.is_finite():
        raise ValueError(f"{label} must be a finite decimal string")
    return number


def _digest_check(release: Path, digests: dict):
    for name, expected in digests.items():
        if sha256((release / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"LOINC release file differs from its pinned digest: {name}")


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


# -- allowlist ---------------------------------------------------------------------------------------

def _unique_pairs(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"Duplicate JSON key {key!r}")
        seen[key] = value
    return seen


def _parse(raw: bytes, label: str):
    try:
        return json.loads(raw, object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc


def parse_allowlist(raw: bytes) -> tuple[dict, str]:
    data = _parse(raw, "Allowlist")
    validate_allowlist(data)
    return data, sha256(raw).hexdigest()


def load_allowlist(path: Path = ALLOWLIST_PATH) -> tuple[dict, str]:
    return parse_allowlist(Path(path).read_bytes())


def validate_allowlist(data: dict) -> None:
    if not isinstance(data, dict) or data.keys() != _TOP:
        raise ValueError("Allowlist fields differ from schema v1")
    if data["allowlist_schema_version"] != ALLOWLIST_SCHEMA_VERSION or data["loinc_version"] != "2.82":
        raise ValueError("Unsupported allowlist schema or LOINC version")
    date.fromisoformat(data["review_date"])
    entries, excluded = data["entries"], data["reviewed_exclusions"]
    if not isinstance(entries, dict) or not entries or not isinstance(excluded, dict):
        raise ValueError("Allowlist needs entries and a reviewed_exclusions object")
    both = sorted(entries.keys() & excluded.keys())
    if both:
        raise ValueError(f"Codes both admitted and excluded: {', '.join(both)}")
    if any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values()):
        raise ValueError("Every reviewed exclusion needs a reason")
    for code, entry in entries.items():
        if not isinstance(entry, dict) or not _ENTRY <= entry.keys() or entry.keys() - _ENTRY - _ENTRY_OPTIONAL:
            unexpected = sorted(entry.keys() - _ENTRY - _ENTRY_OPTIONAL) if isinstance(entry, dict) else []
            raise ValueError(f"Allowlist entry {code} has missing or unexpected fields {unexpected}")
        if "LONG_COMMON_NAME" in entry:
            name = entry["LONG_COMMON_NAME"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{code}: LONG_COMMON_NAME must be a non-empty string")
        if not isinstance(entry["axes"], dict) or set(entry["axes"]) != set(_AXES) or not all(
                isinstance(entry["axes"][key], str) for key in _AXES):
            raise ValueError(f"Allowlist entry {code} needs all six axes")
        kind = entry["result_kind"]
        if kind == "quantity":
            if not isinstance(entry["ucum"], str) or not entry["ucum"].strip() or not isinstance(entry["envelope"], dict):
                raise ValueError(f"Quantity entry {code} needs a unit and an envelope")
            low = _decimal(entry["envelope"].get("min"), f"{code} envelope min")
            high = _decimal(entry["envelope"].get("max"), f"{code} envelope max")
            if not low < high or set(entry["envelope"]) != {"min", "max"}:
                raise ValueError(f"Quantity entry {code} needs an increasing min/max envelope")
            thresholds = entry["thresholds"]
            if thresholds is not None:
                if not isinstance(thresholds, dict) or set(thresholds) != {"ref_low", "ref_high"}:
                    raise ValueError(f"Entry {code} thresholds need ref_low and ref_high")
                ref_low = _decimal(thresholds["ref_low"], f"{code} threshold")
                ref_high = _decimal(thresholds["ref_high"], f"{code} threshold")
                if not low <= ref_low < ref_high <= high:
                    raise ValueError(f"Entry {code} display thresholds must be increasing and inside the envelope")
            if "answers" in entry:
                raise ValueError(f"Quantity entry {code} cannot declare answers")
        elif kind == "coded":
            answers = entry.get("answers")
            if (not isinstance(answers, dict) or set(answers) != {"list", "codes"} or not answers["codes"]
                    or not all(isinstance(item, str) for item in answers["codes"])):
                raise ValueError(f"Coded entry {code} needs an answer list and answer codes")
        else:
            raise ValueError(f"Entry {code} result kind must be quantity or coded")
        calculation = entry["calculation"]
        if calculation is not None and (not isinstance(calculation, dict) or set(calculation) != {"sources", "rule"}
                                        or not calculation["sources"]):
            raise ValueError(f"Entry {code} calculation needs sources and a rule")
        for alias in entry.get("aliases", []):
            if not isinstance(alias, dict) or set(alias) != {"text", "locale", "provenance"} or not alias["text"].strip():
                raise ValueError(f"Entry {code} aliases need text, locale and provenance")
        for source in entry.get("sources", []):
            if not isinstance(source, dict) or not {"name", "licence"} <= source.keys() or not source["licence"]:
                raise ValueError(f"Entry {code} third-party sources need a name and licence terms")
            if source.get("expires") is not None:
                date.fromisoformat(source["expires"])
        if not isinstance(entry["basis"], str) or not entry["basis"].strip():
            raise ValueError(f"Entry {code} needs the basis of its values")
    ids = set()
    for panel in data["panels"]:
        if (not isinstance(panel, dict) or set(panel) != {"id", "name_es", "name_en", "members", "required"}
                or panel["id"] in ids or not panel["members"]):
            raise ValueError("Panels need a unique id, names, members and required members")
        ids.add(panel["id"])
        unknown = sorted(set(panel["members"]) - entries.keys())
        if unknown:
            raise ValueError(f"Panel {panel['id']} names an unknown code: {', '.join(unknown)}")
        if not set(panel["required"]) <= set(panel["members"]) or len(set(panel["members"])) != len(panel["members"]):
            raise ValueError(f"Panel {panel['id']} required members must be distinct members")


# -- review against the release ----------------------------------------------------------------------

def _release_rows(release: Path, codes) -> dict:
    _digest_check(release, build_terminology.DIGESTS)
    return {row["LOINC_NUM"]: row for row in _rows(release / build_terminology.TABLE) if row["LOINC_NUM"] in codes}


def _answer_lists(release: Path, codes):
    _digest_check(release, ANSWER_DIGESTS)
    members, links = {}, {}
    for row in _rows(release / ANSWER_LIST):
        members.setdefault(row["AnswerListId"], set()).add(row["AnswerStringId"])
    for row in _rows(release / ANSWER_LINK):
        if row["LoincNumber"] in codes:
            links.setdefault(row["LoincNumber"], {})[row["AnswerListId"]] = row["AnswerListLinkType"]
    return members, links


def _engine_formulas():
    from .correlation_engine import DERIVED_FORMULAS

    return {item.target_loinc: item for item in DERIVED_FORMULAS}


def review_entries(data: dict, rows: dict, answer_members: dict, answer_links: dict) -> dict:
    """Return {code: reason} for quarantined entries; raise ValueError on any conflict."""
    entries = data["entries"]
    review_date = date.fromisoformat(data["review_date"])
    formulas = _engine_formulas()
    quarantined = {}
    names = {}
    for code, row in rows.items():
        for name in {row.get("SHORTNAME", ""), row.get("LONG_COMMON_NAME", ""), row.get("DisplayName", "")} - {""}:
            names.setdefault(name.casefold(), set()).add(code)
    aliases = {}
    for code, entry in entries.items():
        for alias in entry.get("aliases", []):
            if alias["provenance"] not in _RIGHTS_PROVENANCE:
                raise ValueError(f"{code}: unlicensed alias {alias['text']!r} (provenance {alias['provenance']!r})")
            key = alias["text"].casefold()
            aliases.setdefault(key, set()).add(code)
            owners = (names.get(key, set()) | aliases[key]) - {code}
            if owners:
                raise ValueError(f"{code}: ambiguous alias {alias['text']!r} also names {', '.join(sorted(owners))}")
    for code in sorted(entries):
        entry, row = entries[code], rows.get(code)
        if row is None:
            quarantined[code] = "not_in_release"
            continue
        if "LONG_COMMON_NAME" in entry and entry["LONG_COMMON_NAME"] != row["LONG_COMMON_NAME"]:
            raise ValueError(f"{code}: LONG_COMMON_NAME must match the pinned release")
        if row["STATUS"] != "ACTIVE":
            quarantined[code] = f"inactive_term: release status {row['STATUS']}"
            continue
        if row["ORDER_OBS"] not in ("Observation", "Both"):
            quarantined[code] = f"order_only_term: ORDER_OBS {row['ORDER_OBS']}"
            continue
        if row.get("CLASSTYPE", "1") != "1":
            quarantined[code] = f"not_a_laboratory_term: CLASSTYPE {row['CLASSTYPE']}"
            continue
        changed = [axis for axis in _AXES if entry["axes"][axis] != row[_RELEASE_AXES[axis]]]
        if changed:
            axis = changed[0]
            quarantined[code] = f"axes_changed: {axis} {entry['axes'][axis]} != release {row[_RELEASE_AXES[axis]]}"
            continue
        if entry["result_kind"] == "coded":
            answers = entry["answers"]
            link = answer_links.get(code, {}).get(answers["list"])
            if link != "NORMATIVE":
                raise ValueError(f"{code}: answer list {answers['list']} is not a normative binding ({link})")
            outside = sorted(set(answers["codes"]) - answer_members.get(answers["list"], set()))
            if outside:
                raise ValueError(f"{code}: answer {', '.join(outside)} is not a member of {answers['list']}")
            quarantined[code] = "unsupported_result_kind: coded results are not emitted by the v2 runtime"
            continue
        if row["SCALE_TYP"] != "Qn":
            raise ValueError(f"{code}: a quantity result requires a Qn scale, the release has {row['SCALE_TYP']}")
        unit, prop = entry["ucum"], row["PROPERTY"]
        examples = {item.strip() for item in row["EXAMPLE_UCUM_UNITS"].split(";") if item.strip()}
        if unit not in PROPERTY_UNITS.get(prop, set()):
            raise ValueError(f"{code}: unit {unit!r} is incompatible with property {prop}")
        if unit not in examples:
            if "[" in unit or "{" in unit:
                raise ValueError(f"{code}: arbitrary unit {unit!r} is not the term's example unit "
                                 f"({', '.join(sorted(examples)) or 'none'}); converting between arbitrary units is forbidden")
            raise ValueError(f"{code}: unit {unit!r} is not among the release's example units for this term")
        expired = [s for s in entry.get("sources", []) if s.get("expires") and date.fromisoformat(s["expires"]) < review_date]
        if expired:
            quarantined[code] = f"expired_permission: {expired[0]['name']} expired {expired[0]['expires']}"
            continue
        # A LOINC FORMULA can describe internal analyzer quantities (RDW from the size distribution), so only a
        # calculated method or this engine's own formula makes a result derived from other reported results.
        calculated = "calculat" in row["METHOD_TYP"].casefold() or code in formulas
        calculation = entry["calculation"]
        if calculated and calculation is None:
            raise ValueError(f"{code}: the term is calculated in this engine or release; declare its calculation")
        if calculation is not None:
            if code not in formulas:
                quarantined[code] = "calculated_without_engine_formula"
                continue
            if set(calculation["sources"]) != set(formulas[code].source_loincs):
                raise ValueError(f"{code}: declared sources differ from the engine formula "
                                 f"{sorted(formulas[code].source_loincs)}")
    return quarantined


def _propagate(entries, excluded):
    """Quarantine calculations whose sources are excluded, until nothing changes."""
    excluded = dict(excluded)
    changed = True
    while changed:
        changed = False
        for code in sorted(entries):
            calculation = entries[code]["calculation"]
            if code in excluded or calculation is None:
                continue
            missing = sorted(source for source in calculation["sources"]
                             if source in excluded or source not in entries)
            if missing:
                excluded[code] = f"calculation_source_excluded: {', '.join(missing)}"
                changed = True
    return excluded


def _panels(data, excluded):
    panels, dropped = [], {}
    for panel in data["panels"]:
        lost = [code for code in panel["required"] if code in excluded]
        if lost:
            dropped[panel["id"]] = f"required member {lost[0]} excluded"
            continue
        members = [code for code in panel["members"] if code not in excluded]
        if not members:
            dropped[panel["id"]] = "no admitted members"
            continue
        panels.append({"id": panel["id"], "name_en": panel["name_en"], "name_es": panel["name_es"], "members": members})
    return panels, dropped


# -- coverage and verification -----------------------------------------------------------------------

def coverage_of(policies: dict) -> dict:
    admitted, excluded = policies["admitted"], policies["excluded"]

    def tally(key):
        return dict(sorted(Counter(key(item) for item in admitted.values()).items()))

    panels = Counter(panel for item in admitted.values() for panel in item["panels"])
    return {
        "admitted_codes": len(admitted), "excluded_codes": len(excluded),
        "calculated": sum(item["calculation"] is not None for item in admitted.values()),
        "measured": sum(item["calculation"] is None for item in admitted.values()),
        "by_family": tally(lambda item: item["family"]),
        "by_specimen": tally(lambda item: item["axes"]["system"]),
        "by_property": tally(lambda item: item["axes"]["property"]),
        "by_method": tally(lambda item: item["axes"]["method"] or "unspecified"),
        "by_unit": tally(lambda item: item["ucum"]),
        "by_result_kind": tally(lambda item: item["result_kind"]),
        "distinct_component_specimen_method": len({(item["axes"]["component"], item["axes"]["system"],
                                                    item["axes"]["method"]) for item in admitted.values()}),
        "panels": dict(sorted(panels.items())),
        "excluded_by_stage": dict(sorted(Counter(item["stage"] for item in excluded.values()).items())),
        "excluded_by_reason": dict(sorted(Counter(item["reason"].split(":")[0] for item in excluded.values()).items())),
    }


def _membership(panels):
    membership = {}
    for panel in panels:
        for code in panel["members"]:
            membership.setdefault(code, []).append(panel["id"])
    return membership


def _admitted_policy(data, code, decision, term, membership, formulas):
    entry = data["entries"][code]
    calculation = entry["calculation"]
    return {
        "loinc_version": data["loinc_version"], "official_display": term["official_display"],
        "axes": {axis: term[_CATALOG_AXES[axis]] for axis in _AXES}, "family": entry["family"],
        "panels": sorted(membership.get(code, [])), "result_kind": "quantity", "ucum": decision["ucum"],
        "envelope": decision["effective_bounds"], "thresholds": decision.get("simulation_thresholds"),
        "rounding": decision["precision"], "basis": entry["basis"],
        "calculation": None if calculation is None else {
            "sources": sorted(calculation["sources"]), "rule": calculation["rule"],
            "engine_formula": formulas[code].description},
        "aliases": entry.get("aliases", []), "sources": entry.get("sources", []), "review": entry["review"],
    }


def _header(data, digest):
    return {"pack_id": data["pack_id"], "pack_revision": data["pack_revision"], "review_date": data["review_date"],
            "status": data["status"], "rights": data["rights"], "allowlist_sha256": digest}


def _measurement_policies(data, digest, excluded, dropped, panels, receipt, terms):
    formulas, membership = _engine_formulas(), _membership(panels)
    admitted, out = {}, {code: dict(item) for code, item in excluded.items()}
    for item in sorted(receipt["decisions"], key=lambda item: item["loinc"]):
        code = item["loinc"]
        if item["status"] != "admitted":
            out[code] = {"stage": "admission", "reason": item["reason"]}
            continue
        admitted[code] = _admitted_policy(data, code, item, terms[code], membership, formulas)
    return {**_header(data, digest), "admitted": admitted, "excluded": dict(sorted(out.items())),
            "dropped_panels": dict(sorted(dropped.items()))}


def verify_routine_files(files: dict, policy: dict, receipt: dict, terms: dict, panels: list) -> None:
    """Loader-side check: recompute the routine files from the bundled allowlist and the resolved decisions."""
    try:
        _verify(files, policy, receipt, terms, panels)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"Malformed routine pack files: {type(exc).__name__}: {exc}") from exc


def _verify(files, policy, receipt, terms, panels):
    data, digest = parse_allowlist(files["routine_allowlist.json"])
    if digest != policy["allowlist_sha256"]:
        raise ValueError("Bundled routine allowlist differs from the pack policy digest")
    policies = _parse(files["measurement_policies.json"], "measurement_policies.json")
    if not isinstance(policies, dict):
        raise ValueError("measurement_policies.json must be an object")
    entries, reviewed = data["entries"], data["reviewed_exclusions"]
    decisions = {item["loinc"]: item for item in receipt["decisions"]}
    admitted = {code for code, item in decisions.items() if item["status"] == "admitted"}
    problems = []
    if set(policies) != {*_header(data, digest), "admitted", "excluded", "dropped_panels"} or any(
            policies.get(key) != value for key, value in _header(data, digest).items()):
        problems.append("header")
    excluded = policies.get("excluded", {})
    expected_excluded = (set(entries) - admitted) | set(reviewed)
    if not isinstance(excluded, dict) or set(excluded) != expected_excluded:
        problems.append("excluded codes")
    else:
        for code, item in excluded.items():
            if code in reviewed:
                good = item == {"stage": "allowlist_review", "reason": reviewed[code]}
            elif code in decisions:
                good = item == {"stage": "admission", "reason": decisions[code]["reason"]}
            else:
                good = (isinstance(item, dict) and set(item) == {"stage", "reason"}
                        and item["stage"] in ("quarantine", "admission") and isinstance(item["reason"], str)
                        and item["reason"].strip() != "")
            if not good:
                problems.append(f"exclusion of {code}")
    expected_panels, dropped = _panels(data, set(expected_excluded))
    if [dict(panel) for panel in panels] != expected_panels or policies.get("dropped_panels") != dict(sorted(dropped.items())):
        problems.append("panels")
    formulas, membership = _engine_formulas(), _membership(expected_panels)
    if set(policies.get("admitted", {})) != admitted or not admitted <= set(entries):
        problems.append("admitted codes")
    else:
        for code in sorted(admitted):
            if policies["admitted"][code] != _admitted_policy(data, code, decisions[code], terms[code], membership, formulas):
                problems.append(f"policy for {code}")
            calculation = entries[code]["calculation"]
            if calculation is not None and (code not in formulas or not set(calculation["sources"]) <= admitted):
                problems.append(f"calculation for {code}")
    if problems:
        raise ValueError(f"Pack measurement policies disagree with the resolved pack: {', '.join(problems[:5])}")
    if files["coverage.json"] != _json_bytes(coverage_of(policies)):
        raise ValueError("Pack coverage.json differs from its measurement policies")


# -- build -------------------------------------------------------------------------------------------

def _number(text: str) -> str:
    """A validated decimal string written as a JSON number with its exact digits."""
    _decimal(text, "value")
    return text


def _write_inputs(directory: Path, entries, requested, rows, panels):
    ranges = []
    for code in sorted(requested):
        entry = entries[code]
        fields = [f'"unit":{json.dumps(entry["ucum"])}', f'"min":{_number(entry["envelope"]["min"])}',
                  f'"max":{_number(entry["envelope"]["max"])}']
        if entry["thresholds"] is not None:
            fields += [f'"ref_low":{_number(entry["thresholds"]["ref_low"])}',
                       f'"ref_high":{_number(entry["thresholds"]["ref_high"])}']
        ranges.append(f'{json.dumps(code)}:{{{",".join(fields)}}}')
    # Pack members are LF on every platform: the pack digest is pinned across machines.
    (directory / "reference_ranges.json").write_bytes(("{\n" + ",\n".join(ranges) + "\n}\n").encode("utf-8"))
    metadata = {code: {"COMPONENT": rows[code]["COMPONENT"], "LONG_COMMON_NAME": rows[code]["LONG_COMMON_NAME"],
                       "CLASS": rows[code]["CLASS"]} for code in sorted(requested)}
    (directory / "loinc_metadata.json").write_bytes(_json_bytes(metadata))
    (directory / "panel_definitions.json").write_bytes(_json_bytes({"panels": panels}))


def build_routine_pack(release: Path, allowlist: Path, output: Path, *, today: date | None = None) -> dict:
    from .input_pack import compile_pack

    raw = Path(allowlist).read_bytes()
    data, digest = parse_allowlist(raw)
    entries = data["entries"]
    today = today or date.today()
    review_date = date.fromisoformat(data["review_date"])
    for code, entry in sorted(entries.items()):
        for source in entry.get("sources", []):
            expires = source.get("expires")
            if expires and review_date <= date.fromisoformat(expires) < today:
                raise ValueError(f"{code}: permission {source['name']} expired since review ({expires}); "
                                 "review the allowlist again before building")
    rows = _release_rows(Path(release), set(entries))
    members, links = _answer_lists(Path(release), set(entries))
    excluded = {code: {"stage": "allowlist_review", "reason": reason}
                for code, reason in data["reviewed_exclusions"].items()}
    quarantined = _propagate(entries, review_entries(data, rows, members, links))
    policy = {"version": 2, "include_heuristic_numerics": False, "profile": "routine", "allowlist_sha256": digest}
    admission_excluded = {}
    with TemporaryDirectory() as scratch:
        for attempt in range(len(entries) + 1):
            blocked = _propagate(entries, {**quarantined, **admission_excluded,
                                           **{code: "reviewed_exclusion" for code in data["reviewed_exclusions"]}})
            blocked = {code: reason for code, reason in blocked.items() if code in entries}
            requested = sorted(set(entries) - blocked.keys())
            panels, dropped = _panels(data, set(blocked) | set(data["reviewed_exclusions"]))
            inputs = Path(scratch) / f"inputs-{attempt}"
            inputs.mkdir()
            _write_inputs(inputs, entries, requested, rows, panels)
            probe = Path(scratch) / f"probe-{attempt}"
            receipt = compile_pack(Path(release), inputs, probe, policy=policy)
            newly = {item["loinc"]: item["reason"] for item in receipt["decisions"] if item["status"] != "admitted"}
            if not set(newly) - admission_excluded.keys():
                break
            admission_excluded.update(newly)
        excluded.update({code: {"stage": "quarantine", "reason": reason} for code, reason in blocked.items()
                         if code not in admission_excluded})
        # Codes the runtime refused are not requested again, so record them here, not from the final receipt.
        excluded.update({code: {"stage": "admission", "reason": reason} for code, reason in admission_excluded.items()})

        def extras(resolved):
            policies = _measurement_policies(data, digest, excluded, dropped, panels, resolved.receipt, resolved.terms)
            return {"measurement_policies.json": _json_bytes(policies),
                    "coverage.json": _json_bytes(coverage_of(policies)), "routine_allowlist.json": raw}

        return compile_pack(Path(release), inputs, Path(output), policy=policy, extras=extras)
