"""Compile and verify offline terminology packs for the synthetic generator."""

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from . import build_terminology
from .correlation_engine import CorrelationEngine
from .dataset_output import staged_output
from .terminology import POLICY_PATH, parse_simulation_policy, simulation_names
from .value_generator import _AUTO_DIFFERENTIAL, _unique_object, ValueGenerator

PACK_SIMULATION_REVISION = 6
RECEIPT_NAME = "input_receipt.json"
MANIFEST_NAME = "SHA256SUMS"
DATA_FILES = ("reference_ranges.json", "loinc_metadata.json", "panel_definitions.json")
NOTICE_FILES = {
    "LOINC_short_license.txt": build_terminology.ROOT / "LOINC_short_license.txt",
    "LoincLicense_5.8.txt": build_terminology.ROOT / "licenses" / "LoincLicense_5.8.txt",
}
PAYLOAD_FILES = {*DATA_FILES, *NOTICE_FILES, "catalog.json", "exclusions.json", "pack_policy.json"}
PACK_FILES = {*PAYLOAD_FILES, RECEIPT_NAME, MANIFEST_NAME}
# Pack policy version 2 ("routine" profile, D4) adds reviewed measurement policies and their coverage.
ROUTINE_FILES = ("measurement_policies.json", "coverage.json", "routine_allowlist.json")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _reject_constant(value):
    raise ValueError(f"Invalid number {value}")


def _json_object(data: bytes, name: str, **options) -> dict:
    try:
        obj = json.loads(data.decode("utf-8"), parse_constant=_reject_constant,
                         object_pairs_hook=_unique_object, **options)
    except (ValueError, ArithmeticError) as exc:
        raise ValueError(f"Invalid {name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {name}")
    return obj


def _read_regular(root: Path, name: str) -> bytes:
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular pack input: {path}")
    return path.read_bytes()


def _manifest(files: dict[str, bytes]) -> bytes:
    return "".join(f"{_digest(data)}  {name}\n" for name, data in sorted(files.items())).encode("ascii")


@dataclass(frozen=True)
class ResolvedInputPack:
    terms: dict
    simulation_policy: dict
    values: ValueGenerator
    metadata: dict
    panels: list
    extended: bool
    receipt: dict
    receipt_bytes: bytes
    manifest_sha256: str

    @property
    def run_receipt(self) -> dict:
        return {"receipt": RECEIPT_NAME, "receipt_sha256": _digest(self.receipt_bytes)}


def _validate_panels(panel_data, known_codes):
    panels = panel_data.get("panels")
    if not isinstance(panels, list) or any(not isinstance(panel, dict) for panel in panels):
        raise ValueError("Expected a panels array of objects in panel_definitions.json")
    ids = set()
    for panel in panels:
        name = panel.get("id")
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError("Panel IDs must be nonempty and unique")
        ids.add(name)
        members = panel.get("members", [])
        if not isinstance(members, list) or any(not isinstance(code, str) or code not in known_codes for code in members):
            raise ValueError(f"Panel {name} references a code outside the pack")
        for key in ("name_en", "name_es"):
            if key in panel and not isinstance(panel[key], str):
                raise ValueError(f"Panel {name} has an invalid {key}")
    return panels


def _check_policy(policy, files, *, complete=True):
    if set(policy) == {"version", "include_heuristic_numerics"} and type(policy["version"]) is int \
            and policy["version"] == 1 and type(policy["include_heuristic_numerics"]) is bool:
        if any(name in files for name in ROUTINE_FILES):
            raise ValueError("A version 1 pack cannot carry routine measurement policies")
        return 1
    if (set(policy) == {"version", "include_heuristic_numerics", "profile", "allowlist_sha256"}
            and type(policy["version"]) is int and policy["version"] == 2 and policy["profile"] == "routine"
            and policy["include_heuristic_numerics"] is False and isinstance(policy["allowlist_sha256"], str)
            and len(policy["allowlist_sha256"]) == 64):
        if complete and not all(name in files for name in ROUTINE_FILES):
            raise ValueError(f"A version 2 routine pack needs {', '.join(ROUTINE_FILES)}")
        return 2
    raise ValueError("Unsupported compiled pack policy")


def _resolve(files: dict[str, bytes], manifest_sha256: str, *, verify_extras: bool = True) -> ResolvedInputPack:
    from .report_composer import is_veterinary_record

    simulation_policy_bytes = POLICY_PATH.read_bytes()
    simulation_policy = parse_simulation_policy(simulation_policy_bytes)
    catalog = _json_object(files["catalog.json"], "catalog.json")
    ranges = _json_object(files["reference_ranges.json"], "reference_ranges.json", parse_float=Decimal)
    metadata = _json_object(files["loinc_metadata.json"], "loinc_metadata.json")
    exclusions = _json_object(files["exclusions.json"], "exclusions.json")
    policy = _json_object(files["pack_policy.json"], "pack_policy.json")
    version = _check_policy(policy, files, complete=verify_extras)
    for name, source in NOTICE_FILES.items():
        if files[name] != source.read_bytes():
            raise ValueError(f"Pack license or notice differs for {name}")
    if catalog.get("version") != "2.82" or catalog.get("source_sha256") != build_terminology.DIGESTS:
        raise ValueError("Pack catalog does not declare the pinned LOINC 2.82 source inventory")
    terms = catalog.get("terms")
    if not isinstance(terms, dict):
        raise ValueError("Expected a pack catalog terms object")
    missing = sorted(ranges.keys() - terms.keys())
    if missing:
        raise ValueError(f"No admitted official catalog entry for {', '.join(missing)}")
    if terms.keys() != ranges.keys():
        raise ValueError("Pack catalog term inventory differs from requested codes")
    if exclusions.keys() - ranges.keys() or any(not isinstance(reason, str) or not reason.strip()
                                                for reason in exclusions.values()):
        raise ValueError("Exclusions must name requested codes and provide nonempty reasons")
    if any(not isinstance(item, dict) for item in metadata.values()):
        raise ValueError("Pack metadata entries must be objects")
    panels = _validate_panels(_json_object(files["panel_definitions.json"], "panel_definitions.json"), set(ranges))
    excluded = dict(exclusions)
    for code, item in ranges.items():
        term = terms[code]
        if not isinstance(item, dict):
            raise ValueError(f"Expected a range object for {code}")
        if (not isinstance(term, dict) or term.get("status") != "ACTIVE"
                or term.get("order_obs") not in ("Observation", "Both")
                or term.get("class_type") != "1" or term.get("panel_type") != ""
                or any(not isinstance(term.get(key), str)
                       for key in ("component", "property", "time", "specimen", "scale", "method", "official_display"))
                or not isinstance(term.get("units"), list)
                or not all(isinstance(unit, str) for unit in term["units"])
                or not isinstance(term.get("names"), dict)
                or any(not isinstance(labels, list) or not all(isinstance(label, str) and label.strip() for label in labels)
                       for labels in term["names"].values())
                or not simulation_names(code, term, policy=simulation_policy)):
            raise ValueError(f"Invalid official term in pack catalog for {code}")
        if any(item.get(key) is not None and not isinstance(item[key], str) for key in ("source", "unit")):
            raise ValueError(f"Expected source and unit strings for {code}")
        details = metadata.get(code, {})
        if not all(isinstance(details.get(key, ""), str) for key in ("COMPONENT", "LONG_COMMON_NAME", "CLASS")):
            raise ValueError(f"Invalid pack metadata names or class for {code}")
        if is_veterinary_record({"COMPONENT": term["component"], "LONG_COMMON_NAME": term["specimen"]}) or is_veterinary_record(details):
            excluded.setdefault(code, "Veterinary context excluded by simulation policy")

    extended = policy["include_heuristic_numerics"]
    values = ValueGenerator("reference_ranges.json", "", include_heuristic_numerics=extended,
                            strict_input_ranges=True, terms=terms, policy=simulation_policy, pack_thresholds=version == 2,
                            ranges={code: value for code, value in ranges.items() if code not in excluded})
    admitted = set(values.loinc_codes)
    if not admitted:
        raise ValueError("Compiled pack contains no eligible LOINC terms")
    # Check joint panel feasibility using the same constructor as generation.
    CorrelationEngine(values)

    decisions = []
    for code, item in sorted(ranges.items()):
        term = terms[code]
        allowed = code in admitted
        unit = values.get_unit(code) if allowed else None
        bounds = values.decimal_bounds(code) if unit else None
        requested = {edge: str(item[edge]) for edge in ("min", "max") if edge in item}
        decisions.append({
            "loinc": code, "status": "admitted" if allowed else "excluded",
            "reason": ("Passed simulation admission" if allowed else
                       excluded.get(code, "Excluded by guarded numeric vocabulary")),
            "requested_unit": item.get("unit"), "ucum": unit,
            "requested_bounds": requested or None,
            "effective_bounds": {"min": str(bounds[0]), "max": str(bounds[1])} if bounds else None,
            "precision": ("fixed_hundredths" if bounds and code in _AUTO_DIFFERENTIAL and unit == "%"
                          else "magnitude_based" if bounds else None),
            "source": item.get("source"),
            **({"simulation_thresholds": {"ref_low": str(thresholds[0]), "ref_high": str(thresholds[1])}}
               if allowed and (thresholds := values.simulation_thresholds(code)) else {}),
            "term": {key: term[key] for key in ("component", "property", "time", "specimen", "scale", "method",
                                                "status", "class_type", "order_obs", "panel_type", "official_display")},
        })
    receipt = {
        "receipt_version": 1,
        "policy_version": PACK_SIMULATION_REVISION,
        "catalog_version": catalog["version"],
        "numeric_vocabulary": "extended_simulation" if extended else "guarded",
        "source_sha256": {"loinc_release": catalog["source_sha256"],
                          "local_inputs": {name: _digest(files[name]) for name in (*DATA_FILES, "exclusions.json")}},
        "runtime_artifact_sha256": {name: _digest(files[name]) for name in sorted(PAYLOAD_FILES)},
        "simulation_policy_sha256": _digest(simulation_policy_bytes),
        "requested_count": len(ranges), "admitted_count": len(admitted),
        "excluded_count": len(ranges) - len(admitted), "decisions": decisions,
    }
    if version == 2 and verify_extras:
        from .routine_pack import verify_routine_files

        verify_routine_files(files, policy, receipt, terms, panels)
    return ResolvedInputPack(terms, simulation_policy, values, metadata, panels, extended,
                             receipt, _json_bytes(receipt), manifest_sha256)


def compile_pack(release: Path, data_dir: Path, output: Path, *, exclusions: Path | None = None,
                 include_heuristic_numerics: bool = False, policy: dict | None = None, extras=None) -> dict:
    """Compile a pack. `policy` and `extras(resolved) -> {name: bytes}` add a version 2 (routine) profile."""
    with staged_output(output) as stage, TemporaryDirectory(dir=stage.parent) as snapshot:
        files = {name: _read_regular(data_dir, name) for name in DATA_FILES}
        files.update({name: path.read_bytes() for name, path in NOTICE_FILES.items()})
        files["exclusions.json"] = exclusions.read_bytes() if exclusions is not None else b"{}\n"
        files["pack_policy.json"] = _json_bytes(policy if policy is not None else
                                                {"version": 1, "include_heuristic_numerics": include_heuristic_numerics})
        for name, contents in files.items():
            (stage / name).write_bytes(contents)

        # The importer verifies and parses a private snapshot of the same official tables.
        for name in build_terminology.DIGESTS:
            path = Path(snapshot) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            copyfile(release / name, path)
        build_terminology.build(Path(snapshot), stage / "reference_ranges.json", stage / "catalog.json", include_axes=True)
        files["catalog.json"] = (stage / "catalog.json").read_bytes()
        resolved = _resolve(files, "", verify_extras=False)
        if extras is not None:
            for name, contents in extras(resolved).items():
                if name not in ROUTINE_FILES:
                    raise ValueError(f"Unexpected routine pack member {name}")
                files[name] = contents
                (stage / name).write_bytes(contents)
            resolved = _resolve(files, "")
        files[RECEIPT_NAME] = resolved.receipt_bytes
        (stage / RECEIPT_NAME).write_bytes(resolved.receipt_bytes)
        (stage / MANIFEST_NAME).write_bytes(_manifest(files))
    return resolved.receipt


def resolve_input_pack(root: Path) -> ResolvedInputPack:
    """Verify the complete inventory and rederive admissions from the same bytes."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a compiled pack directory: {root}")
    entries = {path.name for path in root.iterdir()}
    expected = PACK_FILES | set(ROUTINE_FILES) if entries & set(ROUTINE_FILES) else PACK_FILES
    if entries != expected:
        raise ValueError(f"Pack inventory differs (missing: {sorted(expected - entries)}, extra: {sorted(entries - expected)})")
    files = {name: _read_regular(root, name) for name in sorted(expected)}
    manifest = files.pop(MANIFEST_NAME)
    if _manifest(files) != manifest:
        raise ValueError("Compiled pack SHA256SUMS does not match its files")
    claimed = files.pop(RECEIPT_NAME)
    resolved = _resolve(files, _digest(manifest))
    if resolved.receipt_bytes != claimed:
        raise ValueError("Compiled pack admission receipt differs from independently resolved inputs")
    return resolved
