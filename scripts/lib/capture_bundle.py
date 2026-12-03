"""Read back, validate and strictly replay detached capture-v1 bundles and R3.2 projections.

Structural proof re-reads the validated v3 source and every capture byte, recomputes
identities, seeds, stage matrices, raster sizes and (when supplied) every projection record.
Strict replay is explicit: it rerenders the authenticated PDF with PDFium on the pinned
runtime and reruns the recorded recipe, requiring identical JPEG bytes and traces.
"""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import stat

from .capture_geometry import (
    GEOMETRY_POLICY_ID, GEOMETRY_SPACE, MATRIX_ABS_TOLERANCE, MATRIX_REL_TOLERANCE, PROFILE_FIELDS,
    PROJECTION_POLICY_ID, PROJECTION_SCHEMA_VERSION, clean_raster_size, is_sha256, matrices_close, project_view,
)
from .dataset_output import file_sha256


CAPTURE_VALIDATION_SCHEMA_VERSION = 1
CHECKS = ("source_integrity", "artifact_integrity", "registered_geometry", "raster_replay")
_CAPTURE_FIELDS = frozenset((
    "capture_schema_version", "report_id", "case_id", "episode_id", "view_id", "page", "dpi", "source_pdf",
    "source_ground_truth_sha256", "source_coordinates_sha256", "source_raster_sha256", "recipe_id",
    "recipe_revision", "seed_hex", "resolved_tier", "numpy_seed", "operations", "path", "sha256", "encoding",
    "width", "height", "geometry_space", "geometry_stages", "pdf_to_image",
))
_CAPTURE_METADATA = frozenset((
    "capture_schema_version", "source_authority", "source", "seed_derivation", "dataset_seed",
    "source_raster_digest", "rasterizer", "dpi", "recipe_id", "recipe_revision", "requested_camera_tier",
    "reports", "views", "captures_manifest_sha256", "source_checks", "implementation_sha256", "runtime",
))
_PROJECTION_METADATA = frozenset((
    "projection_schema_version", "projection_policy_id", "geometry_policy_id", "geometry_space", "source",
    "captures", "projection_manifest_sha256", "reports", "views", "counts", "checks", "implementation_sha256",
    "runtime",
))
_STAGE_SEQUENCES = {"clean-v2": ((),), "photocopy-v1": ((),),
                    "camera-v1": ((), ("perspective",), ("perspective", "rotation")),
                    "camera-v2": ((), ("perspective",), ("perspective", "rotation"))}
_IMAGE_MODES = {"clean-v2": "RGB", "photocopy-v1": "L", "camera-v1": "RGB", "camera-v2": "RGB"}
_CAMERA = frozenset(("camera-v1", "camera-v2"))
_PINNED_RUNTIME = ("python", "machine", "pdfium", "packages", "pillow_jpeg", "opencv_threads", "opencv_build_sha256")
_PROJECTION_SOURCES = ("scripts/lib/capture_bundle.py", "scripts/lib/capture_geometry.py",
                       "scripts/lib/report_geometry.py", "scripts/lib/lab_row_geometry.py",
                       "scripts/project_capture_views.py")
_TO_EDGE = ((1, 0, 0.5), (0, 1, 0.5), (0, 0, 1))
_TO_CENTER = ((1, 0, -0.5), (0, 1, -0.5), (0, 0, 1))
_ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError, RuntimeError, OverflowError, AttributeError)


class CheckFailure(Exception):
    """A named proof stage failed or could not run."""

    def __init__(self, check, status, reason):
        super().__init__(reason)
        self.check, self.status, self.reason = check, status, reason


def encoded(value) -> bytes:
    """Capture-v1 canonical JSON: sorted keys, compact separators, UTF-8."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _reason(exc):
    if isinstance(exc, KeyError):
        return f"missing field {exc.args[0]!r}" if exc.args else "missing field"
    return str(exc) or type(exc).__name__


def _decode(data, label):
    from ..audit_evaluation_artifacts import _object

    try:
        return _object(data)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _canonical_lines(data, label):
    if not data or not data.endswith(b"\n"):
        raise ValueError(f"{label} must contain newline-terminated records")
    records = []
    for number, line in enumerate(BytesIO(data), 1):
        record = _decode(line, f"{label}:{number}")
        if encoded(record) + b"\n" != line:
            raise ValueError(f"{label}:{number} is not canonical capture JSON")
        records.append(record)
    return records


def _canonical_object(data, label):
    record = _decode(data, label)
    if encoded(record) + b"\n" != data:
        raise ValueError(f"{label} is not canonical capture JSON")
    return record


def _regular(root, relative):
    path = root / relative
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing bundle file: {relative}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Bundle entry must be a regular file, not a link or directory: {relative}")
    return path


def _directory(root, relative):
    path = root / relative
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing bundle directory: {relative}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Bundle entry must be a plain directory: {relative}")
    return path


def _entries(directory):
    return {path.name for path in directory.iterdir()}


@dataclass(frozen=True)
class CaptureBundle:
    root: Path
    metadata_bytes: bytes
    manifest_bytes: bytes
    meta: dict
    records: tuple
    lines: tuple
    images: dict

    @property
    def metadata_sha256(self):
        return sha256(self.metadata_bytes).hexdigest()

    @property
    def manifest_sha256(self):
        return sha256(self.manifest_bytes).hexdigest()

    def image_path(self, view_id):
        return _regular(self.root, f"images/{view_id}.jpg")

    def image_bytes(self, view_id):
        """Re-read one image and require the digest verified when the bundle was read."""
        data = self.image_path(view_id).read_bytes()
        if sha256(data).hexdigest() != self.images[view_id]:
            raise ValueError(f"Image changed after readback: {view_id}")
        return data


def read_capture_bundle(path: Path) -> CaptureBundle:
    """Read a capture-v1 bundle as owned, canonical, exactly inventoried bytes."""
    root = Path(path).resolve(strict=True)
    if _entries(root) != {"metadata.json", "captures.jsonl", "images"}:
        raise ValueError("Capture bundle must contain exactly metadata.json, captures.jsonl and images/")
    metadata = _regular(root, "metadata.json").read_bytes()
    manifest = _regular(root, "captures.jsonl").read_bytes()
    meta = _canonical_object(metadata, "metadata.json")
    if meta.keys() != _CAPTURE_METADATA or type(meta["capture_schema_version"]) is not int \
            or meta["capture_schema_version"] != 1:
        raise ValueError("Capture metadata must be a capture-v1 receipt with the documented fields")
    if sha256(manifest).hexdigest() != meta["captures_manifest_sha256"]:
        raise ValueError("captures.jsonl differs from its recorded SHA-256")
    if any(type(meta[key]) is not int or meta[key] < 1 for key in ("reports", "views")):
        raise ValueError("Capture metadata report and view counts must be positive integers")
    records = _canonical_lines(manifest, "captures.jsonl")
    if len(records) != meta["views"]:
        raise ValueError("Capture manifest record count differs from metadata")
    images = _directory(root, "images")
    expected, payloads = set(), {}
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict) or record.keys() - set(PROFILE_FIELDS) != _CAPTURE_FIELDS:
            raise ValueError(f"captures.jsonl:{number} has unexpected or missing fields")
        view_id = record["view_id"]
        if not isinstance(view_id, str) or record["path"] != f"images/{view_id}.jpg":
            raise ValueError(f"captures.jsonl:{number} image path must be images/<view_id>.jpg")
        name = f"{view_id}.jpg"
        if name in expected:
            raise ValueError(f"Duplicate capture view ID {view_id}")
        expected.add(name)
    if _entries(images) != expected:
        raise ValueError("Capture image inventory differs from captures.jsonl")
    for record in records:
        digest = file_sha256(_regular(root, record["path"]))
        if digest != record["sha256"]:
            raise ValueError(f"Image SHA-256 differs for {record['view_id']}")
        payloads[record["view_id"]] = digest
    lines = tuple(BytesIO(manifest).readlines())
    return CaptureBundle(root, metadata, manifest, meta, tuple(records), lines, payloads)


def _view_id(record, recipe, dpi, tier):
    key = [record["case_id"], record["episode_id"], record["report_id"], record["sha256"][record["pdf"]],
           record["page"], recipe.recipe_id, recipe.revision, dpi, tier]
    return f"{recipe.recipe_id}-{sha256(encoded(key)).hexdigest()[:32]}"


def _expected_pages(source):
    for record in source.records():
        for page in range(1, record["pages"] + 1):
            yield record, page


def _same(first, second):
    """Type-exact deep equality: JSON keeps 1, 1.0 and true distinct."""
    return encoded(first) == encoded(second)


def _sha256_text(value):
    return is_sha256(value)


def _check_runtime_shape(runtime):
    strings = ("python", "platform", "machine", "pdfium", "pillow_jpeg", "opencv_build_sha256")
    if (not isinstance(runtime, dict) or runtime.keys() != {*strings, "packages", "opencv_threads"}
            or not all(isinstance(runtime[key], str) for key in strings)
            or type(runtime["opencv_threads"]) is not int or not isinstance(runtime["packages"], dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in runtime["packages"].items())):
        raise ValueError("Capture runtime receipt has an unexpected shape")


def _check_metadata(source, bundle, native_checks):
    from .capture_recipes import get_capture_recipe

    meta = bundle.meta
    recipe = get_capture_recipe(meta["recipe_id"])
    tier = meta["requested_camera_tier"]
    if (not _same(meta["recipe_revision"], recipe.revision) or not _same(meta["source"], source.source)
            or not _same(meta["dataset_seed"], source.meta["seed"]) or meta["source_authority"] != "retained-pdf"
            or meta["seed_derivation"] != "sha256-canonical-json-prefix64-v1"
            or meta["source_raster_digest"] != "medextract-raster-v1" or meta["rasterizer"] != "PDFium BGR"
            or type(meta["dpi"]) is not int or not 72 <= meta["dpi"] <= 600):
        raise ValueError("Capture metadata disagrees with its source dataset or registered recipe")
    if not _same(meta["source_checks"], native_checks):
        raise ValueError("Capture metadata source checks differ from native validation of the source")
    _check_runtime_shape(meta["runtime"])
    implementation = meta["implementation_sha256"]
    if (not isinstance(implementation, dict) or implementation.keys() != capture_implementation(recipe).keys()
            or not all(_sha256_text(value) for value in implementation.values())):
        raise ValueError("Capture implementation receipt names other files or malformed digests")
    if recipe.recipe_id in _CAMERA:
        if tier != "mixed" and (type(tier) is not int or not 0 <= tier <= 4):
            raise ValueError("Camera capture tier must be mixed or 0 through 4")
    elif tier is not None:
        raise ValueError("Only camera recipes record a requested capture tier")
    return recipe


def _camera_draws(seed, requested):
    """Recompute the tier and NumPy seed from the per-view stdlib seed, as camera recipes consume it."""
    import random

    from .capture_recipes import _CAMERA_TIER_WEIGHTS

    rng = random.Random(seed)
    tier = rng.choices(range(5), weights=_CAMERA_TIER_WEIGHTS, k=1)[0] if requested == "mixed" else requested
    # DegradationEngine._degrade draws the NumPy seed before any tier-specific use of the stream.
    return tier, rng.randint(0, 2**31 - 1)


def _check_record(source, bundle, recipe, record, page, view, pdf_sizes):
    from PIL import Image

    from .capture_recipes import derive_capture_seed

    meta = bundle.meta
    pdf_path = record["pdf"]
    digests = record["sha256"]
    present = [field for field in PROFILE_FIELDS if field in record]
    expected = {
        "capture_schema_version": 1, "report_id": record["report_id"], "case_id": record["case_id"],
        "episode_id": record["episode_id"], "page": page, "dpi": meta["dpi"],
        "source_ground_truth_sha256": digests[record["ground_truth"]],
        "source_coordinates_sha256": digests[record["coordinates"]], "recipe_id": recipe.recipe_id,
        "recipe_revision": recipe.revision, "encoding": "JPEG", "geometry_space": GEOMETRY_SPACE,
        **{field: record[field] for field in present},
    }
    location = f"{record['report_id']} page {page}"
    if any(view.get(key) != value or type(view.get(key)) is not type(value) for key, value in expected.items()) \
            or set(PROFILE_FIELDS) & view.keys() != set(present):
        raise ValueError(f"{location}: capture record identity or source binding differs from the dataset")
    pdf = view["source_pdf"]
    if (not isinstance(pdf, dict) or pdf.keys() != {"path", "sha256", "size_points"} or pdf["path"] != pdf_path
            or pdf["sha256"] != digests[pdf_path] or not _same(pdf["size_points"], list(pdf_sizes[page - 1]))):
        raise ValueError(f"{location}: capture source PDF binding differs from the retained PDF")
    size = view["width"], view["height"]
    if any(type(value) is not int or value < 1 for value in size):
        raise ValueError(f"{location}: capture width and height must be positive integers")
    view_id = _view_id({**record, "page": page}, recipe, meta["dpi"], meta["requested_camera_tier"])
    if view["view_id"] != view_id:
        raise ValueError(f"{location}: view_id differs from its recomputed identity")
    seed = derive_capture_seed(meta["dataset_seed"], record["report_id"], page, view_id, recipe.revision)
    if view["seed_hex"] != f"{seed:016x}":
        raise ValueError(f"{location}: capture seed differs from its derivation")
    draws = (view["resolved_tier"], view["numpy_seed"])
    expected_draws = _camera_draws(seed, meta["requested_camera_tier"]) if recipe.recipe_id in _CAMERA \
        else (None, None)
    if not _same(draws, expected_draws):
        raise ValueError(f"{location}: resolved tier or NumPy seed differs from the seeded camera draw")
    if not _sha256_text(view["source_raster_sha256"]) or not _sha256_text(view["sha256"]):
        raise ValueError(f"{location}: invalid raster or image digest")
    try:
        with Image.open(bundle.image_path(view["view_id"])) as image:
            if (image.format, image.mode, image.size) != ("JPEG", _IMAGE_MODES[recipe.recipe_id], size):
                raise ValueError(f"{location}: decoded image format, mode or size differs from the record")
            image.load()
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError(f"{location}: image does not decode within the recorded frame ({type(exc).__name__})") \
            from exc


def _check_artifacts(source, bundle, native_checks):
    from pypdfium2 import PdfDocument

    from .dataset_integrity import _dataset_entry

    recipe = _check_metadata(source, bundle, native_checks)
    expected = list(_expected_pages(source))
    if len(expected) != len(bundle.records):
        raise ValueError("Capture bundle needs exactly one view per retained source page")
    sizes = {}
    reports = 0
    for (record, page), view in zip(expected, bundle.records, strict=True):
        if record["report_id"] not in sizes:
            reports += 1
            data = _dataset_entry(source.root, record["pdf"]).read_bytes()
            if sha256(data).hexdigest() != record["sha256"][record["pdf"]]:
                raise ValueError(f"{record['report_id']}: retained PDF digest changed")
            with closing(PdfDocument(data)) as document:
                sizes[record["report_id"]] = [document.get_page_size(index) for index in range(len(document))]
        if view.get("report_id") != record["report_id"] or view.get("page") != page:
            raise ValueError(f"Capture records are not in canonical source order at {record['report_id']} "
                             f"page {page}")
        _check_record(source, bundle, recipe, record, page, view, sizes[record["report_id"]])
    if reports != bundle.meta["reports"]:
        raise ValueError("Capture metadata report count differs from the source")
    return recipe


def _edge(matrix):
    import numpy as np

    return (np.asarray(_TO_EDGE) @ np.asarray(matrix) @ np.asarray(_TO_CENTER)).tolist()


def _check_view_geometry(recipe, view, clean):
    from .report_geometry import build_projection

    location = f"{view['report_id']} page {view['page']}"
    operations = view["operations"]
    if not isinstance(operations, list) or not all(
            isinstance(item, dict) and isinstance(item.get("name"), str) and type(item.get("applied")) is bool
            and item.get("geometry") in ("identity", "projective") for item in operations):
        raise ValueError(f"{location}: malformed operation trace")
    warps = [item for item in operations if item["applied"] and item["geometry"] == "projective"]
    try:
        rebuilt = [{"name": item["name"], "matrix": _edge(item["matrix"]), "canvas": list(item["canvas"]),
                    "clip": list(item["clip"])} for item in warps]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{location}: malformed projective operation") from exc
    stored = view["geometry_stages"]
    if (not isinstance(stored, list) or len(stored) != len(rebuilt) or any(
            not isinstance(stage, dict) or stage.keys() != {"name", "matrix", "canvas", "clip"}
            or stage["name"] != item["name"] or not _same(stage["canvas"], item["canvas"])
            or not _same(stage["clip"], item["clip"]) or not matrices_close(stage["matrix"], item["matrix"])
            for stage, item in zip(stored, rebuilt))):
        raise ValueError(f"{location}: geometry stages differ from the edge-frame operation trace")
    if tuple(stage["name"] for stage in rebuilt) not in _STAGE_SEQUENCES[recipe.recipe_id]:
        raise ValueError(f"{location}: unexpected stage order for {recipe.recipe_id}")
    if recipe.recipe_id in _CAMERA and (view["resolved_tier"] == 0) != (not rebuilt):
        raise ValueError(f"{location}: camera tier and recorded warps disagree")
    for stage in rebuilt:
        if not _same(stage["canvas"], list(clean)) or not _same(stage["clip"], [0, 0, *clean]):
            raise ValueError(f"{location}: camera warps keep the clean canvas and clip to it")
    build_projection(tuple(view["source_pdf"]["size_points"]), clean,
                     [(stage["matrix"], stage["canvas"]) for stage in rebuilt])


@dataclass(frozen=True)
class ProjectionBundle:
    root: Path
    metadata_bytes: bytes
    manifest_bytes: bytes
    meta: dict
    records: tuple
    lines: tuple


def read_projection_bundle(path: Path) -> ProjectionBundle:
    root = Path(path).resolve(strict=True)
    if _entries(root) != {"metadata.json", "projection.jsonl"}:
        raise ValueError("Projection bundle must contain exactly metadata.json and projection.jsonl")
    metadata = _regular(root, "metadata.json").read_bytes()
    manifest = _regular(root, "projection.jsonl").read_bytes()
    meta = _canonical_object(metadata, "projection metadata.json")
    if (meta.keys() != _PROJECTION_METADATA or type(meta["projection_schema_version"]) is not int
            or meta["projection_schema_version"] != PROJECTION_SCHEMA_VERSION):
        raise ValueError("Projection metadata must be a projection-v1 receipt with the documented fields")
    if sha256(manifest).hexdigest() != meta["projection_manifest_sha256"]:
        raise ValueError("projection.jsonl differs from its recorded SHA-256")
    records = _canonical_lines(manifest, "projection.jsonl")
    return ProjectionBundle(root, metadata, manifest, meta, tuple(records), tuple(BytesIO(manifest).readlines()))


def _recipe_parameters(recipe):
    return json.loads(json.dumps(dict(recipe.parameters)))


def projection_records(source, bundle, recipe):
    """Yield (capture view, projection record) in capture order from verified source sidecars."""
    from .evaluation_source import checked_labels

    by_report = {}
    for record in source.records():
        by_report[record["report_id"]] = record
    cache = {}
    for line, view in zip(bundle.lines, bundle.records, strict=True):
        record = by_report[view["report_id"]]
        if record["report_id"] not in cache:
            visible = checked_labels(source.root, record, "ground_truth")["results"]
            normalized = checked_labels(source.root, record, "normalized_ground_truth")["results"]
            coordinates = checked_labels(source.root, record, "coordinates")
            covered = sorted(row["result_index"] for page in coordinates["pages"] for row in page["rows"])
            if covered != list(range(len(visible))) or len(visible) != record["result_count"]:
                raise ValueError(f"{record['report_id']}: coordinate rows must cover each result exactly once")
            cache = {record["report_id"]: (visible, normalized, coordinates)}
        visible, normalized, coordinates = cache[record["report_id"]]
        yield view, project_view(
            view, visible, normalized, coordinates, reports_sha256=source.source["reports_sha256"],
            normalized_ground_truth_sha256=record["sha256"][record["normalized_ground_truth"]],
            page_count=record["pages"], capture_record_sha256=sha256(line.rstrip(b"\n")).hexdigest(),
            requested_tier=bundle.meta["requested_camera_tier"], recipe_parameters=_recipe_parameters(recipe),
        )


def _aggregate(records):
    counts = {"rows": 0, "rows_eligible": 0, "cells": 0, "cells_complete": 0, "cells_partial": 0,
              "cells_outside": 0, "cells_degenerate": 0}
    for record in records:
        for key in counts:
            counts[key] += record["counts"][key]
    return counts


_RECORDED_CHECKS = ({"status": "pass"}, {"status": "unavailable", "reason": "not_requested"})


def projection_metadata(source, bundle, recipe, computed, manifest):
    """Fields of projection metadata.json that readback can recompute exactly."""
    return {
        "projection_schema_version": PROJECTION_SCHEMA_VERSION, "projection_policy_id": PROJECTION_POLICY_ID,
        "geometry_policy_id": GEOMETRY_POLICY_ID, "geometry_space": GEOMETRY_SPACE, "source": source.source,
        "captures": {"capture_schema_version": 1, "metadata_sha256": bundle.metadata_sha256,
                     "manifest_sha256": bundle.manifest_sha256, "recipe_id": recipe.recipe_id,
                     "recipe_revision": recipe.revision, "dpi": bundle.meta["dpi"],
                     "requested_camera_tier": bundle.meta["requested_camera_tier"]},
        "projection_manifest_sha256": sha256(manifest).hexdigest(), "reports": bundle.meta["reports"],
        "views": len(computed), "counts": _aggregate(computed),
    }


def _check_projection(source, bundle, recipe, projection, computed):
    """Require byte-identical records and exact bindings; return the producer's recorded claims."""
    expected = b"".join(encoded(record) + b"\n" for record in computed)
    if projection.manifest_bytes != expected:
        stored, rebuilt = projection.lines, tuple(BytesIO(expected).readlines())
        number = next((index for index, pair in enumerate(zip(stored, rebuilt), 1) if pair[0] != pair[1]),
                      min(len(stored), len(rebuilt)) + 1)
        raise ValueError(f"projection.jsonl:{number} differs from geometry recomputed from verified inputs")
    meta = projection.meta
    for key, value in projection_metadata(source, bundle, recipe, computed, expected).items():
        if not _same(meta[key], value):
            raise ValueError(f"Projection metadata field {key} differs from its source, bundle or records")
    checks = meta["checks"]
    if (not isinstance(checks, dict) or checks.keys() != set(CHECKS)
            or any(not _same(checks[name], {"status": "pass"}) for name in CHECKS[:3])
            or not any(_same(checks["raster_replay"], allowed) for allowed in _RECORDED_CHECKS)):
        raise ValueError("Projection metadata records checks that its producer cannot have published")
    implementation = meta["implementation_sha256"]
    if (not isinstance(implementation, dict) or implementation.keys() != set(_PROJECTION_SOURCES)
            or not all(_sha256_text(value) for value in implementation.values())):
        raise ValueError("Projection implementation receipt names other files or malformed digests")
    runtime = meta["runtime"]
    if not isinstance(runtime, dict) or runtime.keys() != {"python", "numpy"} or not all(
            isinstance(value, str) for value in runtime.values()):
        raise ValueError("Projection runtime receipt has an unexpected shape")
    return {"raster_replay": checks["raster_replay"],
            "implementation_matches_current": implementation == projection_implementation()}


def current_runtime():
    from ..capture_report_views import _runtime

    return _runtime()


def capture_implementation(recipe):
    from ..capture_report_views import _source_hashes

    return _source_hashes(recipe)


def _runtime_mismatch(recorded, current):
    for key in _PINNED_RUNTIME:
        if key == "packages":
            for name in sorted(set(recorded.get(key, {})) | set(current[key])):
                if recorded.get(key, {}).get(name) != current[key].get(name):
                    return f"packages.{name}"
        elif recorded.get(key) != current[key]:
            return key
    return None


def _pdf_to_image(raster, captured):
    from ..capture_report_views import _pdf_to_image as producer

    return producer(raster, captured)


def _replay(source, bundle, recipe):
    import numpy as np
    import pypdfium2 as pdfium

    from .capture_recipes import RasterPage, capture_page
    from .dataset_integrity import _dataset_entry

    mismatch = _runtime_mismatch(bundle.meta["runtime"], current_runtime())
    if mismatch:
        raise CheckFailure("raster_replay", "unavailable", f"runtime_mismatch:{mismatch}")
    recorded = bundle.meta["implementation_sha256"]
    implementation = capture_implementation(recipe)
    differing = sorted(path for path in implementation.keys() | recorded.keys()
                       if implementation.get(path) != recorded.get(path))
    note = f" (capture implementation differs from the recorded hashes: {', '.join(differing)})" if differing else ""
    dpi, tier = bundle.meta["dpi"], bundle.meta["requested_camera_tier"]
    views = iter(bundle.records)
    replayed = 0
    for record in source.records():
        data = _dataset_entry(source.root, record["pdf"]).read_bytes()
        digest = sha256(data).hexdigest()
        if digest != record["sha256"][record["pdf"]]:
            raise CheckFailure("raster_replay", "fail", f"{record['report_id']}: retained PDF changed")
        with closing(pdfium.PdfDocument(data)) as document:
            for index in range(len(document)):
                view = next(views)
                location = f"{record['report_id']} page {index + 1}"
                with closing(document[index]) as page, closing(page.render(scale=dpi / 72)) as bitmap:
                    with bitmap.to_pil().convert("RGB") as image:
                        pixels = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
                    raster = RasterPage(pixels, digest, index + 1, dpi, page.get_size())
                if raster.source_raster_sha256 != view["source_raster_sha256"]:
                    raise CheckFailure("raster_replay", "fail", f"{location}: PDFium raster digest differs")
                captured = capture_page(raster, recipe, int(view["seed_hex"], 16), camera_tier=tier)
                if captured.image_bytes != bundle.image_bytes(view["view_id"]) or captured.sha256 != view["sha256"]:
                    raise CheckFailure("raster_replay", "fail",
                                       f"{location}: retained JPEG bytes differ from the replayed capture{note}")
                if not _same([captured.width, captured.height, captured.resolved_tier, captured.numpy_seed],
                             [view["width"], view["height"], view["resolved_tier"], view["numpy_seed"]]):
                    raise CheckFailure("raster_replay", "fail", f"{location}: replayed size, tier or seed differs")
                if not _same(list(captured.operations), view["operations"]):
                    raise CheckFailure("raster_replay", "fail", f"{location}: replayed operation trace differs")
                if not _same(list(captured.geometry_stages), view["geometry_stages"]):
                    raise CheckFailure("raster_replay", "fail", f"{location}: replayed geometry stages differ")
                if not _same(_pdf_to_image(raster, captured), view["pdf_to_image"]):
                    raise CheckFailure("raster_replay", "fail", f"{location}: replayed pdf_to_image differs")
                replayed += 1
    return replayed, {"recorded_matches_current": not differing, "differing_paths": differing}


def _coverage_sha256(source):
    from .dataset_integrity import _dataset_entry

    return file_sha256(_dataset_entry(source.root, "coverage_report.json"))


def _source_snapshot(source, coverage):
    source.verify_snapshot()
    if _coverage_sha256(source) != coverage:
        raise ValueError("Dataset coverage_report.json changed during validation")


def _snapshot(bundle):
    current = read_capture_bundle(bundle.root)
    if (current.metadata_bytes, current.manifest_bytes, current.images) != (
            bundle.metadata_bytes, bundle.manifest_bytes, bundle.images):
        raise ValueError("Capture bundle changed during validation")


def validate_capture_views(dataset: Path, captures: Path, *, projection: Path | None = None,
                           verify_raster: bool = False, _keep=None) -> dict:
    """Return a receipt with separate source, artifact, geometry and replay outcomes."""
    from .evaluation_source import PdfSplitSource

    checks = {name: {"status": "unavailable", "reason": "not_run"} for name in CHECKS}
    if not verify_raster:
        checks["raster_replay"] = {"status": "unavailable", "reason": "not_requested"}
    receipt = {"capture_validation_schema_version": CAPTURE_VALIDATION_SCHEMA_VERSION, "passed": False,
               "inputs": {"dataset": None, "captures": None, "projection": None}, "recipe": None,
               "counts": {"reports": 0, "views": 0, "replayed_views": 0}, "checks": checks,
               "projection_claims": None, "replay_implementation": None,
               "structural_matrix_tolerance": {"relative": MATRIX_REL_TOLERANCE, "absolute": MATRIX_ABS_TOLERANCE}}
    stage = "source_integrity"
    try:
        source = PdfSplitSource.read(dataset)
        native = source.verify_native()
        coverage = _coverage_sha256(source)
        receipt["inputs"]["dataset"] = dict(source.source)
        checks[stage] = {"status": "pass"}
        stage = "artifact_integrity"
        bundle = read_capture_bundle(captures)
        recipe = _check_artifacts(source, bundle, native["checks"])
        receipt["inputs"]["captures"] = {"metadata_sha256": bundle.metadata_sha256,
                                         "manifest_sha256": bundle.manifest_sha256}
        receipt["recipe"] = {"recipe_id": recipe.recipe_id, "recipe_revision": recipe.revision,
                             "dpi": bundle.meta["dpi"], "requested_camera_tier": bundle.meta["requested_camera_tier"]}
        receipt["counts"].update(reports=native["reports"], views=len(bundle.records))
        checks[stage] = {"status": "pass"}
        stage = "registered_geometry"
        for view in bundle.records:
            _check_view_geometry(recipe, view, clean_raster_size(view))
        computed = [record for _, record in projection_records(source, bundle, recipe)]
        if projection is not None:
            stored = read_projection_bundle(projection)
            receipt["projection_claims"] = _check_projection(source, bundle, recipe, stored, computed)
            receipt["inputs"]["projection"] = {"metadata_sha256": sha256(stored.metadata_bytes).hexdigest(),
                                               "manifest_sha256": stored.meta["projection_manifest_sha256"]}
        receipt["counts"].update(_aggregate(computed))
        checks[stage] = {"status": "pass"}
        if verify_raster:
            stage = "raster_replay"
            receipt["counts"]["replayed_views"], receipt["replay_implementation"] = _replay(source, bundle, recipe)
            checks[stage] = {"status": "pass"}
        stage = "source_integrity"
        _source_snapshot(source, coverage)
        stage = "artifact_integrity"
        _snapshot(bundle)
        if _keep is not None:
            _keep.update(source=source, bundle=bundle, recipe=recipe, computed=computed, coverage=coverage)
    except CheckFailure as exc:
        checks[exc.check] = {"status": exc.status, "reason": exc.reason}
    except _ERRORS as exc:
        checks[stage] = {"status": "fail", "reason": _reason(exc)}
    for name in CHECKS:
        if checks[name] == {"status": "unavailable", "reason": "not_run"}:
            checks[name] = {"status": "unavailable", "reason": "blocked_by_earlier_check"}
    receipt["passed"] = all(check["status"] == "pass" for name, check in checks.items()
                            if not (name == "raster_replay" and not verify_raster))
    return receipt


def exit_status(receipt):
    if receipt["passed"]:
        return 0
    return 1 if any(check["status"] == "fail" for check in receipt["checks"].values()) else 2


def projection_implementation():
    root = Path(__file__).resolve().parents[2]
    return {name: file_sha256(root / name) for name in _PROJECTION_SOURCES}


def detached_destination(output: Path, dataset_root: Path, *owned_roots: Path) -> Path:
    """Resolve a new output outside the dataset and every input bundle, including case aliases."""
    from .evaluation_source import _inside

    destination = Path(output).parent.resolve() / Path(output).name
    for root in (dataset_root, *owned_roots):
        if (destination.exists() and destination.samefile(root)) or _inside(destination, root) \
                or _inside(root, destination):
            raise ValueError("Output must sit outside the source dataset and input bundles")
    return destination


def project_capture_views(dataset: Path, captures: Path, output: Path, *, verify_raster=False) -> dict:
    """Validate a capture bundle, then publish its versioned detached projection."""
    from .dataset_output import staged_output

    kept = {}
    implementation = projection_implementation()
    receipt = validate_capture_views(dataset, captures, verify_raster=verify_raster, _keep=kept)
    if not receipt["passed"]:
        failed = next(f"{name}: {check.get('reason')}" for name, check in receipt["checks"].items()
                      if check["status"] != "pass" and not (name == "raster_replay" and not verify_raster))
        raise ValueError(f"Capture bundle did not validate ({failed})")
    source, bundle, recipe, computed = kept["source"], kept["bundle"], kept["recipe"], kept["computed"]
    destination = detached_destination(output, source.root, bundle.root)
    with staged_output(destination) as stage:
        manifest = b"".join(encoded(record) + b"\n" for record in computed)
        (stage / "projection.jsonl").write_bytes(manifest)
        _source_snapshot(source, kept["coverage"])
        _snapshot(bundle)
        if projection_implementation() != implementation:
            raise ValueError("Projection implementation changed during the run")
        meta = {**projection_metadata(source, bundle, recipe, computed, manifest), "checks": receipt["checks"],
                "implementation_sha256": implementation,
                "runtime": {"python": platform.python_version(), "numpy": version("numpy")}}
        (stage / "metadata.json").write_bytes(encoded(meta) + b"\n")
    return meta
