#!/usr/bin/env python3
"""Create one registered raster view per page of a validated schema-v3 PDF dataset."""

import argparse
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.capture_recipes import (
    CAMERA_RECIPES, RasterPage, capture_page, derive_capture_seed, get_capture_recipe,
)
from scripts.lib.dataset_integrity import _dataset_entry
from scripts.lib.dataset_output import file_sha256, staged_output
from scripts.lib.evaluation_source import PdfSplitSource, output_destination
from scripts.lib.report_geometry import build_projection


_RECIPE_IDS = ("clean-v2", "photocopy-v1", "camera-v1", "camera-v2")
_PROFILE_FIELDS = ("report_profile", "template_family_id", "layout_id", "layout_revision")


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _view_id(record, pdf_digest, page, recipe, dpi, tier):
    key = [record["case_id"], record["episode_id"], record["report_id"], pdf_digest,
           page, recipe.recipe_id, recipe.revision, dpi, tier]
    return f"{recipe.recipe_id}-{sha256(_encoded(key)).hexdigest()[:32]}"


def _pdf_to_image(raster, captured):
    import numpy as np

    size = raster.width, raster.height
    stages = tuple((stage["matrix"], stage["canvas"]) for stage in captured.geometry_stages)
    frame = tuple(stages[-1][1]) if stages else size
    if frame != (captured.width, captured.height):
        raise ValueError("Capture dimensions disagree with the applied geometry")
    build_projection(raster.pdf_size, size, stages)
    transform = np.diag((raster.width / raster.pdf_size[0], raster.height / raster.pdf_size[1], 1.0))
    for stage, _ in stages:
        transform = np.asarray(stage) @ transform
    return transform.tolist()


def _runtime():
    import cv2
    from PIL import features
    from pypdfium2 import PDFIUM_INFO

    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "pdfium": PDFIUM_INFO.version,
            "packages": {name: version(name) for name in ("numpy", "Pillow", "pypdfium2", "opencv-python-headless")},
            "pillow_jpeg": features.version_codec("jpg"),
            "opencv_threads": cv2.getNumThreads(),
            "opencv_build_sha256": sha256(cv2.getBuildInformation().encode()).hexdigest()}


def _source_hashes(recipe):
    root = Path(__file__).resolve().parents[1]
    paths = ["scripts/capture_report_views.py", "scripts/lib/capture_recipes.py", "scripts/lib/report_geometry.py"]
    if recipe.recipe_id == "photocopy-v1":
        paths.append("scripts/make_paired_views.py")
    elif recipe.recipe_id in CAMERA_RECIPES:
        paths.append("scripts/lib/degradation_engine.py")
    return {path: file_sha256(root / path) for path in paths}


def _capture_report(source, record, recipe, dpi, tier, stage):
    import numpy as np
    import pypdfium2 as pdfium

    pdf_path = record["pdf"]
    data = _dataset_entry(source.root, pdf_path).read_bytes()
    pdf_digest = sha256(data).hexdigest()
    if pdf_digest != record["sha256"][pdf_path]:
        raise ValueError(f"Source PDF digest changed for {record['report_id']}")
    with closing(pdfium.PdfDocument(data)) as document:
        if len(document) != record["pages"]:
            raise ValueError(f"Unexpected PDF page count for {record['report_id']}")
        for index in range(len(document)):
            number = index + 1
            with closing(document[index]) as page, closing(page.render(scale=dpi / 72)) as bitmap:
                with bitmap.to_pil().convert("RGB") as image:
                    pixels = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
                raster = RasterPage(pixels, pdf_digest, number, dpi, page.get_size())
            view_id = _view_id(record, pdf_digest, number, recipe, dpi, tier)
            seed = derive_capture_seed(source.meta["seed"], record["report_id"], number, view_id, recipe.revision)
            captured = capture_page(raster, recipe, seed, camera_tier=tier)
            relative = f"images/{view_id}.jpg"
            with (stage / relative).open("xb") as image_file:
                image_file.write(captured.image_bytes)
            yield {
                "capture_schema_version": 1, "report_id": record["report_id"], "case_id": record["case_id"],
                "episode_id": record["episode_id"], "view_id": view_id, "page": number, "dpi": dpi,
                **{key: record[key] for key in _PROFILE_FIELDS if key in record},
                "source_pdf": {"path": pdf_path, "sha256": pdf_digest, "size_points": list(raster.pdf_size)},
                "source_ground_truth_sha256": record["sha256"][record["ground_truth"]],
                "source_coordinates_sha256": record["sha256"][record["coordinates"]],
                "source_raster_sha256": captured.source_raster_sha256,
                "recipe_id": recipe.recipe_id, "recipe_revision": recipe.revision,
                "seed_hex": captured.seed_hex, "resolved_tier": captured.resolved_tier,
                "numpy_seed": captured.numpy_seed, "operations": captured.operations,
                "path": relative, "sha256": captured.sha256, "encoding": captured.encoding,
                "width": captured.width, "height": captured.height,
                "geometry_space": "image-pixel-edges", "geometry_stages": captured.geometry_stages,
                "pdf_to_image": _pdf_to_image(raster, captured),
            }


def capture_dataset(dataset: Path, output: Path, recipe_id: str, *, dpi=144, camera_tier=None):
    """Produce a sibling bundle bound to the existing PDF and label inventory."""
    if type(dpi) is not int or not 72 <= dpi <= 600:
        raise ValueError("DPI must be an integer from 72 through 600")
    recipe = get_capture_recipe(recipe_id)
    if recipe_id in CAMERA_RECIPES:
        camera_tier = "mixed" if camera_tier is None else camera_tier
        if camera_tier != "mixed" and (type(camera_tier) is not int or not 0 <= camera_tier <= 4):
            raise ValueError("Camera tier must be mixed or an integer from 0 through 4")
    elif camera_tier is not None:
        raise ValueError("--capture-tier requires a camera recipe")
    source = PdfSplitSource.read(dataset)
    validation = source.verify_native()
    destination = output_destination(source.root, output)
    sources = _source_hashes(recipe)
    runtime = _runtime()
    reports = views = 0
    with staged_output(destination) as stage:
        (stage / "images").mkdir()
        manifest = stage / "captures.jsonl"
        with manifest.open("xb") as stream:
            for report in source.records():
                reports += 1
                for view in _capture_report(source, report, recipe, dpi, camera_tier, stage):
                    stream.write(_encoded(view) + b"\n")
                    views += 1
        if reports != validation["reports"] or views != validation["pages"]:
            raise ValueError("Capture inventory disagrees with the verified PDF source")
        source.verify_snapshot()
        if _source_hashes(recipe) != sources:
            raise ValueError("Capture implementation changed during the run")
        receipt = {
            "capture_schema_version": 1, "source_authority": "retained-pdf", "source": source.source,
            "seed_derivation": "sha256-canonical-json-prefix64-v1", "dataset_seed": source.meta["seed"],
            "source_raster_digest": "medextract-raster-v1", "rasterizer": "PDFium BGR",
            "dpi": dpi, "recipe_id": recipe.recipe_id, "recipe_revision": recipe.revision,
            "requested_camera_tier": camera_tier, "reports": reports, "views": views,
            "captures_manifest_sha256": file_sha256(manifest), "source_checks": validation["checks"],
            "implementation_sha256": sources, "runtime": runtime,
        }
        (stage / "metadata.json").write_bytes(_encoded(receipt) + b"\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Validated schema-v3 PDF source directory")
    parser.add_argument("--output", type=Path, required=True, help="New or empty capture directory")
    parser.add_argument("--capture-recipe", choices=_RECIPE_IDS, required=True)
    parser.add_argument("--capture-tier", choices=("0", "1", "2", "3", "4", "mixed"))
    parser.add_argument("--dpi", type=int, default=144)
    args = parser.parse_args(argv)
    tier = args.capture_tier if args.capture_tier in (None, "mixed") else int(args.capture_tier)
    try:
        receipt = capture_dataset(args.dataset, args.output, args.capture_recipe, dpi=args.dpi, camera_tier=tier)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Capture error: {exc}", file=sys.stderr)
        return 2
    print(f"Captured {receipt['views']} views from {receipt['reports']} reports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
