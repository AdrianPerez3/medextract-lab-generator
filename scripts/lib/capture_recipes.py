"""Versioned captures of decoded synthetic PDF pages."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import json
import random
import re
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np


PHOTOCOPY_FRACTIONS = (0.59, 0.65, 0.72)
PHOTOCOPY_BLUR_RADII = (0.28, 0.38, 0.48)
PHOTOCOPY_JPEG_QUALITIES = (61, 68, 74)
_CAMERA_TIER_WEIGHTS = (0.05, 0.20, 0.35, 0.25, 0.15)
_FINAL_JPEG_QUALITY = 85
CAMERA_RECIPES = ("camera-v1", "camera-v2")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _is_sha256(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class RasterPage:
    """Source page and its decoded BGR pixels. Keep the buffer alive during capture."""

    pixels: np.ndarray
    pdf_sha256: str
    page: int
    dpi: int
    pdf_size: tuple[float, float]
    render_plan_sha256: str | None = None

    def __post_init__(self):
        import numpy as np

        pixels = self.pixels
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3
                or pixels.shape[2] != 3 or not pixels.size):
            raise ValueError("Raster page pixels must be a nonempty uint8 BGR array")
        if not _is_sha256(self.pdf_sha256) or (self.render_plan_sha256 is not None
                                              and not _is_sha256(self.render_plan_sha256)):
            raise ValueError("Raster page source SHA-256 must use 64 lowercase hexadecimal characters")
        if type(self.page) is not int or self.page < 1 or type(self.dpi) is not int or self.dpi < 1:
            raise ValueError("Raster page number and DPI must be positive integers")
        frame = self.pdf_size
        try:
            valid_frame = (isinstance(frame, (tuple, list)) and len(frame) == 2
                           and all(type(value) in (int, float) and isfinite(value) and value > 0 for value in frame))
        except OverflowError:
            valid_frame = False
        if not valid_frame:
            raise ValueError("Raster page PDF dimensions must be two positive finite numbers")
        object.__setattr__(self, "pdf_size", tuple(frame))

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    @property
    def source_raster_sha256(self) -> str:
        import numpy as np

        frame = _canonical_json(["medextract-raster-v1", self.width, self.height, "BGR"])
        digest = sha256(frame + b"\n")
        digest.update(memoryview(np.ascontiguousarray(self.pixels)).cast("B"))
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CaptureRecipe:
    recipe_id: str
    revision: int
    encoding: str
    geometry_mode: str
    parameters: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class CapturedPage:
    image_bytes: bytes
    width: int
    height: int
    encoding: str
    recipe_id: str
    recipe_revision: int
    seed_hex: str
    sha256: str
    source_raster_sha256: str
    operations: tuple[dict, ...]
    geometry_stages: tuple[dict, ...]
    resolved_tier: int | None = None
    numpy_seed: int | None = None


_RECIPES = {
    "clean-v2": CaptureRecipe(
        "clean-v2", 2, "JPEG", "identity", (("jpeg_quality", _FINAL_JPEG_QUALITY),),
    ),
    "photocopy-v1": CaptureRecipe(
        "photocopy-v1", 1, "JPEG", "identity", (
            ("resample_fractions", PHOTOCOPY_FRACTIONS), ("blur_radii", PHOTOCOPY_BLUR_RADII),
            ("jpeg_qualities", PHOTOCOPY_JPEG_QUALITIES),
        ),
    ),
    "camera-v1": CaptureRecipe(
        "camera-v1", 1, "JPEG", "projective",
        (("jpeg_quality", _FINAL_JPEG_QUALITY), ("mixed_tier_weights", _CAMERA_TIER_WEIGHTS)),
    ),
    # Opt-in: camera-v1 draws, warps and tiers with the faster float32 noise kernel.
    "camera-v2": CaptureRecipe(
        "camera-v2", 1, "JPEG", "projective",
        (("jpeg_quality", _FINAL_JPEG_QUALITY), ("mixed_tier_weights", _CAMERA_TIER_WEIGHTS),
         ("noise_kernel", "pcg64-float32-tiled-v1")),
    ),
}


def get_capture_recipe(recipe_id: str) -> CaptureRecipe:
    try:
        return _RECIPES[recipe_id]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported capture recipe: {recipe_id!r}") from exc


def derive_capture_seed(dataset_seed: int, report_id: str, page: int, view_id: str, recipe_revision: int) -> int:
    """Derive a stable unsigned seed independent of page processing order."""
    if (type(dataset_seed) is not int or type(page) is not int or page < 1
            or type(recipe_revision) is not int or recipe_revision < 1
            or not all(isinstance(item, str) and item for item in (report_id, view_id))):
        raise ValueError("Invalid capture seed inputs")
    key = _canonical_json([dataset_seed, report_id, page, view_id, recipe_revision])
    return int.from_bytes(sha256(key).digest()[:8], "big")


def _operation(name, **parameters):
    return {"name": name, "applied": True, "geometry": "identity", "parameters": parameters}


def _encode_bgr_jpeg(pixels):
    import cv2

    success, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, _FINAL_JPEG_QUALITY])
    if not success:
        raise OSError("Could not encode capture as JPEG")
    return data.tobytes()


def _photocopy(source, seed):
    from io import BytesIO

    from PIL import Image

    from ..make_paired_views import photocopy_settings, write_photocopy

    pixels = source.pixels[..., ::-1]
    with Image.fromarray(pixels) as image, BytesIO() as destination:
        image.info["dpi"] = (source.dpi, source.dpi)
        fraction, blur, quality, size = photocopy_settings(image.size, seed)
        write_photocopy(image, destination, seed=seed)
        data = destination.getvalue()
    operations = (
        _operation("grayscale", mode="L"),
        _operation("resample_down", filter="LANCZOS", fraction=fraction, size=list(size)),
        _operation("gaussian_blur", radius=blur),
        _operation("resample_up", filter="BILINEAR", size=[source.width, source.height]),
        _operation("tonal_gradient_and_noise", contrast=0.88, offset=22, vertical_gradient=[0, 4],
                   sigma=1.9, dtype="float32", strip_rows=128, rng="numpy.default_rng"),
        _operation("jpeg_encode", backend="pillow", quality=quality, mode="L", dpi=[source.dpi, source.dpi]),
    )
    return data, operations


def _edge_stages(operations):
    import numpy as np

    to_edge = np.array(((1, 0, 0.5), (0, 1, 0.5), (0, 0, 1)))
    to_center = np.array(((1, 0, -0.5), (0, 1, -0.5), (0, 0, 1)))
    return tuple(
        {
            "name": operation["name"],
            "matrix": (to_edge @ np.asarray(operation["matrix"]) @ to_center).tolist(),
            "canvas": list(operation["canvas"]), "clip": list(operation["clip"]),
        }
        for operation in operations if operation["applied"] and operation["geometry"] == "projective"
    )


def capture_page(
    source: RasterPage,
    recipe: CaptureRecipe,
    seed: int,
    *,
    camera_tier: int | Literal["mixed"] | None = None,
) -> CapturedPage:
    """Encode a capture and bind actual ordered operations to the source raster."""
    if not isinstance(recipe, CaptureRecipe) or recipe != get_capture_recipe(recipe.recipe_id):
        raise ValueError("Expected a registered capture recipe and revision")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Capture seed must be an unsigned 64-bit integer")
    if recipe.recipe_id not in CAMERA_RECIPES and camera_tier is not None:
        raise ValueError("Capture tier is available only for camera recipes")

    source_raster_sha256 = source.source_raster_sha256
    size = source.width, source.height
    stages = ()
    tier = numpy_seed = None
    jpeg = _operation("jpeg_encode", backend="opencv", quality=_FINAL_JPEG_QUALITY, mode="BGR")
    if recipe.recipe_id == "clean-v2":
        data = _encode_bgr_jpeg(source.pixels)
        operations = (jpeg,)
    elif recipe.recipe_id == "photocopy-v1":
        data, operations = _photocopy(source, seed)
    else:
        if camera_tier not in (None, "mixed") and (type(camera_tier) is not int or not 0 <= camera_tier <= 4):
            raise ValueError("Camera capture tier must be 0–4 or mixed")
        from .degradation_engine import DegradationEngine

        rng = random.Random(seed)
        tier = (rng.choices(range(5), weights=_CAMERA_TIER_WEIGHTS, k=1)[0]
                if camera_tier in (None, "mixed") else camera_tier)
        kernel = dict(recipe.parameters).get("noise_kernel", "randomstate-tiled-v1")
        pixels, trace = DegradationEngine(noise_kernel=kernel).degrade_with_trace(source.pixels, tier, rng)
        size = pixels.shape[1], pixels.shape[0]
        data = _encode_bgr_jpeg(pixels)
        numpy_seed = trace["numpy_seed"]
        operations = (*trace["operations"], jpeg)
        stages = _edge_stages(operations)
    return CapturedPage(
        data, *size, recipe.encoding, recipe.recipe_id, recipe.revision, f"{seed:016x}",
        sha256(data).hexdigest(), source_raster_sha256, operations, stages, tier, numpy_seed,
    )
