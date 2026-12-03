"""Day 8: opt-in camera-v2 recipe with a faster noise kernel, and byte locks on the legacy recipe."""

from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.lib.capture_recipes import RasterPage, capture_page, get_capture_recipe


# Digests computed with the R4.1 checkpoint source before camera-v2 existed.
_CAMERA_V1 = {
    0: "b1790f0dec9a9a35eac89ab45b3d1562ce324c059ed5fbde1fd8ee50282a046f",
    1: "2f856e7afebb7bb2de059d5d671473039ceaf9cf815ddddc2f143332a90a04fa",
    2: "de92d476138078008027c08df65f7c5f7571b2b6112fe895e766c092250837b4",
    3: "e2b99fd4b45b368e321e5cb42451608f90dac56cdec87edf756e2cb606156655",
    4: "d365a81faef5fd78230d4888d058eed102d2592da6f7ebfab47f09e4c9c66837",
}
_LEGACY_NOISE = {8.0: "63e15a2f11cab6450902a315b8931003fbcb957209a0d89f2dbf8b68ad589487",
                 22.0: "dcf5c3707f2b2743809c16a228c9066976d07468451efbae0aa0ba3840c8c63a"}


def _raster():
    rows, cols = np.mgrid[0:300, 0:240]
    pixels = np.stack([(rows * 3 + cols) % 256, (rows * 7) % 256, (cols * 5) % 256], -1).astype(np.uint8)
    return RasterPage(np.ascontiguousarray(pixels), "a" * 64, 1, 72, (240.0, 300.0))


@pytest.mark.parametrize("tier", range(5))
def test_camera_v1_bytes_are_locked(tier):
    captured = capture_page(_raster(), get_capture_recipe("camera-v1"), 20261130 + tier, camera_tier=tier)
    assert captured.sha256 == _CAMERA_V1[tier]


@pytest.mark.parametrize("sigma", (8.0, 22.0))
def test_legacy_noise_kernel_bytes_are_locked(sigma):
    from scripts.lib.degradation_engine import _gaussian_noise

    result = _gaussian_noise(_raster().pixels, sigma, np.random.RandomState(11))
    assert sha256(result.tobytes()).hexdigest() == _LEGACY_NOISE[sigma]


def test_camera_v2_is_a_distinct_opt_in_revision():
    recipe = get_capture_recipe("camera-v2")
    assert (recipe.recipe_id, recipe.revision, recipe.geometry_mode) == ("camera-v2", 1, "projective")
    assert dict(recipe.parameters)["noise_kernel"] == "pcg64-float32-tiled-v1"
    assert dict(get_capture_recipe("camera-v1").parameters).get("noise_kernel") is None


@pytest.mark.parametrize("tier", (2, 3, 4))
def test_camera_v2_keeps_camera_v1_draws_and_geometry_and_changes_only_the_noise(tier):
    seed = 20261130 + tier
    first = capture_page(_raster(), get_capture_recipe("camera-v1"), seed, camera_tier=tier)
    second = capture_page(_raster(), get_capture_recipe("camera-v2"), seed, camera_tier=tier)
    assert (second.resolved_tier, second.numpy_seed) == (first.resolved_tier, first.numpy_seed)
    assert second.geometry_stages == first.geometry_stages
    names = [operation["name"] for operation in first.operations]
    assert [operation["name"] for operation in second.operations] == names
    for old, new in zip(first.operations, second.operations, strict=True):
        if old["name"] == "gaussian_noise":
            assert new["kernel"] == "pcg64-float32-tiled-v1" and new["seed_sequence"] == [first.numpy_seed, 1]
            assert {key: new[key] for key in old} == old
        else:
            assert new == old
    assert second.sha256 != first.sha256
    again = capture_page(_raster(), get_capture_recipe("camera-v2"), seed, camera_tier=tier)
    assert again.sha256 == second.sha256


@pytest.mark.parametrize("sigma", (8.0, 22.0))
def test_pcg64_noise_matches_the_legacy_noise_distribution(sigma):
    from scripts.lib.degradation_engine import _gaussian_noise, _gaussian_noise_pcg64

    flat = np.full((600, 500, 3), 128, np.uint8)
    legacy = _gaussian_noise(flat, sigma, np.random.RandomState(3)).astype(np.float64) - 128
    fast = _gaussian_noise_pcg64(flat, sigma, np.random.default_rng(3)).astype(np.float64) - 128
    assert abs(fast.mean() - legacy.mean()) < 0.1
    assert abs(fast.std() - legacy.std()) < 0.05 * legacy.std()


def test_camera_v2_bundle_projects_and_replays_exactly(tmp_path):
    import generate_complete_synthetic as generator
    from scripts.capture_report_views import capture_dataset
    from scripts.lib.capture_bundle import project_capture_views, validate_capture_views

    dataset = tmp_path / "pdfs"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--report-profile", "es-ES",
                           "--case-namespace", "camera-v2-test", "--count", "2", "--workers", "1",
                           "--output", str(dataset)]) == 0
    captures = tmp_path / "camera-v2"
    capture_dataset(dataset, captures, "camera-v2", dpi=144, camera_tier="mixed")
    project_capture_views(dataset, captures, tmp_path / "geometry")
    receipt = validate_capture_views(dataset, captures, projection=tmp_path / "geometry", verify_raster=True)
    assert receipt["passed"] and receipt["counts"]["replayed_views"] == 2, receipt
    meta = json.loads((captures / "metadata.json").read_bytes())
    assert meta["recipe_id"] == "camera-v2" and "scripts/lib/degradation_engine.py" in meta["implementation_sha256"]


def test_strict_replay_reports_implementation_drift_and_still_proves_identical_bytes(tmp_path):
    import generate_complete_synthetic as generator
    from scripts.capture_report_views import capture_dataset
    from scripts.lib.capture_bundle import encoded, validate_capture_views

    dataset = tmp_path / "pdfs"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--report-profile", "en-US",
                           "--case-namespace", "drift-test", "--count", "1", "--workers", "1",
                           "--output", str(dataset)]) == 0
    captures = tmp_path / "clean"
    capture_dataset(dataset, captures, "clean-v2", dpi=137)
    meta = json.loads((captures / "metadata.json").read_bytes())
    meta["implementation_sha256"]["scripts/lib/capture_recipes.py"] = "0" * 64
    (captures / "metadata.json").write_bytes(encoded(meta) + b"\n")
    receipt = validate_capture_views(dataset, captures, verify_raster=True)
    assert receipt["passed"] and receipt["checks"]["raster_replay"] == {"status": "pass"}
    assert receipt["replay_implementation"] == {"recorded_matches_current": False,
                                                "differing_paths": ["scripts/lib/capture_recipes.py"]}
