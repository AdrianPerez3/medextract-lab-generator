"""R3.2 production CLIs: detached projection, retained-bundle readback, strict replay and E3 pairing."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

import generate_complete_synthetic as generator
from scripts.capture_report_views import capture_dataset
from scripts.lib.platform_support import symlink_or_skip


_SIZES = {("es-ES", 137): (1133, 1602), ("es-ES", 144): (1191, 1684),
          ("en-US", 137): (1165, 1507), ("en-US", 144): (1224, 1584)}
_FAMILY = {"es-ES": "sectioned-table", "en-US": "stacked-panel"}


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def generate(root, profile="en-US", family=None, *, scenario=("--scenario", "glucose-absent-repeat-v1")):
    family = family or _FAMILY[profile]
    assert generator.main(["--schema-version", "3", "--format", "pdf", *scenario,
                           "--report-profile", profile, "--template-family", family,
                           "--case-namespace", "r32-cli-test", "--count", "1", "--workers", "1",
                           "--output", str(root)]) == 0
    return root


def project(dataset, captures, output, *options):
    from scripts.project_capture_views import main

    return main(["--dataset", str(dataset), "--captures", str(captures), "--output", str(output), *options])


def validate(capsys, dataset, captures, projection=None, *, strict=False):
    from scripts.validate_capture_views import main

    capsys.readouterr()
    options = ["--dataset", str(dataset), "--captures", str(captures), "--json-receipt"]
    if projection is not None:
        options += ["--projection", str(projection)]
    if strict:
        options.append("--verify-raster")
    code = main(options)
    return code, json.loads(capsys.readouterr().out)


def statuses(receipt):
    return {name: check["status"] for name, check in receipt["checks"].items()}


def rewrite_captures(bundle, edit):
    """Apply an edit and refresh every declared digest, as a coherent forger would."""
    records = lines(bundle / "captures.jsonl")
    edit(records)
    data = b"".join(_encoded(record) + b"\n" for record in records)
    (bundle / "captures.jsonl").write_bytes(data)
    meta = json.loads((bundle / "metadata.json").read_bytes())
    meta["captures_manifest_sha256"] = sha256(data).hexdigest()
    meta["views"] = len(records)
    (bundle / "metadata.json").write_bytes(_encoded(meta) + b"\n")


def replace_image(bundle, index, data):
    def edit(records):
        target = bundle / records[index]["path"]
        target.write_bytes(data)
        records[index]["sha256"] = sha256(data).hexdigest()
    rewrite_captures(bundle, edit)


@pytest.fixture(scope="module")
def letter(tmp_path_factory):
    root = tmp_path_factory.mktemp("letter")
    dataset = generate(root / "pdfs")
    clean, camera = root / "clean", root / "camera"
    capture_dataset(dataset, clean, "clean-v2", dpi=137)
    capture_dataset(dataset, camera, "camera-v1", dpi=137, camera_tier=2)
    return dataset, clean, camera


@pytest.mark.parametrize("profile", ("es-ES", "en-US"))
@pytest.mark.parametrize("dpi", (137, 144))
def test_a4_and_letter_bundles_project_and_replay_exactly(tmp_path, capsys, profile, dpi):
    dataset = generate(tmp_path / "pdfs", profile)
    reports = lines(dataset / "reports.jsonl")
    for recipe, tier in (("clean-v2", None), ("photocopy-v1", None), ("camera-v1", "mixed")):
        captures, projection = tmp_path / recipe, tmp_path / f"{recipe}-geometry"
        capture_dataset(dataset, captures, recipe, dpi=dpi, camera_tier=tier)
        assert project(dataset, captures, projection) == 0
        code, receipt = validate(capsys, dataset, captures, projection, strict=True)
        assert code == 0 and receipt["passed"], receipt
        assert statuses(receipt) == dict.fromkeys(
            ("source_integrity", "artifact_integrity", "registered_geometry", "raster_replay"), "pass")
        assert receipt["counts"]["views"] == len(reports) and receipt["counts"]["replayed_views"] == len(reports)
        records = lines(projection / "projection.jsonl")
        assert [(r["report_id"], r["page"]) for r in records] == [(r["report_id"], 1) for r in reports]
        for record in records:
            assert record["raster"]["size"] == list(_SIZES[profile, dpi])
            assert record["image"]["size"] == list(_SIZES[profile, dpi])
            assert record["report_profile"] == profile and record["recipe"]["recipe_id"] == recipe
            assert record["counts"]["rows"] == 1 and record["legibility"] == "not_assessed"
            if recipe != "camera-v1":
                assert record["stages"] == [] and record["page_region"]["geometry_state"] == "complete"
                assert record["rows"][0]["scoring_eligible"]
        meta = json.loads((projection / "metadata.json").read_bytes())
        assert meta["projection_manifest_sha256"] == sha256((projection / "projection.jsonl").read_bytes()).hexdigest()
        assert meta["captures"]["metadata_sha256"] == sha256((captures / "metadata.json").read_bytes()).hexdigest()
        assert meta["checks"]["raster_replay"] == {"status": "unavailable", "reason": "not_requested"}


def test_rehashed_foreign_and_shifted_images_pass_structure_but_fail_strict_replay(tmp_path, capsys, letter):
    import cv2
    import numpy as np

    dataset, clean, _ = letter
    for name in ("foreign", "shifted"):
        bundle = tmp_path / name
        capture_dataset(dataset, bundle, "clean-v2", dpi=137)
        records = lines(bundle / "captures.jsonl")
        if name == "foreign":
            # Same Letter size, real JPEG of the other report issue.
            data = (bundle / records[1]["path"]).read_bytes()
        else:
            pixels = cv2.imdecode(np.frombuffer((bundle / records[0]["path"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            shifted = np.full_like(pixels, 255)
            shifted[:, :-9] = pixels[:, 9:]
            data = cv2.imencode(".jpg", shifted, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        replace_image(bundle, 0, data)
        code, receipt = validate(capsys, dataset, bundle)
        assert code == 0 and receipt["checks"]["raster_replay"]["reason"] == "not_requested", receipt
        code, receipt = validate(capsys, dataset, bundle, strict=True)
        assert code == 1 and statuses(receipt)["raster_replay"] == "fail"
        assert statuses(receipt)["artifact_integrity"] == "pass"
        assert "RPT_000000" in receipt["checks"]["raster_replay"]["reason"]
        assert "JPEG" in receipt["checks"]["raster_replay"]["reason"]


def test_forged_geometry_claims_fail_structure_or_strict_replay(tmp_path, capsys, letter):
    dataset, _, camera = letter
    import shutil

    lone = tmp_path / "stage-only"
    shutil.copytree(camera, lone)

    def nudge_stage(records):
        import numpy as np

        # The stage and its composed pdf_to_image agree; only the operation trace still disagrees.
        view = records[0]
        view["geometry_stages"][0]["matrix"][0][2] += 3.0
        transform = np.diag((view["width"] / view["source_pdf"]["size_points"][0],
                             view["height"] / view["source_pdf"]["size_points"][1], 1.0))
        for stage in view["geometry_stages"]:
            transform = np.asarray(stage["matrix"]) @ transform
        view["pdf_to_image"] = transform.tolist()
    rewrite_captures(lone, nudge_stage)
    code, receipt = validate(capsys, dataset, lone)
    assert code == 1 and statuses(receipt)["registered_geometry"] == "fail"
    assert "operation trace" in receipt["checks"]["registered_geometry"]["reason"]

    coherent = tmp_path / "coherent"
    shutil.copytree(camera, coherent)

    def nudge_everything(records):
        import numpy as np

        view = records[0]
        warp = next(op for op in view["operations"] if op.get("geometry") == "projective")
        warp["matrix"][0][2] += 3.0
        to_edge = np.array(((1, 0, 0.5), (0, 1, 0.5), (0, 0, 1)))
        to_center = np.array(((1, 0, -0.5), (0, 1, -0.5), (0, 0, 1)))
        view["geometry_stages"][0]["matrix"] = (to_edge @ np.asarray(warp["matrix"]) @ to_center).tolist()
        transform = np.diag((view["width"] / view["source_pdf"]["size_points"][0],
                             view["height"] / view["source_pdf"]["size_points"][1], 1.0))
        for stage in view["geometry_stages"]:
            transform = np.asarray(stage["matrix"]) @ transform
        view["pdf_to_image"] = transform.tolist()
    rewrite_captures(coherent, nudge_everything)
    code, receipt = validate(capsys, dataset, coherent)
    assert code == 0, receipt
    code, receipt = validate(capsys, dataset, coherent, strict=True)
    assert code == 1 and statuses(receipt)["raster_replay"] == "fail"
    assert "operation" in receipt["checks"]["raster_replay"]["reason"]


@pytest.mark.parametrize("mutation", ("extra_file", "missing_image", "duplicate_record", "reordered",
                                      "symlink_image", "path_escape", "noncanonical_line", "duplicate_key"))
def test_bundle_inventory_and_ownership_negatives(tmp_path, capsys, letter, mutation):
    import shutil

    dataset, clean, _ = letter
    bundle = tmp_path / "bundle"
    shutil.copytree(clean, bundle)
    records = lines(bundle / "captures.jsonl")
    first = bundle / records[0]["path"]
    if mutation == "extra_file":
        (bundle / "images" / "extra.jpg").write_bytes(first.read_bytes())
    elif mutation == "missing_image":
        first.unlink()
    elif mutation == "duplicate_record":
        rewrite_captures(bundle, lambda rows: rows.append(dict(rows[0])))
    elif mutation == "reordered":
        rewrite_captures(bundle, lambda rows: rows.reverse())
    elif mutation == "symlink_image":
        outside = tmp_path / "outside.jpg"
        outside.write_bytes(first.read_bytes())
        first.unlink()
        symlink_or_skip(first, outside)
    elif mutation == "path_escape":
        outside = tmp_path / "escaped.jpg"
        outside.write_bytes(first.read_bytes())

        def escape(rows):
            rows[0]["path"] = "../escaped.jpg"
        rewrite_captures(bundle, escape)
    elif mutation == "noncanonical_line":
        data = (bundle / "captures.jsonl").read_bytes().replace(b'{"capture_schema_version":1,', b'{"capture_schema_version": 1,', 1)
        (bundle / "captures.jsonl").write_bytes(data)
        meta = json.loads((bundle / "metadata.json").read_bytes())
        meta["captures_manifest_sha256"] = sha256(data).hexdigest()
        (bundle / "metadata.json").write_bytes(_encoded(meta) + b"\n")
    else:
        data = (bundle / "captures.jsonl").read_bytes().replace(b'{"capture_schema_version":1,', b'{"capture_schema_version":1,"page":1,', 1)
        (bundle / "captures.jsonl").write_bytes(data)
        meta = json.loads((bundle / "metadata.json").read_bytes())
        meta["captures_manifest_sha256"] = sha256(data).hexdigest()
        (bundle / "metadata.json").write_bytes(_encoded(meta) + b"\n")
    code, receipt = validate(capsys, dataset, bundle)
    assert code == 1 and statuses(receipt)["artifact_integrity"] == "fail", receipt
    assert receipt["checks"]["raster_replay"]["status"] == "unavailable"


def test_projection_readback_rejects_rehashed_geometry_and_stale_bindings(tmp_path, capsys, letter):
    import shutil

    dataset, _, camera = letter
    good = tmp_path / "good"
    assert project(dataset, camera, good) == 0
    assert validate(capsys, dataset, camera, good)[0] == 0

    def tampered(name, edit):
        target = tmp_path / name
        shutil.copytree(good, target)
        records = lines(target / "projection.jsonl")
        edit(records)
        data = b"".join(_encoded(record) + b"\n" for record in records)
        (target / "projection.jsonl").write_bytes(data)
        meta = json.loads((target / "metadata.json").read_bytes())
        meta["projection_manifest_sha256"] = sha256(data).hexdigest()
        (target / "metadata.json").write_bytes(_encoded(meta) + b"\n")
        return target

    def envelope(records):
        cell = records[0]["rows"][0]["cells"]["value"]
        xs, ys = zip(*cell["polygon"])
        cell["polygon"] = [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]

    def eligible(records):
        records[0]["rows"][0]["scoring_eligible"] = not records[0]["rows"][0]["scoring_eligible"]

    for name, edit in (("envelope", envelope), ("eligible", eligible)):
        code, receipt = validate(capsys, dataset, camera, tampered(name, edit))
        assert code == 1 and statuses(receipt)["registered_geometry"] == "fail", name
        assert statuses(receipt)["artifact_integrity"] == "pass"

    # A projection made from another bundle stays bound to that bundle's bytes.
    other = tmp_path / "other-camera"
    capture_dataset(dataset, other, "camera-v1", dpi=137, camera_tier=3)
    code, receipt = validate(capsys, dataset, other, good)
    assert code == 1 and statuses(receipt)["registered_geometry"] == "fail"


def test_runtime_pin_mismatch_makes_required_replay_unavailable(tmp_path, capsys, letter):
    import shutil

    dataset, clean, _ = letter
    bundle = tmp_path / "pinned"
    shutil.copytree(clean, bundle)
    meta = json.loads((bundle / "metadata.json").read_bytes())
    meta["runtime"]["pdfium"] = "0.0.0@another-build"
    (bundle / "metadata.json").write_bytes(_encoded(meta) + b"\n")
    assert validate(capsys, dataset, bundle)[0] == 0
    code, receipt = validate(capsys, dataset, bundle, strict=True)
    assert code == 2 and receipt["checks"]["raster_replay"] == {
        "status": "unavailable", "reason": "runtime_mismatch:pdfium"}
    assert receipt["passed"] is False


def test_projected_camera_cells_reject_envelope_only_and_wrong_column_anchors(tmp_path, letter):
    from scripts.lib.lab_row_geometry import build_geometry
    from scripts.lib.lab_row_scoring import score_evaluation
    from scripts.prepare_capture_scoring import main as prepare

    dataset, _, camera = letter
    geometry = tmp_path / "geometry"
    assert project(dataset, camera, geometry) == 0
    scoring = tmp_path / "scoring"
    assert prepare(["--dataset", str(dataset), "--view", "camera", str(camera), str(geometry),
                    "--output", str(scoring)]) == 0
    pages = lines(scoring / "manifest.jsonl")
    outcomes = {}
    for variant in ("oracle", "envelope", "wrong_column"):
        decisions = []
        for page in pages:
            candidates = []
            for row in page["rows"]:
                cells = row["cells"]
                if not all(cells[field]["visibility"] == "visible" for field in ("test_name", "value")):
                    continue
                fields = {field: cell["text"] for field, cell in cells.items() if cell["visibility"] == "visible"}
                anchors = {field: [sum(axis) / len(cells[field]["polygon"]) for axis in zip(*cells[field]["polygon"])]
                           for field in fields}
                if variant == "envelope":
                    located = build_geometry(page["image_size"], [(0, f, c["polygon"]) for f, c in cells.items()
                                                                  if "polygon" in c])
                    xs, ys = zip(*cells["value"]["polygon"])
                    corners = [(min(xs) + .01, min(ys) + .01), (max(xs) - .01, min(ys) + .01),
                               (min(xs) + .01, max(ys) - .01), (max(xs) - .01, max(ys) - .01)]
                    outside = [p for p in corners if located.locate(p)[2] == "outside_cell"]
                    assert outside, "tier-2 camera cells must expose an envelope-only region"
                    anchors["value"] = list(outside[0])
                elif variant == "wrong_column":
                    anchors["value"] = anchors["test_name"]
                candidates.append({"prediction_id": row["observation_id"], "fields": fields, "anchors": anchors})
            decisions.append({key: page[key] for key in ("schema_version", "report_id", "view_id", "page",
                                                          "image_sha256", "image_size")}
                             | {"engine_status": "completed", "predictions": candidates, "decisions": [
                                 {"candidate_ids": [c["prediction_id"]], "selected_id": c["prediction_id"],
                                  "status": "accepted", "reason": "control", "image_sha256": page["image_sha256"]}
                                 for c in candidates]})
        path = tmp_path / f"{variant}.jsonl"
        path.write_bytes(b"".join(_encoded(item) + b"\n" for item in decisions))
        outcomes[variant] = score_evaluation(scoring / "manifest.jsonl", path, protocol=scoring / "protocol.json")
    eligible = outcomes["oracle"]["metrics"]["tuple"]["expected"]
    assert eligible >= 1 and outcomes["oracle"]["metrics"]["tuple"]["matched"] == eligible
    assert outcomes["envelope"]["metrics"]["headline_errors"] == {"outside_cell": eligible}
    assert outcomes["wrong_column"]["metrics"]["headline_errors"] == {"wrong_column": eligible}


def test_two_page_report_with_repeated_loinc_pairs_by_report_view(tmp_path, capsys, monkeypatch):
    from scripts.lib.lab_row_scoring import score_evaluation
    from scripts.prepare_capture_scoring import main as prepare

    original = generator.render_simple_pdf

    def tall_rows(report, config, output, **options):
        return original(report, {**config, "row_height_factor": 19}, output, **options)

    monkeypatch.setattr(generator, "render_simple_pdf", tall_rows)
    dataset = generate(tmp_path / "pdfs", "en-US", "sectioned-table", scenario=())
    report, = lines(dataset / "reports.jsonl")
    assert report["pages"] == 2 and report["result_count"] == 2
    bundles = {}
    for label, recipe, tier in (("clean", "clean-v2", None), ("camera", "camera-v1", 2)):
        captures, geometry = tmp_path / label, tmp_path / f"{label}-geometry"
        capture_dataset(dataset, captures, recipe, dpi=137, camera_tier=tier)
        assert project(dataset, captures, geometry) == 0
        assert validate(capsys, dataset, captures, geometry, strict=True)[0] == 0
        records = lines(geometry / "projection.jsonl")
        assert [r["page"] for r in records] == [1, 2] and len({r["view_id"] for r in records}) == 2
        assert len({r["report_view_id"] for r in records}) == 1
        rows = [row for r in records for row in r["rows"]]
        assert [(row["result_index"], row["loinc"]) for row in rows] == [(0, "2345-7"), (1, "2345-7")]
        assert rows[0]["observation_id"] != rows[1]["observation_id"]
        bundles[label] = captures, geometry
    scoring = tmp_path / "scoring"
    assert prepare(["--dataset", str(dataset), *(item for label, (c, g) in bundles.items()
                                                  for item in ("--view", label, str(c), str(g))),
                    "--output", str(scoring)]) == 0
    manifest = lines(scoring / "manifest.jsonl")
    crosswalk = lines(scoring / "crosswalk.jsonl")
    assert len(manifest) == len(crosswalk) == 4
    assert json.loads((scoring / "protocol.json").read_bytes())["paired_conditions"] == ["clean", "camera"]
    oracle = []
    for page in manifest:
        candidates = []
        for row in page["rows"]:
            cells = row["cells"]
            if not all(cells[field]["visibility"] == "visible" for field in ("test_name", "value")):
                continue
            fields = {f: c["text"] for f, c in cells.items() if c["visibility"] == "visible"}
            anchors = {f: [sum(axis) / len(cells[f]["polygon"]) for axis in zip(*cells[f]["polygon"])] for f in fields}
            candidates.append({"prediction_id": row["observation_id"], "fields": fields, "anchors": anchors})
        oracle.append({key: page[key] for key in ("schema_version", "report_id", "view_id", "page", "image_sha256",
                                                  "image_size")}
                      | {"engine_status": "completed", "predictions": candidates, "decisions": [
                          {"candidate_ids": [c["prediction_id"]], "selected_id": c["prediction_id"],
                           "status": "accepted", "reason": "control", "image_sha256": page["image_sha256"]}
                          for c in candidates]})
    predictions = scoring / "oracle.jsonl"
    predictions.write_bytes(b"".join(_encoded(item) + b"\n" for item in oracle))
    result = score_evaluation(scoring / "manifest.jsonl", predictions, protocol=scoring / "protocol.json")
    assert result["transitions"]["registered_views"]["pairs"] == 1
    assert result["transitions"]["registered_views"]["rows"] == 2
    assert result["metrics"]["tuple"]["matched"] == result["metrics"]["tuple"]["expected"] >= 2

    # Page-qualified capture IDs as E3 views split one report condition in two and are refused.
    by_page = scoring / "page-view-manifest.jsonl"
    by_page.write_bytes(b"".join(_encoded({**page, "view_id": link["view_id"]}) + b"\n"
                                 for page, link in zip(manifest, crosswalk, strict=True)))
    protocol = json.loads((scoring / "protocol.json").read_bytes())
    protocol["manifest_sha256"] = sha256(by_page.read_bytes()).hexdigest()
    (scoring / "page-protocol.json").write_bytes(_encoded(protocol))
    page_predictions = scoring / "page-oracle.jsonl"
    page_predictions.write_bytes(b"".join(_encoded({**item, "view_id": link["view_id"]}) + b"\n"
                                          for item, link in zip(oracle, crosswalk, strict=True)))
    with pytest.raises(ValueError, match="one report view"):
        score_evaluation(by_page, page_predictions, protocol=scoring / "page-protocol.json")

    # Same-size page JPEGs exchanged with refreshed digests survive structure and fail replay.
    clean = bundles["clean"][0]

    def swap(records):
        first, second = (clean / record["path"] for record in records)
        a, b = first.read_bytes(), second.read_bytes()
        first.write_bytes(b)
        second.write_bytes(a)
        records[0]["sha256"], records[1]["sha256"] = records[1]["sha256"], records[0]["sha256"]
    rewrite_captures(clean, swap)
    assert validate(capsys, dataset, clean)[0] == 0
    code, receipt = validate(capsys, dataset, clean, strict=True)
    assert code == 1 and statuses(receipt)["raster_replay"] == "fail"


def test_scoring_inputs_are_isolated_from_answers_and_name_no_condition(tmp_path, letter):
    from scripts.lib.fresh_ocr_evaluation import _load_inputs
    from scripts.prepare_capture_scoring import main as prepare

    dataset, clean, camera = letter
    views = []
    for label, bundle in (("clean", clean), ("camera", camera)):
        geometry = tmp_path / f"{label}-geometry"
        assert project(dataset, bundle, geometry) == 0
        views += ["--view", label, str(bundle), str(geometry)]
    scoring = tmp_path / "scoring"
    assert prepare(["--dataset", str(dataset), *views, "--output", str(scoring)]) == 0
    inputs = scoring / "inputs"
    assert {path.name for path in scoring.iterdir()} == {"inputs", "manifest.jsonl", "protocol.json",
                                                          "crosswalk.jsonl", "metadata.json"}
    assert {path.name for path in inputs.iterdir()} == {"inputs.jsonl", "images"}
    names = [path.name for path in (inputs / "images").iterdir()]
    assert len(names) == 4 and not any(recipe in name for name in names for recipe in ("clean", "camera", "photo"))
    rows = lines(inputs / "inputs.jsonl")
    assert all(row.keys() == {"schema_version", "report_id", "view_id", "page", "image_sha256", "image_size",
                              "image_path"} for row in rows)
    root, pages = _load_inputs(inputs / "inputs.jsonl", (inputs / "inputs.jsonl").read_bytes())
    assert len(pages) == 4
    links = lines(scoring / "crosswalk.jsonl")
    assert [link["image_path"] for link in links] == [f"inputs/{row['image_path']}" for row in rows]


def test_paired_views_with_identical_capture_settings_are_refused_with_a_reason(tmp_path, capsys, letter):
    import shutil

    from scripts.prepare_capture_scoring import main as prepare

    dataset, clean, _ = letter
    twin = tmp_path / "twin"
    shutil.copytree(clean, twin)
    meta = json.loads((twin / "metadata.json").read_bytes())
    meta["runtime"]["platform"] = "another-host"
    (twin / "metadata.json").write_bytes(_encoded(meta) + b"\n")
    views = []
    for label, bundle in (("first", clean), ("second", twin)):
        geometry = tmp_path / f"{label}-geometry"
        assert project(dataset, bundle, geometry) == 0
        views += ["--view", label, str(bundle), str(geometry)]
    capsys.readouterr()
    assert prepare(["--dataset", str(dataset), *views, "--output", str(tmp_path / "scoring")]) == 2
    assert "capture settings" in capsys.readouterr().err and not (tmp_path / "scoring").exists()


def test_blank_cells_stay_blank_when_partially_clipped():
    from scripts.lib.capture_scoring import _e3_cell

    polygon = [[0.0, 0.0], [5.0, 0.0], [5.0, 4.0], [0.0, 4.0]]
    partial = {"geometry_state": "partial", "content": "blank", "polygon": polygon}
    assert _e3_cell(partial, "") == {"visibility": "blank", "text": "", "polygon": polygon}
    printed = {**partial, "content": "printed"}
    assert _e3_cell(printed, "Glucose") == {"visibility": "clipped", "polygon": polygon}
    outside = {"geometry_state": "outside", "content": "blank", "polygon": []}
    assert _e3_cell(outside, "") == {"visibility": "clipped"}


def _camera_edit(name):
    def edit(records):
        view = next(record for record in records if record["geometry_stages"])
        if name == "float_width":
            records[0]["width"] = float(records[0]["width"])
        elif name == "float_clip":
            for item in (view["geometry_stages"][0], next(op for op in view["operations"] if op.get("clip"))):
                item["clip"] = [float(value) for value in item["clip"]]
        elif name == "int_size_points":
            records[0]["source_pdf"]["size_points"] = [612, 792]
        elif name == "nonhex_raster":
            records[0]["source_raster_sha256"] = "Z" * 64
        elif name == "forged_numpy_seed":
            view["numpy_seed"] = (view["numpy_seed"] + 1) % 2**31
    return edit


@pytest.mark.parametrize("mutation", ("float_width", "float_clip", "int_size_points", "nonhex_raster",
                                      "forged_numpy_seed", "views_float", "forged_source_checks",
                                      "runtime_string", "decompression_bomb"))
def test_type_aliases_and_forged_claims_fail_structural_readback(tmp_path, capsys, letter, mutation):
    import shutil

    dataset, _, camera = letter
    bundle = tmp_path / "bundle"
    shutil.copytree(camera, bundle)
    meta_path = bundle / "metadata.json"
    if mutation in ("views_float", "forged_source_checks", "runtime_string"):
        meta = json.loads(meta_path.read_bytes())
        if mutation == "views_float":
            meta["views"] = float(meta["views"])
        elif mutation == "forged_source_checks":
            meta["source_checks"]["pdf_text_geometry"] = {"status": "unavailable", "reason": "forged"}
        else:
            meta["runtime"] = "pinned"
        meta_path.write_bytes(_encoded(meta) + b"\n")
    elif mutation == "decompression_bomb":
        def bomb(records):
            path = bundle / records[0]["path"]
            data = bytearray(path.read_bytes())
            marker = data.index(b"\xff\xc0")
            data[marker + 5:marker + 9] = (20000).to_bytes(2, "big") * 2
            path.write_bytes(bytes(data))
            records[0]["sha256"] = sha256(bytes(data)).hexdigest()
        rewrite_captures(bundle, bomb)
    else:
        rewrite_captures(bundle, _camera_edit(mutation))
    code, receipt = validate(capsys, dataset, bundle)
    assert code == 1, receipt
    assert "fail" in statuses(receipt).values()


def test_mixed_tier_and_numpy_seed_are_recomputed_without_a_raster(tmp_path, capsys, letter):
    dataset, _, _ = letter
    mixed = tmp_path / "mixed"
    capture_dataset(dataset, mixed, "camera-v1", dpi=137, camera_tier="mixed")
    assert validate(capsys, dataset, mixed)[0] == 0

    def other_tier(records):
        records[0]["resolved_tier"] = (records[0]["resolved_tier"] + 1) % 5
    rewrite_captures(mixed, other_tier)
    code, receipt = validate(capsys, dataset, mixed)
    assert code == 1 and statuses(receipt)["artifact_integrity"] == "fail"
    assert "tier" in receipt["checks"]["artifact_integrity"]["reason"]


@pytest.mark.parametrize("mutation", ("page_true", "result_index_float", "eligible_int", "views_float",
                                      "garbage_checks", "implementation_garbage"))
def test_projection_readback_is_type_exact(tmp_path, capsys, letter, mutation):
    import shutil

    dataset, clean, _ = letter
    good = tmp_path / "good"
    assert project(dataset, clean, good) == 0
    target = tmp_path / "alias"
    shutil.copytree(good, target)
    records = lines(target / "projection.jsonl")
    meta = json.loads((target / "metadata.json").read_bytes())
    if mutation == "page_true":
        records[0]["page"] = True
    elif mutation == "result_index_float":
        records[0]["rows"][0]["result_index"] = 0.0
    elif mutation == "eligible_int":
        records[0]["rows"][0]["scoring_eligible"] = int(records[0]["rows"][0]["scoring_eligible"])
    elif mutation == "views_float":
        meta["views"] = float(meta["views"])
    elif mutation == "garbage_checks":
        meta["checks"] = {"raster_replay": "trust me"}
    else:
        meta["implementation_sha256"] = {"x": "y"}
    data = b"".join(_encoded(record) + b"\n" for record in records)
    (target / "projection.jsonl").write_bytes(data)
    meta["projection_manifest_sha256"] = sha256(data).hexdigest()
    (target / "metadata.json").write_bytes(_encoded(meta) + b"\n")
    code, receipt = validate(capsys, dataset, clean, target)
    assert code == 1 and statuses(receipt)["registered_geometry"] == "fail", receipt


def test_projection_replay_claims_are_reported_separately_from_verified_replay(tmp_path, capsys, letter):
    dataset, clean, _ = letter
    geometry = tmp_path / "geometry"
    assert project(dataset, clean, geometry, "--verify-raster") == 0
    code, receipt = validate(capsys, dataset, clean, geometry)
    assert code == 0 and receipt["projection_claims"]["raster_replay"] == {"status": "pass"}
    assert receipt["checks"]["raster_replay"] == {"status": "unavailable", "reason": "not_requested"}


def test_outputs_inside_the_dataset_root_and_missing_inputs_are_usage_errors(tmp_path, capsys, letter):
    from scripts.validate_capture_views import main as validate_main

    dataset, clean, _ = letter
    for inside in (dataset / "geo", dataset / "coordinates" / ".." / "geo2", clean / "GEO"):
        assert project(dataset, clean, inside) == 2
        assert not (dataset / "geo").exists() and not (dataset / "geo2").exists()
    assert validate_main(["--dataset", str(tmp_path / "missing"), "--captures", str(clean)]) == 2
