"""Exercise the on-disk contract through independent artifact mutations."""
import hashlib
import json
import shutil

import pytest

import generate_complete_synthetic as generator
from scripts.lib.dataset_integrity import _check_generator_sources, check_run
from scripts.lib.platform_support import symlink_or_skip

DATA = generator._DATA_DIR


def test_source_inventory_accepts_archived_layout_and_rejects_partial_current_layout(tmp_path):
    names = ("generate_complete_synthetic.py", "scripts/lib/report_layout.py", "scripts/lib/pdf_renderer.py")
    paths = {name: tmp_path / name for name in names}
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    current = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    previous = {names[0]: "0" * 64}
    assert _check_generator_sources(current, paths, True)
    assert not _check_generator_sources(previous, paths, False)
    with pytest.raises(ValueError, match="Generator source differs"):
        _check_generator_sources(previous, paths, True)
    for invalid in ({names[0]: current[names[0]]}, {**previous, names[1]: current[names[1]]}):
        with pytest.raises(ValueError, match="source inventory"):
            _check_generator_sources(invalid, paths, False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    root = tmp_path_factory.mktemp("integrity") / "run"
    assert generator.main(["--output", str(root), "--seed", "42", "--count", "1", "--workers", "1",
                           "--format", "both", "--tiers", "1,0,0,0,0", "--sft", "--dpo", "--grpo"]) == 0
    return root


def test_valid_run(clean):
    summary = check_run(clean, DATA, 0, verify_source=True)
    assert summary["reports"] == 1 and summary["pages"] == summary["images"] >= 1


@pytest.mark.parametrize("mutation,reason", [
    ("pair", "Name or unit"), ("unit", "Name or unit"), ("literal", "Visible result"),
    ("jpeg", "digest"), ("dangling", "page-image paths"), ("dpo", "distinct"),
    ("training", "target differs"), ("coverage", "observed"), ("extra", "Unexpected files"),
    ("inputs", "input digest"), ("source", "source differs"),
])
def test_rejects_damaged_run(tmp_path, clean, mutation, reason):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    manifest = root / "reports.jsonl"
    rec = read(manifest)
    if mutation in {"pair", "unit", "literal"}:
        relative = rec["ground_truth"]
        path = root / relative
        gt = read(path)
        row = gt["results"][0]
        row[{"pair": "test_name", "unit": "unit", "literal": "value"}[mutation]] = "WRONG"
        write(path, gt)
        rec["sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(manifest, rec)
    elif mutation == "jpeg":
        with (root / rec["images"][0]).open("ab") as stream:
            stream.write(b"changed but still decodable")
    elif mutation == "extra":
        (root / "ground_truth" / "extra.json").write_text("{}")
    elif mutation == "dangling":
        rec["images"].append("images/absent.jpg")
        write(manifest, rec)
    elif mutation in ("dpo", "training"):
        p = root / ("dpo_train.jsonl" if mutation == "dpo" else "sft_train.jsonl")
        record = read(p)
        if mutation == "dpo":
            record["rejected_response"] = record["messages"][-1]["content"]
        else:
            record["messages"][-1]["content"] = "{}"
        write(p, record)
    elif mutation == "coverage":
        p = root / "coverage_report.json"
        stats = read(p)
        stats["unique_loincs_covered"] += 1
        write(p, stats)
    else:
        p = root / "metadata.json"
        metadata = read(p)
        hashes = metadata["input_sha256" if mutation == "inputs" else "source_sha256"]
        hashes[next(iter(hashes))] = "0" * 64
        write(p, metadata)
    with pytest.raises(ValueError, match=reason):
        check_run(root, DATA, 0, verify_source=True)


def test_symlink_or_skip_creates_file_and_directory_links(tmp_path):
    target = tmp_path / "target.json"
    target.write_bytes(b"{}")
    symlink_or_skip(tmp_path / "file-link", target)
    symlink_or_skip(tmp_path / "directory-link", tmp_path, target_is_directory=True)
    assert (tmp_path / "file-link").is_symlink() and (tmp_path / "file-link").read_bytes() == b"{}"
    assert (tmp_path / "directory-link").is_symlink() and (tmp_path / "directory-link").samefile(tmp_path)


@pytest.mark.parametrize("platform_name", ["nt", "posix"])
def test_symlink_or_skip_skips_only_when_windows_refuses_the_link(tmp_path, monkeypatch, platform_name):
    import os

    from scripts.lib import platform_support

    class RefusingOs:  # Only the helper's own os reference changes; a global os.name would break pathlib.
        name = platform_name

        @staticmethod
        def symlink(*args, **kwargs):
            raise OSError("A required privilege is not held by the client")

        def __getattr__(self, attribute):
            return getattr(os, attribute)

    monkeypatch.setattr(platform_support, "os", RefusingOs())
    with pytest.raises(BaseException) as refused:
        platform_support.symlink_or_skip(tmp_path / "link", tmp_path, target_is_directory=True)
    if platform_name == "nt":  # Windows without the privilege skips with the declared reason.
        assert refused.type is pytest.skip.Exception
        assert str(refused.value) == "Creating symlinks needs privilege on this platform"
    else:  # On POSIX the failure stays a failure, never a skip.
        assert refused.type is OSError and str(refused.value) == "A required privilege is not held by the client"
    assert list(tmp_path.iterdir()) == []


@pytest.fixture(scope="module", params=[False, True], ids=["no-coordinates", "coordinates"])
def boundary_run(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("dataset-boundary") / "run"
    args = ["--output", str(root), "--seed", "42", "--count", "1", "--workers", "1",
            "--format", "both", "--tiers", "1,0,0,0,0", "--dpi", "72", "--sft", "--dpo", "--grpo"]
    if request.param:
        args.append("--coordinates")
    assert generator.main(args) == 0
    return root


@pytest.mark.parametrize("relative", [
    "metadata.json", "reports.jsonl", "coverage_report.json",
    "sft_train.jsonl", "dpo_train.jsonl", "grpo_train.jsonl",
    "images", "pdfs", "ground_truth", "normalized_ground_truth",
    "images/RPT_000000.jpg", "pdfs/RPT_000000.pdf",
    "ground_truth/RPT_000000.json", "normalized_ground_truth/RPT_000000.json",
])
def test_schema_v2_rejects_outside_dataset_entries(tmp_path, boundary_run, capsys, relative):
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    shutil.copytree(boundary_run, root)
    path = root / relative
    outside = tmp_path / "outside"
    path.rename(outside)
    symlink_or_skip(path, outside, target_is_directory=outside.is_dir())
    # Moving the entry preserves its bytes and every recorded digest.
    expected = f"Dataset artifact path leaves the dataset: {relative}"
    with pytest.raises(ValueError, match=expected):
        check_run(root, DATA, 0, verify_source=True)
    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    assert expected in out.err and expected in receipt["error"]
    assert receipt["checks"]["artifact_integrity"]["status"] == "fail"


@pytest.mark.parametrize(("folder", "kind"), [
    ("images", "file"), ("images", "directory"), ("images", "dangling"),
    ("pdfs", "directory"), ("ground_truth", "dangling"), ("normalized_ground_truth", "directory"),
])
def test_schema_v2_owned_inventory_counts_every_entry(tmp_path, boundary_run, folder, kind):
    root = tmp_path / "run"
    shutil.copytree(boundary_run, root)
    extra = root / folder / "extra"
    if kind == "file":
        extra.write_bytes(b"undeclared")
    elif kind == "directory":
        extra.mkdir()
    else:
        symlink_or_skip(extra, root / "missing-target")
    with pytest.raises(ValueError, match=f"Unexpected files in {folder}: {folder}/extra"):
        check_run(root, DATA, 0)


def test_schema_v2_does_not_read_outside_metadata_before_dispatch(tmp_path, clean, capsys):
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    shutil.copytree(clean, root)
    outside = tmp_path / "invalid.json"
    outside.write_text("{invalid")
    (root / "metadata.json").unlink()
    symlink_or_skip(root / "metadata.json", outside)
    assert validate(["--dataset", str(root), "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["dataset_schema_version"] is None
    assert receipt["checks"]["artifact_integrity"]["status"] == "fail"
    assert receipt["error"] == "Dataset artifact path leaves the dataset: metadata.json"


@pytest.mark.parametrize("relative", ["sft_train.jsonl", "images"])
def test_schema_v2_disabled_paths_distinguish_dangling_links_from_absence(tmp_path, relative):
    root = tmp_path / "run"
    assert generator.main(["--output", str(root), "--seed", "42", "--count", "1",
                           "--workers", "1", "--format", "pdf"]) == 0
    assert check_run(root, DATA, 0)["passed"]
    symlink_or_skip(root / relative, root / "missing-target", target_is_directory=relative == "images")
    with pytest.raises(ValueError, match=f"dataset artifact.*{relative}"):
        check_run(root, DATA, 0)


def test_schema_v2_allows_root_alias_contained_media_link_and_analysis_sibling(tmp_path, boundary_run):
    root = tmp_path / "run"
    shutil.copytree(boundary_run, root)
    images = root / "images"
    stored_images = root / "stored-images"
    images.rename(stored_images)
    image = stored_images / "RPT_000000.jpg"
    stored_image = root / "cached-page.jpg"
    image.rename(stored_image)
    symlink_or_skip(image, stored_image)
    symlink_or_skip(images, stored_images, target_is_directory=True)
    (root / "splits").mkdir()
    (root / "analysis.html").write_text("Local analysis")
    alias = tmp_path / "alias"
    symlink_or_skip(alias, root, target_is_directory=True)
    assert check_run(alias, DATA, 0, verify_source=True)["passed"]


def test_inside_link_uses_root_identity_with_case_alias(tmp_path, clean):
    root = tmp_path / "StoredRun"
    alias = tmp_path / "storedrun"
    shutil.copytree(clean, root)
    if not alias.is_dir() or not alias.samefile(root):
        pytest.skip("This control requires a case-insensitive filesystem")

    meta = root / "metadata.json"
    stored_meta = root / "cached-metadata.json"
    meta.rename(stored_meta)
    symlink_or_skip(meta, stored_meta)
    assert check_run(alias, DATA, 0, verify_source=True)["passed"]


@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_schema_v2_requires_regular_media_before_decoding(tmp_path, clean, monkeypatch, kind):
    import os
    from PIL import Image

    root = tmp_path / "run"
    shutil.copytree(clean, root)
    image = root / "images/RPT_000000.jpg"
    image.unlink()
    if kind == "directory":
        image.mkdir()
    elif hasattr(os, "mkfifo"):
        os.mkfifo(image)
    else:
        pytest.skip("Named pipes as filesystem entries require POSIX")

    def unexpected_decode(*args, **kwargs):
        pytest.fail("A nonregular artifact reached the JPEG decoder")

    monkeypatch.setattr(Image, "open", unexpected_decode)
    with pytest.raises(ValueError, match="Invalid dataset artifact type for images/RPT_000000.jpg"):
        check_run(root, DATA, 0)


@pytest.mark.parametrize("marker", ["reports.jsonl", "normalized_ground_truth", "metadata.json"])
def test_invalid_manifest_marker_does_not_fall_back_to_legacy(tmp_path, capsys, marker):
    from scripts.validate_synthetic_dataset import main as validate

    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "images").mkdir()
    write(tmp_path / "ground_truth/report.json", {"results": [{"loinc": "718-7", "test_name": "Hb", "value": "7"}]})
    (tmp_path / "images/report.jpg").write_bytes(b"legacy inventory-only fixture")
    if marker == "metadata.json":
        write(tmp_path / marker, {"schema_version": None})
    else:
        symlink_or_skip(tmp_path / marker, tmp_path / "missing-target",
                        target_is_directory=marker == "normalized_ground_truth")
    assert validate(["--dataset", str(tmp_path), "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checks"]["artifact_integrity"]["status"] == "fail"
    assert "metadata.json" in receipt["error"] or "Invalid schema version" in receipt["error"]
    assert not (tmp_path / "validation_report.json").exists()


def test_rejects_jointly_impossible_differential():
    from scripts.lib.dataset_integrity import check_projection
    raw, visible = [], []
    for code in ("770-8", "736-9", "5905-5", "713-8", "706-2"):
        row = {"loinc": code, "test_name": code, "unit": "%", "value": "21.0",
               "reference_range": "10.0 - 80.0", "flag": None, "panel": "CBC"}
        raw.append(row)
        visible.append({**row, "value": "21,00", "reference_range": "10,0 - 80,0"})
    with pytest.raises(ValueError, match="differential percentages"):
        check_projection(visible, raw, 5, True, True)


@pytest.mark.parametrize("mutation,reason", [
    ("dpi", "dimensions disagree"), ("missing", "policy metadata"), ("downgrade", "revision|Eligible code set|Input hash inventory"), ("flag", "forbids"),
    ("reference", "forbids"), ("manifest", "reference policy"), ("notice", "synthetic training notice"),
])
def test_modern_policy_is_enforced_after_digest_recomputation(tmp_path, clean, mutation, reason):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "metadata.json"
    meta = read(path)
    manifest = root / "reports.jsonl"
    rec = read(manifest)
    if mutation in {"flag", "reference"}:
        key = rec["normalized_ground_truth"]
        doc = read(root / key)
        row = doc["results"][0]
        row["flag" if mutation == "flag" else "reference_range"] = "A" if mutation == "flag" else "1 - 2"
        write(root / key, doc)
        rec["sha256"][key] = hashlib.sha256((root / key).read_bytes()).hexdigest()
    elif mutation == "notice":
        from reportlab.pdfgen.canvas import Canvas
        key = rec["pdf"]
        replacement = Canvas(str(root / key))
        for _ in range(rec["pages"]):
            replacement.drawString(36, 36, "Example report")
            replacement.showPage()
        replacement.save()
        rec["sha256"][key] = hashlib.sha256((root / key).read_bytes()).hexdigest()
    elif mutation == "manifest":
        rec["reference_policy"] = "simulated"
    elif mutation == "downgrade":
        del meta["simulation_revision"]
    elif mutation == "missing":
        del meta["numeric_vocabulary"]
    else:
        meta["dpi"] = 144
    write(manifest, rec)
    write(path, meta)
    with pytest.raises(ValueError, match=reason):
        check_run(root, DATA, 0)


def test_legacy_v2_projection_still_accepts_simulated_intervals(tmp_path):
    root = tmp_path / "old"
    data = tmp_path / "data"
    data.mkdir()
    write(data / "reference_ranges.json", {"718-7": {"unit":"g/dL","min":1,"max":30}})
    write(data / "loinc_metadata.json", {})
    write(data / "panel_definitions.json", {"panels":[]})
    assert generator.main(["--output", str(root), "--data-dir", str(data), "--count", "1", "--format", "pdf",
                           "--include-heuristic-numerics", "--simulated-reference-ranges", "--name-style", "catalog"]) == 0
    path = root / "metadata.json"
    meta = read(path)
    for key in ("numeric_vocabulary", "reference_policy", "profile_kind", "dpi", "simulation_revision", "name_style"):
        del meta[key]
    del meta["input_sha256"]["simulation_policy"]
    del meta["pdf_heading_revision"]
    del meta["seed"]
    del meta["python_version"]
    del meta["runtime_versions"]
    (root / "pdf_headings.jsonl").unlink()
    write(path, meta)
    manifest = root / "reports.jsonl"
    rec = read(manifest)
    del rec["reference_policy"]
    # Earlier schema-v2 revisions accept a unique integer seed without
    # reconstructing the later public schedule.
    rec["seed"] = -1
    write(manifest, rec)
    assert check_run(root, data, 0)["reports"] == 1


@pytest.mark.parametrize(("dilution", "expected"), [("1:40", None), ("1:320", "H"), ("1:640", "H")])
def test_titre_flags_follow_printed_strict_threshold(dilution, expected):
    from random import Random
    from unittest.mock import patch
    from scripts.lib.dataset_integrity import check_projection
    from scripts.lib.value_generator import ValueGenerator
    vg = ValueGenerator.__new__(ValueGenerator)
    vg._ranges = {"titre": {"type": "titre"}}
    rng = Random(42)
    with patch.object(rng, "choice", return_value=dilution):
        result = vg._generate_semiquantitative("titre", rng, None, False)
    assert result.ref_formatted == "< 1:320"
    assert result.flag == expected
    raw = {"value": dilution, "reference_range": "< 1:320", "flag": expected, "unit": "",
           "loinc": "titre", "test_name": "titre", "panel": "test"}
    check_projection([raw], [raw], 5, True, False, simulation_revision=2)
    wrong = {**raw, "flag": "L"}
    with pytest.raises(ValueError, match="titre flag"):
        check_projection([wrong], [wrong], 5, True, False, simulation_revision=2)


def test_single_titre_without_comparator_has_no_flag():
    from random import Random
    from unittest.mock import patch
    from scripts.lib.value_generator import ValueGenerator
    vg = ValueGenerator.__new__(ValueGenerator)
    vg._ranges = {"titre": {"type": "titre"}}
    with patch.object(vg, "_parse_titre_series", return_value=["1:10"]):
        result = vg._generate_semiquantitative("titre", Random(4), None, False)
    assert (result.value, result.ref_formatted, result.flag) == ("1:10", "1:10", None)


def test_confirmed_erroneous_282_terms_cannot_be_generated_even_with_custom_ranges(tmp_path, monkeypatch):
    from scripts.lib import value_generator as values
    terms = {code: {"scale": "Qn", "property": "Naric", "units": [unit]}
             for code, unit in [("107370-9", "/uL"), ("107371-7", "uL")]}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    ranges = tmp_path / "ranges.json"
    write(ranges, {code: {"min": 1, "max": 2, "unit": term["units"][0]} for code, term in terms.items()})
    for extended in (True, False):
        vg = values.ValueGenerator(str(ranges), "", include_heuristic_numerics=extended)
        assert vg.loinc_codes == []
        for code in (*terms, "114503-6", "114504-4"):
            assert not vg.has_loinc(code)


@pytest.mark.parametrize("code", ["1385-4", "19568-5", "42242-8", "42493-7"])
def test_nonactive_283_terms_are_excluded_in_both_modes(code, tmp_path, monkeypatch):
    from scripts.lib import value_generator as values
    monkeypatch.setattr(values, "load_terms", lambda: {code: {"scale":"Ord","property":"PrThr","units":[]}})
    ranges = tmp_path / "ranges.json"
    write(ranges, {code: {"scale":"Ord"}})
    for extended in (False, True):
        vg = values.ValueGenerator(str(ranges), "", include_heuristic_numerics=extended)
        assert not vg.has_loinc(code)


def test_answer_policy_cannot_be_widened_by_local_ranges_or_numeric_mode(tmp_path, monkeypatch):
    import random
    from scripts.lib import value_generator as values
    terms = {code: {"scale":"Ord", "property":"PrThr", "units":[]} for code in ("bound","unbound")}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    monkeypatch.setattr(values, "load_simulation_policy", lambda: {"binary_answer_lists":{"bound":"LL360-9"}})
    ranges = tmp_path / "ranges.json"
    write(ranges, {code: {"answers":["Heterozygous", "Wild type"]} for code in terms})
    for extended in (False, True):
        vg = values.ValueGenerator(str(ranges), "", include_heuristic_numerics=extended)
        assert vg.loinc_codes == ["bound"]
        assert {vg.generate("bound", random.Random(seed)).value for seed in range(50)} == {"Positivo", "Negativo"}


def test_source_alias_policy_preserves_qualifiers_and_medical_symbols(monkeypatch):
    from scripts.lib import terminology
    from scripts.lib.build_terminology import display_key
    unsafe = "Cristales de urato., Sedimento"
    qualified = "Cristales de urato amorfo, Sedimento"
    monkeypatch.setattr(terminology, "load_simulation_policy", lambda: {"excluded_display_names":{"12454-5":[unsafe]}})
    assert terminology.simulation_names("12454-5", {"names":{"mexico":[unsafe], "spain":[qualified]}}) == {"spain":[qualified]}
    assert display_key(unsafe) == display_key("Cristales de urato , Sedimento")
    assert display_key("RBC # Bld") != display_key("RBC Bld")
    assert display_key("1.05") != display_key("105")


def test_unsupported_strip_and_titre_models_abstain_with_custom_ranges(tmp_path, monkeypatch):
    from scripts.lib import value_generator as values
    terms = {"5803-2":{"scale":"Qn","property":"LsCnc","units":["[pH]"]},
             "5811-5":{"scale":"Qn","property":"SpGrav","units":["1"]},
             "71707-4":{"scale":"SemiQn","property":"Titr","units":[]}}
    monkeypatch.setattr(values, "load_terms", lambda: terms)
    ranges = tmp_path / "ranges.json"
    write(ranges, {code: {"min":1,"max":2,"unit":t["units"][0] if t["units"] else ""} for code,t in terms.items()})
    for extended in (False, True):
        assert values.ValueGenerator(str(ranges), "", include_heuristic_numerics=extended).loinc_codes == []


def test_expected_count_failure_does_not_announce_success(clean, capsys):
    from scripts import validate_synthetic_dataset as validator

    assert validator.main(["--dataset", str(clean), "--expected-count", "2"]) == 1
    output = capsys.readouterr()
    assert '"passed": true' not in output.out
    assert "Expected 2 reports, verified 1" in output.err


def test_checks_jpeg_pixels_after_matching_digest(tmp_path, clean):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    manifest = root / "reports.jsonl"
    record = read(manifest)
    name = record["images"][0]
    page = root / name
    image = page.read_bytes()
    page.write_bytes(image[:len(image) // 2])
    record["sha256"][name] = hashlib.sha256(page.read_bytes()).hexdigest()
    write(manifest, record)
    with pytest.raises(ValueError, match="truncated"):
        check_run(root, DATA, 0)


def test_current_binary_reference_and_flag_are_reconciled():
    from scripts.lib.dataset_integrity import check_projection

    base = {"test_name": "Simulated binary", "value": "Positivo", "unit": "", "reference_range": "Negativo",
            "flag": "A", "loinc": "demo", "panel": ""}
    for value, reference, flag in (("Positivo", "Negativo", "A"), ("Negativo", "Negativo", None)):
        row = {**base, "value": value, "reference_range": reference, "flag": flag}
        check_projection([row], [row], 5, False, True, "simulated", 4)
    for value, reference, flag in (("Positivo", "Negativo", None), ("Negativo", "Negativo", "A"),
                                   ("Positivo", "Positivo", "A")):
        row = {**base, "value": value, "reference_range": reference, "flag": flag}
        with pytest.raises(ValueError, match="binary"):
            check_projection([row], [row], 5, False, True, "simulated", 4)
        # Revisions before the binary answer policy retain their old rules.
        check_projection([row], [row], 5, False, True, "simulated", 3)


def test_panel_spelling_is_checked_against_the_run_revision_and_section_visibility():
    from scripts.lib.dataset_integrity import check_projection

    normalized = {"loinc": "demo", "test_name": "Prueba", "unit": "", "value": "Resultado",
                  "reference_range": "", "flag": None, "panel": "Otros Analisis"}
    accented = {**normalized, "panel": "Otros análisis"}
    for revision, expected, wrong in [(2, accented, normalized), (1, normalized, accented)]:
        check_projection([expected], [normalized], 3, True, True, template_text_revision=revision)
        with pytest.raises(ValueError, match="Visible result differs"):
            check_projection([wrong], [normalized], 3, True, True, template_text_revision=revision)
        check_projection([{**expected, "panel": ""}], [normalized], 3, False, True, template_text_revision=revision)
    custom = {**normalized, "panel": "Mi sección personalizada"}
    check_projection([custom], [custom], 3, True, True, template_text_revision=2)


@pytest.mark.parametrize("change", ["run_seed", "report_seed"])
def test_provenance_contradiction_is_diagnosed(tmp_path, capsys, change):
    from random import Random
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    assert generator.main(["--output", str(root), "--format", "pdf", "--count", "2",
                           "--seed", "42", "--workers", "1", "--coordinates"]) == 0
    assert check_run(root, DATA, 0, verify_source=True)["passed"]
    manifest_path = root / "reports.jsonl"
    records = [json.loads(line) for line in manifest_path.read_bytes().splitlines()]
    if change == "run_seed":
        metadata_path = root / "metadata.json"
        metadata = read(metadata_path)
        metadata["seed"] = 43
        write(metadata_path, metadata)
        record = records[0]
        expected = Random("43").getrandbits(53)
    else:
        record = records[1]
        expected = record["seed"]
        record["seed"] += 7
        manifest_path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    assert record["seed"] != expected

    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    diagnostic = (f"{record['report_id']}: Report seed disagrees with metadata.json seed schedule "
                  f"(expected {expected}, recorded {record['seed']})")
    assert receipt["error"] == diagnostic and diagnostic in out.err
    assert receipt["checks"]["artifact_integrity"] == {
        "status": "fail", "reason": "artifact_validation_failed",
    }
    assert receipt["checks"]["pdf_text_geometry"]["status"] == "unavailable"


@pytest.mark.parametrize("invalid", ["missing", None, True, 42.0, "42"])
def test_current_metadata_requires_an_integer_run_seed(tmp_path, clean, invalid):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "metadata.json"
    metadata = read(path)
    if invalid == "missing":
        del metadata["seed"]
    else:
        metadata["seed"] = invalid
    write(path, metadata)
    with pytest.raises(ValueError, match=r"Invalid dataset seed in metadata.json: expected an integer"):
        check_run(root, DATA, 0)


@pytest.mark.parametrize(("run_seed", "expected_first"), [
    (-42, 1709946270949858),
    (9007199254740993, 4398004031617681),
])
def test_seed_schedule_preserves_signed_and_wide_run_seeds(tmp_path, run_seed, expected_first):
    root = tmp_path / "run"
    assert generator.main(["--output", str(root), "--format", "pdf", "--count", "2",
                           "--seed", str(run_seed), "--workers", "1"]) == 0
    assert read(root / "metadata.json")["seed"] == run_seed
    rows = [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]
    assert [row["seed"] for row in rows] == [expected_first, expected_first + 1]
    assert check_run(root, DATA, 0, verify_source=True)["reports"] == 2


def test_seed_schedule_wraps_at_the_53_bit_boundary(tmp_path, monkeypatch):
    from scripts.lib import dataset_integrity

    root = tmp_path / "run"
    assert generator.main(["--output", str(root), "--format", "pdf", "--count", "4",
                           "--seed", "42", "--workers", "1"]) == 0
    path = root / "reports.jsonl"
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    for record, seed in zip(records, [2**53 - 2, 2**53 - 1, 0, 1], strict=True):
        record["seed"] = seed
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    class NearWrap:
        def __init__(self, seed):
            assert seed == "42"

        def getrandbits(self, bits):
            assert bits == 53
            return 2**53 - 2

    # Supply a controlled first draw to reach rollover with four reports.
    monkeypatch.setattr(dataset_integrity, "Random", NearWrap)
    assert check_run(root, DATA, 0, verify_source=True)["reports"] == 4


def test_seed_schedule_rejects_more_than_one_unique_cycle(tmp_path, clean):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "metadata.json"
    metadata = read(path)
    metadata["count"] = 2**53 + 1
    write(path, metadata)
    with pytest.raises(ValueError, match="Report count exceeds the 53-bit seed schedule"):
        check_run(root, DATA, 0)


@pytest.mark.parametrize("fmt", ["jpg", "both"])
def test_zero_weight_report_tier_fails_artifact_receipt(tmp_path, clean, capsys, fmt):
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    if fmt == "jpg":
        assert generator.main(["--output", str(root), "--seed", "42", "--count", "1", "--workers", "1",
                               "--format", fmt, "--tiers", "1,0,0,0,0", "--dpi", "72"]) == 0
    else:
        shutil.copytree(clean, root)
    assert check_run(root, DATA, 0, verify_source=True)["passed"]

    path = root / "reports.jsonl"
    record = read(path)
    assert record["tier"] == 0
    record["tier"] = 4
    # Preserve the JPEG bytes and all recorded artifact hashes.
    write(path, record)

    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    diagnostic = "RPT_000000: Degradation tier 4 has zero weight in metadata.json"
    assert receipt["error"] == diagnostic and diagnostic in out.err
    assert receipt["checks"]["artifact_integrity"] == {
        "status": "fail", "reason": "artifact_validation_failed",
    }
    assert receipt["checks"]["raster_replay"]["status"] == "unavailable"


@pytest.mark.parametrize("weights", [
    None, "1,0,0,0,0", [1, 0, 0, 0], [1, 0, 0, 0, 0, 0], [True, 0, 0, 0, 0],
    [1, 0, 0, 0, "0"], [1.25, -0.25, 0, 0, 0], [0.99999998, 0, 0, 0, 0], [0] * 5,
    [10**400, 0, 0, 0, 0], [1e308, 0, 0, 0, 1e308],
], ids=["missing", "not-array", "too-short", "too-long", "bool", "string-element", "negative",
        "outside-tolerance", "all-zero", "huge-integer", "huge-floats"])
def test_current_metadata_requires_valid_tier_weights(tmp_path, clean, weights):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "metadata.json"
    metadata = read(path)
    if weights is None:
        del metadata["tiers"]
    else:
        metadata["tiers"] = weights
    write(path, metadata)
    with pytest.raises(ValueError, match="Invalid degradation tier weights in metadata.json"):
        check_run(root, DATA, 0)


@pytest.mark.parametrize(("fmt", "weights", "tier"), [
    ("jpg", "0,-0.0,0,0,1.000000005", 4),
    ("pdf", "0,0,0,0,1", None),
])
def test_tier_policy_accepts_supported_jpeg_and_pdf_only(tmp_path, fmt, weights, tier):
    root = tmp_path / "run"
    args = ["--output", str(root), "--seed", "42", "--count", "1", "--workers", "1",
            "--format", fmt, "--tiers", weights, "--dpi", "72"]
    if fmt == "pdf":
        args.append("--coordinates")
    assert generator.main(args) == 0
    assert read(root / "reports.jsonl")["tier"] == tier
    assert check_run(root, DATA, 0, verify_source=True)["passed"]


@pytest.mark.parametrize(("field", "value", "diagnostic"), [
    ("python_version", "missing", "Invalid python_version"),
    ("python_version", None, "Invalid python_version"),
    ("python_version", " \t", "Invalid python_version"),
    ("runtime_versions", "missing", "Invalid runtime_versions"),
    ("runtime_versions", [], "Invalid runtime_versions"),
    ("runtime_versions.reportlab", "missing", "Missing runtime_versions entries"),
    ("runtime_versions.opencv", "missing", "Missing runtime_versions entries"),
    ("runtime_versions.PDFium", "missing", "Missing runtime_versions entries"),
    ("runtime_versions.Pillow", False, "Invalid runtime_versions entry 'Pillow'"),
    ("runtime_versions.pypdfium2", 5.15, "Invalid runtime_versions entry 'pypdfium2'"),
    ("runtime_versions.numpy", " \n", "Invalid runtime_versions entry 'numpy'"),
])
def test_runtime_metadata_fails_artifact_receipt(tmp_path, clean, capsys, field, value, diagnostic):
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "metadata.json"
    metadata = read(path)
    prefix, _, key = field.partition(".")
    target = metadata[prefix] if key else metadata
    if value == "missing":
        del target[key or prefix]
    else:
        target[key or prefix] = value
    write(path, metadata)

    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    assert diagnostic in receipt["error"] and receipt["error"] in out.err
    assert "metadata.json" in receipt["error"]
    assert receipt["checks"]["artifact_integrity"] == {
        "status": "fail", "reason": "artifact_validation_failed",
    }


@pytest.mark.parametrize("fmt", ["pdf", "jpg"])
def test_recorded_runtime_is_validated_by_format(tmp_path, fmt):
    root = tmp_path / "run"
    assert generator.main(["--output", str(root), "--seed", "42", "--count", "1", "--workers", "1",
                           "--format", fmt, "--tiers", "1,0,0,0,0", "--dpi", "72"]) == 0
    path = root / "metadata.json"
    metadata = read(path)
    # Represent a historical environment and retain a supplemental version.
    metadata["python_version"] = "3.11.0 (example build)\n[example compiler]"
    versions = metadata["runtime_versions"]
    versions.update(reportlab="4.4.10", freetype="2.13.3")
    if fmt == "pdf":
        assert "PDFium" not in versions
    else:
        versions["PDFium"] = "159.0.8149.0@sourcebuild-toolchained"
    write(path, metadata)
    assert check_run(root, DATA, 0, verify_source=True)["passed"]

    missing = "numpy" if fmt == "pdf" else "PDFium"
    recorded = versions.pop(missing)
    if fmt == "jpg":
        versions["pdfium"] = recorded
    write(path, metadata)
    with pytest.raises(ValueError, match=f"Missing runtime_versions entries in metadata.json: {missing}"):
        check_run(root, DATA, 0, verify_source=True)


@pytest.mark.parametrize(("field", "invalid"), [("seed", None), ("seed", True), ("seed", 2**53),
                                                ("tier", 6), ("tier", False), ("result_count", True)])
def test_current_manifest_scalar_types(tmp_path, clean, field, invalid):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "reports.jsonl"
    record = read(path)
    record[field] = invalid
    write(path, record)
    with pytest.raises(ValueError, match=field):
        check_run(root, DATA, 0)


def test_legacy_plausibility_handles_sign_grouping_and_nonfinite():
    from scripts.validate_synthetic_dataset import check_value_plausibility

    def warnings(value, low, high):
        return check_value_plausibility({"results": [{"loinc": "test", "value": value}]},
                                        {"test": {"min": low, "max": high}}, "test.json")

    assert not warnings("-7.5", -10, -5)
    assert not warnings("-75", -10, -5)
    assert warnings("-101", -10, -5)
    assert warnings("-0.1", -10, -5)
    assert warnings("1,234.50", 1, 10)
    assert warnings("1.234,50", 1, 10)
    assert not warnings("1.234", 1, 10)  # Historical normalized JSON uses decimal points.
    for value in ("NaN", "Infinity", "-inf", "1e400"):
        assert "finite" in warnings(value, 1, 10)[0]


def test_legacy_cli_reports_bad_row_fields_and_object_stream_errors(tmp_path, capsys):
    from scripts import validate_synthetic_dataset as validator

    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "images").mkdir()
    shutil.copyfile(DATA.parents[3] / "examples/report.jpg", tmp_path / "images/RPT_000000.jpg")
    # Preserve counts even if the printed report only retains 50 details.
    rows = [{"test_name": "Test", "value": 1, "loinc": [], "panel": {}} for _ in range(40)]
    rows.append({"loinc": "718-7", "value": None, "test_name": " "})
    write(tmp_path / "ground_truth/RPT_000000.json", {"results": rows})
    (tmp_path / "sft_train.jsonl").write_text("null\n")
    assert validator.main(["--dataset", str(tmp_path)]) == 1
    report = read(tmp_path / "validation_report.json")
    assert not report["passed"] and report["total_files"] == 1
    assert report["schema_errors"] == 82 and len(report["schema_error_details"]) == 50
    assert report["jsonl_errors"] == 1
    assert report["training_data"]["sft_train.jsonl"] == {"lines": 1, "errors": 1}
    assert "RESULT: VALIDATION FAILED" in capsys.readouterr().out


def test_legacy_json_receipt_keeps_the_legacy_verdict_and_marks_scope(tmp_path, capsys):
    from scripts.validate_synthetic_dataset import main as validate

    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "images").mkdir()
    write(tmp_path / "ground_truth/report.json", {
        "results": [{"loinc": "718-7", "test_name": "Hb", "value": "7"}],
    })
    (tmp_path / "images/report.jpg").write_bytes(b"legacy inventory-only fixture")
    assert validate(["--dataset", str(tmp_path), "--json-receipt"]) == 0
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    assert receipt["passed"] is True and receipt["dataset_schema_version"] is None
    assert receipt["receipt_schema_version"] == 3
    assert receipt["checks"]["artifact_integrity"] == {"status": "unavailable", "reason": "legacy_validation"}
    assert receipt["checks"]["pdf_text_geometry"] == {"status": "unavailable", "reason": "legacy_validation"}
    assert "VALIDATION PASSED" in out.err
    assert read(tmp_path / "validation_report.json")["passed"] is True


def test_receipt_is_json_on_missing_dataset_and_preserves_cli_exit(tmp_path, capsys):
    from scripts.validate_synthetic_dataset import main as validate

    missing = tmp_path / "absent"
    assert validate(["--dataset", str(missing), "--json-receipt"]) == 1
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    assert receipt["passed"] is False
    assert "Dataset directory not found" in receipt["error"] and "Dataset directory not found" in out.err
    assert receipt["checks"]["artifact_integrity"] == {"status": "unavailable", "reason": "validation_not_started"}
    assert receipt["checks"]["pdf_text_geometry"] == {"status": "unavailable", "reason": "validation_not_started"}


@pytest.mark.parametrize("code", ["2085-9", "2089-1"])
@pytest.mark.parametrize("european", [True, False])
@pytest.mark.parametrize("policy", ["omitted", "simulated"])
def test_rebalanced_cholesterol_display(code, european, policy):
    from scripts.lib.dataset_integrity import check_projection

    ref = "100.0 - 200.0" if policy == "simulated" else ""
    printed_ref = "100 - 200" if policy == "simulated" else ""
    total = {"test_name": "Total", "loinc": "2093-3", "unit": "mg/dL", "value": "200.0",
             "reference_range": ref, "flag": None, "panel": ""}
    component = {**total, "test_name": "Component", "loinc": code, "value": "125.0"}
    printed_total = {**total, "value": "200", "reference_range": printed_ref}
    tenth = "125,0" if european else "125.0"
    printed_component = {**component, "value": tenth, "reference_range": printed_ref}

    def check(raw, visible):
        check_projection(visible, raw, 5, False, european, policy, 4)

    check([total, component], [printed_total, printed_component])
    check([total, component], [printed_total, {**printed_component, "value": "125"}])

    def reject(raw, visible):
        with pytest.raises(ValueError, match="Visible result"):
            check(raw, visible)

    reject([component], [printed_component])  # No compatible total for rebalancing.
    reject([{**total, "unit": "mmol/L"}, component], [{**printed_total, "unit": "mmol/L"}, printed_component])
    for changes in ({"loinc": "2571-8"}, {"unit": "mmol/L"}):
        reject([total, {**component, **changes}], [printed_total, {**printed_component, **changes}])
    reject([total, {**component, "value": "125.0000000000000001"}], [printed_total, printed_component])
    reject([total, component], [printed_total, {**printed_component, "value": "125.0" if european else "125,0"}])
    reject([total, component], [printed_total, {**printed_component, "value": "126,0" if european else "126.0"}])


def test_training_jsonl_rejects_nonstandard_numbers_and_keeps_scanning_legacy(tmp_path):
    from scripts.lib.dataset_integrity import json_lines
    from scripts.validate_synthetic_dataset import check_jsonl_integrity

    path = tmp_path / "sft_train.jsonl"
    path.write_bytes(b'{"ok": true}\n{"nested": [NaN]}\n{"bad": "\xff"}\n{"ok": true}\n')
    count, errors = check_jsonl_integrity(path)
    assert count == 4 and len(errors) == 2
    assert "sft_train.jsonl:2" in errors[0] and "sft_train.jsonl:3" in errors[1]
    with pytest.raises(ValueError, match="sft_train.jsonl:2: invalid JSON"):
        list(json_lines(path))


def test_legacy_orphan_media_without_format_metadata(tmp_path):
    from scripts.validate_synthetic_dataset import validate_dataset
    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "images").mkdir()
    write(tmp_path / "ground_truth/report.json", {"results": [{"loinc": "718-7", "test_name": "Hb", "value": "7"}]})
    for name in ("report.jpg", "orphan.jpg"):
        (tmp_path / "images" / name).write_bytes(b"synthetic fixture")
    report = validate_dataset(tmp_path)
    assert not report["passed"] and any("no matching ground truth" in error for error in report["failures"])


@pytest.mark.parametrize("bad", [[], {"profiles": ["fake"]}, {"regions": {"demo": "1"}},
                                 {"templates": {"demo": True}}, {"profiles": {"demo": -1}}])
def test_legacy_malformed_coverage_returns_failed_receipt(tmp_path, bad):
    from scripts.validate_synthetic_dataset import validate_dataset
    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "images").mkdir()
    write(tmp_path / "ground_truth/report.json", {"results": [{"loinc": "718-7", "test_name": "Hb", "value": "7"}]})
    (tmp_path / "images/report.jpg").write_bytes(b"synthetic fixture")
    write(tmp_path / "coverage_report.json", bad)
    report = validate_dataset(tmp_path)
    assert not report["passed"] and any("coverage_report.json" in error for error in report["failures"])
    assert not read(tmp_path / "validation_report.json")["passed"]


@pytest.mark.parametrize("field,invalid", [
    ("schema_version", 2.0), ("min_loinc_coverage", False), ("min_loinc_coverage", -1),
])
def test_rejects_invalid_numeric_metadata(tmp_path, clean, field, invalid):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "metadata.json"
    metadata = read(path)
    metadata[field] = invalid
    write(path, metadata)
    with pytest.raises(ValueError, match="schema version|minimum coverage"):
        check_run(root, DATA, 0)


@pytest.mark.parametrize("field", ["total_reports", "failures", "loinc_counts", "profiles"])
def test_rejects_booleans_equivalent_to_recorded_counts(tmp_path, clean, field):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    path = root / "coverage_report.json"
    coverage = read(path)
    if isinstance(coverage[field], dict):
        code = next(k for k, n in coverage[field].items() if n in (0, 1))
        coverage[field][code] = bool(coverage[field][code])
    else:
        coverage[field] = bool(coverage[field])
    write(path, coverage)
    with pytest.raises(ValueError, match=field):
        check_run(root, DATA, 0)


def test_negative_coverage_has_a_cli_error_message(clean, capsys):
    from scripts.validate_synthetic_dataset import main
    assert main(["--dataset", str(clean), "--min-loinc", "-1"]) == 1
    assert "negative" in capsys.readouterr().err


@pytest.mark.parametrize("mutation,reason", [
    ("remove-style", "Invalid template text revision"),
    ("unknown-style", "Invalid test name style"),
    ("remove-text-revision", "Current routine-es generator requires"),
    ("invalid-text-revision", "Invalid template text revision"),
    ("resource-hash", "input digest differs"),
    ("technical-print", "Name or unit"),
    ("wrong-catalog-name", "Name or unit"),
])
def test_name_style_binds_both_annotation_forms_and_alias_file(tmp_path, clean, mutation, reason):
    root = tmp_path / "run"
    shutil.copytree(clean, root)
    metadata = root / "metadata.json"
    settings = read(metadata)
    if mutation == "remove-style":
        del settings["name_style"]
    elif mutation == "unknown-style":
        settings["name_style"] = "unknown"
    elif mutation == "remove-text-revision":
        del settings["template_text_revision"]
    elif mutation == "invalid-text-revision":
        settings["template_text_revision"] = True
    elif mutation == "resource-hash":
        settings["input_sha256"]["routine_es_names"] = "0" * 64
    else:
        manifest = root / "reports.jsonl"
        rec = read(manifest)
        if mutation == "technical-print":
            field = "ground_truth"
            normalized = {r["loinc"]: r["test_name"] for r in read(root / rec["normalized_ground_truth"])["results"]}
        else:
            field = "normalized_ground_truth"
        path = root / rec[field]
        labels = read(path)
        rows = labels["results"]
        if mutation == "technical-print":
            row = next(r for r in rows if r["test_name"] != normalized[r["loinc"]])
            row["test_name"] = normalized[row["loinc"]]
        else:
            rows[0]["test_name"] = rows[1]["test_name"]
        write(path, labels)
        rec["sha256"][rec[field]] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(manifest, rec)
    write(metadata, settings)
    with pytest.raises(ValueError, match=reason):
        check_run(root, DATA, 0)


@pytest.mark.parametrize("fmt", ["pdf", "jpg", "both"])
def test_current_validator_rejects_rehashed_out_of_envelope(tmp_path, fmt):
    from scripts.lib.dataset_output import file_sha256

    out = tmp_path / "run"
    assert generator.main(["--output", str(out), "--count", "1", "--workers", "1", "--format", fmt,
                           "--no-sft", "--no-dpo", "--no-grpo", "--tiers", "1,0,0,0,0", "--dpi", "144"]) == 0
    assert check_run(out, DATA, 0, verify_source=True)["reports"] == 1
    manifest = out / "reports.jsonl"
    rec = read(manifest)
    for field, literal in [("ground_truth", "999.999"), ("normalized_ground_truth", "999999.0")]:
        relative = rec[field]
        path = out / relative
        target = read(path)
        row = next(row for row in target["results"] if row["loinc"] == "6690-2")
        row["value"] = literal
        write(path, target)
        rec["sha256"][relative] = file_sha256(path)
    write(manifest, rec)
    with pytest.raises(ValueError, match=r"6690-2.*outside.*envelope"):
        check_run(out, DATA, 0, verify_source=True)


def test_heading_glyph_containment_allows_reader_font_substitution_only():
    # Base-14 fonts are not embedded, so the reader draws a substitute whose accented or round glyphs can rise a
    # few hundredths of a point above the AFM ascent that sizes the heading box (observed: 0.006 pt for "í" at 7.3 pt).
    from scripts.lib.dataset_integrity import _glyph_inside_heading

    box = (31.0, 164.816, 563.0, 172.212)  # x0, top, x1, bottom in top-left page coordinates
    assert _glyph_inside_heading(box, (60.0, 164.81, 62.0, 170.0), 7.3)        # 0.006 pt above: substitution
    assert _glyph_inside_heading(box, (60.0, 164.8, 62.0, 172.3), 7.3)         # 0.016 pt above, 0.09 pt below
    assert not _glyph_inside_heading(box, (60.0, 164.5, 62.0, 170.0), 7.3)     # 0.32 pt above: a layout error
    assert not _glyph_inside_heading(box, (30.0, 165.0, 62.0, 170.0), 7.3)     # starts left of the heading area
    assert not _glyph_inside_heading(box, (60.0, 165.0, 62.0, 170.0), 0.0)     # no measurable font size


def test_heading_slack_uses_the_effective_glyph_size_after_scaling(tmp_path):
    # FPDFText_GetFontSize returns the Tf operand; a glyph drawn at 100 and scaled by 0.1 is visually 10 pt.
    import pypdfium2
    from reportlab.pdfgen.canvas import Canvas
    from scripts.lib.dataset_integrity import _effective_font_size

    path = tmp_path / "scaled.pdf"
    canvas = Canvas(str(path), pagesize=(595, 842), invariant=1)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(60, 700, "A")
    canvas.saveState()
    canvas.translate(60, 650)
    canvas.scale(0.1, 0.1)
    canvas.setFont("Helvetica-Bold", 100)
    canvas.drawString(0, 0, "B")
    canvas.restoreState()
    text = canvas.beginText()
    text.setTextOrigin(60, 600)
    text.setFont("Helvetica-Bold", 100)
    text._code.append("0.1 0 0 0.1 60 600 Tm")
    text.textOut("C")
    canvas.drawText(text)
    canvas.save()
    document = pypdfium2.PdfDocument(path)
    try:
        page = document[0]
        textpage = page.get_textpage()
        sizes = [_effective_font_size(textpage, index) for index in range(textpage.count_chars())]
    finally:
        document.close()
    assert sizes == pytest.approx([10.0, 10.0, 10.0])
