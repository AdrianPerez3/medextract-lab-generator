"""Compile and consume an isolated pack through the supported entry points."""

import csv
import hashlib
import json

import pytest

import generate_complete_synthetic as generator
from scripts.lib import build_terminology
from scripts.lib.dataset_integrity import check_run
from scripts.lib.platform_support import symlink_or_skip
from scripts.validate_synthetic_dataset import main as validate

NEW_CODE = "6301-6"
OTHER_CODE = "6690-2"


@pytest.fixture
def pack_inputs(tmp_path, monkeypatch):
    release, inputs = tmp_path / "release", tmp_path / "inputs"
    inputs.mkdir()
    primary = release / build_terminology.TABLE
    primary.parent.mkdir(parents=True)
    a = dict(STATUS="ACTIVE", CLASSTYPE="1", ORDER_OBS="Both", PanelType="",
             TIME_ASPCT="Pt", EXTERNAL_COPYRIGHT_NOTICE="", EXTERNAL_COPYRIGHT_LINK="",
             SYSTEM="PPP", SCALE_TYP="Qn", PROPERTY="RelTime", METHOD_TYP="")
    rows = [
        dict(a, LOINC_NUM=NEW_CODE, SHORTNAME="Coagulation fixture", LONG_COMMON_NAME="Coagulation fixture",
             DisplayName="Coagulation fixture", EXAMPLE_UCUM_UNITS="{INR}", COMPONENT="INR"),
        dict(a, LOINC_NUM=OTHER_CODE, SHORTNAME="Cell count fixture", LONG_COMMON_NAME="Cell count fixture",
             DisplayName="Cell count fixture", EXAMPLE_UCUM_UNITS="10*3/uL", COMPONENT="Leukocytes"),
    ]
    with primary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for filename in build_terminology.VARIANTS.values():
        path = release / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("LOINC_NUM\n", encoding="utf-8")
    monkeypatch.setattr(build_terminology, "DIGESTS", {
        name: hashlib.sha256((release / name).read_bytes()).hexdigest()
        for name in (build_terminology.TABLE, *build_terminology.VARIANTS.values())
    })
    (inputs / "reference_ranges.json").write_text(
        '{"6301-6":{"unit":"{INR}","min":1.20,"max":1.400},'
        '"6690-2":{"unit":"10*3/uL","min":2,"max":18}}', encoding="utf-8")
    (inputs / "loinc_metadata.json").write_text("{}", encoding="utf-8")
    (inputs / "panel_definitions.json").write_text('{"panels":[]}', encoding="utf-8")
    return release, inputs


@pytest.fixture
def compiled(tmp_path, pack_inputs):
    release, inputs = pack_inputs
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text('{"6690-2":"Outside this test cohort"}', encoding="utf-8")
    pack = tmp_path / "packed área"
    assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                   "--output-pack", str(pack), "--exclusions", str(exclusions)]) == 0
    return pack


def generate(pack, output):
    return generator.main(["--terminology-pack", str(pack), "--count", "1", "--seed", "42",
                           "--workers", "1", "--format", "pdf", "--output", str(output)])


def test_cli_compiles_generates_and_independently_validates(tmp_path, compiled):
    receipt = json.loads((compiled / "input_receipt.json").read_bytes())
    assert [receipt[key] for key in ("requested_count", "admitted_count", "excluded_count")] == [2, 1, 1]
    admitted, excluded = receipt["decisions"]
    assert admitted["loinc"] == NEW_CODE
    assert admitted["effective_bounds"] == {"min": "1.20", "max": "1.400"}
    assert excluded["reason"] == "Outside this test cohort"
    output = tmp_path / "run"
    assert generate(compiled, output) == 0
    assert (output / "input_receipt.json").read_bytes() == (compiled / "input_receipt.json").read_bytes()
    result, = json.loads((output / "normalized_ground_truth/RPT_000000.json").read_bytes())["results"]
    assert result["loinc"] == NEW_CODE
    assert 1.2 <= float(result["value"]) <= 1.4
    assert validate(["--dataset", str(output), "--terminology-pack", str(compiled), "--verify-source"]) == 0
    assert validate(["--dataset", str(output)]) == 1
    assert check_run(output, generator._DATA_DIR, 0, terminology_pack=compiled)["unique_loincs"] == 1


@pytest.mark.parametrize("mutation", ["changed", "missing", "extra", "symlink", "receipt_rehashed"])
def test_pack_verification_fails_before_publishing(tmp_path, compiled, mutation, capsys):
    ranges = compiled / "reference_ranges.json"
    if mutation == "changed":
        ranges.write_bytes(ranges.read_bytes() + b" ")
    elif mutation == "missing":
        ranges.unlink()
    elif mutation == "extra":
        (compiled / "extra").touch()
    elif mutation == "symlink":
        copy = tmp_path / "outside.json"
        copy.write_bytes(ranges.read_bytes())
        ranges.unlink()
        symlink_or_skip(ranges, copy)
    else:
        receipt_path = compiled / "input_receipt.json"
        old = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        receipt = json.loads(receipt_path.read_bytes())
        receipt["admitted_count"] = 99
        receipt_path.write_bytes(json.dumps(receipt).encode("utf-8"))  # pack members are LF bytes everywhere
        manifest = compiled / "SHA256SUMS"
        new = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        manifest.write_bytes(manifest.read_bytes().replace(old.encode("ascii"), new.encode("ascii")))
    output = tmp_path / "run"
    assert generate(compiled, output) == 1
    assert not output.exists()
    if mutation == "receipt_rehashed":  # the rehashed manifest passes, so the admission receipt check must refuse
        assert "Compiled pack admission receipt differs from independently resolved inputs" in capsys.readouterr().err


def test_pack_compilation_is_reproducible(pack_inputs, tmp_path):
    release, inputs = pack_inputs
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                       "--output-pack", str(output)]) == 0
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}


def test_pack_compile_bad_unit_is_atomic(pack_inputs, tmp_path, capsys):
    release, inputs = pack_inputs
    path = inputs / "reference_ranges.json"
    path.write_text(path.read_text().replace("{INR}", "mg/dL"), encoding="utf-8")
    output = tmp_path / "pack"
    assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                   "--output-pack", str(output)]) == 1
    assert NEW_CODE in capsys.readouterr().err
    assert not output.exists()


def test_pack_compile_rejects_invalid_metadata_class(pack_inputs, tmp_path, capsys):
    release, inputs = pack_inputs
    (inputs / "loinc_metadata.json").write_text('{"6301-6":{"CLASS":null}}', encoding="utf-8")
    output = tmp_path / "pack"
    assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                   "--output-pack", str(output)]) == 1
    assert f"class for {NEW_CODE}" in capsys.readouterr().err
    assert not output.exists()


def test_pack_and_data_dir_flags_are_mutually_exclusive(tmp_path):
    args = ["--data-dir", str(tmp_path), "--terminology-pack", str(tmp_path)]
    with pytest.raises(SystemExit, match="2"):
        generator.main(args)
    with pytest.raises(SystemExit, match="2"):
        validate(["--dataset", str(tmp_path), *args])


def test_compiled_pack_is_bound_to_run_and_portable(tmp_path, pack_inputs, compiled):
    from shutil import copytree
    output = tmp_path / "run"
    assert generate(compiled, output) == 0
    moved = copytree(compiled, tmp_path / "relocated pack")
    assert check_run(output, generator._DATA_DIR, 0, terminology_pack=moved)["passed"]
    release, inputs = pack_inputs
    ranges = inputs / "reference_ranges.json"
    ranges.write_text(ranges.read_text().replace("1.20", "2.20").replace("1.400", "2.400"), encoding="utf-8")
    second = tmp_path / "other pack"
    assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                   "--exclusions", str(compiled / "exclusions.json"),
                                   "--output-pack", str(second)]) == 0
    with pytest.raises(ValueError, match="receipt or policy differs"):
        check_run(output, generator._DATA_DIR, 0, terminology_pack=second)
    other = tmp_path / "different-policy-run"
    again = tmp_path / "first-policy-again"
    assert generate(second, other) == 0
    assert generate(moved, again) == 0
    target = "normalized_ground_truth/RPT_000000.json"
    result, = json.loads((other / target).read_bytes())["results"]
    assert 2.2 <= float(result["value"]) <= 2.4
    assert (output / target).read_bytes() == (again / target).read_bytes()
    (output / "input_receipt.json").unlink()
    with pytest.raises(ValueError, match="Run admission receipt differs"):
        check_run(output, generator._DATA_DIR, 0, terminology_pack=moved)


def test_generator_uses_verified_snapshot_bytes(tmp_path, compiled, monkeypatch):
    from scripts.lib.input_pack import resolve_input_pack

    def resolve_then_replace(root):
        pack = resolve_input_pack(root)
        path = root / "reference_ranges.json"
        path.write_bytes(path.read_bytes().replace(b"1.20", b"9.20"))
        return pack

    monkeypatch.setattr(generator, "resolve_input_pack", resolve_then_replace)
    out = tmp_path / "snapshot"
    assert generate(compiled, out) == 0
    result, = json.loads((out / "normalized_ground_truth/RPT_000000.json").read_bytes())["results"]
    assert 1.2 <= float(result["value"]) <= 1.4
    with pytest.raises(ValueError, match="SHA256SUMS"):
        check_run(out, generator._DATA_DIR, 0, terminology_pack=compiled)


@pytest.mark.parametrize("mode", ["jpg", "both"])
def test_image_runs_consume_pack_and_regenerate_its_receipt(tmp_path, compiled, mode):
    out = tmp_path / "images"
    assert generator.main(["--terminology-pack", str(compiled), "--count", "1", "--seed", "42",
                           "--workers", "1", "--format", mode, "--dpi", "144", "--coordinates",
                           "--tiers", "1,0,0,0,0", "--output", str(out)]) == 0
    assert check_run(out, generator._DATA_DIR, 0, verify_source=True, terminology_pack=compiled)["images"] == 1


def test_compiler_preflights_joint_differential_bounds(tmp_path, pack_inputs, monkeypatch, capsys):
    release, inputs = pack_inputs
    codes = ("770-8", "736-9", "5905-5", "713-8", "706-2")
    primary = release / build_terminology.TABLE
    with primary.open(encoding="utf-8", newline="") as stream:
        template = next(csv.DictReader(stream))
    with primary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(template))
        writer.writeheader()
        for code in codes:
            writer.writerow(dict(template, LOINC_NUM=code, SHORTNAME=f"Synthetic {code}",
                                 LONG_COMMON_NAME=f"Synthetic {code}", DisplayName=f"Synthetic {code}",
                                 EXAMPLE_UCUM_UNITS="%", PROPERTY="NFr"))
    monkeypatch.setitem(build_terminology.DIGESTS, build_terminology.TABLE, hashlib.sha256(primary.read_bytes()).hexdigest())
    (inputs / "reference_ranges.json").write_text("{" + ",".join(
        f'"{code}":{{"min":20.000000000005,"max":20.1,"unit":"%"}}' for code in codes
    ) + "}", encoding="utf-8")
    out = tmp_path / "joint pack"
    assert build_terminology.main(["--release", str(release), "--data-dir", str(inputs),
                                   "--output-pack", str(out)]) == 1
    assert "differential bounds" in capsys.readouterr().err
    assert not out.exists()
