"""Reconcile coordinate receipts through the full on-disk dataset validator."""
import hashlib
import json
import shutil

import pytest

import generate_complete_synthetic as generator
from scripts.lib.dataset_integrity import check_run
from scripts.lib.platform_support import symlink_or_skip


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def save_manifest(root, records):
    (root / "reports.jsonl").write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    result = {}
    for fmt, count in (("both", 1), ("pdf", 8), ("jpg", 1)):
        root = tmp_path_factory.mktemp("coordinates") / fmt
        # Long catalog titles exercise page breaks in the PDF fixture.
        name_style = "catalog" if fmt == "pdf" else "routine-es"
        assert generator.main(["--output", str(root), "--seed", "42", "--count", str(count), "--workers", "1",
                               "--format", fmt, "--tiers", "1,0,0,0,0", "--dpi", "72", "--coordinates",
                               "--name-style", name_style]) == 0
        result[fmt] = root
    return result


@pytest.mark.parametrize("fmt", ["pdf", "jpg", "both"])
def test_coordinate_report_passes_full_validation(clean, fmt):
    root = clean[fmt]
    records = manifest(root)
    report = check_run(root, generator._DATA_DIR, 0, verify_source=True)
    assert report["reports"] == len(records)
    assert report["pages"] == sum(rec["pages"] for rec in records)
    if fmt == "pdf":
        assert any(rec["pages"] > 1 for rec in records)


@pytest.mark.parametrize(("fmt", "coordinates", "pdf_geometry"), [
    ("jpg", True, {"status": "unavailable", "reason": "no_retained_pdf"}),
    ("pdf", False, {"status": "unavailable", "reason": "no_result_coordinates"}),
    ("pdf", True, {"status": "pass"}),
    ("both", True, {"status": "pass"}),
])
def test_versioned_validation_receipt_reports_actual_proof(tmp_path, clean, capsys, fmt, coordinates, pdf_geometry):
    from scripts.validate_synthetic_dataset import main as validate

    if coordinates:
        root = clean[fmt]
    else:
        root = tmp_path / "run"
        assert generator.main(["--output", str(root), "--count", "1", "--seed", "42",
                               "--workers", "1", "--format", fmt]) == 0
    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 0
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    assert not out.err
    assert receipt["receipt_schema_version"] == 3
    assert receipt["dataset_schema_version"] == 2
    assert receipt["source_verification_requested"] is True
    assert receipt["reports_sha256"] == hashlib.sha256((root / "reports.jsonl").read_bytes()).hexdigest()
    assert receipt["passed"] is True
    assert receipt["checks"] == {
        "artifact_integrity": {"status": "pass"},
        "pdf_text_geometry": pdf_geometry,
        "raster_replay": {"status": "unavailable", "reason": "not_implemented"},
    }
    assert receipt["pdf_section_headings"] == ("unavailable" if fmt == "jpg" else "verified")


@pytest.mark.parametrize(("change", "message"), [
    ("digest", "File digest differs"),
    ("missing", "RPT_000000.jpg"),
    ("inventory", "Unexpected files in images"),
    ("source", "Generator source differs"),
])
def test_failed_artifact_check_has_versioned_receipt(tmp_path, clean, capsys, change, message):
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    shutil.copytree(clean["both"], root)
    (record,) = manifest(root)
    image = root / record["images"][0]
    if change == "digest":
        image.write_bytes(image.read_bytes() + b"changed")
    elif change == "missing":
        image.unlink()
    elif change == "inventory":
        shutil.copyfile(image, image.with_name("extra.jpg"))
    else:
        settings = load(root / "metadata.json")
        settings["source_sha256"]["scripts/lib/value_generator.py"] = "0" * 64
        save(root / "metadata.json", settings)
        capsys.readouterr()
        assert validate(["--dataset", str(root), "--json-receipt"]) == 0
        unchecked = json.loads(capsys.readouterr().out)
        assert unchecked["source_verification_requested"] is False
        assert unchecked["checks"]["artifact_integrity"] == {"status": "pass"}

    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    out = capsys.readouterr()
    receipt = json.loads(out.out)
    assert message in out.err and message in receipt["error"]
    assert receipt["passed"] is False
    assert receipt["receipt_schema_version"] == 3
    assert receipt["checks"] == {
        "artifact_integrity": {"status": "fail", "reason": "artifact_validation_failed"},
        "pdf_text_geometry": {"status": "unavailable", "reason": "validation_incomplete"},
        "raster_replay": {"status": "unavailable", "reason": "not_implemented"},
    }


def test_versioned_receipt_does_not_claim_raster_replay(tmp_path, clean, capsys):
    from PIL import Image
    from scripts.validate_synthetic_dataset import main as validate

    root = tmp_path / "run"
    shutil.copytree(clean["both"], root)
    (record,) = manifest(root)
    relative, = record["images"]
    path = root / relative
    with Image.open(path) as image:
        size = image.size
    with Image.new("RGB", size, "white") as image:
        image.save(path)
    record["sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_manifest(root, [record])
    capsys.readouterr()

    assert validate(["--dataset", str(root), "--json-receipt"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["source_verification_requested"] is False
    assert receipt["checks"] == {
        "artifact_integrity": {"status": "pass"},
        "pdf_text_geometry": {"status": "pass"},
        "raster_replay": {"status": "unavailable", "reason": "not_implemented"},
    }


def test_versioned_receipt_retains_completed_checks_on_expected_count_failure(clean, capsys):
    from scripts.validate_synthetic_dataset import main as validate

    capsys.readouterr()
    assert validate(["--dataset", str(clean["both"]), "--expected-count", "2", "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["passed"] is False
    assert "Expected 2 reports, verified 1" in receipt["error"]
    assert receipt["reports"] == 1
    assert receipt["checks"]["artifact_integrity"] == {"status": "pass"}
    assert receipt["checks"]["pdf_text_geometry"] == {"status": "pass"}


@pytest.mark.parametrize(("fmt", "coordinates", "change"), [
    ("pdf", False, "media"),
    ("both", False, "media"),
    ("both", True, "media"),
    ("both", True, "unmatched"),
    ("pdf", True, "continuation"),
    ("pdf", False, "height"),
    ("pdf", False, "rotation"),
    ("pdf", False, "crop"),
    ("pdf", False, "media_hidden_by_crop"),
])
def test_current_pdf_rejects_rehashed_wrong_page_size(tmp_path, clean, fmt, coordinates, change):
    from contextlib import closing
    from io import BytesIO

    import pypdfium2 as pdfium

    root = tmp_path / "run"
    if coordinates:
        shutil.copytree(clean[fmt], root)
    else:
        assert generator.main(["--output", str(root), "--seed", "42", "--count", "1",
                               "--workers", "1", "--format", fmt, "--tiers", "1,0,0,0,0", "--dpi", "72"]) == 0
    assert check_run(root, generator._DATA_DIR, 0, verify_source=True)["passed"]

    records = manifest(root)
    page_index = 1 if change == "continuation" else 0
    record = next(record for record in records if record["pages"] > page_index)
    relative = record["pdf"]
    path = root / relative
    altered = BytesIO()
    with closing(pdfium.PdfDocument(path)) as doc, closing(doc[page_index]) as page:
        left, bottom, right, top = page.get_mediabox()
        if change == "crop":
            page.set_cropbox(left, bottom, right - 8, top)
        elif change == "height":
            page.set_mediabox(left, bottom, right, top + 24)
        elif change == "rotation":
            page.set_rotation(90)
        else:
            page.set_mediabox(left, bottom, right + 24, top)
            if change == "media_hidden_by_crop":
                page.set_cropbox(left, bottom, right, top)
        doc.save(altered)

    path.write_bytes(altered.getvalue())
    with closing(pdfium.PdfDocument(path)) as doc:
        width, height = doc.get_page_size(page_index)
    record["sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    if coordinates and change != "unmatched":
        relative = record["coordinates"]
        receipt = load(root / relative)
        # The sidecar agrees with the enlarged PDF. For combined output the
        # declared JPEG dimensions and its original decoded pixels stay intact.
        receipt["pages"][page_index].update(width=width, height=height)
        save(root / relative, receipt)
        record["sha256"][relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    save_manifest(root, records)

    measured_width = right + 24 if change == "media_hidden_by_crop" else width
    with pytest.raises(ValueError) as err:
        check_run(root, generator._DATA_DIR, 0, verify_source=True)
    message = str(err.value)
    assert f"{record['report_id']}: PDF page {page_index + 1} " in message
    assert "expected 595.276 × 841.890 pt" in message
    assert f"measured {measured_width:.3f} × {height:.3f} pt" in message


def test_pdf_accepts_a4_mediabox_with_reversed_corners(tmp_path, clean):
    from contextlib import closing
    from io import BytesIO

    import pypdfium2 as pdfium

    root = tmp_path / "run"
    shutil.copytree(clean["both"], root)
    (record,) = manifest(root)
    path = root / record["pdf"]
    output = BytesIO()
    with closing(pdfium.PdfDocument(path)) as doc, closing(doc[0]) as page:
        left, bottom, right, top = page.get_mediabox()
        page.set_mediabox(right, top, left, bottom)
        doc.save(output)
    path.write_bytes(output.getvalue())
    with closing(pdfium.PdfDocument(path)) as doc, closing(doc[0]) as page:
        assert page.get_mediabox() == (right, top, left, bottom)
    record["sha256"][record["pdf"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_manifest(root, [record])
    assert check_run(root, generator._DATA_DIR, 0, verify_source=True)["passed"]


@pytest.mark.parametrize(("loinc", "field", "old", "new"), [
    ("6690-2", "value", ",", "."),
    ("6690-2", "value", ",", ", "),
    ("6690-2", "unit", "/uL", "/µL"),
    ("789-8", "test_name", "í", "i"),
    ("3094-0", "test_name", " ureico", "ureico"),
])
def test_pdf_rejects_glyph_difference_after_digests_updated(tmp_path, clean, capsys, loinc, field, old, new):
    from contextlib import closing
    from ctypes import cast, create_string_buffer
    from io import BytesIO

    import pypdfium2 as pdfium

    root = tmp_path / "run"
    shutil.copytree(clean["both"], root)
    (record,) = manifest(root)
    assert check_run(root, generator._DATA_DIR, 0, verify_source=True)["passed"]
    label = load(root / record["ground_truth"])
    index = next(i for i, row in enumerate(label["results"]) if row["loinc"] == loinc)
    original = label["results"][index][field]
    assert original.count(old) == 1
    altered = original.replace(old, new, 1)
    geometry = load(root / record["coordinates"])
    row = next(row for row in geometry["pages"][0]["rows"] if row["result_index"] == index)
    left, top, right, bottom = row["cells"][field]

    def cell_objects(page, text_page):
        for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT]):
            x0, y0, x1, y1 = obj.get_bounds()
            if left <= (x0 + x1) / 2 < right and top <= page.get_height() - (y0 + y1) / 2 < bottom:
                obj.textpage = text_page
                yield obj

    pdf = root / record["pdf"]
    output = BytesIO()
    with closing(pdfium.PdfDocument(pdf)) as doc, closing(doc[0]) as page:
        with closing(page.get_textpage()) as text_page:
            (target,) = cell_objects(page, text_page)
            assert target.extract().strip() == original
            encoded = create_string_buffer(altered.encode("utf-16-le") + b"\0\0")
            assert pdfium.raw.FPDFText_SetText(target, cast(encoded, pdfium.raw.FPDF_WIDESTRING))
        page.gen_content()
        doc.save(output)

    data = output.getvalue()
    with closing(pdfium.PdfDocument(data)) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as text_page:
        (target,) = cell_objects(page, text_page)
        assert target.extract().strip() == altered
    pdf.write_bytes(data)
    # Only the PDF and its recorded digest change. Original labels, geometry and
    # JPEGs still participate in the same verification as the accepted control.
    record["sha256"][record["pdf"]] = hashlib.sha256(data).hexdigest()
    save_manifest(root, [record])
    with pytest.raises(ValueError, match=rf"RPT_000000: Coordinate {field} cell disagrees with PDF text on page 1"):
        check_run(root, generator._DATA_DIR, 0, verify_source=True)

    from scripts.validate_synthetic_dataset import main as validate

    capsys.readouterr()
    assert validate(["--dataset", str(root), "--verify-source", "--json-receipt"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert f"Coordinate {field} cell disagrees with PDF text on page 1" in receipt["error"]
    assert receipt["checks"] == {
        "artifact_integrity": {"status": "unavailable", "reason": "validation_incomplete"},
        "pdf_text_geometry": {"status": "fail", "reason": "pdf_text_mismatch"},
        "raster_replay": {"status": "unavailable", "reason": "not_implemented"},
    }


@pytest.mark.parametrize(("change", "reason"), [
    ("label_digest", "ground truth hash"), ("report_id", "identity"), ("page_order", "page order"),
    ("extent", "page dimensions"), ("image", "image path or dimensions"),
    ("image_path", "image path or dimensions"), ("index", "result index"), ("loinc", "LOINC"),
    ("missing_row", "every visible result"), ("empty_box", "no area"), ("wrong_field", "cell fields"),
    ("split", "partition"), ("tiny_cell_overlap", "partition"), ("tiny_beyond_row", "inside the row"),
    ("tiny_row_overlap", "overlap"), ("nonfinite", "Invalid JSON number"), ("outside", "outside"), ("row_order", "overlap"), ("shift", "PDF text"),
])
def test_rehashed_geometry_errors_fail(tmp_path, clean, change, reason):
    root = tmp_path / "run"
    shutil.copytree(clean["both"], root)
    records = manifest(root)
    rec = records[0]
    path = root / rec["coordinates"]
    receipt = load(path)
    page = receipt["pages"][0]
    row = page["rows"][0]
    if change == "label_digest":
        receipt["ground_truth_sha256"] = "0" * 64
    elif change == "report_id":
        receipt["report_id"] = "RPT_999999"
    elif change == "page_order":
        page["page"] = True  # True is not page 1.
    elif change == "extent":
        page["width"] += 1
    elif change == "image":
        page["image"]["width"] += 1
    elif change == "image_path":
        page["image"]["path"] = "../images/other.jpg"
    elif change == "index":
        row["result_index"] = False
    elif change == "loinc":
        row["loinc"] = page["rows"][1]["loinc"]
    elif change == "missing_row":
        page["rows"].pop()
    elif change == "empty_box":
        row["bbox"][2] = row["bbox"][0]
    elif change == "wrong_field":
        row["cells"]["unused"] = row["cells"].pop("unit")
    elif change == "split":
        row["cells"]["value"][0] += 1
    elif change == "tiny_cell_overlap":
        row["cells"]["value"][0] = row["cells"]["test_name"][2] - 1e-6
    elif change == "tiny_beyond_row":
        row["cells"]["value"][1] = row["bbox"][1] - 1e-6
    elif change == "tiny_row_overlap":
        previous, following = next((a, b) for a, b in zip(page["rows"], page["rows"][1:])
                                   if abs(a["bbox"][3] - b["bbox"][1]) < 1e-8)
        for box in [following["bbox"], *following["cells"].values()]:
            box[1] = previous["bbox"][3] - 1e-6
    elif change == "nonfinite":
        row["bbox"][0] = float("nan")
    elif change == "outside":
        row["bbox"][0] = -1
    elif change == "row_order":
        page["rows"][1]["bbox"][1] = row["bbox"][3] - 1
    elif change == "shift":
        # The row/cell partitions remain valid. They now point to the header.
        offset = row["bbox"][1] - 2
        for box in [row["bbox"], *row["cells"].values()]:
            box[1] -= offset
            box[3] -= offset
    save(path, receipt)
    rec["sha256"][rec["coordinates"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_manifest(root, records)
    with pytest.raises(ValueError, match=reason):
        check_run(root, generator._DATA_DIR, 0)


@pytest.mark.parametrize(("change", "reason"), [
    ("undeclared", "Undeclared coordinates"), ("missing_manifest", "coordinate path"),
    ("wrong_path", "coordinate path"), ("missing_hash", "Digest inventory"),
    ("bad_hash", "File digest"), ("extra", "entries in coordinates"), ("directory", "entries in coordinates"),
    ("symlink", "coordinate path or symlink"), ("declared_warp", "clean tier 0"),
    ("actual_warp", "clean tier 0"),
])
def test_coordinate_declarations_and_inventory(tmp_path, clean, change, reason):
    root = tmp_path / "run"
    shutil.copytree(clean["jpg"], root)
    meta = load(root / "metadata.json")
    records = manifest(root)
    rec = records[0]
    name = rec["coordinates"]
    if change == "undeclared":
        del meta["coordinates"]
        del rec["coordinates"]
        del rec["sha256"][name]
    elif change == "missing_manifest":
        del rec["coordinates"]
    elif change == "wrong_path":
        rec["coordinates"] = "../elsewhere.json"
    elif change == "missing_hash":
        del rec["sha256"][name]
    elif change == "bad_hash":
        rec["sha256"][name] = "0" * 64
    elif change == "extra":
        (root / "coordinates/orphan.json").write_text("{}")
    elif change == "directory":
        (root / "coordinates/untracked").mkdir()
    elif change == "symlink":
        copy = tmp_path / "external.json"
        (root / name).rename(copy)
        symlink_or_skip(root / name, copy)
    elif change == "declared_warp":
        meta["tiers"] = [0, 0, 1, 0, 0]
    elif change == "actual_warp":
        rec["tier"] = 3
    save(root / "metadata.json", meta)
    save_manifest(root, records)
    with pytest.raises(ValueError, match=reason):
        check_run(root, generator._DATA_DIR, 0)



def test_reassigned_row_fails_pdf_page_reconciliation(tmp_path, clean):
    root = tmp_path / "run"
    shutil.copytree(clean["pdf"], root)
    records = manifest(root)
    rec = next(record for record in records if record["pages"] > 1)
    path = root / rec["coordinates"]
    receipt = load(path)
    first, second = receipt["pages"][:2]
    row = first["rows"].pop()
    for box in [row["bbox"], *row["cells"].values()]:
        box[1], box[3] = 0.5, 2
    second["rows"].insert(0, row)
    save(path, receipt)
    rec["sha256"][rec["coordinates"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_manifest(root, records)
    with pytest.raises(ValueError, match="result order disagrees with coordinates on page 1"):
        check_run(root, generator._DATA_DIR, 0)


def test_clean_weight_accepted_with_generators_rounding_tolerance(tmp_path, clean):
    root = tmp_path / "run"
    shutil.copytree(clean["jpg"], root)
    metadata = load(root / "metadata.json")
    metadata["tiers"] = [0.999999999, 0, 0, 0, 0]
    save(root / "metadata.json", metadata)
    assert check_run(root, generator._DATA_DIR, 0)["images"] == 1

@pytest.mark.parametrize(("coordinates", "change"), [(False, "missing"), (True, "missing"), (False, "transparent")])
def test_rehashed_pdf_with_missing_section_headings_fails(tmp_path, monkeypatch, coordinates, change):
    from reportlab.pdfgen.canvas import Canvas

    root = tmp_path / "run"
    args = ["--output", str(root), "--count", "1", "--seed", "42", "--format", "pdf"]
    if coordinates:
        args.append("--coordinates")
    assert generator.main(args) == 0
    assert check_run(root, generator._DATA_DIR, 0)["passed"]
    (record,) = manifest(root)
    expected = {row["panel"] for row in load(root / record["ground_truth"])["results"]} - {""}
    assert expected
    draw = Canvas.drawString

    def omit_heading(canvas, x, y, value, *args, **kwargs):
        if value not in expected:
            return draw(canvas, x, y, value, *args, **kwargs)
        if change == "transparent":
            canvas.saveState()
            canvas.setFillAlpha(0)
            draw(canvas, x, y, value, *args, **kwargs)
            canvas.restoreState()

    monkeypatch.setattr(Canvas, "drawString", omit_heading)
    altered = tmp_path / "altered"
    assert generator.main([*args[:1], str(altered), *args[2:]]) == 0
    pdf = root / record["pdf"]
    pdf.write_bytes((altered / record["pdf"]).read_bytes())
    record["sha256"][record["pdf"]] = hashlib.sha256(pdf.read_bytes()).hexdigest()
    save_manifest(root, [record])
    with pytest.raises(ValueError, match=r"RPT_000000.*[Ss]ection heading.*page"):
        check_run(root, generator._DATA_DIR, 0)

def test_custom_multi_line_heading_from_explicit_catalog_validates(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    heading = " ".join(["Sección sintética de control"] * 5) + " " + "X" * 108 + " CIERRE-ÚLTIMO"
    assert len(heading) == 267
    save(data / "reference_ranges.json", {"2028-9": {"min": 20, "max": 32, "unit": "mmol/L"}})
    save(data / "loinc_metadata.json", {})
    save(data / "panel_definitions.json", {"panels": [
        {"id": "long_section", "name_es": heading, "members": ["2028-9"]},
    ]})
    output = tmp_path / "run"
    assert generator.main(["--output", str(output), "--data-dir", str(data), "--seed", "42",
                           "--count", "1", "--format", "pdf", "--coordinates"]) == 0
    (report,) = manifest(output)
    (row,) = load(output / report["ground_truth"])["results"]
    assert row["panel"] == heading
    summary = check_run(output, data, 0, verify_source=True)
    assert summary["pdf_section_headings"] == "verified"

    settings = output / "metadata.json"
    payload = load(settings)
    del payload["pdf_heading_revision"]
    save(settings, payload)
    (output / "pdf_headings.jsonl").unlink()
    with pytest.raises(ValueError, match="requires PDF section heading geometry"):
        check_run(output, data, 0)
