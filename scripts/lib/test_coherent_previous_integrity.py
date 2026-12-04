"""Day 16b: the native validator fully checks coherent-previous-v1, the previous-result column (schema v3)."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json
import shutil

import pypdfium2 as pdfium
import pytest

import generate_complete_synthetic as generator
from scripts.lib import coherent_previous_v3 as previous_scenario
from scripts.lib.dataset_integrity import PDFTextGeometryError
from scripts.lib.dataset_integrity_v3 import check_pdf_run
from scripts.lib.observations import Absent, Quantity
from scripts.lib.report_profiles import get_report_profile, previous_column_title

PROFILES = ("es-ES", "es-MX", "en-US")
NAMESPACE = "d16b"
SCENARIO = "coherent-previous-v1"
DAR = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
ONE_LINE = 9 * 1.6  # one body line: the 9 pt body size at the template's 1.6 row-height factor
PREVIOUS_DATE = "2030-01-02"  # D3 visit 0; the current visit 1 is 2030-01-30


def _generate(output, profile="en-US", count=6):
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--scenario", SCENARIO,
                           "--report-profile", profile, "--count", str(count), "--seed", "42",
                           "--case-namespace", NAMESPACE, "--workers", "1", "--output", str(output)]) == 0
    return output


def _validate(root, count=6):
    from scripts.validate_synthetic_dataset import main as validate

    return validate(["--dataset", str(root), "--expected-count", str(count), "--verify-source"])


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _manifest(root):
    return [json.loads(line) for line in (root / "reports.jsonl").read_bytes().splitlines()]


def _refresh(root, relative):
    """Refresh every digest that binds `relative`: its manifest entry and, for labels, the sidecar's label hash."""
    records = _manifest(root)
    for record in records:
        if relative not in record["sha256"]:
            continue
        record["sha256"][relative] = sha256((root / relative).read_bytes()).hexdigest()
        if relative == record["ground_truth"]:
            sidecar = _read(root / record["coordinates"])
            sidecar["ground_truth_sha256"] = record["sha256"][relative]
            _write(root / record["coordinates"], sidecar)
            record["sha256"][record["coordinates"]] = sha256((root / record["coordinates"]).read_bytes()).hexdigest()
    (root / "reports.jsonl").write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                                        encoding="utf-8")


def _edit(root, relative, change):
    data = _read(root / relative)
    change(data)
    _write(root / relative, data)
    _refresh(root, relative)


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    """One 6-report run per profile, generated on first use and never edited (tamper tests edit a copy)."""
    roots = {}

    def get(profile):
        if profile not in roots:
            roots[profile] = _generate(tmp_path_factory.mktemp("pristine") / profile, profile)
        return roots[profile]

    return get


def _copy(pristine, tmp_path, profile="en-US"):
    return shutil.copytree(pristine(profile), tmp_path / "copy")


def _labels(root):
    return [row for record in _manifest(root) for row in _read(root / record["ground_truth"])["results"]]


@pytest.mark.parametrize("profile", PROFILES)
def test_each_profile_validates_with_verify_source(pristine, profile):
    root = pristine(profile)
    assert _validate(root) == 0
    receipt = check_pdf_run(root, 0, True, include_receipt=True)
    labels = _labels(root)
    assert receipt["passed"] and (receipt["reports"], receipt["cases"], receipt["pages"]) == (6, 6, 6)
    assert receipt["results"] == receipt["previous_results"] == len(labels) == 6 * 26
    assert receipt["cells"] == 6 * receipt["results"]  # six named cells per printed row, the previous one included
    assert receipt["absent_observations"] == 4  # report 4: the RBC count and its three calculations, now
    assert receipt["ties"] == sum(row["value"] == row["previous_value"] for row in labels)
    assert receipt["d3_hard_rules"] == "verified per visit (current and previous)"
    assert (receipt["report_profile"], receipt["template_family_id"], receipt["layout_id"]) == (
        profile, "cumulative-table", "cumulative-table-standard")


# --- Tampering with the previous column, each edit followed by a full digest refresh ----------------------------

def _numeric(text):
    return text[:1].isdigit()


def _other_digit(text):
    """Change the last digit only: the same glyph width, so the literal keeps its geometry."""
    index = max(position for position, char in enumerate(text) if char.isdigit())
    return text[:index] + str((int(text[index]) + 1) % 10) + text[index + 1:]


def _rewrite_previous(rows):
    row = next(row for row in rows if _numeric(row["previous_value"]))
    row["previous_value"] = _other_digit(row["previous_value"])


def _swap_literals(rows):
    row = next(row for row in rows if _numeric(row["value"]) and _numeric(row["previous_value"])
               and row["value"] != row["previous_value"])
    row["value"], row["previous_value"] = row["previous_value"], row["value"]


def _printed(edit):
    """A producer patch that edits the printed rows (applied to the PDF only, see _pdf_only)."""
    def patch(m):
        original = previous_scenario.visible_rows

        def rows(current, previous, profile):
            printed = original(current, previous, profile)
            edit(printed)
            return printed

        m.setattr(previous_scenario, "visible_rows", rows)

    return patch


def _wrong_title_date(m):
    m.setattr(previous_scenario, "previous_date", lambda previous: "2030-01-03")


def _pdf_only(patch):
    """Regenerate under a producer patch and keep only its PDFs. Labels, normalized results and sidecars stay
    pristine, and the geometry is unchanged, so only the PDF text check can see the edit."""
    def tamper(root, monkeypatch, tmp_path):
        with monkeypatch.context() as m:
            patch(m)
            other = _generate(tmp_path / "patched")
        for record, edited in zip(_manifest(root), _manifest(other), strict=True):
            assert _read(other / edited["coordinates"])["pages"] == _read(root / record["coordinates"])["pages"]
            shutil.copyfile(other / edited["pdf"], root / record["pdf"])
            _refresh(root, record["pdf"])

    return tamper


def _file(relative, change):
    return lambda root, monkeypatch, tmp_path: _edit(root, relative, change)


def _previous_value_and_literal(root, monkeypatch, tmp_path):
    """Edit a previous typed value and its printed label together: only the declared scenario can tell."""
    labels, normalized = _read(root / _LABELS), _read(root / _NORMALIZED)
    row = next(row for row in labels["results"] if _numeric(row["previous_value"]))
    earlier = next(item for item in normalized["previous_results"]
                   if item["observation_id"] == row["previous_observation_id"])
    earlier["result"]["decimal"] = _other_digit(earlier["result"]["decimal"])
    row["previous_value"] = earlier["result"]["decimal"]  # en-US prints the decimal unchanged
    for relative, data in ((_NORMALIZED, normalized), (_LABELS, labels)):
        _write(root / relative, data)
        _refresh(root, relative)


def _cells(data):
    return data["pages"][0]["rows"][0]["cells"]


_LABELS, _NORMALIZED, _SIDECAR = ("ground_truth/RPT_000000.json", "normalized_ground_truth/RPT_000000.json",
                                  "coordinates/RPT_000000.json")
_PREVIOUS_TAMPERS = {
    "edited previous literal": (_file(_LABELS, lambda d: _rewrite_previous(d["results"])),
                                "Visible previous_value differs for observation_id"),
    "previous and current literals swapped in the labels": (_file(_LABELS, lambda d: _swap_literals(d["results"])),
                                                            "Visible value differs for observation_id"),
    "PDF previous cell rewritten": (_pdf_only(_printed(_rewrite_previous)),
                                    "Coordinate previous_value cell for observation_id .* disagrees with PDF text"),
    "PDF previous value printed in the current cell": (
        _pdf_only(_printed(_swap_literals)), "Coordinate value cell for observation_id .* disagrees with PDF"),
    "wrong date in the previous title": (_pdf_only(_wrong_title_date), "Localized column titles differ on PDF page 1"),
    "extra previous cell in the sidecar": (
        _file(_SIDECAR, lambda d: _cells(d).update(previous_value_2=list(_cells(d)["previous_value"]))),
        "Coordinate cell fields differ from the report columns"),
    "missing previous cell in the sidecar": (_file(_SIDECAR, lambda d: _cells(d).pop("previous_value")),
                                             "Coordinate cell fields differ from the report columns"),
    "previous result removed": (_file(_NORMALIZED, lambda d: d["previous_results"].pop(3)),
                                "Unknown previous_observation_id"),
    "previous result duplicated": (_file(_NORMALIZED, lambda d: d["previous_results"].append(d["previous_results"][3])),
                                   "Duplicate observation_id .* in previous_results"),
    "previous typed value and its label edited together": (
        _previous_value_and_literal, "Normalized previous observations disagree with the declared scenario"),
    "normalized file without previous_results": (_file(_NORMALIZED, lambda d: d.pop("previous_results")),
                                                 "Invalid results and previous_results object"),
}


@pytest.mark.parametrize("tamper", sorted(_PREVIOUS_TAMPERS))
def test_validator_rejects_previous_tampering(pristine, tmp_path, monkeypatch, tamper):
    root = _copy(pristine, tmp_path)
    edit, message = _PREVIOUS_TAMPERS[tamper]
    edit(root, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=f"RPT_000000: {message}"):
        check_pdf_run(root, 0, True, include_receipt=False)
    assert _validate(root) != 0


_BOUNDARY_SHIFT = 40.0  # pt: well inside the previous column's blank left part (its cell is 97-100 pt wide)


def _move_value_boundary(data):
    """The row stays partitioned in column order, but not by the registered widths (the auditor's tamper, wider)."""
    cells = data["pages"][0]["rows"][3]["cells"]
    cells["value"][2] += _BOUNDARY_SHIFT
    cells["previous_value"][0] += _BOUNDARY_SHIFT


def test_validator_rejects_cells_off_the_registered_widths(pristine, tmp_path):
    root = _copy(pristine, tmp_path)
    _edit(root, _SIDECAR, _move_value_boundary)
    # Both numeric columns are right-aligned, so the edge moved through whitespace only: each moved cell still holds
    # exactly its own printed literal, and only the registered widths can tell.
    label = _read(root / _LABELS)["results"][3]
    row = _read(root / _SIDECAR)["pages"][0]["rows"][3]
    assert _numeric(label["value"]) and _numeric(label["previous_value"])
    with closing(pdfium.PdfDocument(root / _manifest(root)[0]["pdf"])) as document:
        with closing(document[0]) as page, closing(page.get_textpage()) as text:
            height = page.get_height()
            for field in ("value", "previous_value"):
                left, top, right, bottom = row["cells"][field]
                assert text.get_text_bounded(left, height - bottom, right, height - top).strip() == label[field]
    with pytest.raises(ValueError, match="RPT_000000: Coordinate cells differ from the registered column widths"):
        check_pdf_run(root, 0, True, include_receipt=False)
    assert _validate(root) != 0


def _swap_previous_ids(data):
    first, second = data["results"][:2]  # WBC and RBC
    first["previous_observation_id"], second["previous_observation_id"] = (second["previous_observation_id"],
                                                                           first["previous_observation_id"])


def _reuse_previous_id(data):
    data["results"][1]["previous_observation_id"] = data["results"][0]["previous_observation_id"]


def _orphan(data):
    data["previous_results"].append({**data["previous_results"][0],
                                     "observation_id": "00000000-0000-5000-8000-0000000000aa"})


def _current_as_previous(root, monkeypatch, tmp_path):
    _edit(root, _NORMALIZED, lambda d: d["previous_results"].__setitem__(0, deepcopy(d["results"][0])))
    _edit(root, _LABELS, lambda d: d["results"][0].update(previous_observation_id=d["results"][0]["observation_id"]))


_IDENTITY_TAMPERS = {
    "previous ID points to another code": (_file(_LABELS, _swap_previous_ids),
                                           "previous_observation_id .* reports 789-8, not 6690-2"),
    "reused previous ID": (_file(_LABELS, _reuse_previous_id), "Reused previous_observation_id"),
    "orphaned previous observation": (_file(_NORMALIZED, _orphan),
                                      "Orphaned previous observation: 00000000-0000-5000-8000-0000000000aa"),
    "previous ID names the current observation": (_current_as_previous,
                                                  "Previous observation reuses current observation_id"),
}


@pytest.mark.parametrize("tamper", sorted(_IDENTITY_TAMPERS))
def test_validator_rejects_previous_identity_tampering(pristine, tmp_path, monkeypatch, tamper):
    root = _copy(pristine, tmp_path)
    edit, message = _IDENTITY_TAMPERS[tamper]
    edit(root, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=f"RPT_000000: {message}"):
        check_pdf_run(root, 0, True, include_receipt=False)


def test_normalized_rows_are_linked_by_id_so_their_stored_order_is_free(pristine, tmp_path):
    # docs/dataset-schema-v3.md: the visible file defines the order and the join is by ID, for both lists.
    root = _copy(pristine, tmp_path)
    for record in _manifest(root)[:3]:
        _edit(root, record["normalized_ground_truth"],
              lambda data: (data["results"].reverse(), data["previous_results"].reverse()))
    assert _validate(root) == 0


def test_validator_checks_the_printed_order(tmp_path, monkeypatch):
    # The producer swaps two chemistry rows in both visits; every file agrees, only the declared order differs.
    original = previous_scenario.case_report

    def swap(observations):
        observations = list(observations)
        first = next(index for index, observation in enumerate(observations) if observation.loinc == "2951-2")
        observations[first], observations[first + 1] = observations[first + 1], observations[first]
        return tuple(observations)

    def case_report(namespace, seed, index):
        case, case_id, episode_id, current, previous = original(namespace, seed, index)
        return case, case_id, episode_id, swap(current), swap(previous)

    with monkeypatch.context() as m:
        m.setattr(previous_scenario, "case_report", case_report)
        root = _generate(tmp_path / "swapped", count=1)
    with pytest.raises(ValueError, match="RPT_000000: Visible result order differs from the declared previous-result"):
        check_pdf_run(root, 0, True, include_receipt=False)


_METADATA_TAMPERS = {
    "extended layout digest changed": (lambda d: d.update(extended_layouts_sha256="0" * 64),
                                       "presentation metadata differs"),
    "extended layout digest removed": (lambda d: d.pop("extended_layouts_sha256"), "Invalid schema-v3 PDF metadata"),
    "family changed": (lambda d: d.update(template_family_id="sectioned-table"), "Invalid schema-v3 PDF metadata"),
    "scenario changed to Day 16": (lambda d: d.update(scenario="coherent-routine-v1"),
                                   "Invalid schema-v3 PDF metadata"),
    "glossary digest changed": (lambda d: d.update(coherent_glossary_sha256="0" * 64), "glossary differs"),
    "minimum coverage above the case count": (lambda d: d.update(min_loinc_coverage=7), "Minimum coverage exceeds"),
    "source inventory without the previous module": (
        lambda d: d["source_sha256"].pop("scripts/lib/coherent_previous_v3.py"), "generator source inventory"),
}


@pytest.mark.parametrize("tamper", sorted(_METADATA_TAMPERS))
def test_validator_rejects_previous_metadata_tampering(pristine, tmp_path, tamper):
    root = _copy(pristine, tmp_path)
    change, message = _METADATA_TAMPERS[tamper]
    meta = _read(root / "metadata.json")
    change(meta)
    _write(root / "metadata.json", meta)
    with pytest.raises(ValueError, match=message):
        check_pdf_run(root, 0, False, include_receipt=False)


def test_an_older_scenario_cannot_claim_the_cumulative_family(tmp_path):
    root = tmp_path / "day16"
    assert generator.main(["--schema-version", "3", "--format", "pdf", "--scenario", "coherent-routine-v1",
                           "--report-profile", "en-US", "--count", "1", "--seed", "42", "--case-namespace", NAMESPACE,
                           "--workers", "1", "--output", str(root)]) == 0
    assert check_pdf_run(root, 0, True, include_receipt=True)["template_family_id"] == "sectioned-table"
    meta = _read(root / "metadata.json")
    meta.update(template_family_id="cumulative-table", layout_id="cumulative-table-standard")
    _write(root / "metadata.json", meta)
    with pytest.raises(ValueError, match="Template family cumulative-table requires scenario coherent-previous-v1"):
        check_pdf_run(root, 0, False, include_receipt=False)


def test_validator_counts_the_current_rows_for_coverage(pristine, tmp_path):
    root = _copy(pristine, tmp_path)
    coverage = _read(root / "coverage_report.json")
    assert set(coverage["loinc_counts"].values()) == {6}
    coverage["loinc_counts"]["2345-7"] = 12  # the previous glucose counted as well
    _write(root / "coverage_report.json", coverage)
    with pytest.raises(ValueError, match="coverage_report.json differs"):
        check_pdf_run(root, 0, True, include_receipt=False)


# --- The D3 hard rules and absence justification on the previous visit (shared producer and validator defect) ---

def _shared_defect(monkeypatch, edit):
    """Patch case_report itself, so the producer and the validator agree: only the hard-rule rerun can object."""
    original = previous_scenario.case_report

    def case_report(namespace, seed, index):
        case, case_id, episode_id, current, previous = original(namespace, seed, index)
        return case, case_id, episode_id, current, tuple(edit(index, current, previous))

    monkeypatch.setattr(previous_scenario, "case_report", case_report)


def _previous_mch(index, current, previous):
    return [replace(o, result=Quantity(o.result.decimal + Decimal("2.0"), o.result.ucum))
            if o.loinc == "785-6" and isinstance(o.result, Quantity) else o for o in previous]


def _previous_rbc_unknown(index, current, previous):
    """Report 4's absences copied to its previous visit, with the RBC count recorded as unknown, not not-performed."""
    if index != 4:
        return previous
    now = {o.loinc: o for o in current}
    return [replace(o, result=Absent("unknown", DAR), status="cancelled") if o.loinc == "789-8"
            else replace(o, result=now[o.loinc].result, status=now[o.loinc].status)
            if o.loinc in ("4544-3", "785-6", "786-4") else o for o in previous]


@pytest.mark.parametrize("edit, count, message", (
    (_previous_mch, 1, "D3 hard rule derived_formula fails for 785-6"),
    (_previous_rbc_unknown, 5, "D3 hard rule unjustified_absence fails for 789-8"),
), ids=("previous MCH", "previous RBC absent as unknown"))
def test_validator_reruns_hard_rules_and_absence_on_previous_visit(tmp_path, monkeypatch, edit, count, message):
    _shared_defect(monkeypatch, edit)
    root = _generate(tmp_path / "defect", count=count)
    with pytest.raises(ValueError, match=message):
        check_pdf_run(root, 0, True, include_receipt=False)


# --- Wrapped absent literals in the previous cell --------------------------------------------------------------

def _glucose(root, index):
    """Report `index`'s glucose: its label, its sidecar row and the previous cell's text read back from the PDF."""
    record = _manifest(root)[index]
    label = next(row for row in _read(root / record["ground_truth"])["results"] if row["loinc"] == "2345-7")
    rows = [row for page in _read(root / record["coordinates"])["pages"] for row in page["rows"]]
    row = next(row for row in rows if row["loinc"] == "2345-7")
    with closing(pdfium.PdfDocument(root / record["pdf"])) as document:
        with closing(document[0]) as page, closing(page.get_textpage()) as text:
            left, top, right, bottom = row["cells"]["previous_value"]
            height = page.get_height()
            printed = text.get_text_bounded(left, height - bottom, right, height - top)
    return label, row["bbox"][3] - row["bbox"][1], printed


@pytest.mark.parametrize("profile", ("en-US", "es-ES"))
def test_longest_absent_literal_wraps_and_validates_in_previous_cell(tmp_path, monkeypatch, profile):
    """(a) The brief's setup, an unjustified "error" absence, is rejected; (b) a shared glossary patch forces a
    genuine wrap of a justified absence in the previous cell, which validates."""
    from scripts.lib import coherent_reports_v3 as coherent

    terms = coherent.load_glossary()[profile]["absent_literals"]
    # The plan's setup, measured: the previous glucose absent as "error" prints the error literal ("Calculation
    # error" 66.0 pt, "Error de cálculo" 63.0 pt at 9 pt) on ONE line of the 93-96 pt previous column, and D3 refuses
    # it, because glucose is measured and only not-performed justifies its absence.
    with monkeypatch.context() as m:
        _shared_defect(m, lambda index, current, previous: [
            replace(o, result=Absent("error", DAR), status="cancelled") if index == 5 and o.loinc == "2345-7" else o
            for o in previous])
        root = _generate(tmp_path / "error", profile)
        label, row_height, printed = _glucose(root, 5)
        assert label["previous_value"] == terms["error"] and _numeric(label["value"])
        assert row_height == pytest.approx(ONE_LINE) and printed.split() == terms["error"].split()
        with pytest.raises(ValueError, match="RPT_000005: D3 hard rule unjustified_absence fails for 2345-7"):
            check_pdf_run(root, 0, True, include_receipt=False)
    # No glossary literal is wide enough to wrap there, so force one: report 5's previous glucose is not performed by
    # the schedule (a justified absence), and a shared glossary patch prints that status as a literal wider than the
    # column, the not-performed text followed by the error text.
    wrapped = f"{terms['not-performed']} ({terms['error']})"
    original = coherent.load_glossary

    def glossary():
        patched = deepcopy(original())
        patched[profile]["absent_literals"]["not-performed"] = wrapped
        return patched

    monkeypatch.setattr(coherent, "load_glossary", glossary)
    root = _generate(tmp_path / "wrapped", profile)
    label, row_height, printed = _glucose(root, 5)
    assert label["previous_value"] == wrapped and _numeric(label["value"])
    assert row_height > ONE_LINE + 1 and len(printed.splitlines()) > 1 and printed.split() == wrapped.split()
    assert _validate(root) == 0
    assert check_pdf_run(root, 0, True, include_receipt=True)["passed"]


def test_ties_are_counted_and_validate(pristine):
    root = pristine("es-ES")
    receipt = check_pdf_run(root, 0, True, include_receipt=True)
    ties = [(record["report_id"], row["loinc"]) for record in _manifest(root)
            for row in _read(root / record["ground_truth"])["results"] if row["value"] == row["previous_value"]]
    assert receipt["ties"] == len(ties) > 0


# --- Decision 12: titles repeat on a continuation page and the validator reads them there -----------------------

@pytest.mark.parametrize("profile", ("en-US", "es-MX"))
def test_continuation_page_repeats_titles_and_validates(tmp_path, monkeypatch, profile):
    from scripts.lib import pdf_renderer, report_profiles

    report_profile = get_report_profile(profile)
    assert report_profile.paper_size == "Letter" and report_profile.paper_points == (612, 792)
    title = previous_column_title(report_profile, PREVIOUS_DATE)
    with monkeypatch.context() as m:
        # A shorter Letter page in this process only, for the producer and the validator alike. paper_points reads
        # this table on every call, and no cache holds a page size.
        m.setitem(report_profiles._PAPER_POINTS, "Letter", (612, 500))
        root = _generate(tmp_path / "short", profile, count=2)
        assert [record["pages"] for record in _manifest(root)] == [2, 2]
        with closing(pdfium.PdfDocument(root / "pdfs" / "RPT_000000.pdf")) as document:
            with closing(document[1]) as page, closing(page.get_textpage()) as text:
                assert page.get_height() == 500 and title in text.get_text_bounded()
        receipt = check_pdf_run(root, 0, True, include_receipt=True)
        assert (receipt["reports"], receipt["pages"], receipt["results"]) == (2, 4, 52)
        assert _validate(root, 2) == 0
        # The same run with a wrong date in page 2's dated title only: the validator must object on page 2.
        paint = pdf_renderer._paint_table_header
        right, wrong = report_profile.format_date(PREVIOUS_DATE), report_profile.format_date("2030-01-03")

        def continuation_with_wrong_date(canvas, spec, page):
            if page.number > 1:
                spec = replace(spec, columns=tuple(
                    replace(column, header_lines=tuple(line.replace(right, wrong) for line in column.header_lines))
                    for column in spec.columns))
            paint(canvas, spec, page)

        m.setattr(pdf_renderer, "_paint_table_header", continuation_with_wrong_date)
        tampered = _generate(tmp_path / "tampered", profile, count=2)
        with pytest.raises(PDFTextGeometryError, match="RPT_000000: Localized column titles differ on PDF page 2"):
            check_pdf_run(tampered, 0, True, include_receipt=False)
    assert get_report_profile(profile).paper_points == (612, 792)  # the registry is restored
