"""Day 16c: adjacent result rows share one exact edge in every layout, so their captured pages can be scored.

A row's bottom is the expression the next row's top evaluates. Before Day 16c only cumulative-table did this: the older
layouts used ``top + row_height``, which can sit one float ULP below the next row's top. The checkers tolerate that,
but the frozen row scorer compares cell interiors with exact rationals and refused every multi-row captured page of
those layouts with "Cell polygons have overlapping interiors".
"""

import pytest

import generate_complete_synthetic as generator

from .test_coherent_previous_scoring import (
    _assert_shared_edges, _canonical_coordinates_tree, _capture_and_project, _documents_tree, _generate, _labels,
    _predictions, _score, _states, lines,
)

NAMESPACE = "d16c-row-edges"
# run -> (schema-3 flags or None for the schema-2 run, the exact pair kinds the run contains). The glucose scenarios
# print one result per section, so their rows are separated by headings or alone on their page; they still pass the
# check. The absent-repeat runs print one row per page and have no pairs at all: their check is empty on purpose, and
# a change that gives them pairs must update this table. Schema-3 runs print no reference range or flag, so their
# stacked rows have a single band.
EDGE_RUNS = {
    "v2-coordinates": (None, {"joined", "separated"}),
    "v3-glucose-preview": ((), {"separated"}),
    "absent-repeat-es-MX-sectioned": (("--scenario", "glucose-absent-repeat-v1", "--report-profile", "es-MX",
                                       "--template-family", "sectioned-table"), set()),
    "absent-repeat-es-MX-stacked": (("--scenario", "glucose-absent-repeat-v1", "--report-profile", "es-MX",
                                     "--template-family", "stacked-panel"), set()),
    **{f"routine-{profile}-{short}": (("--scenario", "coherent-routine-v1", "--report-profile", profile,
                                       "--template-family", family), {"joined", "separated"})
       for profile in ("es-ES", "en-US")
       for short, family in (("sectioned", "sectioned-table"), ("stacked", "stacked-panel"))},
    "previous-es-ES": (("--scenario", "coherent-previous-v1", "--report-profile", "es-ES"), {"joined", "separated"}),
}
# The run "routine-en-US-stacked" generated with commit 7e1269a's own scripts (`git archive 7e1269a`, run in the
# extracted tree under this interpreter on 2026-12-01) with the same flags as _generate below: coherent-routine-v1
# en-US stacked-panel, --count 3 --seed 42 --case-namespace d16c-row-edges --workers 1. Stacked panels paint each row
# box, so their multi-row PDFs are pinned byte for byte (_documents_tree), and their sidecars apart from float rounding
# (_canonical_coordinates_tree). In those 7e1269a sidecars 35 of 100 adjacent row pairs overlap.
BASE_STACKED_RUN = "routine-en-US-stacked"
BASE_STACKED_DOCUMENTS_SHA256 = "dbabbf1fd16854dc9d99148e27ad761a6081ffaa8e999df2ac7542a22efb331b"
BASE_STACKED_COORDINATES_SHA256 = "ad88dcff0bca060ae8633d3e355956731a274faf2a60ee3fc810ba5699f80ed1"


@pytest.mark.parametrize("run", EDGE_RUNS)
def test_adjacent_rows_share_exact_edges_in_every_layout(tmp_path, run):
    """Rows not separated by a section heading share one exact edge; a heading between two rows fills the gap."""
    flags, kinds = EDGE_RUNS[run]
    dataset = tmp_path / run
    if flags is None:
        assert generator.main(["--count", "12", "--seed", "42", "--workers", "1", "--format", "both", "--coordinates",
                               "--tiers", "1,0,0,0,0", "--output", str(dataset)]) == 0
    else:
        _generate(dataset, *flags, namespace=NAMESPACE, count=3)
    counts = _assert_shared_edges(dataset)
    assert {kind for kind, count in counts.items() if count} == kinds, counts
    if not kinds:
        assert not counts, counts
    assert all(record["result_count"] >= 1 for record in lines(dataset / "reports.jsonl"))
    if run == BASE_STACKED_RUN:
        assert _documents_tree(dataset) == BASE_STACKED_DOCUMENTS_SHA256
        assert _canonical_coordinates_tree(dataset) == BASE_STACKED_COORDINATES_SHA256


@pytest.mark.parametrize("family", ("sectioned-table", "stacked-panel"))
def test_existing_layouts_capture_pages_can_be_scored(tmp_path, family):
    """Captured multi-row pages of the older layouts reach the frozen scorer, and every eligible row scores exact.

    Anchors are the centroids of the projected current cells and the text is the visible label (the ``exact`` variant
    of the Day 16b scoring test), so the expected counts come from projection geometry only.
    """
    from scripts.prepare_capture_scoring import main as prepare

    dataset = _generate(tmp_path / "pdfs", "--scenario", "coherent-routine-v1", "--report-profile", "es-ES",
                        "--template-family", family, namespace=NAMESPACE, count=3)
    captures, geometry = _capture_and_project(dataset, tmp_path, "clean", "clean-v2")
    scoring = tmp_path / "scoring"
    assert prepare(["--dataset", str(dataset), "--view", "clean", str(captures), str(geometry),
                    "--output", str(scoring)]) == 0
    pages = lines(scoring / "manifest.jsonl")
    records = {(record["report_id"], record["report_view_id"], record["page"]): record
               for record in lines(geometry / "projection.jsonl")}
    rows = [row for page in pages for row in records[page["report_id"], page["view_id"], page["page"]]["rows"]]
    assert sum(len(page["rows"]) >= 2 for page in pages) >= 1
    eligible = sum(row["scoring_eligible"] for row in rows)
    assert eligible >= 2
    stream, selected = _predictions({"pages": pages, "records": records, "labels": _labels(dataset)}, "exact")
    assert selected == {None: eligible}
    metrics = _score(tmp_path, "exact", scoring / "manifest.jsonl", scoring / "protocol.json", stream)["metrics"]
    assert metrics["tuple"]["matched"] == metrics["tuple"]["expected"] == metrics["tuple"]["submitted"] == eligible
    assert metrics["association"]["matched"] == eligible
    assert metrics["headline_errors"] == {}
    assert metrics["row_states"] == _states(exact=eligible, unavailable=len(rows) - eligible)
