"""Day 13: the coherent cohort fixture CLI (typed observations plus an independently checked receipt)."""

import json

from scripts.simulate_panel_cohort import main


def _run(tmp_path, name, *extra):
    output = tmp_path / name
    code = main(["--output", str(output), "--count", "8", "--seed", "42", "--visits", "2", "--edge-cases", *extra])
    return code, output


def test_cohort_cli_writes_checked_typed_observations(tmp_path):
    code, output = _run(tmp_path, "one")
    assert code == 0 and sorted(p.name for p in output.iterdir()) == ["observations.jsonl", "receipt.json"]
    receipt = json.loads((output / "receipt.json").read_text())
    lines = (output / "observations.jsonl").read_text().splitlines()
    assert receipt["passed"] is True and receipt["hard_violations"] == {}
    assert receipt["lines"] == len(lines) == 8 * 2 + receipt["edge_cases"]
    assert receipt["policy_sha256"] and receipt["calibration_sha256"] and receipt["observations_sha256"]
    assert receipt["absences_by_cause"]["not_performed"] >= 1 and "source_absent" in receipt["absences_by_cause"]
    assert set(receipt["redraws"]) >= {"red_cells", "lipids", "leukocyte_differential"}
    assert not list(tmp_path.glob(".*partial"))


def test_cohort_cli_is_identical_across_worker_counts(tmp_path):
    _, one = _run(tmp_path, "one")
    _, two = _run(tmp_path, "two", "--workers", "2")
    assert (one / "observations.jsonl").read_bytes() == (two / "observations.jsonl").read_bytes()
    first, second = (json.loads((path / "receipt.json").read_text()) for path in (one, two))
    assert {k: v for k, v in first.items() if k != "runtime"} == {k: v for k, v in second.items() if k != "runtime"}
    assert first["runtime"]["workers"] == first["runtime"]["processes"] == 1
    parallel = second["runtime"]
    assert parallel["workers"] == 2 and parallel["tasks"] > 1
    # One process can finish every task before the other starts.
    assert 1 <= parallel["processes"] <= parallel["workers"]


def test_cohort_cli_refuses_an_existing_output_and_bad_settings(tmp_path, capsys):
    (tmp_path / "taken").mkdir()
    assert _run(tmp_path, "taken")[0] == 2
    assert main(["--output", str(tmp_path / "x"), "--count", "-1", "--seed", "1"]) == 2
    assert main(["--output", str(tmp_path / "y"), "--count", "1", "--seed", "1", "--visits", "0"]) == 2
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()
    assert "Cohort error" in capsys.readouterr().err


def test_cohort_cli_never_replaces_a_stale_partial_or_an_output_that_appears_mid_run(tmp_path, monkeypatch):
    import scripts.lib.panel_simulation as simulation

    stale = tmp_path / ".busy.partial"
    stale.mkdir()
    (stale / "keep").write_text("another run")
    assert main(["--output", str(tmp_path / "busy"), "--count", "2", "--seed", "1"]) == 2
    assert (stale / "keep").read_text() == "another run"

    original = simulation.simulate_cohort

    def racing(*args, **kwargs):
        (tmp_path / "raced").mkdir()
        return original(*args, **kwargs)

    monkeypatch.setattr(simulation, "simulate_cohort", racing)
    assert main(["--output", str(tmp_path / "raced"), "--count", "2", "--seed", "1"]) == 2
    assert list((tmp_path / "raced").iterdir()) == [] and not (tmp_path / ".raced.partial").exists()


def test_cohort_receipt_pins_every_input_and_separates_redraw_reasons(tmp_path):
    _, output = _run(tmp_path, "pinned")
    receipt = json.loads((output / "receipt.json").read_text())
    assert {"scripts/lib/resources/loinc_2_82.json", "scripts/simulate_panel_cohort.py",
            "scripts/lib/resources/routine_panel_models.json",
            "scripts/lib/resources/routine_panel_calibration.json"} <= set(receipt["sources"])
    assert isinstance(receipt["redraw_reasons"], dict)
