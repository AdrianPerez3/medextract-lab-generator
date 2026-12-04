"""Exercise the pinned Tesseract adapter without an OCR installation."""

from hashlib import sha256
from pathlib import Path
import subprocess

import pytest

from scripts.lib.tesseract_evaluation import TesseractAdapter


_VERSION = b"tesseract 5.5.2\n leptonica-1.87.0\n"
_TSV = (
    b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    b"1\t1\t0\t0\t0\t0\t0\t0\t640\t800\t-1\t\n"
)


@pytest.fixture
def installation(tmp_path):
    executable = tmp_path / "tesseract executable"
    executable.write_bytes(b"pinned executable")
    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()
    weights = {}
    for language in ("spa", "eng"):
        model = language.encode()
        (tessdata / f"{language}.traineddata").write_bytes(model)
        weights[language] = sha256(model).hexdigest()
    return {
        "adapter_id": "tesseract-native-v1",
        "executable": executable.name,
        "executable_sha256": sha256(executable.read_bytes()).hexdigest(),
        "version": "5.5.2",
        "tessdata_dir": tessdata.name,
        "traineddata_sha256": weights,
        "timeout_seconds": 3,
    }


def test_native_ocr_reads_only_page_bytes_with_pinned_settings(tmp_path, installation, monkeypatch):
    monkeypatch.setenv("TESSDATA_PREFIX", "inherited language directory")
    monkeypatch.setenv("PYTHONPATH", "private evaluation reference directory")
    calls = []

    def run(command, *, cwd, env, input, timeout, capture_output, check, **options):
        assert cwd != tmp_path and Path(cwd).is_dir() and not list(Path(cwd).iterdir())
        assert "TESSDATA_PREFIX" not in env and "PYTHONPATH" not in env
        assert env["LC_ALL"] == "C"
        assert env["OMP_THREAD_LIMIT"] == "1"
        assert capture_output and not check
        assert timeout == 3
        assert command[0] == str(tmp_path / installation["executable"])
        calls.append(command)
        if command[1:] == ["--version"]:
            assert input == b""
            return subprocess.CompletedProcess(command, 0, _VERSION, b"")
        assert input == b"exact verified page bytes"
        assert command[1:] == [
            "stdin", "stdout", "--tessdata-dir", str(tmp_path / "tessdata"),
            "-l", "spa+eng", "--oem", "1", "--psm", "6",
            "-c", "tessedit_create_tsv=1", "-c", "tessedit_load_sublangs=",
        ]
        return subprocess.CompletedProcess(command, 0, _TSV, b"Estimating resolution as 144\n")

    monkeypatch.setattr(subprocess, "run", run)
    adapter = TesseractAdapter.from_config(installation, tmp_path)
    assert adapter.recognize(b"exact verified page bytes") == _TSV
    assert len(calls) == 2
    adapter.verify_assets()
    assert adapter.provenance["adapter_id"] == installation["adapter_id"]
    assert adapter.provenance["version"] == "5.5.2"
    assert adapter.provenance["traineddata_sha256"] == installation["traineddata_sha256"]
    assert adapter.provenance["executable_sha256"] == installation["executable_sha256"]
    assert str(tmp_path) not in repr(adapter.provenance)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"adapter_id": "native"}, "adapter_id"),
        ({"version": "5.5.1"}, "version"),
        ({"extra": True}, "configuration"),
        ({"timeout_seconds": True}, "timeout_seconds"),
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"timeout_seconds": float("inf")}, "timeout_seconds"),
        ({"traineddata_sha256": {"eng": "0" * 64}}, "spa and eng"),
        ({"executable_sha256": "bogus"}, "executable_sha256"),
    ],
)
def test_config_rejects_invalid_or_unpinned_settings(tmp_path, installation, change, message):
    with pytest.raises(ValueError, match=message):
        TesseractAdapter.from_config({**installation, **change}, tmp_path)


def test_asset_hashes_are_checked_before_running_and_can_be_rechecked(tmp_path, installation, monkeypatch):
    calls = []

    def run(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, _VERSION, b"")

    monkeypatch.setattr(subprocess, "run", run)
    model = tmp_path / "tessdata/spa.traineddata"
    model.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="spa.traineddata.*SHA-256"):
        TesseractAdapter.from_config(installation, tmp_path)
    assert calls == []
    model.write_bytes(b"spa")
    adapter = TesseractAdapter.from_config(installation, tmp_path)
    (tmp_path / installation["executable"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="executable.*SHA-256"):
        adapter.verify_assets()


def test_reports_actual_engine_version_mismatch(tmp_path, installation, monkeypatch):
    def run(command, **_):
        return subprocess.CompletedProcess(command, 0, b"tesseract 5.5.3\n", b"")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="Tesseract version.*5.5.2"):
        TesseractAdapter.from_config(installation, tmp_path)


@pytest.mark.parametrize(
    "exit_status, output, stderr, message",
    [
        (0, _TSV, b"Failed loading language 'spa'\n", "language"),
        (0, _TSV, b"Error: LSTM requested, but not present!! Loading tesseract.\n", "fallback"),
        (1, b"", b"", "status 1"),
        (0, b"not TSV\n", b"", "TSV"),
    ],
)
def test_failed_pages_cannot_return_result_bytes(
    tmp_path, installation, monkeypatch, exit_status, output, stderr, message,
):
    def run(command, **_):
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, _VERSION, b"")
        return subprocess.CompletedProcess(command, exit_status, output, stderr)

    monkeypatch.setattr(subprocess, "run", run)
    adapter = TesseractAdapter.from_config(installation, tmp_path)
    with pytest.raises(RuntimeError, match=message):
        adapter.recognize(b"page")


def test_timeout_has_distinct_page_failure(tmp_path, installation, monkeypatch):
    def run(command, **kwargs):
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, _VERSION, b"")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    adapter = TesseractAdapter.from_config(installation, tmp_path)
    with pytest.raises(TimeoutError, match="3 seconds"):
        adapter.recognize(b"page")
