"""Exercise directory publication under Windows rename semantics."""

import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from scripts.lib import dataset_output


@pytest.fixture
def windows_rename(monkeypatch):
    monkeypatch.setattr(dataset_output, "_WINDOWS", True, raising=False)
    real_rename = Path.rename

    def rename(path, target):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        return real_rename(path, target)

    monkeypatch.setattr(Path, "rename", rename)


def test_windows_publishes_to_existing_empty_destination(tmp_path, windows_rename):
    output = tmp_path / "output with spaces"
    output.mkdir()
    with dataset_output.staged_output(output) as stage:
        assert output.is_dir() and not list(output.iterdir())
        (stage / "receipt.json").write_bytes(b"published")
    assert (output / "receipt.json").read_bytes() == b"published"
    assert list(tmp_path.iterdir()) == [output]


def test_windows_rename_failure_restores_original_empty_output(tmp_path, windows_rename, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()

    def failed(path, target):
        assert not target.exists()
        raise PermissionError("publication unavailable")

    monkeypatch.setattr(Path, "rename", failed)
    with pytest.raises(PermissionError, match="publication unavailable"):
        with dataset_output.staged_output(output) as stage:
            (stage / "receipt.json").write_bytes(b"unpublished")
    assert output.is_dir() and not list(output.iterdir())
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("with_content", (True, False))
def test_windows_keeps_competing_output_after_empty_placeholder_removal(tmp_path, windows_rename, monkeypatch,
                                                                       with_content):
    output = tmp_path / "output"
    output.mkdir()
    competing = []

    def claimed(path, target):
        assert not target.exists()
        target.mkdir()
        competing.append(target.stat())
        if with_content:
            (target / "marker").write_bytes(b"other writer")
        raise FileExistsError("destination claimed")

    monkeypatch.setattr(Path, "rename", claimed)
    with pytest.raises(FileExistsError, match="destination claimed"):
        with dataset_output.staged_output(output) as stage:
            (stage / "receipt.json").write_bytes(b"unpublished")
    assert os.path.samestat(output.stat(), competing[0])
    assert {path.name for path in output.iterdir()} == ({"marker"} if with_content else set())
    if with_content:
        assert (output / "marker").read_bytes() == b"other writer"


def test_windows_rejects_replaced_empty_destination_before_removal(tmp_path, windows_rename):
    output = tmp_path / "output"
    output.mkdir()
    original = tmp_path / "original"
    with pytest.raises(FileExistsError, match="Output directory changed"):
        with dataset_output.staged_output(output) as stage:
            (stage / "receipt.json").write_bytes(b"unpublished")
            output.rename(original)
            output.mkdir()
            competing = output.stat()
    assert original.is_dir()
    assert os.path.samestat(output.stat(), competing)
    assert not list(output.iterdir())


def test_windows_keeps_writes_to_original_directory_while_staged(tmp_path, windows_rename):
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(OSError):
        with dataset_output.staged_output(output) as stage:
            (stage / "receipt.json").write_bytes(b"unpublished")
            (output / "marker").write_bytes(b"other writer")
    assert [path.name for path in output.iterdir()] == ["marker"]
    assert (output / "marker").read_bytes() == b"other writer"


@pytest.mark.parametrize("mode, attributes", ((stat.S_IFLNK, 0), (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT)))
def test_windows_checks_alias_type_again_before_removal(tmp_path, windows_rename, monkeypatch, mode, attributes):
    output = tmp_path / "output"
    output.mkdir()
    original = output.lstat()
    real_lstat = Path.lstat

    def lstat(path):
        if path == output:
            return SimpleNamespace(st_mode=mode, st_file_attributes=attributes, st_ino=original.st_ino,
                                   st_dev=original.st_dev)
        return real_lstat(path)

    with pytest.raises(FileExistsError, match="Output directory changed"):
        with dataset_output.staged_output(output) as stage:
            (stage / "receipt.json").write_bytes(b"unpublished")
            monkeypatch.setattr(Path, "lstat", lstat)
    assert output.is_dir() and not list(output.iterdir())


def test_posix_leaves_empty_destination_in_place_for_atomic_rename(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_output, "_WINDOWS", False, raising=False)
    output = tmp_path / "output"
    output.mkdir()
    original = output.stat()

    def failed(path, target):
        assert os.path.samestat(target.stat(), original)
        raise PermissionError("publication unavailable")

    monkeypatch.setattr(Path, "rename", failed)
    with pytest.raises(PermissionError, match="publication unavailable"):
        with dataset_output.staged_output(output) as stage:
            (stage / "receipt.json").write_bytes(b"unpublished")
    assert os.path.samestat(output.stat(), original)
    assert not list(output.iterdir())
