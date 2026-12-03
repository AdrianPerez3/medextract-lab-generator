"""Hash dataset artifacts and publish completed output directories."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_IMODE, S_ISDIR
from tempfile import TemporaryDirectory


PDF_HEADINGS_NAME = "pdf_headings.jsonl"
_WINDOWS = os.name == "nt"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _ordinary_directory(info):
    return S_ISDIR(info.st_mode) and not getattr(info, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT


def _publish_windows_empty_directory(staging, destination, original):
    current = destination.lstat()
    if not _ordinary_directory(current) or not os.path.samestat(current, original):
        raise FileExistsError(f"Output directory changed while staging: {destination}")
    # Windows cannot rename a directory over an existing directory. rmdir
    # refuses a directory populated by another writer since the initial check.
    destination.rmdir()
    try:
        staging.rename(destination)
    except OSError:
        # mkdir is exclusive. A competing writer's new path takes precedence
        # over restoring the original empty placeholder.
        try:
            destination.mkdir(mode=S_IMODE(original.st_mode))
        except OSError:
            pass
        raise


@contextmanager
def staged_output(destination: Path):
    """Publish staged contents by rename. An empty Windows placeholder is briefly absent."""
    destination = destination.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        original = destination.lstat()
    except FileNotFoundError:
        original = None
    if original is not None and (not _ordinary_directory(original) or any(destination.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {destination}")
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        # A normal child inherits the caller's umask/group setup. Its private
        # parent protects the staging contents until the final same-volume rename.
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        yield staging
        if original is not None:
            try:
                staging.chmod(S_IMODE(original.st_mode))
            except OSError:
                if not _WINDOWS:
                    raise
        if _WINDOWS and original is not None:
            _publish_windows_empty_directory(staging, destination, original)
        else:
            staging.rename(destination)
