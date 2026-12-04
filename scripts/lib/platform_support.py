"""Test support for capabilities that a recipient's platform may lack."""

import os
from pathlib import Path


def symlink_or_skip(link: Path, target: Path, **kw) -> None:
    """Create the symlink ``link`` pointing to ``target``, like ``link.symlink_to(target, **kw)``.

    Windows needs administrator rights or Developer Mode to create symlinks, so there the calling test skips with a
    declared reason when creation raises OSError. On POSIX symlinks need no privilege, so an OSError is a real
    failure and is raised: tests that create symlinks always run there.
    """
    try:
        os.symlink(target, link, **kw)
    except OSError:
        if os.name != "nt":
            raise
        import pytest  # Lazily, so that importing this module does not need pytest.

        pytest.skip("Creating symlinks needs privilege on this platform")
