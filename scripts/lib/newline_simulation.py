"""Test support: approximate Windows newline translation on macOS and Linux.

On Windows `os.linesep` is "\\r\\n", and a file opened in text mode with `newline=None` (the default) writes every
"\\n" as "\\r\\n". `windows_newlines()` reproduces both inside this process, so a test can run a writer twice and
compare its bytes. Binary writes, and text writes with `newline="\\n"` or `newline=""`, are left untranslated, which
matches Windows.

Limits: these are places where the simulation differs from Windows.
- Reading back in a `+` mode returns the raw "\\r\\n", because the patched `newline="\\r\\n"` also governs reading.
  Windows (`newline=None`) would return "\\n".
- Only `builtins.open` and `io.open` are patched, plus whatever looks `io.open` up when called: pathlib's
  `open`/`write_text`, `os.fdopen`, and text-mode `tempfile.NamedTemporaryFile`/`TemporaryFile`.
  - `sys.stdout` and `sys.stderr` are not simulated. On Windows they translate "\\n" to "\\r\\n"; to test a CLI's
    stdout bytes, give it a `TextIOWrapper` with `newline="\\r\\n"`.
  - An `io.TextIOWrapper` built directly is not simulated either. That includes a text-mode
    `tempfile.SpooledTemporaryFile` before it rolls over.
- Child processes are not simulated: a spawned worker or a subprocess writes LF, where on Windows it would translate.
  Writers under test must therefore run in this process (for example with `--workers 1`).
"""

import builtins
from contextlib import contextmanager
import io
import os

WINDOWS_LINESEP = "\r\n"


@contextmanager
def windows_newlines():
    """Set `os.linesep` to CRLF and make text-mode writes with `newline=None` emit CRLF; restore both on exit."""
    saved_open, saved_io_open, saved_linesep = builtins.open, io.open, os.linesep

    def crlf_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
        if "b" not in mode and newline is None and any(flag in mode for flag in "wax+"):
            newline = WINDOWS_LINESEP
        return saved_io_open(file, mode, buffering, encoding, errors, newline, closefd, opener)

    # pathlib's open, write_text and os.fdopen look up io.open when called, so they see the patch too.
    os.linesep = WINDOWS_LINESEP
    builtins.open = io.open = crlf_open
    try:
        yield
    finally:
        builtins.open, io.open, os.linesep = saved_open, saved_io_open, saved_linesep


def normalize_newlines(data: bytes) -> bytes:
    """CRLF line ends as LF: how a route published with native newlines compares across platforms."""
    return data.replace(b"\r\n", b"\n")
