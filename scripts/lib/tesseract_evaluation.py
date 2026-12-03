"""Run an explicitly pinned Tesseract installation on native page bytes."""

from dataclasses import dataclass, replace
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from ..extract_ocr_rows import TSV_COLUMNS
from .dataset_output import file_sha256


_ADAPTER_ID = "tesseract-native-v1"
_VERSION = "5.5.2"
_LANGUAGES = ("spa", "eng")
_LANGUAGE_ARGUMENT = "+".join(_LANGUAGES)
_OEM = 1
_PSM = 6
_THREAD_LIMIT = 1
_CONFIG_FIELDS = {
    "adapter_id", "executable", "executable_sha256", "version", "tessdata_dir",
    "traineddata_sha256", "timeout_seconds",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TSV_HEADER = "\t".join(TSV_COLUMNS).encode("ascii")


def _asset_path(config_dir, value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Tesseract {field} must be a nonempty path")
    try:
        return (Path(config_dir) / value).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Cannot resolve Tesseract {field}") from exc


def _digest(value, field):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"Tesseract {field} must contain a lowercase SHA-256 digest")
    return value


def _seconds(value):
    if type(value) in (int, float):
        try:
            value = float(value)
            if isfinite(value) and value > 0:
                return value
        except OverflowError:
            pass
    raise ValueError("Tesseract timeout_seconds must be positive and finite")


@dataclass(frozen=True, slots=True)
class TesseractAdapter:
    _executable: Path
    _executable_sha256: str
    _tessdata_dir: Path
    _traineddata_sha256: tuple[tuple[str, str], ...]
    _timeout: float
    _version_output: str = ""

    @classmethod
    def from_config(cls, config, config_dir: Path) -> "TesseractAdapter":
        """Resolve relative asset paths against the configuration directory."""
        if not isinstance(config, dict) or config.keys() != _CONFIG_FIELDS:
            raise ValueError("Tesseract configuration must contain the exact pinned asset and timeout fields")
        if config["adapter_id"] != _ADAPTER_ID:
            raise ValueError(f"Tesseract adapter_id must be {_ADAPTER_ID}")
        if config["version"] != _VERSION:
            raise ValueError(f"Tesseract version must be {_VERSION}")
        checksums = config["traineddata_sha256"]
        if not isinstance(checksums, dict) or checksums.keys() != set(_LANGUAGES):
            raise ValueError("Tesseract traineddata_sha256 must pin spa and eng")
        adapter = cls(
            _asset_path(config_dir, config["executable"], "executable"),
            _digest(config["executable_sha256"], "executable_sha256"),
            _asset_path(config_dir, config["tessdata_dir"], "tessdata_dir"),
            tuple((lang, _digest(checksums[lang], f"{lang}.traineddata")) for lang in _LANGUAGES),
            _seconds(config["timeout_seconds"]),
        )
        adapter.verify_assets()
        try:
            result = adapter._run(["--version"], b"")
        except (RuntimeError, TimeoutError) as exc:
            raise ValueError(f"Could not verify Tesseract version: {exc}") from exc
        version_output = result.stdout.decode("utf-8", errors="replace").strip()
        if result.returncode or version_output.partition("\n")[0].rstrip() != f"tesseract {_VERSION}":
            raise ValueError(f"Expected Tesseract version {_VERSION} from the pinned executable")
        return replace(adapter, _version_output=version_output)

    def verify_assets(self) -> None:
        """Check the executable and both models against the declared digests."""
        assets = [(self._executable, self._executable_sha256, "executable")]
        for language, digest in self._traineddata_sha256:
            name = f"{language}.traineddata"
            assets.append((self._tessdata_dir / name, digest, name))
        for path, expected, name in assets:
            try:
                if not path.is_file():
                    raise ValueError(f"Tesseract {name} is missing or not a regular file")
                actual = file_sha256(path)
            except OSError as exc:
                raise ValueError(f"Could not read Tesseract {name}") from exc
            if actual != expected:
                raise ValueError(f"Tesseract {name} SHA-256 differs from the configuration")

    @property
    def provenance(self) -> dict:
        return {
            "adapter_id": _ADAPTER_ID,
            "version": _VERSION,
            "version_output": self._version_output,
            "executable_sha256": self._executable_sha256,
            "traineddata_sha256": dict(self._traineddata_sha256),
            "timeout_seconds": self._timeout,
            "settings": {
                "language": _LANGUAGE_ARGUMENT, "oem": _OEM, "psm": _PSM, "scale": 1,
                "input": "stdin", "output": "tsv", "omp_thread_limit": _THREAD_LIMIT,
            },
        }

    def _run(self, arguments, data):
        try:
            with TemporaryDirectory(prefix="medextract-tesseract-") as cwd:
                env = {"LC_ALL": "C", "OMP_THREAD_LIMIT": str(_THREAD_LIMIT)}
                if os.name == "nt" and "SystemRoot" in os.environ:
                    env["SystemRoot"] = os.environ["SystemRoot"]
                return subprocess.run(
                    [str(self._executable), *arguments], input=data, capture_output=True,
                    cwd=cwd, env=env, timeout=self._timeout, check=False,
                )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Tesseract exceeded {self._timeout:g} seconds") from exc
        except OSError as exc:
            raise RuntimeError("Could not launch or communicate with the pinned Tesseract executable") from exc

    def recognize(self, image_bytes: bytes) -> bytes:
        """Return native TSV or raise a page timeout or failure."""
        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise RuntimeError("Tesseract requires nonempty page bytes")
        result = self._run(
            [
                "stdin", "stdout", "--tessdata-dir", str(self._tessdata_dir),
                "-l", _LANGUAGE_ARGUMENT, "--oem", str(_OEM), "--psm", str(_PSM),
                # Set the TSV option directly, without reading the system's tsv config.
                "-c", "tessedit_create_tsv=1", "-c", "tessedit_load_sublangs=",
            ],
            image_bytes,
        )
        diagnostic = result.stderr.lower()
        if b"failed loading language" in diagnostic or b"error opening data file" in diagnostic:
            raise RuntimeError("Tesseract could not load both requested languages")
        if b"lstm requested" in diagnostic or b"failed to load the lstm" in diagnostic:
            raise RuntimeError("Tesseract reported a failure or fallback while loading the pinned LSTM engine")
        if result.returncode:
            raise RuntimeError(f"Tesseract exited with status {result.returncode}")
        if result.stdout.partition(b"\n")[0].rstrip(b"\r") != _TSV_HEADER:
            raise RuntimeError("Tesseract did not return the standard TSV header")
        return result.stdout
