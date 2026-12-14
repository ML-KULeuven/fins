"""Shared utilities for experiment run scripts."""

from __future__ import annotations

import hashlib
import os
import ssl
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import certifi
from lightning.pytorch import Callback, Trainer

__all__ = [
    "download_url",
    "extract_archive",
    "load_yaml",
    "TrainingTimer",
]


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_url(
    url: str,
    output_path: str | os.PathLike,
    md5: str | None = None,
    verify: bool = True,
) -> Path:
    """Download *url* to *output_path* unless it exists, checking *md5* if given.

    Args:
        verify: check the server's TLS certificate.
    """
    output_path = Path(output_path)
    if output_path.exists():
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(output_path.name + ".part")

    # uv-managed Pythons may not find a system CA bundle
    context = ssl.create_default_context(cafile=certifi.where())
    if not verify:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))
    urllib.request.install_opener(opener)

    print(f"downloading {url} -> {output_path}", flush=True)
    try:
        urllib.request.urlretrieve(url, filename=partial_path)
    except OSError as error:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {error}") from error

    if md5 is not None and _md5(partial_path) != md5:
        partial_path.unlink()
        raise RuntimeError(f"Failed to download {url}: md5 does not match {md5}.")

    os.replace(partial_path, output_path)
    return output_path


def extract_archive(archive: Path, output_dir: Path) -> None:
    """Extract a ``.zip`` or ``.tar.gz`` archive into *output_dir*."""
    archive = Path(archive)
    print(f"extracting {archive} -> {output_dir}", flush=True)

    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(output_dir)
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as tar_file:
            tar_file.extractall(output_dir, filter="data")
    else:
        raise ValueError(
            f"Cannot extract {archive.name}: only .zip and .tar.gz archives are supported."
        )


def load_yaml(path: str | None) -> dict:
    """Load a YAML file as a dict, returning ``{}`` when *path* is ``None``."""
    if path is None:
        return {}
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh) or {}


class TrainingTimer(Callback):
    """Accumulate per-epoch wall-clock training time, excluding validation."""

    def __init__(self) -> None:
        super().__init__()
        self.epoch_train_times: list[float] = []
        self.cumulative_train_time: float = 0.0
        self._epoch_start: float | None = None

    def on_train_epoch_start(self, trainer: Trainer, pl_module: object) -> None:
        self._epoch_start = time.monotonic()

    def on_train_epoch_end(self, trainer: Trainer, pl_module: object) -> None:
        if self._epoch_start is not None:
            elapsed = time.monotonic() - self._epoch_start
            self.epoch_train_times.append(elapsed)
            self.cumulative_train_time += elapsed

    def time_to_epoch(self, epoch: int) -> float:
        """Cumulative training time up to and including *epoch*."""
        return sum(self.epoch_train_times[: epoch + 1])

