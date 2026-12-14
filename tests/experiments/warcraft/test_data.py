import hashlib
import io
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pytest

TYPES = ("maps", "shortest_paths", "vertex_weights")


def _add_array(archive: tarfile.TarFile, name: str, array: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, array)

    info = tarfile.TarInfo(name)
    info.size = buffer.tell()
    buffer.seek(0)
    archive.addfile(info, buffer)


def _warcraft_archive(path: Path) -> dict[str, np.ndarray]:
    """Write a tiny warcraft-style tar.gz with a 12x12 and a split-train 30x30 folder."""
    arrays = {}
    for split in ("train", "val", "test"):
        for kind in TYPES:
            arrays[f"12x12/{split}_{kind}.npy"] = np.full(
                (2, 3), len(arrays), np.float32
            )
    for kind in TYPES:
        arrays[f"30x30/train_{kind}_part0.npy"] = np.zeros((2, 3), np.float32)
        arrays[f"30x30/train_{kind}_part1.npy"] = np.ones((1, 3), np.float32)
        arrays[f"30x30/val_{kind}.npy"] = np.full((4, 3), 2.0, np.float32)

    with tarfile.open(path, "w:gz") as archive:
        for name, array in arrays.items():
            _add_array(archive, f"warcraft_maps/{name}", array)
    return arrays


def _serve(monkeypatch, archive: Path, calls: list) -> None:
    """Serve *archive* in place of the real download, with its md5 as the expected one."""
    payload = archive.read_bytes()
    checksum = hashlib.md5(payload).hexdigest()

    def fake(url, filename=None, *args, **kwargs):
        calls.append(url)
        Path(filename).write_bytes(payload)
        return filename, None

    monkeypatch.setattr(urllib.request, "urlretrieve", fake)
    monkeypatch.setattr("experiments.warcraft.data.WARCRAFT_MD5", checksum)


def test_ensure_warcraft_data_downloads_and_arranges_layout(tmp_path, monkeypatch):
    from experiments.warcraft.data import WARCRAFT_URL, ensure_warcraft_data

    arrays = _warcraft_archive(tmp_path / "served.tar.gz")
    calls = []
    _serve(monkeypatch, tmp_path / "served.tar.gz", calls)
    data_dir = tmp_path / "data"

    folder = ensure_warcraft_data(12, data_dir)

    assert calls == [WARCRAFT_URL]
    assert folder == data_dir / "12x12"
    for name, array in arrays.items():
        np.testing.assert_array_equal(np.load(data_dir / name), array)
    assert sorted(p.name for p in data_dir.iterdir()) == ["12x12", "30x30"]


def test_ensure_warcraft_data_skips_download_when_present(tmp_path, monkeypatch):
    from experiments.warcraft.data import ensure_warcraft_data

    (tmp_path / "unused.tar.gz").write_bytes(b"")
    calls = []
    _serve(monkeypatch, tmp_path / "unused.tar.gz", calls)
    (tmp_path / "12x12").mkdir()

    folder = ensure_warcraft_data(12, tmp_path)

    assert calls == []
    assert folder == tmp_path / "12x12"


def test_ensure_warcraft_data_raises_for_grid_missing_from_archive(
    tmp_path, monkeypatch
):
    from experiments.warcraft.data import WARCRAFT_URL, ensure_warcraft_data

    _warcraft_archive(tmp_path / "served.tar.gz")
    _serve(monkeypatch, tmp_path / "served.tar.gz", [])

    with pytest.raises(FileNotFoundError, match=re.escape(WARCRAFT_URL)):
        ensure_warcraft_data(18, tmp_path / "data")


def test_load_warcraft_reads_single_file_or_parts(tmp_path, monkeypatch):
    from experiments.warcraft.data import load_warcraft_from_disk

    _warcraft_archive(tmp_path / "served.tar.gz")
    _serve(monkeypatch, tmp_path / "served.tar.gz", [])
    data_dir = tmp_path / "data"

    parts = load_warcraft_from_disk(30, "train", "maps", data_dir)
    single = load_warcraft_from_disk(30, "val", "maps", data_dir)
    np.save(data_dir / "30x30" / "train_maps.npy", np.full((5, 3), 7.0, np.float32))
    whole = load_warcraft_from_disk(30, "train", "maps", data_dir)

    np.testing.assert_array_equal(parts, [[0, 0, 0], [0, 0, 0], [1, 1, 1]])
    assert single.shape == (4, 3)
    assert whole.shape == (5, 3)
    assert parts.dtype == np.float32
