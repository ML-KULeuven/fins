import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest

NAME = "ViSudo-PC_dimension::4_datasets::mnist_strategy::simple"
SPLIT = (
    "dimension::4/datasets::mnist/strategy::simple/strategy::simple/numTrain::00100"
    "/numTest::00100/numValid::00100/corruptChance::0.50/overlap::0.00/split::11"
)
COUNTS = {"train": 3, "valid": 2, "test": 4}


def _visudo_zip(path: Path) -> None:
    """Write a tiny ViSudo-PC-style zip laid out like the real 4x4 archive."""
    root = f"tmp/ViSudo-PC/{NAME}/{SPLIT}"
    pixels_per_puzzle = 4 * 4 * 28 * 28

    with zipfile.ZipFile(path, "w") as archive:
        for partition, count in COUNTS.items():
            labels = "".join("1\t0\n" if i % 2 == 0 else "0\t1\n" for i in range(count))
            row = "\t".join(["0.0"] * pixels_per_puzzle) + "\n"
            archive.writestr(f"{root}/{partition}_puzzle_labels.txt", labels)
            archive.writestr(f"{root}/{partition}_puzzle_pixels.txt", row * count)


def _serve(monkeypatch, archive: Path, calls: list) -> None:
    payload = archive.read_bytes()

    def fake(url, filename=None, *args, **kwargs):
        calls.append(url)
        Path(filename).write_bytes(payload)
        return filename, None

    monkeypatch.setattr(urllib.request, "urlretrieve", fake)


def test_download_and_unzip_unpacks_dataset_dir(tmp_path, monkeypatch):
    from experiments.visudo.data.generation import download_and_unzip, get_data_url

    _visudo_zip(tmp_path / "served.zip")
    calls = []
    _serve(monkeypatch, tmp_path / "served.zip", calls)
    data_dir = tmp_path / "data"

    dataset = download_and_unzip(4, data_dir)

    assert calls == [get_data_url(4)]
    assert dataset == data_dir / NAME
    assert (dataset / SPLIT / "train_puzzle_labels.txt").is_file()
    assert sorted(p.name for p in data_dir.iterdir()) == [NAME, f"{NAME}.zip"]


def test_download_and_unzip_reuses_existing_files(tmp_path, monkeypatch):
    from experiments.visudo.data.generation import download_and_unzip

    _visudo_zip(tmp_path / "served.zip")
    calls = []
    _serve(monkeypatch, tmp_path / "served.zip", calls)
    data_dir = tmp_path / "data"

    download_and_unzip(4, data_dir)
    (data_dir / NAME / "marker").write_text("kept")
    dataset = download_and_unzip(4, data_dir)

    assert len(calls) == 1
    assert (dataset / "marker").read_text() == "kept"


def test_download_and_unzip_reuses_existing_zip(tmp_path, monkeypatch):
    from experiments.visudo.data.generation import download_and_unzip

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _visudo_zip(data_dir / f"{NAME}.zip")
    calls = []
    _serve(monkeypatch, data_dir / f"{NAME}.zip", calls)

    dataset = download_and_unzip(4, data_dir)

    assert calls == []
    assert (dataset / SPLIT / "test_puzzle_pixels.txt").is_file()


def test_failed_download_names_url_and_manual_zip_path(tmp_path, monkeypatch):
    from experiments.visudo.data.generation import download_and_unzip, get_data_url

    def broken(url, filename=None, *args, **kwargs):
        raise urllib.error.URLError("certificate verify failed")

    monkeypatch.setattr(urllib.request, "urlretrieve", broken)
    manual_zip = tmp_path / f"{NAME}.zip"

    with pytest.raises(RuntimeError) as failure:
        download_and_unzip(4, tmp_path)

    assert get_data_url(4) in str(failure.value)
    assert str(manual_zip) in str(failure.value)


def test_load_visudo_reads_puzzles_from_data_dir(tmp_path, monkeypatch):
    from experiments.visudo.data.generation import load_visudo

    _visudo_zip(tmp_path / "served.zip")
    _serve(monkeypatch, tmp_path / "served.zip", [])
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    grids, labels = load_visudo(
        4, "train", "00100", "0.00", 11, True, data_dir=data_dir
    )
    positives, _ = load_visudo(4, "test", "00100", "0.00", 11, False, data_dir=data_dir)

    assert grids.shape == (COUNTS["train"], 4, 4, 28, 28)
    np.testing.assert_array_equal(labels, [1, 0, 1])
    assert len(positives) == 2


def test_visudo_download_uses_no_subprocess():
    from experiments.visudo.data import generation

    source = Path(generation.__file__).read_text()

    assert "subprocess" not in source
    assert "wget" not in source
