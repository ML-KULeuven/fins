import os
import shutil
from pathlib import Path

import einops as E
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.utils import download_url, extract_archive

MNIST_DIM = 28
DATA_DIR = Path(__file__).parent


def get_data_url(grid_size):
    return f"https://linqs-data.soe.ucsc.edu/public/datasets/ViSudo-PC/v01/ViSudo-PC_dimension::{grid_size}_datasets::mnist_strategy::simple.zip"


def get_zipfile_name(grid_size):
    return f"ViSudo-PC_dimension::{grid_size}_datasets::mnist_strategy::simple"


def download_and_unzip(grid_size: int, output_dir: Path = DATA_DIR) -> Path:
    """Download and unpack the ViSudo-PC dataset if needed; return its folder."""
    zipfile_name = get_zipfile_name(grid_size)
    dataset_dir = output_dir / zipfile_name
    if dataset_dir.exists():
        return dataset_dir

    archive_path = output_dir / f"{zipfile_name}.zip"
    try:
        # linqs serves an incomplete certificate chain
        archive = download_url(get_data_url(grid_size), archive_path, verify=False)
    except RuntimeError as error:
        raise RuntimeError(
            f"{error} Download the zip manually and save it as {archive_path}; "
            "the next run unpacks it."
        ) from error

    extract_dir = output_dir / f".extract-{zipfile_name}"
    shutil.rmtree(extract_dir, ignore_errors=True)
    extract_archive(archive, extract_dir)

    os.replace(extract_dir / "tmp" / "ViSudo-PC" / zipfile_name, dataset_dir)
    shutil.rmtree(extract_dir)
    return dataset_dir


def load_visudo(
    grid_size: int,
    partition: str,
    num_train: str,
    overlap: str,
    split: int,
    use_negative: bool,
    data_dir: Path = DATA_DIR,
):
    spl = str(split)
    if split < 10:
        spl = "0" + spl

    dataset_dir = download_and_unzip(grid_size, data_dir)
    split_dir = (
        dataset_dir
        / f"dimension::{grid_size}"
        / "datasets::mnist"
        / "strategy::simple"
        / "strategy::simple"
        / f"numTrain::{num_train}"
        / "numTest::00100"
        / "numValid::00100"
        / "corruptChance::0.50"
        / f"overlap::{overlap}"
        / f"split::{spl}"
    )

    grids_file = split_dir / f"{partition}_puzzle_pixels.txt"
    labels_file = split_dir / f"{partition}_puzzle_labels.txt"

    labels = np.loadtxt(labels_file, delimiter="\t", dtype=int)
    labels = labels[:, 0]

    grids = np.loadtxt(grids_file, delimiter="\t", dtype=float)

    if not use_negative:
        indices = np.where(labels == 1)[0]
        grids = grids[indices]
        labels = labels[indices]

    grids = E.rearrange(
        grids,
        "b (gs1 gs2 md1 md2) -> b gs1 gs2 md1 md2",
        gs1=grid_size,
        gs2=grid_size,
        md1=MNIST_DIM,
        md2=MNIST_DIM,
    )

    return grids, labels


def create_loader(
    grid_size: int,
    batch_size: int = 10,
    test_batch_size: int = 50,
    num_train: str = "00100",
    overlap: str = "0.00",
    split: int = 11,
    use_negative: bool = False,
):
    train_data = load_visudo(
        grid_size, "train", num_train, overlap, split, use_negative
    )
    val_data = load_visudo(grid_size, "valid", num_train, overlap, split, True)
    test_data = load_visudo(grid_size, "test", num_train, overlap, split, True)

    train_data = (
        torch.tensor(train_data[0], dtype=torch.get_default_dtype()),
        torch.tensor(train_data[1], dtype=torch.get_default_dtype()),
    )
    train_data = TensorDataset(*train_data)
    train_data = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    val_data = (
        torch.tensor(val_data[0], dtype=torch.get_default_dtype()),
        torch.tensor(val_data[1], dtype=torch.get_default_dtype()),
    )
    val_data = TensorDataset(*val_data)
    val_data = DataLoader(val_data, batch_size=batch_size, shuffle=True)

    test_data = (
        torch.tensor(test_data[0], dtype=torch.get_default_dtype()),
        torch.tensor(test_data[1], dtype=torch.get_default_dtype()),
    )
    test_data = TensorDataset(*test_data)
    test_data = DataLoader(test_data, batch_size=test_batch_size, shuffle=True)
    return train_data, val_data, test_data
