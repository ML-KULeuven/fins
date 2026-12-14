from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import einops as E
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.utils import download_url, extract_archive

DATA_DIR = Path(__file__).parent
WARCRAFT_URL = "https://edmond.mpdl.mpg.de/api/access/datafile/102059"
WARCRAFT_MD5 = "acea5ea60a47664ff189923a84814e96"


def ensure_warcraft_data(grid_size: int, data_dir: Path = DATA_DIR) -> Path:
    """Download and unpack the Warcraft maps if needed; return the grid's folder."""
    grid_dir = data_dir / f"{grid_size}x{grid_size}"
    if grid_dir.exists():
        return grid_dir

    archive = download_url(
        WARCRAFT_URL, data_dir / "warcraft_maps.tar.gz", md5=WARCRAFT_MD5
    )

    extract_dir = data_dir / ".extract-warcraft"
    shutil.rmtree(extract_dir, ignore_errors=True)
    extract_archive(archive, extract_dir)

    grid_folders = [
        path
        for path in extract_dir.rglob("*")
        if path.is_dir() and re.fullmatch(r"\d+x\d+", path.name)
    ]
    for folder in grid_folders:
        target = data_dir / folder.name
        if not target.exists():
            os.replace(folder, target)

    shutil.rmtree(extract_dir)
    archive.unlink()

    if not grid_dir.exists():
        raise FileNotFoundError(
            f"No {grid_size}x{grid_size} folder in the archive from {WARCRAFT_URL}."
        )
    return grid_dir


def load_warcraft_from_disk(
    grid_size: int, split: str, type: str, data_dir: Path = DATA_DIR
) -> np.ndarray:
    """Load one split of Warcraft data as float32, downloading it first if missing.

    Args:
        grid_size: Map size in cells per side.
        split: One of 'train', 'val', 'test'.
        type: One of 'maps', 'shortest_paths', 'vertex_weights'.
        data_dir: Folder holding the ``{N}x{N}`` data folders.
    """
    assert split in ["train", "val", "test"]

    grid_dir = ensure_warcraft_data(grid_size, data_dir)
    single_file = grid_dir / f"{split}_{type}.npy"
    first_part = grid_dir / f"{split}_{type}_part0.npy"
    second_part = grid_dir / f"{split}_{type}_part1.npy"

    if single_file.exists():
        split_data = np.load(single_file)
    elif first_part.exists():
        first_half = np.load(first_part)
        second_half = np.load(second_part)
        split_data = np.concatenate((first_half, second_half), axis=0)
    else:
        raise FileNotFoundError(f"No {split}_{type} data in {grid_dir}.")

    split_data = split_data.astype(np.float32)
    if not np.all(np.isfinite(split_data)):
        raise ValueError(f"Data loaded from {grid_dir} contains non-finite values.")

    return split_data


def normalise(data: np.ndarray) -> np.ndarray:
    """Standardise pixel values per channel."""
    mean, std = (
        np.mean(data, axis=(0, 2, 3), keepdims=True),
        np.std(data, axis=(0, 2, 3), keepdims=True),
    )
    std = np.maximum(std, 1e-8)
    return (data - mean) / std


def _to_cell_grid(array: np.ndarray, grid_size: int) -> Tensor:
    """Rearrange ``(b, H, W, c)`` pixels into per-cell tiles ``(b, g1, g2, w, h, c)``."""
    tensor = torch.tensor(array, dtype=torch.float32)
    tensor = E.rearrange(
        tensor, "b (g1 w) (g2 h) c -> b g1 g2 w h c", g1=grid_size, g2=grid_size
    )
    return tensor


def make_dataloader(
    grid_size: int,
    batch_size: int,
    maps: np.ndarray,
    target: np.ndarray,
    *,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Create a DataLoader over standardised map pixels and their targets.

    Args:
        target: Path labels and vertex weights.
        generator: RNG generator for shuffling.
    """
    maps_tensor = _to_cell_grid(maps, grid_size)
    target_tensor = torch.tensor(target, dtype=torch.float32)

    if not torch.all(torch.isfinite(maps_tensor)):
        raise ValueError("Input maps contain non-finite values.")
    if not torch.all(torch.isfinite(target_tensor)):
        raise ValueError("Input targets contain non-finite values.")

    dataset = TensorDataset(maps_tensor, target_tensor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        generator=generator,
    )


def load_warcraft_data(
    grid_size: int,
    batch_size: int,
    split: str,
    *,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Load and prepare Warcraft data for a specific split."""
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")

    maps_raw = load_warcraft_from_disk(grid_size, split, "maps")
    maps = normalise(maps_raw)

    labels = load_warcraft_from_disk(grid_size, split, "shortest_paths")
    weights = load_warcraft_from_disk(grid_size, split, "vertex_weights")

    # target is (B, N, 2): path label, then vertex weight
    target = np.stack([labels, weights], axis=-1)
    target = E.rearrange(target, "b g1 g2 o -> b (g1 g2) o")

    shuffle = split == "train"
    data = make_dataloader(
        grid_size,
        batch_size,
        maps,
        target,
        shuffle=shuffle,
        generator=generator,
    )
    return data


def create_loader(
    grid_size: int,
    batch_size: int = 10,
    *,
    seed: int | None = None,
    **kwargs,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, and test loaders with optional seeding."""
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    if "val_batch_size" in kwargs:
        val_batch_size = kwargs["val_batch_size"]
    else:
        val_batch_size = batch_size

    if "test_batch_size" in kwargs:
        test_batch_size = kwargs["test_batch_size"]
    else:
        test_batch_size = 50

    train_loader = load_warcraft_data(
        grid_size, batch_size, "train", generator=generator
    )
    val_loader = load_warcraft_data(
        grid_size, val_batch_size, "val", generator=generator
    )
    test_loader = load_warcraft_data(
        grid_size, test_batch_size, "test", generator=generator
    )
    return train_loader, val_loader, test_loader
