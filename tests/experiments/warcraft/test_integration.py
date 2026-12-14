"""Integration tests: the path CPF chain, the cell network, and one training step."""

from __future__ import annotations

import pytest
import torch

from experiments.warcraft.cpf import OnShortestPath, PathMatch
from experiments.warcraft.models import FactorisingModel


GRID_SIZE = 4
NUM_CELLS = GRID_SIZE ** 2


def test_cpf_chain_match():
    """Dijkstra path should match itself when comparison target equals prediction."""
    dijkstra_cpf = OnShortestPath(grid_size=GRID_SIZE)
    path_match_cpf = PathMatch(grid_size=GRID_SIZE)

    cells = torch.zeros(1, NUM_CELLS)
    predicted_path = dijkstra_cpf({"cells": cells}).tensor.float()

    target = torch.stack([predicted_path, torch.ones(1, NUM_CELLS)], dim=-1)
    valid = path_match_cpf({"path": predicted_path, "data": [None, target]})

    assert valid.tensor.shape == (1, 1)
    assert torch.isclose(valid.tensor.float(), torch.ones(1, 1), atol=1e-5), (
        f"Expected truth 1 for perfect self-match, got {valid.tensor.item()}"
    )


def test_cpf_chain_mismatch():
    """A fully-flipped path should be exactly false."""
    dijkstra_cpf = OnShortestPath(grid_size=GRID_SIZE)
    path_match_cpf = PathMatch(grid_size=GRID_SIZE)

    cells = torch.full((1, NUM_CELLS), 4.0)
    predicted_path = dijkstra_cpf({"cells": cells}).tensor.float()
    flipped_path = 1.0 - predicted_path

    target = torch.stack([flipped_path, torch.ones(1, NUM_CELLS)], dim=-1)
    valid = path_match_cpf({"path": predicted_path, "data": [None, target]})

    assert torch.isclose(valid.tensor.float(), torch.zeros(1, 1), atol=1e-5), (
        f"Expected truth 0 for complete mismatch, got {valid.tensor.item()}"
    )


def test_cell_net_forward():
    """FactorisingModel(flatten=True) should produce logits compatible with OnShortestPath."""
    cell_net = FactorisingModel(grid_size=GRID_SIZE, flatten=True)
    dijkstra_cpf = OnShortestPath(grid_size=GRID_SIZE)

    B = 2
    maps = torch.randn(B, GRID_SIZE, GRID_SIZE, 8, 8, 3)
    logits = cell_net(maps)
    cell_cats = logits.view(B, NUM_CELLS, 5).argmax(dim=-1).float()

    path = dijkstra_cpf({"cells": cell_cats}).tensor
    assert path.shape == (B, NUM_CELLS)
    assert torch.all(torch.isfinite(path))


def _fit_one_step(conduit, loader):
    """Fit ``conduit`` for one CPU batch and return the logged training loss."""
    from lightning.pytorch import Trainer

    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(conduit, train_dataloaders=loader, val_dataloaders=loader)
    return trainer.callback_metrics["train/loss"]


@pytest.fixture
def _ray_shutdown():
    """Stop any Ray instance the solver started."""
    import ray

    yield
    ray.shutdown()


@pytest.mark.parametrize("grid_size,relaxation", [(12, 1e-12), (30, 1e-36)])
def test_paper_setting_trains_one_step(grid_size, relaxation, _ray_shutdown):
    """The factorising mixture-cells setting builds and completes one training step."""
    import numpy as np
    from rebayes.core import Conduit

    from experiments.config import optimizer_class
    from experiments.warcraft.assembly import build_model
    from experiments.warcraft.config import parse_config
    from experiments.warcraft.data import make_dataloader

    torch.manual_seed(0)
    raw = {
        "latent": "cells",
        "backbone": "mixture",
        "weights": "factorising",
        "component_model": "factorising",
        "grid_size": grid_size,
        "relaxation": relaxation,
        "num_samples": 2,
        "gradient_estimator": "rloo",
        "num_workers": 2,
        "device": "cpu",
    }
    cfg = parse_config(raw)
    model = build_model(cfg)
    conduit = Conduit(
        model.nelbo,
        lr=cfg.training.lr,
        optimizer_cls=optimizer_class(cfg.training.optimiser),
        metric=model.metrics,
    )

    rng = np.random.default_rng(seed=42)
    maps = rng.standard_normal((2, 8 * grid_size, 8 * grid_size, 3))
    path = rng.integers(0, 2, size=(2, grid_size**2))
    target = np.stack([path, np.ones_like(path)], axis=-1)
    loader = make_dataloader(grid_size, 2, maps, target, shuffle=False)

    loss = _fit_one_step(conduit, loader)
    assert torch.isfinite(loss)


def test_nelbo_scores_the_log_likelihood_of_a_wrong_path(_ray_shutdown):
    """A sampled path that misses the target costs at least -log eps in the loss."""
    import math

    import numpy as np

    from experiments.warcraft.assembly import build_model
    from experiments.warcraft.config import parse_config

    torch.manual_seed(0)
    relaxation = 1e-12
    raw = {
        "latent": "cells",
        "grid_size": GRID_SIZE,
        "relaxation": relaxation,
        "num_samples": 2,
        "gradient_estimator": "rloo",
        "num_workers": 2,
        "device": "cpu",
    }
    model = build_model(parse_config(raw))

    rng = np.random.default_rng(seed=42)
    maps = torch.tensor(rng.standard_normal((3, GRID_SIZE, GRID_SIZE, 8, 8, 3)))
    maps = maps.float()

    # A shortest path never visits every cell, so no prediction matches all ones.
    target_path = torch.ones(3, NUM_CELLS)
    target = torch.stack([target_path, torch.ones_like(target_path)], dim=-1)

    nelbo = model.nelbo([maps, target], space="nat")
    assert nelbo.item() >= -math.log(relaxation) * (1 - 1e-5)
