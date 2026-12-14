"""Smoke test: the paper visual-Sudoku settings build and complete a training step."""

from __future__ import annotations

import pytest
import torch
from lightning.pytorch import Trainer
from rebayes.core import Conduit
from torch.utils.data import DataLoader, TensorDataset

from experiments.config import optimizer_class
from experiments.visudo.assembly import build_model
from experiments.visudo.config import parse_config


@pytest.mark.parametrize(
    "raw",
    [
        {"backbone": "gnn", "grid_size": 4, "kl_weight": 1.5},
        {"backbone": "gat_gnn", "grid_size": 9, "num_layers": 9, "kl_free_bits": 1.0},
    ],
)
def test_paper_setting_trains_one_step(raw):
    torch.manual_seed(0)
    raw = {**raw, "latent": "cells", "num_samples": 4, "gradient_estimator": "rloo"}
    cfg = parse_config(raw)
    model = build_model(cfg)
    conduit = Conduit(
        model.nelbo,
        lr=cfg.training.lr,
        optimizer_cls=optimizer_class(cfg.training.optimiser),
        metric=model.metrics,
    )

    grid_size = cfg.grid_size
    images = torch.rand(2, grid_size, grid_size, 28, 28)
    labels = torch.ones(2)
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)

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

    assert torch.isfinite(trainer.callback_metrics["train/loss"])


def test_nelbo_scores_the_log_likelihood_of_an_invalid_grid():
    """Untrained cells almost never form a valid grid, so the loss is at least -log eps."""
    import math

    torch.manual_seed(0)
    relaxation = 1e-12
    raw = {"latent": "cells", "grid_size": 4, "relaxation": relaxation, "num_samples": 4}
    model = build_model(parse_config(raw))

    images = torch.rand(3, 4, 4, 28, 28)
    labels = torch.ones(3)

    nelbo = model.nelbo([images, labels], space="nat")
    assert nelbo.item() >= -math.log(relaxation) * (1 - 1e-5)
