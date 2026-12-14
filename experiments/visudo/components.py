"""Build the visual-Sudoku Conduit and data loaders from a config."""

from __future__ import annotations

from rebayes.core import Conduit
from torch.utils.data import DataLoader

from experiments.config import optimizer_class
from experiments.visudo.assembly import Model, build_model
from experiments.visudo.config import ExperimentConfig
from experiments.visudo.data import create_loader

__all__ = ["build_experiment"]


def build_experiment(
    cfg: ExperimentConfig,
) -> tuple[Conduit, DataLoader, DataLoader, DataLoader, Model]:
    """Assemble the Conduit, data loaders and model for a validated config."""
    model = build_model(cfg)

    conduit = Conduit(
        model.nelbo,
        lr=cfg.training.lr,
        optimizer_cls=optimizer_class(cfg.training.optimiser),
        metric=model.metrics,
        weight_decay=cfg.training.weight_decay,
    )

    train_loader, val_loader, test_loader = create_loader(
        model.grid_size,
        batch_size=cfg.training.batch_size,
        test_batch_size=cfg.training.test_batch_size or cfg.training.batch_size,
        use_negative=cfg.use_negatives,
    )

    return conduit, train_loader, val_loader, test_loader, model
