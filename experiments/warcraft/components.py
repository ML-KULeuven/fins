"""Build the Warcraft Conduit and data loaders from a config."""

from __future__ import annotations

from rebayes.core import Conduit
from torch.utils.data import DataLoader

from experiments.config import optimizer_class
from experiments.warcraft.assembly import Model, build_model
from experiments.warcraft.config import ExperimentConfig
from experiments.warcraft.data import create_loader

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

    loader_kwargs: dict[str, int] = {}
    if cfg.training.test_batch_size is not None:
        loader_kwargs["test_batch_size"] = cfg.training.test_batch_size

    train_loader, val_loader, test_loader = create_loader(
        model.grid_size,
        batch_size=cfg.training.batch_size,
        seed=cfg.training.seed,
        **loader_kwargs,
    )

    return conduit, train_loader, val_loader, test_loader, model
