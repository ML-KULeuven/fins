"""Evaluate the effective sample size of the SNIS posterior of a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from lightning.pytorch import Trainer
from rebayes.core import Conduit
from rebayes.core.quantities import (
    EffectiveSampleSize,
    Evaluation,
    Quantity,
    RelayQuantity,
)
from rebayes.core.strategies import SNIS
from rebayes.families import Constraint, Relay
from torch.optim import AdamW

from experiments.eval import load_run_config, load_weights
from experiments.warcraft.assembly import Model, build_model
from experiments.warcraft.assembly.observations import obs_valid
from experiments.warcraft.config import parse_config
from experiments.warcraft.cpf import PathMatch
from experiments.warcraft.data import create_loader

torch.set_float32_matmul_precision("high")

__all__ = ["main"]


def _build_conduit(model: Model, cfg: dict[str, Any]) -> Conduit:
    """Build a Conduit around the model for loading weights and evaluating."""
    optimizer_cls = AdamW
    return Conduit(
        model.nelbo,
        lr=float(cfg.get("lr", 1e-3)),
        optimizer_cls=optimizer_cls,
        metric=model.metrics,
        weight_decay=float(cfg.get("weight_decay", 1e-3)),
    )


def _build_snis_targets(model: Model) -> list[Quantity]:
    """Build the SNIS targets p(cells, path, valid=1), one for the prior and one for q."""
    grid_size = model.grid_size
    cells_q = model.nodes["cells"]
    cells_prior = model.priors["cells"]
    path_q = model.nodes["path"]

    targets: list[Quantity] = []
    for cells_dist in [cells_prior, cells_q]:
        joint = Relay()
        joint.add("cells", cells_dist)
        joint.add("path", path_q)
        joint.add(
            "valid",
            Constraint(pf=PathMatch(grid_size=grid_size), dim=1, parents=["path"]),
        )
        target: Quantity = RelayQuantity(joint)
        target = Evaluation(target, variables=["valid"], value=obs_valid)
        targets.append(target)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consistency (ESS) evaluation for Warcraft models."
    )
    parser.add_argument(
        "--ckpt", type=str, required=True, help="Path to the checkpoint to evaluate."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML config (or run hparams.yaml) the checkpoint was trained with.",
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        default=12,
        help="Grid size for the test dataset.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1000,
        help="Number of SNIS importance samples (default: 1000).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="Batch size for testing (default: 1000).",
    )
    args = parser.parse_args()

    cfg = load_run_config(args.config)
    cfg["grid_size"] = args.grid_size
    cfg["batch_size"] = args.batch_size
    experiment = parse_config(cfg)

    model = build_model(experiment)
    conduit = _build_conduit(model, cfg)
    load_weights(conduit, args.ckpt)

    conduit.metric = nn.ModuleDict()
    targets = _build_snis_targets(model)
    for index, target in enumerate(targets):
        snis = SNIS(num_samples=args.num_samples, proposal=model.q, target=target)
        conduit.metric[f"ess_{index}"] = EffectiveSampleSize(snis)

    _, _, test_loader = create_loader(
        args.grid_size,
        batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        seed=int(cfg.get("seed", 42)),
    )

    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
    )
    metrics = trainer.test(conduit, dataloaders=test_loader)[0]

    ess_prior = metrics["test/ess_0"]
    ess_q = metrics["test/ess_1"]
    print(f"ESS: prior target = {ess_prior}, q target = {ess_q}")

    run_name = Path(args.ckpt).resolve().parent.name
    results_dir = Path("experiments/warcraft/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"ess_results_{run_name}_{args.grid_size}.txt"
    with open(results_file, "a") as f:
        f.write(f"Run {run_name}: test_ess = {ess_prior}, {ess_q}\n")


if __name__ == "__main__":
    main()
