"""Evaluate the effective sample size of the SNIS posterior of a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from lightning.pytorch import Trainer
from rebayes.core.quantities import (
    EffectiveSampleSize,
    Evaluation,
    Quantity,
    RelayQuantity,
)
from rebayes.core.strategies import SNIS
from rebayes.families import Constraint, Relay
from torch import Tensor

from experiments.eval import load_run_config, load_weights
from experiments.visudo.assembly import Model
from experiments.visudo.components import build_experiment
from experiments.visudo.config import ExperimentConfig, parse_config
from experiments.visudo.cpf import Solved
from experiments.visudo.data import create_loader
from experiments.visudo.models import ExactlyOnce

torch.set_float32_matmul_precision("high")

__all__ = ["main"]


def _obs_valid(batch: list[Tensor]) -> Tensor:
    return batch[1].unsqueeze(-1)


def _build_snis_targets(model: Model, cfg: ExperimentConfig) -> list[Quantity]:
    """Build one SNIS target p(cells, constraints, valid=1) for the prior and one for q."""
    grid_size = model.grid_size
    num_constraints = 4 * grid_size**2
    cells_q = model.nodes["cells"]
    cells_prior = model.priors["cells"]

    targets: list[Quantity] = []
    for cells_dist in [cells_prior, cells_q]:
        joint = Relay()
        joint.add("cells", cells_dist)
        joint.add(
            "constraints",
            Constraint(pf=ExactlyOnce(grid_size), dim=num_constraints, parents=["cells"]),
        )
        joint.add(
            "valid",
            Constraint(pf=Solved(), dim=1, parents=["constraints"]),
        )
        joint = joint.relax(cfg.relaxation)
        target: Quantity = RelayQuantity(joint)
        target = Evaluation(target, variables=["valid"], value=_obs_valid)
        targets.append(target)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consistency (ESS) evaluation for Visudo models."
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
        default=4,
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

    conduit, _, _, _, model = build_experiment(experiment)
    load_weights(conduit, args.ckpt)

    conduit.metric = nn.ModuleDict()
    targets = _build_snis_targets(model, experiment)
    for index, target in enumerate(targets):
        snis = SNIS(num_samples=args.num_samples, proposal=model.q, target=target)
        conduit.metric[f"ess_{index}"] = EffectiveSampleSize(snis)

    _, _, test_loader = create_loader(
        args.grid_size,
        batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        use_negative=True,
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
    results_dir = Path("experiments/visudo/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"ess_results_{run_name}_{args.grid_size}.txt"
    with open(results_file, "a") as f:
        f.write(f"Run {run_name}: test_ess = {ess_prior}, {ess_q}\n")


if __name__ == "__main__":
    main()
