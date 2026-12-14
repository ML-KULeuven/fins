"""Evaluate a Warcraft checkpoint on a dataset of a different grid size."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from lightning.pytorch import Trainer

from experiments.eval import load_run_config, load_weights
from experiments.warcraft.components import build_experiment
from experiments.warcraft.config import parse_config
from experiments.warcraft.data import create_loader

torch.set_float32_matmul_precision("high")

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generalisation testing for Warcraft path-planning models."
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
        required=True,
        help="The new grid size to evaluate on (e.g., 30).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for testing. Default is 256.",
    )
    args = parser.parse_args()

    cfg = load_run_config(args.config)
    cfg["grid_size"] = args.grid_size
    cfg["batch_size"] = args.batch_size
    experiment = parse_config(cfg)
    conduit, _, _, _, _ = build_experiment(experiment)

    _, _, test_loader = create_loader(
        args.grid_size,
        batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        seed=int(cfg.get("seed", 42)),
    )

    load_weights(conduit, args.ckpt)

    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
    )
    metrics = trainer.test(conduit, dataloaders=test_loader)[0]

    same_cost = metrics["test/same_cost"]
    print(f"test_same_cost = {same_cost}")

    run_name = Path(args.ckpt).resolve().parent.name
    results_dir = Path("experiments/warcraft/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"generalisation_results_{args.grid_size}.txt"
    with open(results_file, "a") as f:
        f.write(f"Run {run_name}: test_same_cost = {same_cost}\n")


if __name__ == "__main__":
    main()
