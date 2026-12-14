"""Evaluate a learned Visual Sudoku checkpoint at its training grid size (val and test)."""

from __future__ import annotations

import argparse

import torch
from lightning.pytorch import Trainer

from experiments.eval import load_run_config, load_weights
from experiments.visudo.components import build_experiment
from experiments.visudo.config import parse_config

torch.set_float32_matmul_precision("high")

__all__ = ["main", "evaluate_checkpoint"]


def evaluate_checkpoint(
    ckpt_path: str, config_path: str, batch_size: int | None = None
) -> dict[str, dict]:
    """Evaluate a checkpoint on the val and test splits.

    Args:
        config_path: The YAML config or run ``hparams.yaml`` the checkpoint was trained with.
        batch_size: Overrides the config's evaluation batch size.

    Returns:
        ``{"val": <metrics>, "test": <metrics>}`` from Lightning.
    """
    raw_cfg = load_run_config(config_path)
    if batch_size is not None:
        raw_cfg["batch_size"] = batch_size
    experiment = parse_config(raw_cfg)

    conduit, _, val_loader, test_loader, _ = build_experiment(experiment)

    load_weights(conduit, ckpt_path)

    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
    )
    val_metrics = trainer.validate(conduit, dataloaders=val_loader)
    test_metrics = trainer.test(conduit, dataloaders=test_loader)

    return {
        "val": val_metrics[0] if val_metrics else {},
        "test": test_metrics[0] if test_metrics else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a Visual Sudoku checkpoint on its val and test splits."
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
        "--batch_size",
        type=int,
        default=50,
        help="Batch size for testing. Default is 50.",
    )
    args = parser.parse_args()

    results = evaluate_checkpoint(args.ckpt, args.config, args.batch_size)
    print(f"val:  {results['val']}")
    print(f"test: {results['test']}")


if __name__ == "__main__":
    main()
