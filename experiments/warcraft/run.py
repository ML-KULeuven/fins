"""Entry point for the Warcraft path-planning experiment."""

from __future__ import annotations

import argparse

import torch

from experiments.runner import ExperimentRunner, add_boolean_flag
from experiments.warcraft.components import build_experiment
from experiments.warcraft.config import ExperimentConfig, parse_config


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Ray Dijkstra worker count (num_cpus); overrides the config when set.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU index used when device is 'cuda' (overrides the config; default 0).",
    )
    add_boolean_flag(
        parser,
        "--eval_test_each_epoch",
        help="Also evaluate the test set at every validation epoch, logged as "
        "'test_epoch/<metric>' (reporting only — never used for model selection).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Compute device; 'cpu' forces CPU even when a GPU is available. "
        "Overrides the config's device when set.",
    )


def _apply_overrides(
    raw_cfg: dict[str, object], args: argparse.Namespace
) -> dict[str, object]:
    if args.num_workers is not None:
        raw_cfg["num_workers"] = args.num_workers
    if args.eval_test_each_epoch is not None:
        raw_cfg["eval_test_each_epoch"] = args.eval_test_each_epoch
    if args.device == "cpu":
        raw_cfg["device"] = "cpu"
    elif args.device == "cuda" or args.gpu is not None:
        raw_cfg["device"] = f"cuda:{args.gpu if args.gpu is not None else 0}"
    return raw_cfg


def _configure_device(args: argparse.Namespace) -> None:
    if args.device == "cpu":
        return
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu if args.gpu is not None else 0)


def _checkpoint_subdir(cfg: ExperimentConfig) -> str:
    return f"{cfg.latent.kind}_gs{cfg.grid_size}_seed{cfg.training.seed}"


runner = ExperimentRunner(
    name="warcraft",
    default_config="experiments/warcraft/configs/warcraft-12.yaml",
    parse_config=parse_config,
    build_experiment=build_experiment,
    monitor="val/same_cost",
    checkpoint_subdir=_checkpoint_subdir,
    monitor_mode="max",
    description="Warcraft path-planning experiment (mixture cells + Dijkstra path).",
    add_cli_args=_add_cli_args,
    apply_overrides=_apply_overrides,
    configure_device=_configure_device,
)


def main() -> None:
    runner.run()


if __name__ == "__main__":
    main()
