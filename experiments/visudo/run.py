"""Entry point for the visual Sudoku experiment."""

from __future__ import annotations

import argparse
import os


def _mask_gpu_early() -> None:
    """Set ``CUDA_VISIBLE_DEVICES`` from ``--gpu`` unless set; call before importing torch."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=int, default=0)
    args, _ = parser.parse_known_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))


_mask_gpu_early()

import torch  # noqa: E402

from experiments.runner import ExperimentRunner  # noqa: E402
from experiments.visudo.components import build_experiment  # noqa: E402
from experiments.visudo.config import ExperimentConfig, parse_config  # noqa: E402


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU device index (default 0).",
    )


def _configure_device(args: argparse.Namespace) -> None:
    # the requested GPU is device 0 after masking
    if torch.cuda.is_available():
        torch.cuda.set_device(0)


def _checkpoint_subdir(cfg: ExperimentConfig) -> str:
    return f"{cfg.latent.kind}_gs{cfg.grid_size}_seed{cfg.training.seed}"


runner = ExperimentRunner(
    name="visudo",
    default_config="experiments/visudo/configs/visudo-4.yaml",
    parse_config=parse_config,
    build_experiment=build_experiment,
    monitor="val/accuracy",
    checkpoint_subdir=_checkpoint_subdir,
    monitor_mode="max",
    description="Visual Sudoku experiment (GNN cells).",
    add_cli_args=_add_cli_args,
    configure_device=_configure_device,
)


def main() -> None:
    runner.run()


if __name__ == "__main__":
    main()
