"""Lightning training driver shared by the experiments."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from experiments.utils import TrainingTimer, load_yaml

__all__ = [
    "EpochTestEvaluation",
    "ExperimentRunner",
    "add_boolean_flag",
    "make_checkpoint_callbacks",
    "resolve_accelerator",
]

_TRUE_TOKENS = frozenset({"true", "t", "yes", "y", "1"})
_FALSE_TOKENS = frozenset({"false", "f", "no", "n", "0"})


def _parse_bool(value: str) -> bool:
    """Parse a boolean CLI token."""
    token = value.strip().lower()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def add_boolean_flag(
    parser: argparse.ArgumentParser, name: str, *, help: str
) -> None:
    """Register a boolean flag accepting bare use and ``--flag=value``, defaulting to ``None``.

    Args:
        name: The flag name, including the leading dashes.
    """
    parser.add_argument(
        name,
        type=_parse_bool,
        nargs="?",
        const=True,
        default=None,
        help=help,
    )


def resolve_accelerator(device: str) -> tuple[str, int | list[int]]:
    """Map a device string to Lightning ``(accelerator, devices)``.

    Args:
        device: ``"cpu"``, ``"cuda"`` or ``"cuda:<index>"``.
    """
    if device == "cpu":
        return "cpu", 1
    if device == "cuda":
        return "gpu", 1
    return "gpu", [int(device[len("cuda:") :])]

BuildExperiment = Callable[
    [Any], tuple[Any, DataLoader, DataLoader, DataLoader, Any]
]


def make_checkpoint_callbacks(
    ckpt_dir: str, *, monitor: str, mode: str
) -> tuple[ModelCheckpoint, ModelCheckpoint]:
    """Build the best-by-metric and every-25-epochs checkpoint callbacks."""
    flat_monitor = monitor.replace("/", "_")
    best = ModelCheckpoint(
        dirpath=ckpt_dir,
        monitor=monitor,
        mode=mode,
        save_top_k=1,
        filename="best-epoch{epoch:04d}-" + flat_monitor + "{" + monitor + ":.4f}",
        auto_insert_metric_name=False,
    )
    periodic = ModelCheckpoint(
        dirpath=ckpt_dir,
        every_n_epochs=25,
        save_top_k=-1,
        save_last=False,
        filename="periodic-epoch{epoch:04d}",
    )
    return best, periodic


class EpochTestEvaluation(Callback):
    """Log test-set metrics after every validation epoch, for reporting only.

    Args:
        prefix: Metric-name namespace.
    """

    def __init__(self, test_loader: DataLoader, prefix: str = "test_epoch") -> None:
        self.test_loader = test_loader
        self.prefix = prefix

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: Any) -> None:
        """Evaluate the test loader and log the sample-weighted metric means."""
        if trainer.sanity_checking:
            return

        totals: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        was_training = pl_module.training
        pl_module.eval()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                batch = pl_module.transfer_batch_to_device(batch, pl_module.device, 0)
                values = pl_module.evaluate_metrics(batch, batch_idx)
                for name, value in values.items():
                    value = value.float()
                    weight = value.numel() if value.dim() > 0 else 1
                    totals[name] = totals.get(name, 0.0) + value.sum()
                    counts[name] = counts.get(name, 0) + weight

        if was_training:
            pl_module.train()

        for name, total in totals.items():
            pl_module.log(
                f"{self.prefix}/{name}",
                (total / counts[name]).item(),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
            )


@dataclass
class ExperimentRunner:
    """Drive one experiment's train/validate/test loop from a YAML config.

    Attributes:
        parse_config: Validates a raw config dict into the experiment's typed config.
        build_experiment: Builds ``(conduit, train, val, test, model)`` from the typed config.
        monitor: Validation metric to checkpoint and early-stop on.
        checkpoint_subdir: Maps the typed config to a per-run checkpoint directory name.
        extra_callbacks: ``(cfg, raw_cfg, ckpt_dir, model) -> list[Callback]``.
        apply_overrides: Applies CLI overrides to the raw config dict before parsing.
    """

    name: str
    default_config: str
    parse_config: Callable[[dict[str, Any]], Any]
    build_experiment: BuildExperiment
    monitor: str
    checkpoint_subdir: Callable[[Any], str]
    monitor_mode: str = "max"
    description: str = ""
    extra_callbacks: Callable[[Any, dict[str, Any], str, Any], list[Callback]] = field(
        default=lambda cfg, raw_cfg, ckpt_dir, model: []
    )
    add_cli_args: Callable[[argparse.ArgumentParser], None] = field(
        default=lambda parser: None
    )
    apply_overrides: Callable[[dict[str, Any], argparse.Namespace], dict[str, Any]] = (
        field(default=lambda raw_cfg, args: raw_cfg)
    )
    configure_device: Callable[[argparse.Namespace], None] = field(
        default=lambda args: None
    )

    def _parse_args(self, argv: list[str] | None) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description=self.description)
        parser.add_argument(
            "--config",
            type=str,
            default=self.default_config,
            help="Path to a YAML configuration file.",
        )
        parser.add_argument(
            "--csv-dir",
            dest="csv_dir",
            type=str,
            default=f"runs/{self.name}",
            help="Directory receiving one metrics.csv + hparams.yaml folder per run.",
        )
        add_boolean_flag(
            parser, "--wandb", help="Log to Weights & Biases as well as CSV."
        )
        parser.add_argument(
            "--wandb-project",
            dest="wandb_project",
            type=str,
            default=None,
            help="Weights & Biases project (default: WANDB_PROJECT).",
        )
        parser.add_argument(
            "--wandb-entity",
            dest="wandb_entity",
            type=str,
            default=None,
            help="Weights & Biases entity (default: WANDB_ENTITY).",
        )
        parser.add_argument(
            "--limit-batches",
            dest="limit_batches",
            type=int,
            default=None,
            help="Cap every train, validation and test epoch at this many batches.",
        )
        self.add_cli_args(parser)
        args, _ = parser.parse_known_args(argv)
        return args

    def _build_callbacks(
        self,
        cfg: Any,
        raw_cfg: dict[str, Any],
        ckpt_dir: str,
        model: Any,
        test_loader: DataLoader,
    ) -> tuple[list[Callback], ModelCheckpoint, TrainingTimer]:
        best, periodic = make_checkpoint_callbacks(
            ckpt_dir, monitor=self.monitor, mode=self.monitor_mode
        )
        timer = TrainingTimer()
        callbacks: list[Callback] = [best, periodic, timer]
        if cfg.training.eval_test_each_epoch:
            callbacks.append(EpochTestEvaluation(test_loader))
        patience = cfg.training.early_stopping_patience_epochs
        if patience is not None:
            callbacks.append(
                EarlyStopping(
                    monitor=self.monitor, patience=patience, mode=self.monitor_mode
                )
            )
        callbacks.extend(self.extra_callbacks(cfg, raw_cfg, ckpt_dir, model))
        return callbacks, best, timer

    def run(self, argv: list[str] | None = None) -> None:
        """Run the full train → log → test loop for one config."""
        args = self._parse_args(argv)

        yaml_cfg = load_yaml(args.config)
        use_wandb = bool(args.wandb) or bool(yaml_cfg.pop("wandb", False))
        raw_cfg = self.apply_overrides(yaml_cfg, args)
        cfg = self.parse_config(raw_cfg)

        if use_wandb:
            import wandb

            wandb.init(
                config=raw_cfg,
                project=args.wandb_project,
                entity=args.wandb_entity,
            )

        self.configure_device(args)
        torch.set_float32_matmul_precision("medium")
        seed_everything(42 * cfg.training.seed)

        conduit, train_loader, val_loader, test_loader, model = self.build_experiment(
            cfg
        )
        conduit.debug = cfg.training.debug

        if use_wandb:
            run_id = wandb.run.id
        else:
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        ckpt_dir = f"checkpoints/{self.name}/{self.checkpoint_subdir(cfg)}/{run_id}"

        callbacks, checkpoint_best, timer = self._build_callbacks(
            cfg, raw_cfg, ckpt_dir, model, test_loader
        )
        csv_logger = CSVLogger(save_dir=args.csv_dir, name="", version=run_id)
        csv_logger.log_hyperparams({**raw_cfg, "checkpoint_dir": ckpt_dir})
        loggers = [csv_logger]
        if use_wandb:
            from lightning.pytorch.loggers import WandbLogger

            loggers.append(WandbLogger(experiment=wandb.run))

        limits = {}
        if args.limit_batches is not None:
            limits = {
                "limit_train_batches": args.limit_batches,
                "limit_val_batches": args.limit_batches,
                "limit_test_batches": args.limit_batches,
            }

        accelerator, devices = resolve_accelerator(cfg.training.device)
        trainer = Trainer(
            max_epochs=cfg.training.max_epochs,
            accelerator=accelerator,
            devices=devices,
            gradient_clip_val=cfg.training.gradient_clip_val,
            gradient_clip_algorithm=cfg.training.gradient_clip_algorithm,
            callbacks=callbacks,
            logger=loggers,
            **limits,
        )

        trainer.fit(
            conduit, train_dataloaders=train_loader, val_dataloaders=val_loader
        )

        best_path = checkpoint_best.best_model_path
        match = re.search(r"epoch(\d+)", best_path)
        best_epoch = int(match.group(1)) if match else trainer.current_epoch
        train_time_to_best = timer.time_to_epoch(best_epoch)

        flat_monitor = self.monitor.replace("/", "_")
        summary = {
            "best/epoch": best_epoch,
            f"best/{flat_monitor}": checkpoint_best.best_model_score,
            "train/time_to_best": train_time_to_best,
            "train/time_total": timer.cumulative_train_time,
            "checkpoint_dir": ckpt_dir,
        }
        if use_wandb:
            wandb.log(summary)
        csv_logger.log_metrics(
            {key: value for key, value in summary.items() if key != "checkpoint_dir"},
            step=trainer.global_step,
        )

        results = trainer.test(
            conduit,
            dataloaders=test_loader,
            ckpt_path=checkpoint_best.best_model_path,
            weights_only=False,
        )

        if results:
            best_results = {
                f"best/{key.replace('/', '_')}": value
                for key, value in results[0].items()
            }
            if use_wandb:
                wandb.log(best_results)
            csv_logger.log_metrics(best_results, step=trainer.global_step)

        csv_logger.save()
        if use_wandb:
            wandb.finish()
