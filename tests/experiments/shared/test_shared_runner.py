"""Tests for the shared runner, its callbacks, and its end-to-end run on a toy module."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import wandb
import yaml
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch import loggers as lightning_loggers
from lightning.pytorch.loggers import Logger, WandbLogger
from torch.utils.data import DataLoader, TensorDataset

from experiments import runner as runner_module
from experiments.runner import (
    EpochTestEvaluation,
    ExperimentRunner,
    make_checkpoint_callbacks,
)


class _RecordingLogger(Logger):
    """Collect every metrics dict Lightning flushes, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, float]] = []

    @property
    def name(self) -> str:
        return "recording"

    @property
    def version(self) -> str:
        return "0"

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self.records.append(dict(metrics))

    def log_hyperparams(self, *args: Any, **kwargs: Any) -> None:
        return None


class _ToyModule(LightningModule):
    """Minimal stand-in for a Conduit: one parameter, one metric per batch."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.metric_calls = 0

    def evaluate_metrics(self, batch: Any, batch_idx: int) -> dict[str, torch.Tensor]:
        self.metric_calls += 1
        # Per-sample values, so the callback exercises its weighted mean.
        return {"same_cost": torch.full((batch[0].shape[0],), 0.5)}

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return (self.weight * batch[0].sum()).sum()

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        self.log("val/same_cost", 1.0, on_step=False, on_epoch=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _toy_loader(num_samples: int = 4, batch_size: int = 2) -> DataLoader:
    dataset = TensorDataset(torch.ones(num_samples, 1))
    return DataLoader(dataset, batch_size=batch_size)


def _fit_with_epoch_test_evaluation(max_epochs: int) -> _RecordingLogger:
    logger = _RecordingLogger()
    trainer = Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        logger=logger,
        callbacks=[EpochTestEvaluation(_toy_loader())],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        _ToyModule(),
        train_dataloaders=_toy_loader(),
        val_dataloaders=_toy_loader(),
    )
    return logger


def test_epoch_test_evaluation_logs_once_per_epoch():
    """The test metric must appear once per epoch, not once per run."""
    logger = _fit_with_epoch_test_evaluation(max_epochs=3)

    logged = [
        r["test_epoch/same_cost"] for r in logger.records if "test_epoch/same_cost" in r
    ]

    assert len(logged) == 3
    assert all(value == 0.5 for value in logged)
    assert not any("test/same_cost" in r for r in logger.records)


def test_epoch_test_evaluation_is_namespaced_alongside_validation():
    """Test and validation metrics land in the same epoch-end flush."""
    logger = _fit_with_epoch_test_evaluation(max_epochs=1)

    paired = [
        r
        for r in logger.records
        if "test_epoch/same_cost" in r and "val/same_cost" in r
    ]

    assert len(paired) == 1


def test_make_checkpoint_callbacks_sets_monitor_and_mode():
    best, periodic = make_checkpoint_callbacks(
        "checkpoints/x", monitor="val/accuracy", mode="max"
    )
    assert isinstance(best, ModelCheckpoint)
    assert best.monitor == "val/accuracy"
    assert best.mode == "max"
    assert periodic.every_n_epochs == 25


def test_runner_defaults_are_noops():
    runner = ExperimentRunner(
        name="demo",
        default_config="cfg.yaml",
        parse_config=lambda raw: raw,
        build_experiment=lambda cfg: (None, None, None, None, None),
        monitor="val/accuracy",
        checkpoint_subdir=lambda cfg: "sub",
    )
    # Default injected callables are side-effect-free.
    assert runner.extra_callbacks(None, {}, "dir", None) == []
    assert runner.apply_overrides({"a": 1}, None) == {"a": 1}
    assert runner.add_cli_args(None) is None
    assert runner.configure_device(None) is None
    assert runner.checkpoint_subdir(None) == "sub"


class _RunModule(_ToyModule):
    """Toy Conduit that logs a train, val and test metric."""

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        loss = (self.weight * batch[0].sum()).sum()
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> None:
        self.log("test/same_cost", 0.5, on_step=False, on_epoch=True)


def _toy_training_config(raw: dict[str, Any]) -> SimpleNamespace:
    training = SimpleNamespace(
        seed=raw["seed"],
        debug=False,
        device="cpu",
        max_epochs=raw["max_epochs"],
        gradient_clip_val=None,
        gradient_clip_algorithm=None,
        eval_test_each_epoch=raw.get("eval_test_each_epoch", False),
        early_stopping_patience_epochs=None,
    )
    return SimpleNamespace(training=training)


def _inject_override(raw_cfg: dict[str, Any], args: Any) -> dict[str, Any]:
    return {**raw_cfg, "injected": "override"}


def _toy_runner() -> ExperimentRunner:
    loaders = (_toy_loader(), _toy_loader(), _toy_loader())
    return ExperimentRunner(
        name="toy",
        default_config="unused.yaml",
        parse_config=_toy_training_config,
        build_experiment=lambda cfg: (_RunModule(), *loaders, None),
        monitor="val/same_cost",
        checkpoint_subdir=lambda cfg: "sub",
        apply_overrides=_inject_override,
    )


class _WandbRecord:
    """Every `wandb.init` call, `wandb.log` payload and `WandbLogger` built during a run."""

    def __init__(self) -> None:
        self.inits: list[dict[str, Any]] = []
        self.payloads: list[dict] = []
        self.loggers: list[WandbLogger] = []


def _record_wandb(monkeypatch: Any) -> _WandbRecord:
    record = _WandbRecord()
    wandb_init = wandb.init

    def _init_then_record(*args: Any, **kwargs: Any) -> Any:
        record.inits.append(kwargs)
        run = wandb_init(*args, **kwargs)
        # wandb.init rebinds wandb.log, so the recorder goes in afterwards.
        monkeypatch.setattr(
            wandb, "log", lambda data, **_: record.payloads.append(dict(data))
        )
        return run

    class _RecordingWandbLogger(WandbLogger):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            record.loggers.append(self)

    monkeypatch.setattr(wandb, "init", _init_then_record)
    monkeypatch.setattr(lightning_loggers, "WandbLogger", _RecordingWandbLogger)
    monkeypatch.setattr(
        runner_module, "WandbLogger", _RecordingWandbLogger, raising=False
    )
    return record


def _run_toy(
    tmp_path: Path, monkeypatch: Any, argv: list[str], **config_overrides: Any
) -> _WandbRecord:
    """Run the toy runner offline from `tmp_path`; return what reached wandb."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"seed": 1, "max_epochs": 2, **config_overrides}))
    record = _record_wandb(monkeypatch)
    _toy_runner().run(["--config", str(config), *argv])
    return record


def _single_run_dir(csv_root: Path) -> Path:
    runs = list(csv_root.iterdir())
    assert len(runs) == 1
    return runs[0]


def _csv_columns(run_dir: Path) -> set[str]:
    with (run_dir / "metrics.csv").open() as handle:
        return set(next(csv.reader(handle)))


def test_run_logs_to_csv_without_touching_wandb_by_default(tmp_path, monkeypatch):
    record = _run_toy(tmp_path, monkeypatch, ["--csv-dir", str(tmp_path / "csv")])

    columns = _csv_columns(_single_run_dir(tmp_path / "csv"))

    assert record.inits == []
    assert record.loggers == []
    assert record.payloads == []
    assert {"train/loss", "val/same_cost", "test/same_cost"} <= columns
    assert {"best/epoch", "best/test_same_cost", "train/time_total"} <= columns


def test_run_logs_epoch_test_curve_apart_from_final_test(tmp_path, monkeypatch):
    """Per-epoch test values go to `test_epoch/`; `test/` holds only the final pass."""
    _run_toy(
        tmp_path,
        monkeypatch,
        ["--csv-dir", str(tmp_path / "csv")],
        eval_test_each_epoch=True,
    )

    run_dir = _single_run_dir(tmp_path / "csv")
    with (run_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    epoch_values = [r["test_epoch/same_cost"] for r in rows if r["test_epoch/same_cost"]]
    final_values = [r["test/same_cost"] for r in rows if r["test/same_cost"]]

    assert len(epoch_values) == 2
    assert len(final_values) == 1


def test_run_writes_resolved_config_to_hparams(tmp_path, monkeypatch):
    _run_toy(tmp_path, monkeypatch, ["--csv-dir", str(tmp_path / "csv")])

    run_dir = _single_run_dir(tmp_path / "csv")
    hparams = yaml.safe_load((run_dir / "hparams.yaml").read_text())

    assert hparams["seed"] == 1
    assert hparams["max_epochs"] == 2
    assert hparams["injected"] == "override"
    assert "checkpoint_dir" in hparams


def test_run_csv_dir_is_named_like_its_checkpoint_dir(tmp_path, monkeypatch):
    _run_toy(tmp_path, monkeypatch, ["--csv-dir", str(tmp_path / "csv")])

    run_dir = _single_run_dir(tmp_path / "csv")
    hparams = yaml.safe_load((run_dir / "hparams.yaml").read_text())
    ckpt_dir = hparams["checkpoint_dir"]

    assert ckpt_dir.startswith("checkpoints/toy/sub/")
    assert Path(ckpt_dir).name == run_dir.name
    assert list((tmp_path / ckpt_dir).glob("best*.ckpt"))


def test_run_limit_batches_caps_every_epoch(tmp_path, monkeypatch):
    """Two epochs of one batch each end on step 1, not on step 3."""
    _run_toy(
        tmp_path,
        monkeypatch,
        ["--csv-dir", str(tmp_path / "csv"), "--limit-batches", "1"],
    )

    run_dir = _single_run_dir(tmp_path / "csv")
    with (run_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    train_steps = [int(r["step"]) for r in rows if r["train/loss"]]

    assert train_steps == [0, 1]


def test_csv_dir_flag_defaults_per_experiment_beside_experiment_flags():
    runner = _toy_runner()
    runner.add_cli_args = lambda parser: parser.add_argument("--extra", type=int)

    default = runner._parse_args(["--extra", "3"])
    explicit = runner._parse_args(["--csv-dir", "elsewhere", "--extra", "3"])

    assert default.csv_dir == "runs/toy"
    assert explicit.csv_dir == "elsewhere"
    assert explicit.extra == 3


def test_wandb_flag_selects_wandb_logging_and_keeps_checkpointing(
    tmp_path, monkeypatch
):
    record = _run_toy(
        tmp_path, monkeypatch, ["--wandb", "--csv-dir", str(tmp_path / "csv")]
    )

    logged = {key for payload in record.payloads for key in payload}
    ckpt_dir = next(p["checkpoint_dir"] for p in record.payloads if "checkpoint_dir" in p)
    run_dir = _single_run_dir(tmp_path / "csv")

    assert len(record.inits) == 1
    assert len(record.loggers) == 1
    assert {
        "best/epoch",
        "best/val_same_cost",
        "train/time_to_best",
        "train/time_total",
        "checkpoint_dir",
        "best/test_same_cost",
    } <= logged
    assert ckpt_dir.startswith("checkpoints/toy/sub/")
    assert Path(ckpt_dir).name == run_dir.name
    assert list((tmp_path / ckpt_dir).glob("best*.ckpt"))
    assert logged - {"checkpoint_dir"} <= _csv_columns(run_dir)


def test_wandb_project_and_entity_come_only_from_flags(tmp_path, monkeypatch):
    """Without flags wandb gets None, so it falls back to WANDB_PROJECT/WANDB_ENTITY."""
    first = tmp_path / "default"
    second = tmp_path / "explicit"
    first.mkdir()
    second.mkdir()

    default = _run_toy(first, monkeypatch, ["--wandb"])
    explicit = _run_toy(
        second,
        monkeypatch,
        ["--wandb", "--wandb-project", "demo", "--wandb-entity", "team"],
    )

    assert default.inits[0].get("project") is None
    assert default.inits[0].get("entity") is None
    assert explicit.inits[0]["project"] == "demo"
    assert explicit.inits[0]["entity"] == "team"


def test_wandb_config_key_opts_in_and_stays_out_of_the_run_config(
    tmp_path, monkeypatch
):
    record = _run_toy(
        tmp_path, monkeypatch, ["--csv-dir", str(tmp_path / "csv")], wandb=True
    )

    run_dir = _single_run_dir(tmp_path / "csv")
    hparams = yaml.safe_load((run_dir / "hparams.yaml").read_text())

    assert len(record.inits) == 1
    assert len(record.loggers) == 1
    assert "wandb" not in hparams
