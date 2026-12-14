"""Helpers for evaluating a trained checkpoint: run-config and weight loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml

__all__ = ["load_run_config", "load_weights"]

# Lightning writes the conduit's own hyperparameters into a run's hparams.yaml.
_RUN_BOOKKEEPING_KEYS = (
    "checkpoint_dir",
    "wandb",
    "space",
    "optimizer_cls",
    "scheduler_cls",
    "scheduler_kwargs",
    "scheduler_interval",
)


class _ConfigLoader(yaml.SafeLoader):
    """Safe YAML loader that reads Python object tags as ``None`` instead of failing."""


_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/", lambda loader, suffix, node: None
)


def load_run_config(path: str | Path) -> dict[str, Any]:
    """Load a paper config or a run's ``hparams.yaml``, without the run bookkeeping keys."""
    with open(path) as handle:
        raw_cfg = yaml.load(handle, Loader=_ConfigLoader)

    for key in _RUN_BOOKKEEPING_KEYS:
        raw_cfg.pop(key, None)

    return raw_cfg


def load_weights(module: torch.nn.Module, ckpt_path: str | Path) -> None:
    """Load a checkpoint's weights into ``module``, skipping tensors whose shape differs.

    Raises:
        RuntimeError: If the checkpoint and the module disagree on parameter names.
    """
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    module_state = module.state_dict()

    missing = sorted(module_state.keys() - state_dict.keys())
    unexpected = sorted(state_dict.keys() - module_state.keys())
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} does not match the module: "
            f"missing keys {missing}, unexpected keys {unexpected}. "
            "Build the module from the config the checkpoint was trained with."
        )

    kept = {}
    for key, value in state_dict.items():
        if module_state[key].shape != value.shape:
            print(
                f"Skipping {key} with shape {tuple(value.shape)} "
                f"(expected {tuple(module_state[key].shape)})"
            )
            continue
        kept[key] = value

    module.load_state_dict(kept, strict=False)
