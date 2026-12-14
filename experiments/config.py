"""Typed configuration blocks shared by all experiments."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from torch.optim import SGD, Adam, Adamax, AdamW, Optimizer, RMSprop

__all__ = [
    "ConfigError",
    "Frozen",
    "PosInt",
    "PosFloat",
    "NonNegFloat",
    "Optimiser",
    "Inference",
    "Training",
    "optimizer_class",
]


class ConfigError(ValueError):
    """Raised when a raw config is malformed, has unknown keys, or illegal combos."""


# ── Pydantic aliases shared by every experiment config ───────────────────────

Frozen = ConfigDict(frozen=True, extra="forbid")
PosInt = Annotated[int, Field(gt=0)]
PosFloat = Annotated[float, Field(gt=0.0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]


# ── Optimiser ────────────────────────────────────────────────────────────────


class Optimiser(str, Enum):
    """Torch optimiser identifiers (wire values)."""

    ADAMW = "adamw"
    ADAM = "adam"
    ADAMAX = "adamax"
    SGD = "sgd"
    RMS = "rms"


_OPTIMIZERS: dict[Optimiser, type[Optimizer]] = {
    Optimiser.ADAMW: AdamW,
    Optimiser.ADAM: Adam,
    Optimiser.ADAMAX: Adamax,
    Optimiser.SGD: SGD,
    Optimiser.RMS: RMSprop,
}


def optimizer_class(optimiser: Optimiser) -> type[Optimizer]:
    """Return the torch optimiser class for an :class:`Optimiser` value."""
    return _OPTIMIZERS[optimiser]


# ── Shared config blocks ─────────────────────────────────────────────────────


class Inference(BaseModel):
    """Monte-Carlo / ELBO inference settings.

    Attributes:
        num_samples: Number of Monte-Carlo samples for the shared ELBO estimator.
        gradient_estimator: Gradient estimator name; ``None`` uses the rebayes default.
        kl_weight: Constant multiplier on the KL term.
        kl_free_bits: Per-dimension free-bits floor in the KL term; ``0`` disables it.
    """

    model_config = Frozen
    num_samples: PosInt
    gradient_estimator: str | None = None
    kl_weight: NonNegFloat = 1.0
    kl_free_bits: NonNegFloat = 0.0


class Training(BaseModel):
    """Optimiser, schedule, and logging settings consumed by the run driver."""

    model_config = Frozen
    lr: PosFloat = 1e-3
    batch_size: PosInt = 1000
    test_batch_size: PosInt | None = None
    weight_decay: NonNegFloat = 1e-3
    optimiser: Optimiser = Optimiser.ADAMW
    seed: int = 0
    max_epochs: PosInt = 200
    gradient_clip_val: NonNegFloat = 0.3
    gradient_clip_algorithm: Literal["norm", "value"] = "norm"
    early_stopping_patience_epochs: PosInt | None = None
    eval_test_each_epoch: bool = False
    debug: bool = False
    device: str = "cuda:0"

    @field_validator("device")
    @classmethod
    def _check_device(cls, value: str) -> str:
        """Accept only ``"cpu"``, ``"cuda"``, or ``"cuda:<index>"``."""
        if value == "cpu" or value == "cuda":
            return value
        if value.startswith("cuda:") and value[len("cuda:") :].isdigit():
            return value
        raise ValueError(
            f"device must be 'cpu', 'cuda', or 'cuda:<index>'; got {value!r}."
        )
