"""Typed, validated configuration for the Warcraft experiment."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from experiments.config import (
    ConfigError,
    Inference,
    Optimiser,
    Training,
)
from experiments.config import (
    Frozen as _Frozen,
)
from experiments.config import (
    NonNegFloat as _NonNegFloat,
)
from experiments.config import (
    PosFloat as _PosFloat,
)
from experiments.config import (
    PosInt as _PosInt,
)

# ── Domain models ────────────────────────────────────────────────────────────


class DijkstraPath(BaseModel):
    """Path CPF that runs the Ray Dijkstra shortest-path solver on predicted cells."""

    model_config = _Frozen
    kind: Literal["dijkstra"] = "dijkstra"
    num_workers: _PosInt = 16


class MixtureCellsBackbone(BaseModel):
    """Per-cell mixture backbone (``MixtureCells``): K factorising components."""

    model_config = _Frozen
    kind: Literal["mixture"] = "mixture"
    component_model: Literal["factorising"] = "factorising"
    n_components: _PosInt = 5
    weights: Literal["factorising"] = "factorising"
    hidden_sizes: tuple[_PosInt, ...] = (32, 16)


class CellsLatent(BaseModel):
    """Latent structure ``q(cells | image) q(path | cells)``."""

    model_config = _Frozen
    kind: Literal["cells"] = "cells"
    backbone: MixtureCellsBackbone
    path: DijkstraPath


# Truth degree of a violated constraint; `Relay.relax` requires it strictly inside (0, 1).
_Relaxation = Annotated[float, Field(gt=0.0, lt=1.0)]


class ExperimentConfig(BaseModel):
    """Fully-validated, immutable configuration for one Warcraft experiment."""

    model_config = _Frozen
    grid_size: _PosInt = 12
    latent: CellsLatent
    relaxation: _Relaxation = 1e-12
    inference: Inference
    training: Training


# ── Flat YAML config ─────────────────────────────────────────────────────────


class RawConfig(BaseModel):
    """Flat YAML config, validated and mapped to nested types."""

    model_config = ConfigDict(extra="forbid")

    latent: Literal["cells"]

    # per-cell mixture backbone
    backbone: Literal["mixture"] = "mixture"
    hidden_sizes: tuple[_PosInt, ...] = (32, 16)
    component_model: Literal["factorising"] = "factorising"
    n_components: _PosInt = 5
    weights: Literal["factorising"] = "factorising"

    # Ray Dijkstra path mechanism
    num_workers: _PosInt = 16

    # truth degree of a violated constraint, applied to the likelihood relay via `Relay.relax`
    relaxation: _Relaxation = 1e-12

    # inference
    grid_size: _PosInt = 12
    num_samples: _PosInt = 20
    gradient_estimator: str | None = None
    kl_weight: _NonNegFloat = 1.0

    # training / infra
    lr: _PosFloat = 1e-3
    batch_size: _PosInt = 1000
    test_batch_size: _PosInt | None = None
    weight_decay: _NonNegFloat = 1e-3
    optimiser: Optimiser = Optimiser.ADAMW
    seed: int = 0
    max_epochs: _PosInt = 200
    gradient_clip_val: _NonNegFloat = 0.3
    gradient_clip_algorithm: Literal["norm", "value"] = "norm"
    early_stopping_patience_epochs: _PosInt | None = None
    eval_test_each_epoch: bool = False
    debug: bool = False
    device: str = "cuda:0"

    def _latent(self) -> CellsLatent:
        backbone = MixtureCellsBackbone(
            component_model=self.component_model,
            n_components=self.n_components,
            weights=self.weights,
            hidden_sizes=self.hidden_sizes,
        )
        path = DijkstraPath(num_workers=self.num_workers)
        return CellsLatent(backbone=backbone, path=path)

    def _inference(self) -> Inference:
        return Inference(
            num_samples=self.num_samples,
            gradient_estimator=self.gradient_estimator,
            kl_weight=self.kl_weight,
        )

    def _training(self) -> Training:
        return Training(
            lr=self.lr,
            batch_size=self.batch_size,
            test_batch_size=self.test_batch_size,
            weight_decay=self.weight_decay,
            optimiser=self.optimiser,
            seed=self.seed,
            max_epochs=self.max_epochs,
            gradient_clip_val=self.gradient_clip_val,
            gradient_clip_algorithm=self.gradient_clip_algorithm,
            early_stopping_patience_epochs=self.early_stopping_patience_epochs,
            eval_test_each_epoch=self.eval_test_each_epoch,
            debug=self.debug,
            device=self.device,
        )

    def to_experiment(self) -> ExperimentConfig:
        """Map the validated flat config into the nested :class:`ExperimentConfig`."""
        return ExperimentConfig(
            grid_size=self.grid_size,
            latent=self._latent(),
            relaxation=self.relaxation,
            inference=self._inference(),
            training=self._training(),
        )


def parse_config(raw: dict[str, object]) -> ExperimentConfig:
    """Validate a raw YAML config dict into a typed :class:`ExperimentConfig`.

    Raises:
        ConfigError: If a key is unknown or a value is out of range.
    """
    try:
        return RawConfig.model_validate(raw).to_experiment()
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
