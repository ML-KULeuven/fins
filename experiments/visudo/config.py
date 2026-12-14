"""Typed configuration for the visual Sudoku experiment."""

from __future__ import annotations

from enum import Enum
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

# ── Enumerations ─────────────────────────────────────────────────────────────


class CellBackboneKind(str, Enum):
    GNN = "gnn"  # GridGNN with GraphSAGE layers
    GAT_GNN = "gat_gnn"  # GridGNN with GATv2 layers


class GNNLayerType(str, Enum):
    SAGE = "sage"
    GAT = "gat"


# ── Backbone and latent ──────────────────────────────────────────────────────


class GNNBackbone(BaseModel):
    """Grid GNN backbone (``GridGNN``); ``layer_type`` selects SAGE vs GAT."""

    model_config = _Frozen
    kind: Literal["gnn"] = "gnn"
    layer_type: GNNLayerType = GNNLayerType.SAGE
    num_layers: _PosInt = 3
    heads: _PosInt = 4
    dropout_p: _NonNegFloat = 0.0


class CellsLatent(BaseModel):
    """Latent ``q(cells | image) q(constraints | cells)`` — the flat perception VI."""

    model_config = _Frozen
    kind: Literal["cells"] = "cells"
    backbone: GNNBackbone


# Truth degree of a violated constraint; `Relay.relax` requires it strictly inside (0, 1).
_Relaxation = Annotated[float, Field(gt=0.0, lt=1.0)]


class ExperimentConfig(BaseModel):
    """Fully-validated, immutable configuration for one visual-Sudoku experiment."""

    model_config = _Frozen
    grid_size: _PosInt = 4
    latent: CellsLatent
    relaxation: _Relaxation = 1e-12
    use_negatives: bool = False
    inference: Inference
    training: Training


# ── Flat YAML config ─────────────────────────────────────────────────────────


class RawConfig(BaseModel):
    """Flat YAML config, validated and then mapped to nested types."""

    model_config = ConfigDict(extra="forbid")

    latent: Literal["cells"]

    # GNN backbone
    backbone: CellBackboneKind | None = None
    layer_type: GNNLayerType = GNNLayerType.SAGE
    num_layers: _PosInt = 3
    heads: _PosInt = 4
    dropout_p: _NonNegFloat = 0.0

    # truth degree of a violated constraint, applied to every Constraint in the likelihood relay
    relaxation: _Relaxation = 1e-12

    # inference
    grid_size: _PosInt = 4
    num_samples: _PosInt = 100
    gradient_estimator: str | None = None
    kl_weight: _NonNegFloat = 1.0
    kl_free_bits: _NonNegFloat = 1.0

    # data
    use_negatives: bool = False

    # training / infra
    lr: _PosFloat = 1e-3
    batch_size: _PosInt = 10
    test_batch_size: _PosInt | None = None
    weight_decay: _NonNegFloat = 0.0
    optimiser: Optimiser = Optimiser.ADAMW
    seed: int = 0
    max_epochs: _PosInt = 250
    gradient_clip_val: _NonNegFloat = 0.3
    gradient_clip_algorithm: Literal["norm", "value"] = "norm"
    early_stopping_patience_epochs: _PosInt | None = None
    debug: bool = False

    # ── flat → nested mapping ────────────────────────────────────────────────

    def _latent(self) -> CellsLatent:
        layer_type = self.layer_type
        if self.backbone == CellBackboneKind.GAT_GNN:
            layer_type = GNNLayerType.GAT
        backbone = GNNBackbone(
            layer_type=layer_type,
            num_layers=self.num_layers,
            heads=self.heads,
            dropout_p=self.dropout_p,
        )
        return CellsLatent(backbone=backbone)

    def _inference(self) -> Inference:
        return Inference(
            num_samples=self.num_samples,
            gradient_estimator=self.gradient_estimator,
            kl_weight=self.kl_weight,
            kl_free_bits=self.kl_free_bits,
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
            debug=self.debug,
        )

    def to_experiment(self) -> ExperimentConfig:
        """Map the validated flat config into the nested :class:`ExperimentConfig`."""
        return ExperimentConfig(
            grid_size=self.grid_size,
            latent=self._latent(),
            relaxation=self.relaxation,
            use_negatives=self.use_negatives,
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
