"""Experiment-agnostic assembly of variational models."""

from __future__ import annotations

from experiments.assembly.blocks import (
    LikelihoodBlock,
    assemble_metric,
    assemble_nelbo,
    observation_relay,
)
from experiments.assembly.inference import build_mc, build_mc_from_inference
from experiments.assembly.spec import (
    AggStep,
    LatentBuild,
    LatentSpec,
    MetricSpec,
    assemble_latent,
)

__all__ = [
    "AggStep",
    "LatentBuild",
    "LatentSpec",
    "LikelihoodBlock",
    "MetricSpec",
    "assemble_latent",
    "assemble_metric",
    "assemble_nelbo",
    "build_mc",
    "build_mc_from_inference",
    "observation_relay",
]
