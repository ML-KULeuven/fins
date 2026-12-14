"""Specs describing a latent block and its metric."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from rebayes.core.quantities import Quantity
from rebayes.families import Relay

__all__ = [
    "AggStep",
    "MetricSpec",
    "LatentSpec",
    "LatentBuild",
    "assemble_latent",
]


@dataclass(frozen=True)
class AggStep:
    """One metric aggregation step: marginalise ``variables`` with ``bimonoid``.

    Attributes:
        variables: Proposal variables marginalised in this step.
        strategy: Estimation strategy; ``None`` defers to the default supplied at assembly.
    """

    variables: tuple[str, ...]
    bimonoid: type
    strategy: object | None = None


@dataclass(frozen=True)
class MetricSpec:
    """Accuracy/cost relay nodes plus the ordered aggregation steps over them."""

    nodes: Mapping[str, object]
    steps: tuple[AggStep, ...]


@dataclass(frozen=True)
class LatentSpec:
    """Structure of a latent: proposal, prior, KL and observation conditions.

    Attributes:
        kl: The assembled KL term, or ``None`` when the latent has no KL.
    """

    q: Relay
    nodes: Mapping[str, object]
    prior_nodes: Mapping[str, object]
    kl: Quantity | None
    cond_dims: Mapping[str, int]


@dataclass(frozen=True)
class LatentBuild:
    """A built latent: its structural spec plus its metric spec."""

    spec: LatentSpec
    metrics: MetricSpec


def assemble_latent(
    *,
    q_nodes: Mapping[str, object],
    prior_nodes: Mapping[str, object],
    kl: Quantity | None,
    cond_dims: Mapping[str, int],
    metric_steps: tuple[AggStep, ...],
    metric_nodes: Mapping[str, object] | None = None,
) -> LatentBuild:
    """Fold declared nodes into the proposal ``Relay``, ``LatentSpec`` and ``MetricSpec``.

    Args:
        q_nodes: Proposal nodes in dependency order.
        metric_nodes: Metric relay nodes in dependency order; defaults to ``q_nodes``.
    """
    q = Relay()
    for name, node in q_nodes.items():
        q.add(name, node)
    spec = LatentSpec(
        q=q,
        nodes=q_nodes,
        prior_nodes=prior_nodes,
        kl=kl,
        cond_dims=cond_dims,
    )
    nodes = q_nodes if metric_nodes is None else metric_nodes
    return LatentBuild(spec, MetricSpec(nodes=nodes, steps=metric_steps))
