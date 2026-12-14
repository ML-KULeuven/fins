"""Likelihood blocks and the helpers that fold them into an ELBO."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from rebayes.core.quantities import (
    Aggregation,
    Evaluation,
    Expectation,
    Quantity,
    RelayQuantity,
)
from rebayes.families import Condition, Relay
from torch import Tensor

from experiments.assembly.spec import MetricSpec

__all__ = [
    "LikelihoodBlock",
    "observation_relay",
    "assemble_nelbo",
    "assemble_metric",
]


@dataclass(frozen=True)
class LikelihoodBlock:
    """One observed factor of the ELBO likelihood.

    Attributes:
        node: The distribution defining ``p(obs | parent)``.
        obs: Maps a data batch to the observed value evaluated under ``node``.
        weight: Static multiplier, or a quantity evaluated per call.
        num_samples: Per-block sample override; ``None`` uses the shared default.
    """

    name: str
    node: object
    obs: Callable[[list[Tensor]], Tensor]
    weight: float | Quantity
    num_samples: int | None = None


def observation_relay(
    cond_dims: Mapping[str, int], blocks: tuple[LikelihoodBlock, ...]
) -> Relay:
    """Build the observation relay: a ``Condition`` per latent, then each block node.

    Args:
        cond_dims: Latent dimensions of the leading ``Condition`` nodes.
    """
    relay = Relay()
    for name, dim in cond_dims.items():
        relay.add(name, Condition(dim=dim))
    for block in blocks:
        relay.add(block.name, block.node)
    return relay


def assemble_nelbo(
    kl_term: Quantity | None,
    blocks: tuple[LikelihoodBlock, ...],
    *,
    proposal: object,
    valid_relay: Relay,
    block_mc: Callable[[int | None], object],
) -> Quantity:
    """Assemble ``kl_term - sum_i ll_i * weight_i`` from the likelihood blocks.

    Args:
        kl_term: The weighted KL term, or ``None`` for a latent with no KL.
        proposal: The proposal ``q`` the expectations are taken under.
        valid_relay: The relay built by :func:`observation_relay`.
        block_mc: Maps a block's ``num_samples`` to a Monte-Carlo strategy.
    """
    nelbo = kl_term
    for block in blocks:
        mc = block_mc(block.num_samples)
        ll = RelayQuantity(valid_relay, space="log")
        ll = Evaluation(ll, variables=[block.name], value=block.obs)
        ll = Expectation(proposal, ll, mc)
        static_unit_weight = isinstance(block.weight, float) and block.weight == 1.0
        term = ll if static_unit_weight else ll * block.weight
        nelbo = -term if nelbo is None else nelbo - term
    return nelbo


def assemble_metric(
    metric: MetricSpec,
    *,
    default_strategy: object,
    finalize: Callable[[Quantity], Quantity],
) -> Quantity:
    """Assemble a metric by folding the aggregation steps over the metric relay.

    Args:
        default_strategy: Strategy for any step whose ``strategy`` is ``None``.
        finalize: Turns the aggregated quantity into the reported metric.
    """
    relay = Relay()
    for name, node in metric.nodes.items():
        relay.add(name, node)
    quantity: Quantity = RelayQuantity(relay)
    for step in metric.steps:
        strategy = step.strategy if step.strategy is not None else default_strategy
        quantity = Aggregation(
            quantity,
            variables=list(step.variables),
            bimonoid=step.bimonoid,
            strategy=strategy,
        )
    return finalize(quantity)
