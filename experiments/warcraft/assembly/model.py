"""Assemble a Warcraft model from a typed config."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from rebayes.core.quantities import Quantity
from rebayes.families import Relay

from experiments.assembly import (
    assemble_metric,
    assemble_nelbo,
    build_mc_from_inference,
    observation_relay,
)
from experiments.warcraft.assembly.latents import build_latent
from experiments.warcraft.assembly.likelihoods import build_likelihoods
from experiments.warcraft.config import ExperimentConfig
from experiments.warcraft.utils import get_cost_metric


@dataclass(frozen=True)
class Model:
    """An assembled model ready for a ``Conduit``; ``metrics`` always includes ``same_cost``."""

    q: Relay
    nelbo: Quantity
    metrics: Mapping[str, Quantity]
    grid_size: int
    nodes: Mapping[str, object]
    priors: Mapping[str, object]


def build_model(cfg: ExperimentConfig) -> Model:
    """Assemble the proposal, negative ELBO and metrics for a validated config."""
    build = build_latent(cfg.latent, grid_size=cfg.grid_size)
    spec = build.spec
    blocks = build_likelihoods(grid_size=cfg.grid_size)

    valid_relay = observation_relay(spec.cond_dims, blocks)
    mc = build_mc_from_inference(cfg.inference, spec.q)

    # the ELBO scores a violated constraint log ε instead of -inf; metrics stay exact
    likelihood_relay = valid_relay.relax(cfg.relaxation)

    kl_weight = cfg.inference.kl_weight
    kl_term = spec.kl if kl_weight == 1.0 else spec.kl * kl_weight
    nelbo = assemble_nelbo(
        kl_term,
        blocks,
        proposal=spec.q,
        valid_relay=likelihood_relay,
        block_mc=lambda n: build_mc_from_inference(
            cfg.inference, spec.q, num_samples=n
        ),
    )
    metric = assemble_metric(
        build.metrics, default_strategy=mc, finalize=get_cost_metric
    )

    return Model(
        q=spec.q,
        nelbo=nelbo,
        metrics={"same_cost": metric},
        grid_size=cfg.grid_size,
        nodes=spec.nodes,
        priors=spec.prior_nodes,
    )
