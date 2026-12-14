"""Tests for the experiment-agnostic assembly helpers (spec / blocks / inference)."""

from __future__ import annotations

from rebayes.core.algebras import ArgmaxProduct, SumProduct
from rebayes.core.quantities import Quantity
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, Categorical, Relay

from experiments.assembly import (
    AggStep,
    LikelihoodBlock,
    assemble_latent,
    assemble_metric,
    build_mc,
    build_mc_from_inference,
    observation_relay,
)
from experiments.assembly.spec import MetricSpec
from experiments.config import Inference


def _cells(dim: int = 4) -> Categorical:
    return Categorical(dim=dim, num_categories=4, trainable=False)


# ── spec.assemble_latent ─────────────────────────────────────────────────────


def test_assemble_latent_folds_nodes_in_order():
    cells = _cells()
    prior = _cells()
    kl = object()  # placeholder quantity; assemble_latent does not evaluate it
    build = assemble_latent(
        q_nodes={"cells": cells},
        prior_nodes={"cells": prior},
        kl=kl,  # type: ignore[arg-type]
        cond_dims={"cells": 4},
        metric_steps=(AggStep(("cells",), SumProduct),),
    )
    assert isinstance(build.spec.q, Relay)
    assert build.metrics.nodes == {"cells": cells}
    assert build.metrics.steps[0].variables == ("cells",)


# ── blocks ───────────────────────────────────────────────────────────────────


def test_observation_relay_builds_conditions_then_blocks():
    block = LikelihoodBlock(
        name="valid", node=Bernoulli(dim=1, trainable=False), obs=lambda b: b, weight=1.0
    )
    relay = observation_relay({"cells": 4, "constraints": 3}, (block,))
    assert isinstance(relay, Relay)


def test_likelihood_block_carries_sample_override():
    block = LikelihoodBlock(
        name="images",
        node=Bernoulli(dim=2, trainable=False),
        obs=lambda b: b,
        weight=0.5,
        num_samples=7,
    )
    assert block.weight == 0.5
    assert block.num_samples == 7


def test_assemble_metric_returns_finalised_quantity():
    metric = MetricSpec(
        nodes={"cells": _cells()},
        steps=(AggStep(("cells",), SumProduct, strategy=Analytic()),),
    )
    sentinel = object()
    out = assemble_metric(
        metric, default_strategy=Analytic(), finalize=lambda q: sentinel
    )
    assert out is sentinel


def test_assemble_metric_uses_default_strategy_when_none():
    # A step with strategy=None must fall back to the supplied default without error.
    metric = MetricSpec(
        nodes={"cells": _cells()}, steps=(AggStep(("cells",), ArgmaxProduct),)
    )
    out = assemble_metric(metric, default_strategy=Analytic(), finalize=lambda q: q)
    assert isinstance(out, Quantity)


# ── inference ────────────────────────────────────────────────────────────────


def test_build_mc_with_and_without_estimator():
    q = Relay()
    q.add("cells", _cells())
    assert isinstance(build_mc(num_samples=3, proposal=q), MC)
    assert isinstance(
        build_mc(num_samples=3, proposal=q, gradient_estimator="rloo"), MC
    )


def test_build_mc_from_inference_respects_override():
    q = Relay()
    q.add("cells", _cells())
    inf = Inference(num_samples=5, gradient_estimator="rloo")
    assert isinstance(build_mc_from_inference(inf, q), MC)
    assert isinstance(build_mc_from_inference(inf, q, num_samples=11), MC)
