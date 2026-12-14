"""Monte-Carlo inference-strategy construction shared by all experiments."""

from __future__ import annotations

from rebayes.core.strategies import MC

from experiments.config import Inference

__all__ = ["build_mc", "build_mc_from_inference"]


def build_mc(
    *, num_samples: int, proposal: object, gradient_estimator: str | None = None
) -> MC:
    """Build a Monte-Carlo strategy for ``proposal``.

    Args:
        gradient_estimator: Gradient-estimator name; ``None`` uses the rebayes default.
    """
    if gradient_estimator is not None:
        return MC(
            num_samples=num_samples,
            proposal=proposal,
            gradient_estimator=gradient_estimator,
        )
    return MC(num_samples=num_samples, proposal=proposal)


def build_mc_from_inference(
    inference: Inference, proposal: object, *, num_samples: int | None = None
) -> MC:
    """Build a Monte-Carlo strategy from :class:`~experiments.config.Inference`.

    Args:
        num_samples: Overrides ``inference.num_samples``.
    """
    n = inference.num_samples if num_samples is None else num_samples
    return build_mc(
        num_samples=n,
        proposal=proposal,
        gradient_estimator=inference.gradient_estimator,
    )
