"""Observation functions mapping a ``[images, labels]`` batch to a likelihood node's value."""

from __future__ import annotations

from torch import Tensor


def obs_valid(batch: list[Tensor]) -> Tensor:
    """Return the puzzle validity label as the observed ``valid`` value, shape ``(B, 1)``."""
    return batch[1].unsqueeze(-1)

