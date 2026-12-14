"""Observation functions mapping a data batch to a likelihood node's observed value."""

from __future__ import annotations

import torch
from torch import Tensor


def obs_valid(batch: list[Tensor]) -> Tensor:
    """Return the observed ``valid`` value: an all-ones tensor of shape ``(B, 1)``."""
    b = batch[1].shape[0]
    return torch.ones((b, 1), device=batch[1].device)

