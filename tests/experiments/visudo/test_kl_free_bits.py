"""Free bits act as a floor on the KL: ``clamp_min(KL, free_bits)`` in nat-space."""

from __future__ import annotations

import pytest
import torch
from rebayes.core.quantities import KL
from rebayes.core.strategies import Analytic
from rebayes.families import Categorical


def _kl(free_bits: float, space: str = "nat") -> float:
    torch.manual_seed(42)
    pf_q = torch.tensor([[0.7, 0.1, 0.1, 0.1]] * 4)
    cells_q = Categorical(dim=4, num_categories=4, pf=pf_q)
    cells_prior = Categorical(dim=4, num_categories=4, trainable=False)
    return KL(cells_q, cells_prior, Analytic(), free_bits=free_bits)(space=space).item()


def test_free_bits_zero_passes_kl_through():
    """free_bits=0 disables the floor: the (positive) KL passes through unchanged."""
    assert _kl(free_bits=0.0) > 0.0


def test_free_bits_below_kl_is_inactive():
    """A floor below the actual KL leaves the divergence unchanged."""
    base = _kl(free_bits=0.0)
    assert _kl(free_bits=base * 0.5) == pytest.approx(base, rel=1e-5)


def test_free_bits_above_kl_floors_upward():
    """A floor above the actual KL clamps the divergence *up* to the floor."""
    base = _kl(free_bits=0.0)
    floor = base + 1.0
    assert _kl(free_bits=floor) == pytest.approx(floor, rel=1e-5)
