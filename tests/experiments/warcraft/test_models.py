from __future__ import annotations

import pytest
import torch
from experiments.warcraft.models import FactorisingModel


@pytest.fixture
def grid_size():
    return 12


@pytest.fixture
def factorising_model(grid_size):
    return FactorisingModel(grid_size=grid_size)


def test_factorising_model_happy_path(factorising_model, grid_size):
    """Happy-path test: check output shape and finiteness."""
    batch_size = 2
    x = torch.randn(batch_size, grid_size, grid_size, 8, 8, 3)
    out = factorising_model(x)

    assert out.shape == (batch_size, grid_size**2, 5)
    assert torch.all(torch.isfinite(out))


def test_factorising_model_batch_tuple(factorising_model, grid_size):
    """Test that it handles rebayes-style batch tuples."""
    batch_size = 1
    x = torch.randn(batch_size, grid_size, grid_size, 8, 8, 3)
    out = factorising_model((x, None))

    assert out.shape == (batch_size, grid_size**2, 5)


def test_factorising_model_non_finite_input_raises(factorising_model, grid_size):
    """Error-path test: non-finite input should raise ValueError."""
    x = torch.randn(1, grid_size, grid_size, 8, 8, 3)
    x[0, 0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite values"):
        factorising_model(x)


def test_factorising_model_invalid_grid_size_raises():
    """Error-path test: non-positive grid_size should raise ValueError."""
    with pytest.raises(ValueError, match="must be positive"):
        FactorisingModel(grid_size=0)


def test_factorising_model_flatten_happy_path(grid_size):
    """Happy-path test for the flattened (rebayes Categorical) output layout."""
    model = FactorisingModel(grid_size=grid_size, flatten=True)
    batch_size = 2
    x = torch.randn(batch_size, grid_size, grid_size, 8, 8, 3)
    out = model(x)

    assert out.shape == (batch_size, grid_size**2 * 5)
    assert torch.all(torch.isfinite(out))
