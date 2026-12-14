from __future__ import annotations

import math

import pytest
import torch
from experiments.warcraft.cpf import OnShortestPath, PathMatch
from experiments.warcraft.dijkstra import RayDijkstra
from rebayes.families import Condition, Constraint, Relay

EPS = 1e-6
LOG_EPS = math.log(EPS)


@pytest.fixture
def grid_size() -> int:
    return 12


@pytest.fixture
def path_cpf(grid_size: int) -> OnShortestPath:
    solver = RayDijkstra(grid_size=grid_size, num_workers=2)
    return OnShortestPath(grid_size=grid_size, solver=solver)


def _target(target_path: torch.Tensor) -> list:
    """Wrap a (B, N) target mask into the loader's (maps, target) batch tuple."""
    ones = torch.ones_like(target_path)
    return [None, torch.stack([target_path, ones], dim=-1)]


def _relaxed_valid(pf, *, dim: int = 1) -> Relay:
    """A one-node relaxed relay scoring ``valid=1`` under ``pf``."""
    relay = Relay()
    relay.add("path", Condition(dim=dim))
    relay.add("valid", Constraint(pf=pf, dim=1, parents=["path"]))
    return relay.relax(EPS)


# ---------------------------------------------------------------------------
# OnShortestPath  tests
# ---------------------------------------------------------------------------


def test_on_shortest_path_output_shape(path_cpf, grid_size):
    """Happy-path: output has shape (B, G2) for (B, G2) input."""
    b = 2
    x = torch.zeros(b, grid_size ** 2)
    out = path_cpf({"cells": x})
    assert out.tensor.shape == (b, grid_size ** 2), f"Wrong shape: {out.tensor.shape}"


def test_on_shortest_path_output_finite(path_cpf, grid_size):
    """All output truth degrees must be finite."""
    x = torch.randint(0, 5, (3, grid_size ** 2)).float()
    out = path_cpf({"cells": x})
    assert torch.all(torch.isfinite(out.tensor)), "Output contains non-finite values"


def test_on_shortest_path_is_exact_boolean(path_cpf, grid_size):
    """Authored exactly: truth degrees are hard 0/1, with no epsilon baked in."""
    x = torch.zeros(1, grid_size ** 2)  # all category 0
    out = path_cpf({"cells": x}).tensor
    on = torch.isclose(out, torch.ones_like(out), atol=1e-6)
    off = torch.isclose(out, torch.zeros_like(out), atol=1e-6)
    assert torch.all(on | off), f"Expected hard 0/1 truth values, got {out.unique()}"


def test_on_shortest_path_samples_batched(path_cpf, grid_size):
    """Handles (S, B, G2) input correctly."""
    s, b = 4, 3
    x = torch.zeros(s, b, grid_size ** 2)
    out = path_cpf({"cells": x})
    assert out.tensor.shape == (s, b, grid_size ** 2)


def test_on_shortest_path_invalid_grid_size():
    """Non-positive grid_size should raise ValueError."""
    with pytest.raises(ValueError, match="grid_size must be positive"):
        OnShortestPath(grid_size=0)


def test_on_shortest_path_defaults_to_ray_dijkstra():
    """Without an explicit solver, the path CPF solves with RayDijkstra on its grid."""
    from experiments.warcraft.dijkstra import RayDijkstra

    pf = OnShortestPath(grid_size=4)
    assert isinstance(pf.solver, RayDijkstra)
    assert pf.solver.grid_size == 4


# ---------------------------------------------------------------------------
# PathMatch  tests
# ---------------------------------------------------------------------------


@pytest.fixture
def match_cpf(grid_size: int) -> PathMatch:
    return PathMatch(grid_size=grid_size)


def test_path_match_perfect_match(match_cpf, grid_size):
    """When predicted path equals target path, the conjunction is true."""
    b, n = 2, grid_size ** 2
    path = torch.ones(b, n)

    out = match_cpf({"path": path, "data": _target(torch.ones(b, n))})
    assert out.tensor.shape == (b, 1), f"Wrong shape: {out.tensor.shape}"
    assert torch.allclose(out.tensor.float(), torch.ones(b, 1), atol=1e-5)


def test_path_match_full_mismatch(match_cpf, grid_size):
    """When every cell is wrong, the exact conjunction is false."""
    b, n = 1, grid_size ** 2
    path = torch.ones(b, n)

    out = match_cpf({"path": path, "data": _target(torch.zeros(b, n))})
    assert torch.allclose(out.tensor.float(), torch.zeros(b, 1), atol=1e-5)


def test_path_match_batched_samples(match_cpf, grid_size):
    """Handles a leading sample dimension (S, B, N)."""
    s, b, n = 3, 2, grid_size ** 2
    path = torch.ones(s, b, n)

    out = match_cpf({"path": path, "data": _target(torch.ones(b, n))})
    assert out.tensor.shape == (s, b, 1), f"Wrong shape: {out.tensor.shape}"
    assert torch.allclose(out.tensor.float(), torch.ones(s, b, 1), atol=1e-5)


def test_path_match_invalid_grid_size():
    """Non-positive grid_size should raise ValueError."""
    with pytest.raises(ValueError, match="grid_size must be positive"):
        PathMatch(grid_size=0)


# ---------------------------------------------------------------------------
# Relaxation: a k-cell mismatch must score exactly k * log(eps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [0, 1, 5, 17])
def test_path_match_relaxed_scores_k_log_eps(k, grid_size):
    """A k-cell mismatch scores exactly k * log(eps)."""
    n = grid_size ** 2
    relay = _relaxed_valid(PathMatch(grid_size=grid_size), dim=n)

    path = torch.ones(1, n)
    target_path = torch.ones(1, n)
    target_path[0, :k] = 0.0

    out = relay.log_likelihood(
        {"path": path, "valid": torch.ones(1, 1)}, data=_target(target_path)
    )
    assert out.item() == pytest.approx(k * LOG_EPS, rel=1e-5)


def test_path_match_relaxed_is_finite_on_total_mismatch(grid_size):
    """Relaxation exists so a fully-wrong path is finite, not -inf."""
    n = grid_size ** 2
    relay = _relaxed_valid(PathMatch(grid_size=grid_size), dim=n)

    out = relay.log_likelihood(
        {"path": torch.ones(1, n), "valid": torch.ones(1, 1)},
        data=_target(torch.zeros(1, n)),
    )
    assert torch.isfinite(out).all()
    assert out.item() == pytest.approx(n * LOG_EPS, rel=1e-5)


# ---------------------------------------------------------------------------
# The ELBO's path-validity term under the paper configs' relaxation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", ["warcraft-12.yaml", "warcraft-30.yaml"])
def test_validity_term_is_zero_for_true_path_and_log_eps_for_wrong_path(config):
    """Relaxed as in the model: log 1 for the true path, at most log eps otherwise."""
    from pathlib import Path

    from experiments.utils import load_yaml
    from experiments.warcraft.assembly.likelihoods import build_likelihoods
    from experiments.warcraft.config import parse_config

    path = Path(__file__).resolve().parents[3] / "experiments/warcraft/configs" / config
    cfg = parse_config(load_yaml(str(path)))
    n = cfg.grid_size**2

    (valid,) = build_likelihoods(grid_size=cfg.grid_size)
    relay = Relay()
    relay.add("path", Condition(dim=n))
    relay.add("valid", valid.node)
    relay = relay.relax(cfg.relaxation)

    target_path = torch.zeros(2, n)
    target_path[:, :: cfg.grid_size + 1] = 1.0

    predicted = target_path.clone()
    predicted[1, 1] = 1.0

    out = relay.log_likelihood(
        {"path": predicted, "valid": torch.ones(2, 1)},
        variables=["valid"],
        data=_target(target_path),
    )
    assert out.shape[-1] == 2
    assert out[..., 0].item() == 0.0
    assert out[..., 1].item() <= math.log(cfg.relaxation) * (1 - 1e-5)
