"""Constraint relaxation for visual Sudoku: one epsilon applied by ``Relay.relax``."""

from __future__ import annotations

import math

import pytest
import torch
from rebayes.families import Condition, Constraint, Relay

from experiments.visudo.config import parse_config
from experiments.visudo.cpf import Solved
from experiments.visudo.models.constraint_cpf import ExactlyOnce

EPS = 1e-6
LOG_EPS = math.log(EPS)
GRID = 4


def num_constraints(grid_size: int) -> int:
    """Row, column, box and cell constraints per digit."""
    return 4 * grid_size**2


def _valid_relay(relaxation: float | None) -> Relay:
    """A ``constraints -> valid`` relay, optionally relaxed."""
    relay = Relay()
    relay.add("constraints", Condition(dim=num_constraints(GRID)))
    relay.add("valid", Constraint(pf=Solved(), dim=1, parents=["constraints"]))
    return relay if relaxation is None else relay.relax(relaxation)


def _latin_square() -> torch.Tensor:
    """A valid 4x4 Sudoku solution, flattened to (1, 16)."""
    cells = [[(2 * r + r // 2 + c) % GRID for c in range(GRID)] for r in range(GRID)]
    return torch.tensor(cells).float().reshape(1, GRID**2)


# ── ExactlyOnce: exact semantics, no epsilon baked in ────────────────────────


def test_exactly_once_accepts_a_valid_grid():
    """Every constraint of a valid Latin square holds."""
    out = ExactlyOnce(GRID)({"cells": _latin_square()})
    assert out.tensor.shape == (1, num_constraints(GRID))
    assert bool((out.tensor == 1).all())


def test_exactly_once_is_hard_without_relaxation():
    """Authored exactly: truth degrees are 0/1, never log epsilon."""
    broken = _latin_square()
    broken[0, 1] = broken[0, 0]

    out = ExactlyOnce(GRID)({"cells": broken}).tensor
    assert set(out.unique().tolist()) <= {0, 1}
    assert int((out == 0).sum()) > 0, "a duplicate digit must violate something"


def test_exactly_once_rejects_non_positive_grid_size():
    with pytest.raises(ValueError, match="grid_size must be positive"):
        ExactlyOnce(0)


# ── Solved: the conjunction, and how relaxation grades it ────────────────────


def test_solved_is_true_only_when_all_constraints_hold():
    n = num_constraints(GRID)
    assert bool(Solved()({"constraints": torch.ones(1, n)}).tensor.item() == 1)

    one_off = torch.ones(1, n)
    one_off[0, 3] = 0.0
    assert bool(Solved()({"constraints": one_off}).tensor.item() == 0)


@pytest.mark.parametrize("k", [0, 1, 7, 64])
def test_relaxed_conjunction_scores_k_log_eps(k):
    """k violated constraints cost exactly k*log(eps)."""
    n = num_constraints(GRID)
    relay = _valid_relay(EPS)

    constraints = torch.ones(1, n)
    constraints[0, :k] = 0.0

    out = relay.log_likelihood({"constraints": constraints, "valid": torch.ones(1, 1)})
    assert out.item() == pytest.approx(k * LOG_EPS, rel=1e-5)


def test_relaxation_keeps_a_fully_violated_puzzle_finite():
    """Relaxation exists so an all-wrong puzzle is finite rather than -inf."""
    n = num_constraints(GRID)
    relay = _valid_relay(EPS)

    out = relay.log_likelihood(
        {"constraints": torch.zeros(1, n), "valid": torch.ones(1, 1)}
    )
    assert torch.isfinite(out).all()
    assert out.item() == pytest.approx(n * LOG_EPS, rel=1e-5)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -1e-3])
def test_relay_rejects_out_of_range_relaxation(bad):
    with pytest.raises(ValueError, match="relaxation must lie in"):
        _valid_relay(bad)


# ── Config surface ───────────────────────────────────────────────────────────


def test_relaxation_is_configurable_and_bounded():
    assert parse_config({"latent": "cells"}).relaxation == 1e-12
    assert parse_config({"latent": "cells", "relaxation": 1e-4}).relaxation == 1e-4

    from experiments.config import ConfigError

    for bad in (0.0, 1.0, 2.0):
        with pytest.raises(ConfigError):
            parse_config({"latent": "cells", "relaxation": bad})


# ── The model's relay under the paper config's relaxation ────────────────────


def _paper_relay(config: str) -> tuple[Relay, float]:
    """``cells -> constraints -> valid`` built as the model does, relaxed by ``config``."""
    from pathlib import Path

    from experiments.utils import load_yaml
    from experiments.visudo.assembly.likelihoods import build_likelihoods

    path = Path(__file__).resolve().parents[3] / "experiments/visudo/configs" / config
    cfg = parse_config(load_yaml(str(path)))
    grid = cfg.grid_size

    (valid,) = build_likelihoods()
    constraints = Constraint(
        pf=ExactlyOnce(grid), dim=num_constraints(grid), parents=["cells"]
    )

    relay = Relay()
    relay.add("cells", Condition(dim=grid**2))
    relay.add("constraints", constraints)
    relay.add("valid", valid.node)
    return relay.relax(cfg.relaxation), cfg.relaxation


def _valid_and_broken() -> torch.Tensor:
    """A valid 4x4 solution and a copy with one duplicated digit, shape (2, 16)."""
    broken = _latin_square()
    broken[0, 1] = broken[0, 0]
    return torch.cat([_latin_square(), broken])


def test_validity_term_is_zero_for_a_valid_solution_and_negative_otherwise():
    """Constraints are computed from the cells; only the valid grid scores log 1."""
    relay, _ = _paper_relay("visudo-4.yaml")

    out = relay.log_likelihood(
        {"cells": _valid_and_broken(), "valid": torch.ones(2, 1)},
        variables=["valid"],
    )
    assert out[..., 0].item() == 0.0
    assert out[..., 1].item() < 0.0


def test_relaxed_constraints_read_log_truth_as_log_probability():
    """Held constraints score log 1 and each violated one log eps, never a logit."""
    relay, relaxation = _paper_relay("visudo-4.yaml")
    cells = _valid_and_broken()

    exact = ExactlyOnce(GRID)({"cells": cells}).tensor
    violated = (exact == 0).sum(dim=-1)
    assert violated[0] == 0 and violated[1] > 0

    out = relay.log_likelihood(
        {"cells": cells, "constraints": torch.ones(2, num_constraints(GRID))},
        variables=["constraints"],
    )
    expected = violated.float() * math.log(relaxation)
    assert out[..., 0].item() == 0.0
    assert out[..., 1].item() == pytest.approx(expected[1].item(), rel=1e-5)
