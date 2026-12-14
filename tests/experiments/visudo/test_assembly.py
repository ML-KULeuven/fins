"""Tests for visual-Sudoku model assembly."""

from __future__ import annotations

from experiments.visudo.assembly import build_model
from experiments.visudo.assembly.likelihoods import build_likelihoods
from experiments.visudo.config import parse_config


# ── Latent structure ──────────────────────────────────────────────────


def test_cells_latent_builds_accuracy_metric():
    """The canonical ``accuracy`` metric is present (and the only metric)."""
    model = build_model(parse_config({"latent": "cells"}))
    assert list(model.metrics) == ["accuracy"]


def test_cells_latent_has_cells_and_constraints_nodes():
    model = build_model(parse_config({"latent": "cells"}))
    assert set(model.nodes) == {"cells", "constraints"}
    assert set(model.priors) == {"cells"}


# ── Parametrisations ──────────────────────────────────────────────────


def test_constraints_node_is_a_deterministic_constraint():
    """``constraints`` is derived deterministically from the cells.

    An unrelaxed ``Constraint`` emits truth degrees directly as probabilities;
    ε only appears once a relay relaxes the node.
    """
    model = build_model(parse_config({"latent": "cells"}))
    node = model.nodes["constraints"]
    assert node.deterministic
    assert node.parametrisation == "prob"


def test_valid_likelihood_is_a_deterministic_constraint():
    """``valid`` is an exact Constraint; epsilon arrives later via Relay.relax."""
    (valid,) = build_likelihoods()
    assert valid.name == "valid"
    assert valid.node.deterministic
    assert valid.node.parametrisation == "prob"
