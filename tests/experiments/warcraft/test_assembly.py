"""Tests for compositional model assembly (build_model)."""

from __future__ import annotations

import pytest

from experiments.warcraft.assembly import build_model
from experiments.warcraft.assembly.latents import build_latent
from experiments.warcraft.assembly.likelihoods import build_likelihoods
from experiments.warcraft.config import parse_config


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    """Build on CPU so the Dijkstra solver never needs a GPU."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_build_model_yields_proposal_nelbo_and_metric():
    raw = {"latent": "cells", "num_samples": 2, "gradient_estimator": "rloo", "grid_size": 4}
    model = build_model(parse_config(raw))
    assert model.q is not None
    assert model.nelbo is not None
    assert "same_cost" in model.metrics


def test_only_validity_block():
    blocks = build_likelihoods(grid_size=4)
    assert [b.name for b in blocks] == ["valid"]


def test_latent_metric_steps():
    build = build_latent(parse_config({"latent": "cells"}).latent, grid_size=4)
    assert build.metrics.steps[0].variables == ("cells",)
    assert build.metrics.steps[-1].variables == ("path",)
