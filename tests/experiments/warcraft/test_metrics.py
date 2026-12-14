"""The canonical ``same_cost`` metric and the ESS diagnostic on hand-built batches."""

from __future__ import annotations

import torch
from rebayes.families import Categorical, Relay
from torch import nn

from experiments.assembly import MetricSpec, assemble_metric, build_mc_from_inference
from experiments.warcraft.assembly.latents import build_latent
from experiments.warcraft.config import parse_config
from experiments.warcraft.utils import get_cost_metric

GRID = 4
NUM_CELLS = GRID**2
NUM_CLASSES = 5


class FixedCells(nn.Module):
    """Emit logits that put all mass on the cell classes given as ``batch[0]``."""

    def forward(self, batch: list[torch.Tensor]) -> torch.Tensor:
        classes = batch[0].long()
        one_hot = nn.functional.one_hot(classes, NUM_CLASSES).float()
        logits = (one_hot - 1.0) * 1e4
        return logits.flatten(-2)


def _build(num_samples: int = 2):
    """Return the config, the latent build, fixed cells, and a proposal over them."""
    cfg = parse_config(
        {
            "latent": "cells",
            "grid_size": GRID,
            "num_samples": num_samples,
            "gradient_estimator": "rloo",
            "num_workers": 2,
            "device": "cpu",
        }
    )
    build = build_latent(cfg.latent, grid_size=GRID)

    cells = Categorical(dim=NUM_CELLS, num_categories=NUM_CLASSES, pf=FixedCells())
    proposal = Relay()
    proposal.add("cells", cells)
    proposal.add("path", build.metrics.nodes["path"])
    return cfg, build, cells, proposal


def _batch() -> list[torch.Tensor]:
    """Two uniform-terrain maps: the first target is a shortest path, the second is not.

    On uniform terrain every shortest corner-to-corner path is the 4-cell diagonal,
    so with unit target weights only the first target has the predicted cost.
    """
    classes = torch.zeros(2, NUM_CELLS)

    diagonal = torch.zeros(NUM_CELLS)
    diagonal[:: GRID + 1] = 1.0
    detour = diagonal.clone()
    detour[1] = 1.0

    target_path = torch.stack([diagonal, detour])
    target = torch.stack([target_path, torch.ones_like(target_path)], dim=-1)
    return [classes, target]


def test_same_cost_is_exact_on_a_hand_built_batch():
    cfg, build, cells, proposal = _build()
    nodes = {**build.metrics.nodes, "cells": cells}
    spec = MetricSpec(nodes=nodes, steps=build.metrics.steps)
    mc = build_mc_from_inference(cfg.inference, proposal)

    metric = assemble_metric(spec, default_strategy=mc, finalize=get_cost_metric)
    same = metric(_batch(), space="nat")

    assert torch.equal(same.flatten(), torch.tensor([1.0, 0.0]))


def test_effective_sample_size_is_full_on_a_matching_path_and_zero_otherwise():
    """With deterministic cells every SNIS weight is equal (match) or zero (mismatch)."""
    from dataclasses import replace

    from rebayes.core.quantities import EffectiveSampleSize
    from rebayes.core.strategies import SNIS

    from experiments.warcraft.assembly import build_model
    from experiments.warcraft.consistency import _build_snis_targets

    num_samples = 8
    cfg, build, cells, proposal = _build(num_samples)
    model = build_model(cfg)
    model = replace(
        model,
        q=proposal,
        nodes={"cells": cells, "path": build.metrics.nodes["path"]},
        priors={"cells": cells},
    )

    for target in _build_snis_targets(model):
        snis = SNIS(num_samples=num_samples, proposal=proposal, target=target)
        ess = EffectiveSampleSize(snis)(_batch(), space="nat")

        assert torch.allclose(ess.flatten(), torch.tensor([float(num_samples), 0.0]))
