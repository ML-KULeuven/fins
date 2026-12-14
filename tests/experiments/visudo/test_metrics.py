"""The canonical visual-Sudoku ``accuracy`` metric on a hand-built batch."""

from __future__ import annotations

import torch
from rebayes.families import Categorical, Relay
from torch import nn

from experiments.assembly import MetricSpec, assemble_metric, build_mc_from_inference
from experiments.visudo.assembly.latents import build_latent
from experiments.visudo.config import parse_config
from experiments.visudo.utils import get_accuracy_metric

GRID = 4


class FixedCells(nn.Module):
    """Emit logits that put all mass on the digits given as ``batch[0]``."""

    def forward(self, batch: list[torch.Tensor]) -> torch.Tensor:
        digits = batch[0].long()
        one_hot = nn.functional.one_hot(digits, GRID).float()
        logits = (one_hot - 1.0) * 1e4
        return logits.flatten(-2)


def _batch() -> list[torch.Tensor]:
    """A valid grid labelled valid, a broken grid labelled valid, and one labelled invalid."""
    valid = [[(2 * r + r // 2 + c) % GRID for c in range(GRID)] for r in range(GRID)]
    valid = torch.tensor(valid).reshape(GRID**2)

    broken = valid.clone()
    broken[1] = broken[0]

    digits = torch.stack([valid, broken, broken])
    labels = torch.tensor([1.0, 1.0, 0.0])
    return [digits, labels]


def test_accuracy_is_exact_on_a_hand_built_batch():
    cfg = parse_config({"latent": "cells", "grid_size": GRID, "num_samples": 2})
    build = build_latent(cfg.latent, grid_size=GRID, inference=cfg.inference)

    cells = Categorical(dim=GRID**2, num_categories=GRID, pf=FixedCells())
    proposal = Relay()
    proposal.add("cells", cells)
    proposal.add("constraints", build.metrics.nodes["constraints"])
    mc = build_mc_from_inference(cfg.inference, proposal)

    nodes = {**build.metrics.nodes, "cells": cells}
    spec = MetricSpec(nodes=nodes, steps=build.metrics.steps)
    metric = assemble_metric(spec, default_strategy=mc, finalize=get_accuracy_metric)
    correct = metric(_batch(), space="nat")

    assert torch.equal(correct.flatten(), torch.tensor([1.0, 0.0, 1.0]))
