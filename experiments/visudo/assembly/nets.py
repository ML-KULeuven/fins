"""Factories that turn typed config blocks into the neural networks they describe."""

from __future__ import annotations

from torch.nn import Module

from experiments.visudo.config import GNNBackbone
from experiments.visudo.models import GridGNN


def build_cell_net(backbone: GNNBackbone, *, grid_size: int) -> Module:
    """Instantiate the network mapping images to flat per-cell digit logits."""
    return GridGNN(
        grid_size,
        num_layers=backbone.num_layers,
        layer_type=backbone.layer_type.value,
        heads=backbone.heads,
        dropout_p=backbone.dropout_p,
    )
