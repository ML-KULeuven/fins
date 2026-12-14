"""Factories that turn typed config blocks into networks and CPFs."""

from __future__ import annotations

from torch.nn import Module

from experiments.warcraft.config import DijkstraPath, MixtureCellsBackbone
from experiments.warcraft.cpf import OnShortestPath
from experiments.warcraft.dijkstra import RayDijkstra
from experiments.warcraft.models import MixtureCells


def build_cell_net(backbone: MixtureCellsBackbone, *, grid_size: int) -> Module:
    """Instantiate the network mapping images to per-cell class logits."""
    return MixtureCells(
        grid_size=grid_size,
        n_components=backbone.n_components,
        hidden_sizes=list(backbone.hidden_sizes),
    )


def build_path_cpf(path: DijkstraPath, *, grid_size: int) -> Module:
    """Instantiate the path CPF mapping predicted cells to the shortest-path mask."""
    solver = RayDijkstra(grid_size=grid_size, num_workers=path.num_workers)
    return OnShortestPath(grid_size=grid_size, solver=solver)
