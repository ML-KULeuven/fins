from __future__ import annotations

from typing import Any

import einops as E
from rebayes.families.base import PF
from rebayes.formal import Booleans, SymbolTensor
from torch import Tensor
from torch.nn import Module

from experiments.warcraft.dijkstra import RayDijkstra


def _target_path(data: Any, like: Tensor) -> Tensor:
    """Extract the target path mask from a ``(maps, target)`` batch and broadcast it to ``like``."""
    if isinstance(data, (list, tuple)):
        target = data[1]  # (B, N, 2)
    else:
        target = data
    target = target[..., 0]  # (B, N)

    while target.dim() < like.dim():
        target = target.unsqueeze(0)
    return target.expand_as(like)


class OnShortestPath(PF):
    """Constraint PF: a cell lies on the Dijkstra shortest path through ``cells``.

    Args:
        solver: Maps cell categories to path masks; defaults to ``RayDijkstra``.
    """

    def __init__(
        self,
        *,
        grid_size: int,
        solver: Module | None = None,
    ) -> None:
        super().__init__()
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size!r}")
        self.grid_size = grid_size
        if solver is None:
            solver = RayDijkstra(grid_size=grid_size)
        self.solver = solver

    def forward(self, inputs: dict[str, Any]) -> Tensor:
        """Return per-cell on-path truth values for the flattened ``"cells"`` categories."""
        condition: Tensor = inputs["cells"]

        squeeze_s = condition.dim() == 2

        x = condition.unsqueeze(0) if squeeze_s else condition

        path = self.solver(x)  # (S, B, G, G)
        path = E.rearrange(path, "... g1 g2 -> ... (g1 g2)")  # (S, B, N)

        if squeeze_s:
            path = path.squeeze(0)  # → (B, N)

        return Booleans.symbol(path)


class PathMatch(PF):
    """Constraint PF: the predicted path equals the supervised target path."""

    def __init__(self, *, grid_size: int) -> None:
        super().__init__()
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size!r}")
        self.grid_size = grid_size

    def forward(self, inputs: dict[str, Any]) -> Tensor:
        """Conjoin cell-wise equality of ``"path"`` and the target in ``"data"``."""
        path = inputs["path"]
        if isinstance(path, SymbolTensor):
            path = path.value("nat")

        target = _target_path(inputs["data"], path)

        matches = (path == target).unsqueeze(-2)
        matches = Booleans.symbol(matches, name="k n")
        return matches.forall("n")
