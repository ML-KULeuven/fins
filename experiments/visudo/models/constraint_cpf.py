"""The Sudoku constraint groups (row, column, box, cell) and the constraint PF."""

from __future__ import annotations

import einops as E
import numpy as np
import torch
from rebayes.families.base import PF
from rebayes.formal import Booleans
from torch import Tensor

__all__ = [
    "CONSTRAINT_TYPES",
    "ExactlyOnce",
    "all_constraint_groups",
    "constraint_groups",
]

# fixes the layout of the `constraints` variable (interleaved by `all_constraint_groups`)
CONSTRAINT_TYPES = ("row", "column", "box", "cell")


def _concat(values: list) -> Tensor:
    """Flatten nested lists of tensors and concatenate them along the last axis."""
    flat = []
    for value in values:
        if isinstance(value, list):
            value = _concat(value)
        flat.append(value)

    return torch.cat(flat, dim=-1)


def constraint_groups(x: Tensor, grid_size: int, ctype: str) -> Tensor:
    """Reshape per-cell values ``(..., rows, columns, digits)`` into one family's members.

    Args:
        ctype: One of :data:`CONSTRAINT_TYPES`.

    Raises:
        NotImplementedError: If ``ctype`` is not one of :data:`CONSTRAINT_TYPES`.
    """
    if ctype == "row":
        return E.rearrange(x, "... r c p -> ... (r p) c")
    elif ctype == "column":
        return E.rearrange(x, "... r c p -> ... (c p) r")
    elif ctype == "box":
        box_dim = int(np.sqrt(grid_size))
        return E.rearrange(
            x,
            "... (r box_r) (c box_c) p -> ... (r c p) (box_r box_c)",
            r=box_dim,
            c=box_dim,
        )
    elif ctype == "cell":
        return E.rearrange(x, "... r c p -> ... (r c) p")
    else:
        raise NotImplementedError(f"unknown constraint type: {ctype!r}")


def all_constraint_groups(x: Tensor, grid_size: int) -> Tensor:
    """Interleave all constraint families as ``row0, column0, box0, cell0, row1, ...``."""
    groups = [constraint_groups(x, grid_size, t) for t in CONSTRAINT_TYPES]
    groups = torch.stack(groups, dim=0)
    return E.rearrange(groups, "i ... index members -> ... (index i) members")


class ExactlyOnce(PF):
    """Constraint PF: truth of "every Sudoku group contains each digit exactly once"."""

    def __init__(self, grid_size: int) -> None:
        super().__init__()
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size!r}")
        self.grid_size = grid_size

    def _cells(self, inputs: dict) -> Tensor:
        """Concatenate the parent cell values in node order."""
        values = [value for name, value in inputs.items() if name != "data"]
        if not values:
            raise ValueError("ExactlyOnce expected at least one cells parent.")
        return _concat(values)

    def _one_hot(self, x: Tensor) -> Tensor:
        """Decode categorical (or bit-encoded) cells to a one-hot digit grid."""
        if x.shape[-1] == self.grid_size**2 * self.grid_size:
            bits = x.reshape(*x.shape[:-1], self.grid_size**2, self.grid_size)
            powers = 2 ** torch.arange(
                self.grid_size - 1, -1, -1, device=x.device, dtype=x.dtype
            )
            x = torch.sum(bits * powers, dim=-1)

        x = torch.clamp(x.long(), 0, self.grid_size - 1)
        x = torch.nn.functional.one_hot(x, num_classes=self.grid_size)
        return E.rearrange(
            x, "... (r c) p -> ... r c p", r=self.grid_size, c=self.grid_size
        )

    def forward(self, inputs: dict) -> Tensor:
        """Return the truth value of each constraint, shape ``(..., 4 * grid_size**2)``."""
        cells = self._cells(inputs)
        grid = self._one_hot(cells)

        counts = all_constraint_groups(grid, self.grid_size)
        counts = torch.sum(counts, dim=-1)

        ones = torch.ones_like(counts)
        return Booleans.symbol(counts == ones)
