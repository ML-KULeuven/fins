"""Constraint PF for the visual-Sudoku likelihood."""

from __future__ import annotations

from typing import Any

from rebayes.families.base import PF
from rebayes.formal import Booleans, SymbolTensor
from torch import Tensor

__all__ = ["Solved"]


class Solved(PF):
    """Constraint PF: the puzzle is solved iff every constraint holds."""

    def forward(self, inputs: dict[str, Any]) -> Tensor:
        """Conjoin the per-constraint truth degrees under ``"constraints"``."""
        constraints = inputs["constraints"]
        space = "nat"
        if isinstance(constraints, SymbolTensor):
            space = constraints.space
            constraints = constraints.tensor

        constraints = constraints.unsqueeze(-2)
        constraints = Booleans.symbol(constraints, space=space, name="k n")
        return constraints.forall("n")

