"""Likelihood blocks of the visual-Sudoku ELBO: the puzzle-validity term."""

from __future__ import annotations

from rebayes.families import Constraint

from experiments.assembly import LikelihoodBlock
from experiments.visudo.assembly.names import CONSTRAINTS, VALID
from experiments.visudo.assembly.observations import obs_valid
from experiments.visudo.cpf import Solved


def build_likelihoods() -> tuple[LikelihoodBlock, ...]:
    """Build the ELBO likelihood blocks: the puzzle-validity term."""
    node = Constraint(pf=Solved(), dim=1, parents=[CONSTRAINTS])
    valid = LikelihoodBlock(name=VALID, node=node, obs=obs_valid, weight=1.0)
    return (valid,)
