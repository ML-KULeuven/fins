"""Likelihood blocks of the Warcraft ELBO: the path-validity term."""

from __future__ import annotations

from rebayes.families import Constraint

from experiments.assembly import LikelihoodBlock
from experiments.warcraft.assembly.names import PATH, VALID
from experiments.warcraft.assembly.observations import obs_valid
from experiments.warcraft.cpf import PathMatch


def build_likelihoods(*, grid_size: int) -> tuple[LikelihoodBlock, ...]:
    """Build the ELBO likelihood blocks: the path-match term."""
    node = Constraint(pf=PathMatch(grid_size=grid_size), dim=1, parents=[PATH])
    valid = LikelihoodBlock(name=VALID, node=node, obs=obs_valid, weight=1.0)
    return (valid,)
