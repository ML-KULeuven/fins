"""Latent block of the visual-Sudoku model: cells and their constraints."""

from __future__ import annotations

from rebayes.core.algebras import ArgmaxProduct, SumProduct
from rebayes.core.quantities import KL
from rebayes.core.strategies import Analytic
from rebayes.families import Categorical, Constraint

from experiments.assembly import (
    AggStep,
    LatentBuild,
    LatentSpec,
    MetricSpec,
    assemble_latent,
)
from experiments.config import Inference
from experiments.visudo.assembly.names import CELLS, CONSTRAINTS, VALIDITY
from experiments.visudo.assembly.nets import build_cell_net
from experiments.visudo.config import CellsLatent
from experiments.visudo.cpf import Solved
from experiments.visudo.models import ExactlyOnce

__all__ = [
    "AggStep",
    "LatentBuild",
    "LatentSpec",
    "MetricSpec",
    "build_latent",
]


def build_latent(
    latent: CellsLatent, *, grid_size: int, inference: Inference
) -> LatentBuild:
    """Build the proposal, prior/KL and metric spec for the cells latent."""
    num_cells = grid_size**2

    cell_net = build_cell_net(latent.backbone, grid_size=grid_size)
    cells_q = Categorical(dim=num_cells, num_categories=grid_size, pf=cell_net)
    constraints = _constraints_node(grid_size, parents=[CELLS])

    cells_p = Categorical(dim=num_cells, num_categories=grid_size, trainable=False)
    kl = KL(cells_q, cells_p, Analytic(), free_bits=inference.kl_free_bits)

    return assemble_latent(
        q_nodes={CELLS: cells_q, CONSTRAINTS: constraints},
        prior_nodes={CELLS: cells_p},
        kl=kl,
        cond_dims={CELLS: num_cells, CONSTRAINTS: 4 * num_cells},
        metric_steps=_metric_steps((CELLS,)),
        metric_nodes={
            CELLS: cells_q,
            CONSTRAINTS: constraints,
            VALIDITY: _validity_node(),
        },
    )


def _constraints_node(grid_size: int, *, parents: list[str]):
    """Deterministic ``constraints`` node over the row, column, box and cell checks."""
    return Constraint(
        pf=ExactlyOnce(grid_size),
        dim=4 * grid_size**2,
        parents=parents,
    )


def _validity_node():
    """Exact (unrelaxed) ``validity`` conjunction for the metric."""
    return Constraint(pf=Solved(), dim=1, parents=[CONSTRAINTS])


def _metric_steps(cell_vars: tuple[str, ...]) -> tuple[AggStep, ...]:
    """Marginalise the cell/constraint nodes (MC), then MAP-decode ``validity`` (analytic)."""
    return (
        AggStep((*cell_vars, CONSTRAINTS), SumProduct),
        AggStep((VALIDITY,), ArgmaxProduct, strategy=Analytic()),
    )
