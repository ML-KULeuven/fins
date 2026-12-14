"""Latent block of the Warcraft model: cells and the shortest path."""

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
from experiments.warcraft.assembly.names import CELLS, PATH
from experiments.warcraft.assembly.nets import build_cell_net, build_path_cpf
from experiments.warcraft.config import CellsLatent, DijkstraPath

__all__ = [
    "AggStep",
    "LatentBuild",
    "LatentSpec",
    "MetricSpec",
    "build_latent",
]

_NUM_CLASSES = 5


def build_latent(latent: CellsLatent, *, grid_size: int) -> LatentBuild:
    """Build the proposal, prior/KL and metric spec for the cells latent."""
    num_cells = grid_size**2

    cell_net = build_cell_net(latent.backbone, grid_size=grid_size)
    cells_q = Categorical(dim=num_cells, num_categories=_NUM_CLASSES, pf=cell_net)
    path_q = _path_tail(latent.path, grid_size=grid_size)

    cells_p = Categorical(dim=num_cells, num_categories=_NUM_CLASSES, trainable=False)
    kl = KL(cells_q, cells_p, Analytic())

    return assemble_latent(
        q_nodes={CELLS: cells_q, PATH: path_q},
        prior_nodes={CELLS: cells_p},
        kl=kl,
        cond_dims={CELLS: num_cells, PATH: num_cells},
        metric_steps=(AggStep((CELLS,), SumProduct), AggStep((PATH,), ArgmaxProduct)),
    )


def _path_tail(path: DijkstraPath, *, grid_size: int) -> Constraint:
    """Build ``q(path | cells)``: a deterministic Dijkstra constraint on ``cells``."""
    path_cpf = build_path_cpf(path, grid_size=grid_size)
    return Constraint(pf=path_cpf, dim=grid_size**2, parents=[CELLS])
