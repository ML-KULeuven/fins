from __future__ import annotations

from experiments.warcraft.cpf import OnShortestPath


def test_on_shortest_path_init():
    """OnShortestPath should construct without errors."""
    cpf = OnShortestPath(grid_size=12)
    assert cpf.grid_size == 12
