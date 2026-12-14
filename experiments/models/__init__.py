"""Experiment-agnostic neural building blocks shared across experiments."""

from __future__ import annotations

from experiments.models.gnn import GNN, batched_edge_index, get_grid_edges

__all__ = ["GNN", "batched_edge_index", "get_grid_edges"]
