"""Tests for the shared configurable grid GNN and its edge helpers."""

from __future__ import annotations

import pytest
import torch

from experiments.models.gnn import GNN, batched_edge_index, get_grid_edges


def test_get_grid_edges_shape_and_self_loops():
    ei = get_grid_edges(2, 2)
    assert ei.shape[0] == 2
    # 4 self-loops + 8 directed neighbour edges on a 2x2 grid.
    assert ei.shape[1] == 12
    assert int(ei.max()) == 3


def test_batched_edge_index_offsets_per_graph():
    ei = get_grid_edges(2, 2)  # 4 nodes
    batched = batched_edge_index(ei, num_graphs=3, num_nodes=4)
    assert batched.shape == (2, 3 * ei.shape[1])
    # Indices stay within the 3*4 = 12 disjoint-node range, second graph offset by 4.
    assert int(batched.max()) == 11


@pytest.mark.parametrize("layer_type", ["sage", "gat"])
def test_gnn_forward_shape(layer_type):
    net = GNN(
        grid_size=3,
        in_channels=8,
        hidden_channels=16,
        out_channels=4,
        layer_type=layer_type,
    )
    out = net(torch.randn(2, 9, 8))
    assert out.shape == (2, 9, 4)
    assert torch.all(torch.isfinite(out))


def test_gnn_residual_upsample_when_out_multiple_of_in():
    # in=4, out=8: residual repeat-interleaves the input to match out width.
    net = GNN(grid_size=2, in_channels=4, hidden_channels=8, out_channels=8)
    out = net(torch.randn(2, 4, 4))
    assert out.shape == (2, 4, 8)


def test_gnn_rejects_unknown_layer_type():
    with pytest.raises(ValueError):
        GNN(
            grid_size=2,
            in_channels=4,
            hidden_channels=8,
            out_channels=4,
            layer_type="nope",
        )
