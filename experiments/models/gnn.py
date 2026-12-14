"""Message-passing GNN over a 4-connected square grid graph."""

from __future__ import annotations

import einops as E
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module
from torch_geometric.nn import GATv2Conv, SAGEConv
from torch_geometric.utils import grid

__all__ = ["GNN", "get_grid_edges", "batched_edge_index"]


def get_grid_edges(height: int, width: int) -> Tensor:
    """Return the ``(2, E)`` edge index of a 4-connected grid graph with self-loops."""
    rows: list[int] = []
    cols: list[int] = []
    for r in range(height):
        for c in range(width):
            idx = r * width + c
            rows.append(idx)
            cols.append(idx)
            if r > 0:
                rows.append(idx)
                cols.append((r - 1) * width + c)
            if r < height - 1:
                rows.append(idx)
                cols.append((r + 1) * width + c)
            if c > 0:
                rows.append(idx)
                cols.append(r * width + (c - 1))
            if c < width - 1:
                rows.append(idx)
                cols.append(r * width + (c + 1))
    return torch.tensor([rows, cols], dtype=torch.long)


def batched_edge_index(edge_index: Tensor, num_graphs: int, num_nodes: int) -> Tensor:
    """Offset one graph's ``edge_index`` into ``num_graphs`` disjoint copies.

    Args:
        num_nodes: Node count of a single graph.
    """
    num_edges = edge_index.size(1)
    offset = torch.arange(num_graphs, device=edge_index.device) * num_nodes
    offset = offset.view(num_graphs, 1, 1)
    batched = edge_index.unsqueeze(0) + offset
    return batched.permute(1, 0, 2).reshape(2, num_graphs * num_edges)


class GNN(Module):
    """A GraphSAGE or GATv2 network over a square grid graph with a residual connection.

    Args:
        grid_size: Side length of the square grid.
        layer_type: ``"sage"`` or ``"gat"``.
        heads: Number of attention heads (``"gat"`` only).
        gnn_dropout_p: Dropout probability between hidden layers.
    """

    def __init__(
        self,
        *,
        grid_size: int,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 3,
        layer_type: str = "sage",
        heads: int = 4,
        gnn_dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        if layer_type not in ("sage", "gat"):
            raise ValueError(f"layer_type must be 'sage' or 'gat', got {layer_type!r}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.layer_type = layer_type
        self.dropout_p = float(gnn_dropout_p)

        layers: list[Module] = []
        for i in range(num_layers):
            is_last = i == num_layers - 1
            layer_in = in_channels if i == 0 else hidden_channels
            if layer_type == "gat":
                layer_out = out_channels if is_last else (hidden_channels // heads)
                layers.append(
                    GATv2Conv(layer_in, layer_out, heads=heads, concat=not is_last)
                )
            else:
                layer_out = out_channels if is_last else hidden_channels
                layers.append(SAGEConv(layer_in, layer_out))
        self.layers = torch.nn.ModuleList(layers)
        self.register_buffer("edge_index", grid(grid_size, grid_size)[0])

    def _residual(self, x_flat: Tensor, num_graphs: int) -> Tensor:
        """Shape-match the input to ``out_channels`` for the residual connection."""
        factor = self.in_channels // self.out_channels
        if factor == 0 and self.out_channels % self.in_channels == 0:
            return x_flat.repeat_interleave(self.out_channels // self.in_channels, dim=1)
        if factor != 0:
            return x_flat.view(num_graphs, factor, self.out_channels).sum(dim=1)
        return x_flat

    def forward(self, x: Tensor) -> Tensor:
        """Map node features ``(B, N, in_channels)`` to ``(B, N, out_channels)``."""
        batch, num_nodes, _ = x.shape
        x_flat = E.rearrange(x, "b n c -> (b n) c")
        ei = batched_edge_index(self.edge_index, batch, num_nodes)

        h = x_flat
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index=ei)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                if self.dropout_p > 0.0:
                    h = F.dropout(h, p=self.dropout_p, training=self.training)

        out = self._residual(x_flat, batch * num_nodes) + h
        return out.view(batch, num_nodes, -1)
