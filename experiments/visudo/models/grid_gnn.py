from __future__ import annotations

import einops as E
from torch import Tensor
from torch.nn import Module

from experiments.models import GNN
from experiments.visudo.models._base import LeNetEmbedding, LeNetHead


class GridGNN(Module):
    def __init__(
        self,
        grid_size: int,
        num_layers: int = 3,
        layer_type: str = "sage",
        heads: int = 4,
        dropout_p: float = 0.0,
        cnn_dropout_p: float | None = None,
        gnn_dropout_p: float | None = None,
        head_dropout_p: float | None = None,
    ) -> None:
        super().__init__()
        # dropout_p sets all three stages unless a per-stage value is given
        cnn_dropout_p = dropout_p if cnn_dropout_p is None else cnn_dropout_p
        gnn_dropout_p = dropout_p if gnn_dropout_p is None else gnn_dropout_p
        head_dropout_p = dropout_p if head_dropout_p is None else head_dropout_p
        self.grid_size = grid_size
        self.embedding = LeNetEmbedding(grid_size, dropout_p=cnn_dropout_p)
        input_channels = 256
        self.gnn = GNN(
            grid_size=grid_size,
            in_channels=input_channels,
            hidden_channels=128,
            out_channels=64,
            num_layers=num_layers,
            layer_type=layer_type,
            heads=heads,
            gnn_dropout_p=gnn_dropout_p,
        )
        self.head = LeNetHead(grid_size, 64, dropout_p=head_dropout_p)

    def forward(self, x):
        x = x[0]
        x = E.rearrange(x, "b r c w h -> (b r c) 1 w h")
        x = self.embedding(x)
        x = E.rearrange(
            x,
            "(b r c) p -> b (r c) p",
            r=self.grid_size,
            c=self.grid_size,
        )
        x = self.gnn(x)
        x = self.head(x)
        x = E.rearrange(x, "b (r c) p -> b (r c p)", r=self.grid_size, c=self.grid_size)
        return x
