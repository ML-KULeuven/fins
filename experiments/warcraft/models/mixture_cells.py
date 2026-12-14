from __future__ import annotations

import einops as E
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from experiments.warcraft.models._base import FactorisingModel


class MixtureCells(Module):
    def __init__(
        self,
        *,
        grid_size: int,
        n_components: int = 5,
        hidden_sizes: list[int] = [32, 16],
    ):
        super().__init__()
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size!r}")
        self.grid_size = grid_size

        self.models = torch.nn.ModuleList(
            [
                FactorisingModel(grid_size=grid_size, hidden_sizes=hidden_sizes)
                for _ in range(n_components)
            ]
        )
        self.weights = FactorisingModel(
            grid_size=grid_size,
            hidden_sizes=hidden_sizes,
            output_size=n_components,
        )

    def forward(self, x: Tensor | list[Tensor] | tuple[Tensor, ...]) -> Tensor:
        """Return flattened mixture cell logits of shape ``(B, grid_size**2 * 5)``."""
        weights = self.weights(x)
        weights = F.log_softmax(weights, dim=-1)
        weights = weights.unsqueeze(-1)

        model_outs = [model(x) for model in self.models]
        out = torch.stack(model_outs, dim=-2)
        out = torch.log_softmax(out, dim=-1)
        out = weights + out
        out = torch.logsumexp(out, dim=-2)
        out = E.rearrange(out, "b n c -> b (n c)")
        return out
