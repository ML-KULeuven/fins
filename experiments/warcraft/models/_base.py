from __future__ import annotations

import einops as E
import torch
from torch import Tensor
from torch.nn import Module


class FactorisingModel(Module):
    """Classify each cell tile of a Warcraft map independently with an MLP.

    Args:
        flatten: Merge the cell and class axes of the output into one.
    """

    def __init__(
        self,
        *,
        grid_size: int,
        hidden_sizes: list[int] = [32, 16],
        output_size: int = 5,
        flatten: bool = False,
    ):
        super(FactorisingModel, self).__init__()

        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size!r}")

        self.grid_size = grid_size
        self.output_size = output_size
        self.flatten = flatten

        in_features = 3 * 8 * 8
        self.model = torch.nn.Sequential()

        for i, hidden_size in enumerate(hidden_sizes):
            self.model.add_module(f"fc{i}", torch.nn.Linear(in_features, hidden_size))
            self.model.add_module(f"relu{i}", torch.nn.ReLU())
            in_features = hidden_size
        self.model.add_module("fc_out", torch.nn.Linear(in_features, output_size))

    def forward(self, x: Tensor | list[Tensor] | tuple[Tensor, ...]) -> Tensor:
        if isinstance(x, (list, tuple)):
            x = x[0]

        if not torch.all(torch.isfinite(x)):
            raise ValueError(f"Input x contains non-finite values (NaN or Inf): {x!r}")

        x = x.to(torch.float32)
        x = E.rearrange(x, "b row col w h c -> (b row col) (c w h)")
        x = self.model(x)

        if not torch.all(torch.isfinite(x)):
            raise RuntimeError("Model output contains non-finite values (NaN or Inf)")

        x = E.rearrange(
            x,
            "(b row col) o -> b (row col) o",
            row=self.grid_size,
            col=self.grid_size,
        )
        if self.flatten:
            x = E.rearrange(x, "b n o -> b (n o)")
        return x

