"""Two proposals that change what a single unit of a network computes.

An ordinary layer multiplies by fixed-shape weights and then applies one fixed curve (ReLU, tanh)
to every unit. Both proposals here move the "shape" somewhere else.
"""
import torch
from torch import nn


class KANLayer(nn.Module):
    """A Kolmogorov-Arnold layer (Liu et al., 2024): every CONNECTION carries its own learned curve.

    An ordinary layer computes  out_j = sum_i w_ji * x_i  and then one fixed nonlinearity.
    Here  out_j = sum_i curve_ji(x_i),  where each curve is a weighted sum of ``bumps`` fixed
    bell shapes spread over the interval [-2, 2], plus a multiple of a fixed smooth curve. A
    connection therefore costs ``bumps`` + 1 numbers instead of 1. (The original uses B-splines
    where this uses bells; the idea and the cost are the same.)
    """

    def __init__(self, in_size: int, out_size: int, bumps: int = 8):
        super().__init__()
        self.register_buffer("centres", torch.linspace(-2, 2, bumps))
        self.width = 4 / (bumps - 1)
        self.heights = nn.Parameter(torch.randn(out_size, in_size, bumps) * 0.1 / in_size ** 0.5)
        self.base = nn.Linear(in_size, out_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bells = torch.exp(-(((x[..., None] - self.centres) / self.width) ** 2))          # (n, in, bumps)
        return torch.einsum("nib,oib->no", bells, self.heights) + self.base(torch.nn.functional.silu(x))

    def curve(self, i: int, j: int, x: torch.Tensor) -> torch.Tensor:
        """The learned curve on the connection from input i to output j, evaluated at the points x."""
        bells = torch.exp(-(((x[:, None] - self.centres) / self.width) ** 2))
        return bells @ self.heights[j, i] + self.base.weight[j, i] * torch.nn.functional.silu(x)


def kan(sizes: list[int], bumps: int = 8) -> nn.Sequential:
    return nn.Sequential(*[KANLayer(a, b, bumps) for a, b in zip(sizes[:-1], sizes[1:])])


class FANLayer(nn.Module):
    """A Fourier analysis layer (Dong et al., 2024): a quarter of the units are cos(w x), a quarter sin(w x), the rest ordinary.

    The frequencies w are learned. Periodicity is built into the layer instead of being hoped for.
    """

    def __init__(self, in_size: int, out_size: int):
        super().__init__()
        periodic = out_size // 4
        self.frequencies = nn.Linear(in_size, periodic, bias=False)
        self.ordinary = nn.Linear(in_size, out_size - 2 * periodic)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.frequencies(x)
        return torch.cat([torch.cos(p), torch.sin(p), torch.nn.functional.gelu(self.ordinary(x))], dim=-1)
