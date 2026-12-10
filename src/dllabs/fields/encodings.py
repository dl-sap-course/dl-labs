"""Ways of giving a network access to fine detail in its input coordinates.

Two options besides raw coordinates: random Fourier features of the input, and a network with
sine activations.
"""
import math

import torch
from torch import nn

from dllabs.models.mlp import MLP


class FourierFeatures(nn.Module):
    """Replace a coordinate p by [sin(p . b_1), cos(p . b_1), ..., sin(p . b_m), cos(p . b_m)] (Tancik et al., 2020).

    The directions b are random and fixed, drawn from a normal distribution with standard
    deviation ``scale``: the scale sets how fast the features vary with p.

    ``scale`` is not the sigma of the paper. The paper uses sin(2 pi b . p) with p in [0, 1]; here
    there is no factor 2 pi, and the range of p is whatever the caller passes:

    - p in [-1, 1]: a scale of 10 is a sigma of about 3 there (divide by pi). Used by
      parameterisation.fit_image (Parts 2 and 3; with --ask-elsewhere it is also asked over
      [-1.5, 1.5], outside the training square), parameterisation.image_prior --model
      coordinates-fourier (Part 4 of "Inductive bias with a single example"), and differentiable.shadows.
    - p in [0, 1]: a scale of 30 is a sigma of about 4.8 (divide by 2 pi). Used by
      parameterisation.fit_signal_1d (Part 1), and by differentiable.pinn, whose time runs over
      [0, 1] by default ([0, T] with --until T).
    """

    def __init__(self, dim: int, scale: float, features: int = 64, seed: int = 1):
        super().__init__()
        self.register_buffer("directions", torch.randn(dim, features, generator=torch.Generator().manual_seed(seed)) * scale)
        self.size = 2 * features

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        projected = p @ self.directions
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=1)


class Sine(nn.Module):
    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.factor * x)


def sine_network(dim: int, out: int, factor: float, width: int = 128, depth: int = 3) -> nn.Sequential:
    """A network whose activation is sin(factor * x) (Sitzmann et al., 2020), with the initialisation the paper prescribes."""
    layers, size = [], dim
    for i in range(depth):
        linear = nn.Linear(size, width)
        bound = 1 / size if i == 0 else math.sqrt(6 / size) / factor
        nn.init.uniform_(linear.weight, -bound, bound)
        layers += [linear, Sine(factor)]
        size = width
    return nn.Sequential(*layers, nn.Linear(size, out))


def field(features: str, dim: int = 2, out: int = 1, scale: float = 10.0, width: int = 128) -> nn.Module:
    """A network from coordinates to values: 'none' (raw coordinates), 'fourier' or 'sine'."""
    if features == "none":
        return MLP(dim, out, width)
    if features == "fourier":
        encoding = FourierFeatures(dim, scale)
        return nn.Sequential(encoding, MLP(encoding.size, out, width))
    if features == "sine":
        return sine_network(dim, out, scale, width)
    raise ValueError(f"unknown features {features!r}")


FEATURES = ("none", "fourier", "sine")
