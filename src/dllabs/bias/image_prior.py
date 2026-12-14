"""Four ways to produce a picture with a network.

In the experiment each is trained to reproduce ONE noisy picture and nothing else, and its output
is recorded on the way.
"""
import torch
from torch import nn

from dllabs.fields.encodings import FourierFeatures
from dllabs.fields.signals import grid
from dllabs.models.mlp import MLP

KINDS = ("conv", "coordinates", "coordinates-fourier", "fixed-vector")


def clean_picture(size: int = 64) -> torch.Tensor:
    """A simple picture with flat regions and sharp edges, values between 0 and 1, shape (size, size)."""
    p = grid(size)
    x, y = p[:, 0], p[:, 1]
    picture = 0.3 + 0.2 * x + 0.4 * ((x ** 2 + y ** 2) < 0.25).float() + 0.3 * ((x.abs() < 0.8) & (y > 0.6)).float()
    return picture.clamp(0, 1).reshape(size, size)


class Generator(nn.Module):
    """``forward()`` takes no input and returns a picture of shape (size, size)."""

    def __init__(self, kind: str, size: int = 64):
        super().__init__()
        self.kind, self.size = kind, size
        if kind == "conv":
            # an encoder-decoder of convolutions applied to a fixed random input (Ulyanov et al., 2017)
            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))
            self.net = nn.Sequential(block(8, 32), nn.AvgPool2d(2), block(32, 32), nn.AvgPool2d(2), block(32, 32),
                                     nn.Upsample(scale_factor=2, mode="bilinear"), block(32, 32), nn.Upsample(scale_factor=2, mode="bilinear"), block(32, 32),
                                     nn.Conv2d(32, 1, 1), nn.Sigmoid())
            self.register_buffer("fixed_input", torch.rand(1, 8, size, size) * 0.1)
        elif kind in ("coordinates", "coordinates-fourier"):
            # one small network asked for the brightness of each pixel from its coordinates
            encoding = FourierFeatures(2, scale=10.0) if kind.endswith("fourier") else nn.Identity()
            self.net = nn.Sequential(encoding, MLP(encoding.size if kind.endswith("fourier") else 2, 1, width=128), nn.Sigmoid())
            self.register_buffer("fixed_input", grid(size))
        elif kind == "fixed-vector":
            # one network that outputs all the pixels at once, with nothing that relates neighbouring pixels
            self.net = nn.Sequential(MLP(64, size * size, width=256, depth=2), nn.Sigmoid())
            self.register_buffer("fixed_input", torch.rand(1, 64))
        else:
            raise ValueError(f"unknown kind {kind!r}; choose one of {KINDS}")

    def forward(self) -> torch.Tensor:
        return self.net(self.fixed_input).reshape(self.size, self.size)
