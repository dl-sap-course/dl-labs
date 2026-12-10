"""Small classifiers for 28 x 28 digit images, and two for the 40-number signals of MNIST-1D ("Inductive bias", module M6)."""
import torch
from torch import nn

KINDS = ("dense", "conv", "conv-global-pool", "conv-no-downsampling", "conv-no-downsampling-wrap")


def dense(hidden: int = 128, activation=nn.ReLU) -> nn.Sequential:
    """Every pixel is connected to every hidden unit. Nothing in it knows that the input is an image."""
    return nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), activation(), nn.Linear(hidden, 10))


def conv(variant: str = "conv") -> nn.Sequential:
    """Convolutional classifiers for 28 x 28 digits.

    conv                        two convolutions with down-sampling, then a linear layer from the flattened maps to the ten classes
    conv-global-pool            three convolutions with down-sampling, then the maximum of each map over all positions
    conv-no-downsampling        three convolutions, no down-sampling, global maximum, ordinary (zero) padding
    conv-no-downsampling-wrap   the same with wrap-around padding: what leaves on one side enters on the other
    """
    if variant == "conv":
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(32 * 7 * 7, 10))
    if variant == "conv-global-pool":
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    if variant in ("conv-no-downsampling", "conv-no-downsampling-wrap"):
        mode = "circular" if variant.endswith("wrap") else "zeros"
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1, padding_mode=mode), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1, padding_mode=mode), nn.ReLU(),
                             nn.Conv2d(32, 64, 3, padding=1, padding_mode=mode), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    raise ValueError(f"unknown classifier {variant!r}; choose one of {KINDS}")


def build(kind: str, hidden: int = 128) -> nn.Sequential:
    return dense(hidden) if kind == "dense" else conv(kind)


class QuarterTurnInvariant(nn.Module):
    """A classifier built around another one, ``base``.

    The same network looks at the image in all four orientations (turned by 0, 90, 180 and 270
    degrees) and the four answers are averaged.
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, x):
        return sum(self.base(torch.rot90(x, k, dims=(2, 3))) for k in range(4)) / 4


def signal_dense(hidden: int = 100) -> nn.Sequential:
    """MNIST-1D: every one of the 40 numbers is connected to every hidden unit (module M6 of "Inductive bias" asks for its parameter count)."""
    return nn.Sequential(nn.Linear(40, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def signal_conv(channels: int = 25) -> nn.Sequential:
    """MNIST-1D: three small filters that slide along the signal, each halving its length (40, 19, 10, 5),
    then a linear layer from the flattened maps to the ten classes."""
    return nn.Sequential(nn.Unflatten(1, (1, 40)),                                  # (batch, 40) -> (batch, 1 channel, 40)
                         nn.Conv1d(1, channels, 5, stride=2, padding=1), nn.ReLU(),
                         nn.Conv1d(channels, channels, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv1d(channels, channels, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Flatten(), nn.Linear(channels * 5, 10))
