"""A function that a small network can represent exactly, with the weights written down by hand.

A network with one hidden layer of ReLU units draws a curve made of straight pieces: every unit
adds one bend. A triangle wave with 8 teeth on [0, 1] has 16 straight pieces, so 16 units are
enough, and the weights that do it can simply be written out.

(The wave must be continuous. A sawtooth that drops back instantly has jumps, and no network of
this kind can draw a jump.)
"""
import torch
from torch import nn

TEETH = 8


def target(x: torch.Tensor) -> torch.Tensor:
    """The triangle wave: up from 0 to 1 and down again, ``TEETH`` times between x = 0 and x = 1."""
    return 1 - ((2 * TEETH * x) % 2 - 1).abs()


def network(units: int = 2 * TEETH) -> nn.Sequential:
    return nn.Sequential(nn.Linear(1, units), nn.ReLU(), nn.Linear(units, 1))


def hand_written() -> nn.Sequential:
    """The 16-unit network that IS the triangle wave.

    Unit k switches on at x = k / 16:  relu(x - k/16).  The first has output weight +16, which gives
    the first rising piece (slope 16). Every later unit changes the slope by 32 in alternating
    directions, turning +16 into -16, back into +16, and so on.
    """
    model = network()
    pieces = 2 * TEETH
    with torch.no_grad():
        model[0].weight.fill_(1.0)
        model[0].bias.copy_(-torch.arange(pieces) / pieces)
        model[2].weight.copy_(torch.tensor([[float(pieces)] + [2.0 * pieces * (-1) ** k for k in range(1, pieces)]]))
        model[2].bias.zero_()
    return model


def deep(width: int = 32, depth: int = 4) -> nn.Sequential:
    layers, size = [], 1
    for _ in range(depth):
        layers += [nn.Linear(size, width), nn.ReLU()]
        size = width
    return nn.Sequential(*layers, nn.Linear(size, 1))
