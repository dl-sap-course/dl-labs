"""A plain multilayer perceptron."""
import torch
from torch import nn


class MLP(nn.Module):
    """``depth`` hidden layers of ``width`` units with a smooth activation."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 64, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        size = in_dim
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.SiLU()]
            size = width
        layers.append(nn.Linear(size, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VelocityField(nn.Module):
    """A network v(x, t): given a position and a time, return a velocity of the same shape as the position.

    Time is simply appended to the position as one more input. Without it (``use_time=False``)
    the network has to use one velocity field for every moment of the journey; how much that
    costs is a question of Part 3 of "Generation as transport".
    """

    def __init__(self, dim: int = 2, width: int = 64, depth: int = 3, use_time: bool = True):
        super().__init__()
        self.use_time = use_time
        self.net = MLP(dim + (1 if use_time else 0), dim, width, depth)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if not self.use_time:
            return self.net(x)
        return self.net(torch.cat([x, t.expand(len(x), 1)], dim=1))


class ConditionalVelocityField(nn.Module):
    """A velocity field v(x, t, label). The label is given as a one-hot vector.

    One extra class, the last one, means "no label". Training replaces the true label by it
    now and then, so the same network learns both the field for each class and the field for
    all the data together. Guidance combines the two at sampling time.
    """

    def __init__(self, n_classes: int, dim: int = 2, width: int = 64, depth: int = 3):
        super().__init__()
        self.n_classes = n_classes
        self.net = MLP(dim + 1 + n_classes + 1, dim, width, depth)

    @property
    def no_label(self) -> int:
        return self.n_classes

    def forward(self, x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        one_hot = nn.functional.one_hot(label, self.n_classes + 1).to(x.dtype)
        return self.net(torch.cat([x, t.expand(len(x), 1), one_hot], dim=1))
