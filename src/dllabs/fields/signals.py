"""Signals and shapes given by formulas, so that the truth is known at every point."""
import math

import torch


def image(p: torch.Tensor) -> torch.Tensor:
    """A picture with a smooth wavy part and a disc with a sharp edge. p has shape (n, 2), values (n, 1) between -1 and 1."""
    waves = 0.5 * torch.sin(14 * p[:, 0]) * torch.cos(11 * p[:, 1])
    disc = ((p ** 2).sum(dim=1) < 0.3).float()
    return (waves + disc - 0.5).unsqueeze(1)


def three_sines(x: torch.Tensor, frequencies=(1, 4, 16)) -> torch.Tensor:
    """A 1-D signal: the average of three sine waves with the given numbers of periods on [0, 1]. x has shape (n, 1)."""
    return sum(torch.sin(2 * math.pi * k * x) for k in frequencies) / len(frequencies)


def amplitudes(values: torch.Tensor, x: torch.Tensor, frequencies, target_amplitudes) -> list[float]:
    """How much of each sine wave of the target is present in ``values`` (1 = all of it, 0 = none), one number per frequency.

    A least-squares fit of ``values`` on a constant, the line x, and sin(2 pi k x) and cos(2 pi k x) for every k in
    ``frequencies``, together. The wave with k periods is present with amplitude sqrt(a_k^2 + b_k^2), its sine and
    cosine coefficients; that is divided by the target's amplitude for that wave. The constant and the line take up
    a trend: a network whose output is still a straight line has drawn none of the waves, and scores about 0 (a
    plain projection on each sine, without them, would credit a straight line with part of the slow waves).
    """
    columns = [torch.ones_like(x), x]
    for k in frequencies:
        columns += [torch.sin(2 * math.pi * k * x), torch.cos(2 * math.pi * k * x)]
    basis = torch.cat(columns, dim=1).double()
    coefficients = torch.linalg.lstsq(basis, values.reshape(-1, 1).double()).solution.flatten()
    return [math.hypot(coefficients[2 + 2 * i].item(), coefficients[3 + 2 * i].item()) / a
            for i, a in enumerate(target_amplitudes)]


def amplitude(values: torch.Tensor, x: torch.Tensor, frequency: int, n_frequencies: int = 3, others=(1, 4, 16)) -> float:
    """How much of one sine wave of ``three_sines`` is present in ``values`` (1 = all of it, 0 = none): ``amplitudes``
    for one frequency, fitted together with the target's other waves (``others``) so that they do not leak into it."""
    frequencies = [frequency] + [k for k in others if k != frequency]
    return amplitudes(values, x, frequencies, [1 / n_frequencies] * len(frequencies))[0]


def grid(n: int, low: float = -1.0, high: float = 1.0) -> torch.Tensor:
    """The centres of an n x n grid of pixels covering the square [low, high]^2, as (n * n, 2) coordinates."""
    axis = torch.linspace(low, high, n)
    xs, ys = torch.meshgrid(axis, axis, indexing="xy")
    return torch.stack([xs.flatten(), ys.flatten()], dim=1)


def psnr(prediction: torch.Tensor, truth: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in decibels: higher is better; +10 dB means ten times less squared error."""
    return 10 * math.log10(1.0 / ((prediction - truth) ** 2).mean().item())


# ---- shapes as signed distance functions: negative inside, positive outside, zero on the boundary

def circle(p: torch.Tensor, centre=(0.0, 0.0), radius: float = 0.5) -> torch.Tensor:
    return (p - torch.tensor(centre, device=p.device)).norm(dim=1) - radius


def square(p: torch.Tensor, centre=(0.0, 0.0), half: float = 0.4) -> torch.Tensor:
    d = (p - torch.tensor(centre, device=p.device)).abs() - half
    return d.clamp(min=0).norm(dim=1) + d.max(dim=1).values.clamp(max=0)


def keyhole(p: torch.Tensor) -> torch.Tensor:
    """A circle joined to a square: the distance to a union is the smaller of the two distances."""
    return torch.minimum(circle(p, (-0.3, 0.0), 0.4), square(p, (0.35, 0.0), 0.3))


SHAPES = {"circle": circle, "square": square, "keyhole": keyhole}
