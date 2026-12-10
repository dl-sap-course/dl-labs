"""Two small renderers that can be differentiated: one draws 2D Gaussians, one computes X-ray projections.

A renderer turns a description of a scene into an image. If every step of it is differentiable,
the description can be found from an image by gradient descent: render, compare with the picture
you have, and change the description in the direction that reduces the difference. This is called
analysis by synthesis, or inverse rendering.
"""
import math

import torch
from torch import nn

from dllabs.fields.signals import grid


class Blobs(nn.Module):
    """A picture described as a sum of 2D Gaussians (soft elliptical "Gaussian splats").

    Each Gaussian has a centre, two widths, an angle and a brightness: 6 numbers. The picture is the
    sum of all Gaussians. 3D Gaussian splatting (Kerbl et al., 2023) shares the idea, a scene described
    by Gaussians whose parameters are found by gradient descent, and does more: its Gaussians live in space,
    are projected onto the image and blended by opacity from front to back, and Gaussians are added
    and removed while fitting. A plain sum of a fixed number of Gaussians, as here, leaves that out.
    """

    def __init__(self, n: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.centre = nn.Parameter(torch.rand(n, 2, generator=g) * 1.8 - 0.9)
        self.log_width = nn.Parameter(torch.full((n, 2), math.log(0.15)))
        self.angle = nn.Parameter(torch.zeros(n))
        self.brightness = nn.Parameter(torch.full((n,), 0.1))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Brightness at each of the given points, shape (p,)."""
        offset = points[:, None, :] - self.centre[None, :, :]                       # (p, n, 2)
        cos, sin = torch.cos(self.angle), torch.sin(self.angle)
        along = offset[..., 0] * cos + offset[..., 1] * sin                           # coordinates in each Gaussian's own axes
        across = -offset[..., 0] * sin + offset[..., 1] * cos
        width = self.log_width.exp()
        falloff = torch.exp(-0.5 * ((along / width[:, 0]) ** 2 + (across / width[:, 1]) ** 2))
        return (falloff * self.brightness).sum(dim=1)

    def picture(self, size: int) -> torch.Tensor:
        return self(grid(size).to(self.centre.device)).reshape(size, size)

    def inside(self, centre=(0.0, 0.0), radius: float = 0.55) -> torch.Tensor:
        """Which Gaussians have their centre inside the given disc: a selection, as in a drawing program."""
        return (self.centre.detach() - torch.tensor(centre, device=self.centre.device)).norm(dim=1) < radius

    @torch.no_grad()
    def edit(self, chosen: torch.Tensor, how: str, about=(0.0, 0.0)) -> None:
        """Change the chosen Gaussians in place: 'delete' them, 'move' them to the right, or 'enlarge' them about a point."""
        about = torch.tensor(about, device=self.centre.device)
        if how == "delete":
            self.brightness[chosen] = 0.0
        elif how == "move":
            self.centre[chosen] += torch.tensor([0.35, 0.0], device=self.centre.device)
        elif how == "enlarge":
            self.centre[chosen] = about + 1.5 * (self.centre[chosen] - about)
            self.log_width[chosen] += math.log(1.5)
        else:
            raise ValueError(f"unknown edit {how!r}")


def phantom(points: torch.Tensor) -> torch.Tensor:
    """A made-up cross-section, as a density at every point of the plane: two discs and a bar. Shape (p,)."""
    x, y = points[:, 0], points[:, 1]
    big = (((x + 0.25) ** 2 + (y - 0.1) ** 2) < 0.2).float() * 0.6
    small = (((x - 0.45) ** 2 + (y + 0.35) ** 2) < 0.05).float() * 1.0
    bar = ((x.abs() < 0.6) & ((y - 0.6).abs() < 0.08)).float() * 0.8
    return big + small + bar


def shadows(density, angles: torch.Tensor, detector: int = 48, depth: int = 48) -> torch.Tensor:
    """Project the density onto a line from several directions, like an X-ray (the Radon transform). Returns shape (angles, detector).

    For each direction, a ray goes through the scene for every detector position, and the density
    is added up along it. A neural radiance field (NeRF, Mildenhall et al., 2020) is trained in the
    same way from photographs, with more ingredients: above all, matter in front hides matter
    behind, and the colour of a point may depend on the direction it is seen from.
    """
    s = torch.linspace(-1, 1, detector, device=angles.device)                         # position on the detector
    t = torch.linspace(-1.2, 1.2, depth, device=angles.device)                        # position along the ray
    across = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)               # (a, 2)
    along = torch.stack([-torch.sin(angles), torch.cos(angles)], dim=1)
    points = s[None, :, None, None] * across[:, None, None, :] + t[None, None, :, None] * along[:, None, None, :]     # (a, detector, depth, 2)
    values = density(points.reshape(-1, 2)).reshape(len(angles), detector, depth)
    return values.sum(dim=2) * (t[1] - t[0])


class PixelGrid(nn.Module):
    """A density stored as a grid of free numbers, read between the grid points by interpolation."""

    def __init__(self, size: int = 64):
        super().__init__()
        self.values = nn.Parameter(torch.zeros(1, 1, size, size))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        sampled = nn.functional.grid_sample(self.values, points.reshape(1, -1, 1, 2), mode="bilinear", padding_mode="zeros", align_corners=True)
        return sampled.reshape(-1)


def soft_strokes(points: torch.Tensor, ends: torch.Tensor, width=0.06, softness: float = 0.02) -> torch.Tensor:
    """Draw line segments with soft edges. ``ends`` has shape (n, 4): x0, y0, x1, y1. Returns ink at each point, (p,).

    A pixel is inked according to its distance to the nearest segment: the ink is a sigmoid of
    (width - distance) / softness, so ``softness`` sets how blurred the edge is.
    The formula is that of Soft Rasterizer (Liu et al., 2019) and of the differentiable strokes of
    Mihai and Hare (2021); differentiable vector graphics (Li et al., 2020) reaches the same goal by
    another route. ``width`` is one number, or one half-width per segment.
    """
    a, b = ends[:, :2], ends[:, 2:]
    ab = b - a
    along = (((points[:, None, :] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-8)).clamp(0, 1)       # where on each segment is closest
    nearest = a[None] + along[..., None] * ab[None]
    distance = (points[:, None, :] - nearest).norm(dim=-1)                              # (p, n)
    ink = torch.sigmoid((width - distance) / softness)
    return 1 - (1 - ink).prod(dim=1)                                                    # inked if any stroke inks it


def curve_points(control: torch.Tensor, pieces: int = 8) -> torch.Tensor:
    """Points along quadratic Bezier curves. ``control`` has shape (n, 6): start, a point that pulls the curve, end. Returns (n, pieces + 1, 2).

    The curve is (1 - t)^2 start + 2 t (1 - t) pull + t^2 end for t from 0 to 1: the curve of
    every font and of every drawing program.
    """
    t = torch.linspace(0, 1, pieces + 1, device=control.device)[None, :, None]
    start, pull, end = control[:, None, 0:2], control[:, None, 2:4], control[:, None, 4:6]
    return (1 - t) ** 2 * start + 2 * t * (1 - t) * pull + t ** 2 * end


def soft_curves(points: torch.Tensor, control: torch.Tensor, width, softness: float = 0.02, pieces: int = 8) -> torch.Tensor:
    """Draw quadratic Bezier curves with soft edges, each cut into short straight pieces. ``width``: one half-width per curve, or one number."""
    along = curve_points(control, pieces)
    segments = torch.cat([along[:, :-1], along[:, 1:]], dim=-1).reshape(-1, 4)          # (n * pieces, 4)
    if torch.is_tensor(width) and width.dim() == 1:
        width = width.repeat_interleave(pieces)
    return soft_strokes(points, segments, width, softness)


def svg(shapes: torch.Tensor, widths, size: int = 280) -> str:
    """The drawing as an SVG file: text that any browser or drawing program opens. ``shapes`` is (n, 4) for lines or (n, 6) for curves."""
    scale = lambda v: f"{(float(v) + 1) / 2 * size:.1f}"
    widths = [float(w) for w in (widths.tolist() if torch.is_tensor(widths) else [widths] * len(shapes))]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">', f'<rect width="{size}" height="{size}" fill="black"/>']
    for shape, half in zip(shapes.tolist(), widths):
        c = [scale(v) for v in shape]
        path = f"M {c[0]} {c[1]} L {c[2]} {c[3]}" if len(c) == 4 else f"M {c[0]} {c[1]} Q {c[2]} {c[3]} {c[4]} {c[5]}"
        lines.append(f'<path d="{path}" stroke="white" stroke-width="{abs(half) * size:.1f}" stroke-linecap="round" fill="none"/>')
    return "\n".join(lines + ["</svg>"]) + "\n"
