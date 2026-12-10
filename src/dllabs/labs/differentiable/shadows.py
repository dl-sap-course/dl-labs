"""Differentiate the program, Part 3: rebuild what is inside from its projections (the idea behind NeRF, in two dimensions).

A hidden cross-section is X-rayed from a few directions. Each X-ray is a line of numbers: the
density added up along every ray. The cross-section is then found by guessing a density, computing
its projections with the same (differentiable) procedure, and reducing the difference.

    python -m dllabs.labs.differentiable.shadows --views 2
    python -m dllabs.labs.differentiable.shadows --views 4
    python -m dllabs.labs.differentiable.shadows --views 16
    python -m dllabs.labs.differentiable.shadows --views 4 --as grid
    python -m dllabs.labs.differentiable.shadows --views 16 --as grid --smooth 0.01

--as network  the unknown density is a small network from coordinates to density (it takes the coordinates of a point and returns the density there)
--as grid     the unknown density is a grid of 64 x 64 free numbers
--smooth W    add to the loss W times the average difference between neighbouring points of the density:
              a stated preference for scenes made of flat regions (0, the default, adds nothing)

The scene is never observed directly, only its projections.

Before you run it: with only 2 views, will the scene found be the hidden one? Which of the printed
numbers would tell you, if you could not see the scene?
"""
import math

import torch

from dllabs.common.cli import base_parser, start
from dllabs.fields import encodings, signals
from dllabs.inverse import render
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--as", dest="representation", default="network", choices=("network", "grid"))
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--smooth", type=float, default=0.0, metavar="W")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "shadows")
    angles = (torch.arange(args.views) * math.pi / args.views).to(device)
    observed = render.shadows(render.phantom, angles)                                    # all that is known about the scene
    if args.representation == "network":
        field = encodings.field("fourier", scale=4.0).to(device)
        density = lambda points: torch.nn.functional.softplus(field(points).squeeze(1))  # a density cannot be negative
        parameters, lr = list(field.parameters()), 2e-3
    else:
        store = render.PixelGrid().to(device)
        density = lambda points: torch.nn.functional.softplus(store(points) - 3.0)
        parameters, lr = list(store.parameters()), 5e-2
    opt = torch.optim.Adam(parameters, lr=lr)
    view = signals.grid(64).to(device)
    for step in range(1, args.iterations + 1):
        chosen = torch.randperm(args.views, device=device)[:4]                              # at most four views per step, to keep each step cheap
        loss = ((render.shadows(density, angles[chosen]) - observed[chosen]) ** 2).mean()
        if args.smooth > 0:                                                                 # neighbouring points should have nearly the same density
            scene = density(view).reshape(64, 64)
            loss = loss + args.smooth * ((scene[1:] - scene[:-1]).abs().mean() + (scene[:, 1:] - scene[:, :-1]).abs().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            run.log(step=step, shadow_mismatch=round(loss.item(), 6))
    with torch.no_grad():
        truth, found = render.phantom(view).reshape(64, 64), density(view).reshape(64, 64)
        unseen = (torch.arange(7) + 0.5) * math.pi / 7                                    # directions that were never used for fitting
        new_views = ((render.shadows(density, unseen.to(device)) - render.shadows(render.phantom, unseen.to(device))) ** 2).mean().item()
    quality = signals.psnr(found, truth)
    images.panels({"the hidden scene": truth, f"found from {args.views} views ({args.representation})": found, "the projections it was given": observed / observed.max()}, run.path("scene.png"))
    print(f"views: {args.views}   unknown density stored as: {args.representation}{f', with a preference for smooth scenes of weight {args.smooth:g}' if args.smooth > 0 else ''}   device: {device}")
    with torch.no_grad():
        loss = ((render.shadows(density, angles) - observed) ** 2).mean()
    print(f"mismatch on the projections it was given:    {loss.item():.5f}")
    print(f"mismatch on projections from new directions: {new_views:.5f}")
    print(f"quality of the scene itself:                 {quality:.1f} dB   (an empty scene scores {signals.psnr(torch.zeros_like(truth), truth):.1f} dB)")
    return run.finish({"scene_psnr": round(quality, 2), "given_shadow_mismatch": round(loss.item(), 6), "new_shadow_mismatch": round(new_views, 6)})


if __name__ == "__main__":
    main()
