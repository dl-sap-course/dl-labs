"""Differentiate the program, Part 2: find a scene by differentiating through a renderer (Gaussian splatting in two dimensions).

A picture is described by 2D Gaussians (soft ellipses), 6 parameters each. The renderer adds them up. Starting
from random Gaussians, gradient descent moves, stretches, turns and brightens them until the rendered
picture matches the target.

    python -m dllabs.labs.differentiable.splat_image --blobs 10
    python -m dllabs.labs.differentiable.splat_image --blobs 50
    python -m dllabs.labs.differentiable.splat_image --blobs 200                     (slow: about a minute)
    python -m dllabs.labs.differentiable.splat_image --blobs 50 --picture digit
    python -m dllabs.labs.differentiable.splat_image --blobs 50 --freeze positions

--freeze positions  only brightness, width and angle may change

Before you run it: the picture has 4,096 pixels. How good can 50 Gaussians (300 parameters) be? Which of
a Gaussian's 6 parameters matters most?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.fields import signals
from dllabs.inverse.render import Blobs
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--blobs", type=int, default=50)
    p.add_argument("--picture", default="waves", choices=("waves", "digit"))
    p.add_argument("--freeze", default=None, choices=("positions",))
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--size", type=int, default=64)
    return p.parse_args(argv)


def target_picture(name: str, size: int) -> torch.Tensor:
    if name == "digit":
        image, _ = digits.subset(1, seed=3)
        return torch.nn.functional.interpolate(image, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    return ((signals.image(signals.grid(size)) + 1.5) / 3).reshape(size, size)          # a wavy picture with a sharp-edged disc, rescaled to lie between 0 and 1


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "splat_image")
    target = target_picture(args.picture, args.size).to(device)
    scene = Blobs(args.blobs, seed=args.seed).to(device)
    if args.freeze == "positions":
        scene.centre.requires_grad_(False)
    opt = torch.optim.Adam([p for p in scene.parameters() if p.requires_grad], lr=0.02)
    first = scene.picture(args.size).detach()
    trace = {}
    for step in range(1, args.iterations + 1):
        loss = ((scene.picture(args.size) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 50, 200, args.iterations):
            trace[step] = round(signals.psnr(scene.picture(args.size).detach(), target), 2)
            run.log(step=step, quality_db=trace[step])
    final = scene.picture(args.size).detach()
    images.panels({"target": target, "random Gaussians at the start": first, f"{args.blobs} Gaussians after fitting": final}, run.path("picture.png"))
    numbers = sum(p.numel() for p in scene.parameters() if p.requires_grad)
    print(f"picture: {args.picture} ({args.size * args.size:,} pixels)   Gaussians: {args.blobs}   parameters being fitted: {numbers:,}   device: {device}")
    for step, quality in trace.items():
        print(f"  iteration {step:4d}: quality {quality:5.1f} dB")
    return run.finish({"psnr": trace[args.iterations], "numbers_fitted": numbers, "by_iteration": trace})


if __name__ == "__main__":
    main()
