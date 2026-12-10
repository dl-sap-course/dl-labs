"""Differentiate the program, Part 2 continued: edit the description, not the pixels.

A picture is fitted with 2D Gaussians, as in splat_image. After that the picture IS the list of
Gaussians, and three things become one line of code each:

    python -m dllabs.labs.differentiable.edit_image --zoom 4
    python -m dllabs.labs.differentiable.edit_image --edit delete
    python -m dllabs.labs.differentiable.edit_image --edit move
    python -m dllabs.labs.differentiable.edit_image --edit enlarge --zoom 4

--zoom Z   render the same Gaussians on a grid Z times finer. The target picture is given by a formula,
           so the truth at that resolution is known. The result is compared with enlarging the
           64 x 64 pixels, and with enlarging a small picture that takes as much storage as the Gaussians.
--edit     select the Gaussians whose centre lies in the disc in the middle and delete them, move them
           to the right, or enlarge them about the centre

Before you run it: the Gaussians were fitted to 64 x 64 pixels and never saw anything finer. Rendered
at 256 x 256, will they be closer to the true picture than the enlarged pixels are?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.fields import signals
from dllabs.inverse.render import Blobs
from dllabs.viz import images

SIZE = 64


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--blobs", type=int, default=100)
    p.add_argument("--zoom", type=int, default=1)
    p.add_argument("--edit", default=None, choices=("delete", "move", "enlarge"))
    p.add_argument("--iterations", type=int, default=400)
    return p.parse_args(argv)


def true_picture(size: int) -> torch.Tensor:
    return ((signals.image(signals.grid(size)) + 1.5) / 3).reshape(size, size)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "edit_image")
    target = true_picture(SIZE).to(device)
    scene = Blobs(args.blobs, seed=args.seed).to(device)
    opt = torch.optim.Adam(scene.parameters(), lr=0.02)
    for _ in range(args.iterations):
        loss = ((scene.picture(SIZE) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    big = SIZE * args.zoom
    with torch.no_grad():
        fitted = scene.picture(SIZE)
        results = {"fit_db": signals.psnr(fitted, target)}
        pictures = {"target (64 x 64)": target, f"{args.blobs} Gaussians": fitted}
        print(f"{args.blobs} Gaussians ({6 * args.blobs} parameters) fitted to {SIZE} x {SIZE} pixels: {results['fit_db']:.1f} dB   device: {device}")
        if args.zoom > 1:
            truth = true_picture(big).to(device)
            enlarged = torch.nn.functional.interpolate(target[None, None], size=(big, big), mode="bilinear", align_corners=True)[0, 0]
            side = round((6 * args.blobs) ** 0.5)                              # a small picture stored in about as many numbers as the Gaussians
            small = torch.nn.functional.interpolate(true_picture(side).to(device)[None, None], size=(big, big), mode="bilinear", align_corners=True)[0, 0]
            results["blobs_at_zoom_db"], results["pixels_enlarged_db"], results["same_storage_pixels_db"] = signals.psnr(scene.picture(big), truth), signals.psnr(enlarged, truth), signals.psnr(small, truth)
            pictures[f"pixels enlarged x{args.zoom}"], pictures[f"{side} x {side} enlarged (same storage)"], pictures[f"Gaussians rendered x{args.zoom}"] = enlarged, small, scene.picture(big)
            print(f"against the true picture at {big} x {big}:")
            print(f"  the 64 x 64 pixels, enlarged ({SIZE * SIZE:,} numbers):   {results['pixels_enlarged_db']:.1f} dB")
            print(f"  a {side} x {side} picture, enlarged ({side * side} numbers):     {results['same_storage_pixels_db']:.1f} dB")
            print(f"  the Gaussians, rendered finer ({6 * args.blobs} numbers):   {results['blobs_at_zoom_db']:.1f} dB")
        if args.edit:
            chosen = scene.inside()
            region = (signals.grid(SIZE).to(device).norm(dim=1) < 0.55).reshape(SIZE, SIZE)
            scene.edit(chosen, args.edit)
            edited = scene.picture(SIZE)
            change = (edited - fitted).abs()
            results.update(blobs_selected=int(chosen.sum()), change_inside=change[region].mean().item(), change_outside=change[~region].mean().item())
            pictures[f"after '{args.edit}'"] = scene.picture(big)
            print(f"edit: {args.edit}   Gaussians selected (centre inside the disc): {int(chosen.sum())} of {args.blobs}")
            print(f"  average change of a pixel inside the disc:  {results['change_inside']:.3f}")
            print(f"  average change of a pixel outside the disc: {results['change_outside']:.3f}")
    images.panels({k: v.clamp(0, 1) for k, v in pictures.items()}, run.path("edited.png"))
    return run.finish({k: (round(v, 4) if isinstance(v, float) else v) for k, v in results.items()})


if __name__ == "__main__":
    main()
