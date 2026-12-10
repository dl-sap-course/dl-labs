"""Differentiate the program, module M2: redraw a digit with a few pen strokes (differentiable vector graphics).

A digit image is approximated by pen strokes: straight lines (4 numbers each: two end points) or
curves (6 numbers each: two end points and a point that pulls the curve towards it). A soft-edged
drawing routine turns the strokes into an image; gradient descent moves the points until the
drawing matches the digit. The result is not an image but a DESCRIPTION that can be edited,
scaled and counted. It is also written as drawing.svg, which a browser or a drawing program opens.
The soft edge is that of Liu et al. (2019, "Soft Rasterizer") and of Mihai and Hare (2021).

    python -m dllabs.labs.differentiable.strokes --strokes 6
    python -m dllabs.labs.differentiable.strokes --strokes 4 --shape curves
    python -m dllabs.labs.differentiable.strokes --strokes 4 --shape curves --learn-width
    python -m dllabs.labs.differentiable.strokes --strokes 6 --softness 0.002
    python -m dllabs.labs.differentiable.strokes --strokes 6 --sharpen

--shape        lines or curves. 6 lines and 4 curves are both described by 24 numbers
--learn-width  the thickness of each stroke is found too (one more number per stroke)
--softness     how blurred the edge of a stroke is. A hard edge is what a real drawing has.
--sharpen      start very blurred (0.09) and sharpen steadily to 0.01 while fitting

Before you run it: why would a perfectly sharp edge make gradient descent useless here?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.fields import signals
from dllabs.inverse import render
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--strokes", type=int, default=6)
    p.add_argument("--shape", default="lines", choices=("lines", "curves"))
    p.add_argument("--learn-width", action="store_true")
    p.add_argument("--softness", type=float, default=0.03)
    p.add_argument("--sharpen", action="store_true")
    p.add_argument("--digit", type=int, default=3, help="which example image to redraw")
    p.add_argument("--iterations", type=int, default=600)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "strokes")
    image, label = digits.subset(20, seed=0)
    target = image[args.digit, 0].to(device)
    points = signals.grid(28).to(device)
    g = torch.Generator().manual_seed(args.seed)
    per_stroke = 4 if args.shape == "lines" else 6
    ends = ((torch.rand(args.strokes, per_stroke, generator=g) - 0.5) * 0.8).to(device).requires_grad_(True)
    width = torch.full((args.strokes,), 0.06, device=device, requires_grad=args.learn_width)
    opt = torch.optim.Adam([ends] + ([width] if args.learn_width else []), lr=0.02)
    routine = render.soft_strokes if args.shape == "lines" else render.soft_curves
    draw = lambda softness: routine(points, ends, width.clamp(min=0.01), softness=softness).reshape(28, 28)
    first = draw(args.softness).detach()
    for step in range(1, args.iterations + 1):
        softness = 0.01 + 0.08 * (1 - step / args.iterations) if args.sharpen else args.softness
        loss = ((draw(softness) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            run.log(step=step, loss=round(loss.item(), 5))
    numbers = (per_stroke + int(args.learn_width)) * args.strokes
    with torch.no_grad():
        sharp = draw(0.002)
        error = ((sharp - target) ** 2).mean().item()
    run.path("drawing.svg").write_text(render.svg(ends.detach(), width.detach().clamp(min=0.01)))
    images.panels({f"a {int(label[args.digit])}: 784 pixels": target, "random strokes at the start": first, f"{args.strokes} {args.shape}: {numbers} numbers": sharp}, run.path("drawing.png"))
    print(f"digit: {int(label[args.digit])}   strokes: {args.strokes} {args.shape}   widths learned: {args.learn_width}   softness while fitting: {'from 0.09 down to 0.01' if args.sharpen else args.softness}   device: {device}")
    print(f"error of the final drawing, redrawn with sharp edges: {error:.4f}   (a blank page scores {(target ** 2).mean().item():.4f})")
    print(f"numbers describing the drawing: {numbers}   (the image has 784)   also written as drawing.svg")
    return run.finish({"error": round(error, 5), "blank_page_error": round((target ** 2).mean().item(), 5), "numbers": numbers})


if __name__ == "__main__":
    main()
