"""Part 2 and modules of "Inductive bias with a single example": store a picture as a function from coordinates to brightness.

The network sees half of the pixels of a 128 x 128 picture and is scored on the other half.

    python -m dllabs.labs.parameterisation.fit_image --features none
    python -m dllabs.labs.parameterisation.fit_image --features fourier --scale 2
    python -m dllabs.labs.parameterisation.fit_image --features fourier --scale 10
    python -m dllabs.labs.parameterisation.fit_image --features fourier --scale 80
    python -m dllabs.labs.parameterisation.fit_image --features sine --scale 15                  (sine activations)
    python -m dllabs.labs.parameterisation.fit_image --features fourier --scale 30 --ask-elsewhere   (between the pixels)

--scale sets how fast the Fourier features wiggle (or the factor inside the sine activation).
--ask-elsewhere trains on a coarse 64 x 64 grid, then asks the network between the pixels and
outside the square it was trained on. The picture is a formula, so the truth is known everywhere.

Before you run it: what will a plain network (--features none) produce for a picture with a sharp edge?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.fields import encodings, signals
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--features", default="none", choices=encodings.FEATURES)
    p.add_argument("--scale", type=float, default=10.0)
    p.add_argument("--train-steps", type=int, default=800)
    p.add_argument("--ask-elsewhere", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "fit_image")
    model = encodings.field(args.features, scale=args.scale).to(device)
    g = torch.Generator().manual_seed(args.seed)
    if args.ask_elsewhere:
        train_points = signals.grid(64).to(device)                                         # every pixel of a coarse grid
        test_sets = {"on the training grid": train_points, "between the pixels": signals.grid(256).to(device)}
        outside = signals.grid(96, -1.5, 1.5)
        test_sets["outside the square"] = outside[outside.abs().max(dim=1).values > 1.05].to(device)
        steps = max(args.train_steps, 1500)
    else:
        points = signals.grid(128).to(device)
        order = torch.randperm(len(points), generator=g).to(device)
        train_points = points[order[: len(points) // 2]]
        test_sets = {"training pixels": train_points, "held-out pixels": points[order[len(points) // 2:]]}
        steps = args.train_steps
    truth = signals.image(train_points)

    def loss_fn(step):
        chosen = torch.randint(0, len(train_points), (4096,), device=device)
        return ((model(train_points[chosen]) - truth[chosen]) ** 2).mean()
    run_steps(model.parameters(), loss_fn, steps, lr=1e-3, on_log=lambda s, l: run.log(step=s, loss=round(l, 5)))

    with torch.no_grad():
        scores = {name: signals.psnr(model(p), signals.image(p)) for name, p in test_sets.items()}
        view = signals.grid(192, -1.5, 1.5).to(device) if args.ask_elsewhere else signals.grid(128).to(device)
        side = 192 if args.ask_elsewhere else 128
        images.panels({"the picture": signals.image(view).reshape(side, side), "the network": model(view).reshape(side, side)}, run.path("picture.png"), value_range=(-1, 1))
    label = args.features if args.features == "none" else f"{args.features}, scale {args.scale:g}"
    print(f"features: {label}   training steps: {steps}   device: {device}")
    for name, value in scores.items():
        print(f"  quality {name:22s} {value:5.1f} dB")
    return run.finish({"psnr": {k: round(v, 2) for k, v in scores.items()}})


if __name__ == "__main__":
    main()
