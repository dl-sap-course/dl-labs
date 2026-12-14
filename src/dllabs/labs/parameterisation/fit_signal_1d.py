"""Part 1 of "Inductive bias with a single example": which part of a signal does a network learn first?

The target is the average of three sine waves with 1, 4 and 16 periods. During training the
script reports how much of each wave the network has drawn (1.00 = all of it): the network's output is
fitted by least squares with a constant, a straight line and the sines and cosines of the three waves,
and each wave's amplitude in that fit is divided by its amplitude in the target. fit.png draws the
network's output against the target at steps 100, 1,000 and 3,000.

    python -m dllabs.labs.parameterisation.fit_signal_1d --features none
    python -m dllabs.labs.parameterisation.fit_signal_1d --features fourier --scale 30
    python -m dllabs.labs.parameterisation.fit_signal_1d --target triangle --features none      (a triangle wave with 8 teeth)
    python -m dllabs.labs.parameterisation.fit_signal_1d --target triangle --features fourier

--target triangle  fit a triangle wave with 8 teeth, which a 16-unit network can draw exactly but does not learn from a random start.
                   The script then reports the squared error, with the error of a constant beside it.

Before you run it: in which order will the three waves appear?
"""
import matplotlib.pyplot as plt
import torch

import dllabs.viz  # noqa: F401  (the course style for pictures)
from dllabs.bias import triangle_wave
from dllabs.common.cli import base_parser, start
from dllabs.fields import encodings, signals

FREQUENCIES = (1, 4, 16)
SNAPSHOTS = (100, 1000, 3000)


def draw_fits(x, target, snapshots: dict, path, title: str) -> None:
    """One panel per step: the target in grey, the network's output at that step in colour."""
    fig, axes = plt.subplots(len(snapshots), 1, figsize=(6.4, 1.2 + 1.5 * len(snapshots)), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for (step, output), ax, colour in zip(snapshots.items(), axes[:, 0], ("#0072B2", "#D55E00", "#009E73")):
        ax.plot(x, target, color="#999999", linewidth=1.2, label="target")
        ax.plot(x, output, color=colour, linewidth=1.8, label=f"network after {step:,} steps")
        ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")
        ax.set_ylabel("value")
    axes[-1, 0].set_xlabel("x")
    axes[0, 0].set_title(title)
    fig.savefig(path)
    plt.close(fig)


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--features", default="none", choices=encodings.FEATURES)
    p.add_argument("--scale", type=float, default=30.0)
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--target", default="three-sines", choices=("three-sines", "triangle"))
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "fit_signal_1d")
    x = torch.linspace(0, 1, 512, device=device).unsqueeze(1)
    target = signals.three_sines(x, FREQUENCIES) if args.target == "three-sines" else triangle_wave.target(x)
    model = encodings.field(args.features, dim=1, scale=args.scale).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoints_at = [s for s in (10, 30, 100, 300, 1000, 3000, 10000) if s <= args.train_steps]
    recovered, errors, snapshots = {}, {}, {}
    for step in range(1, args.train_steps + 1):
        loss = ((model(x) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in checkpoints_at:
            with torch.no_grad():
                output = model(x)
                recovered[step] = [round(v, 2) for v in signals.amplitudes(output, x, FREQUENCIES, [1 / len(FREQUENCIES)] * len(FREQUENCIES))]
                errors[step] = round(((output - target) ** 2).mean().item(), 5)
        if step in SNAPSHOTS or step == args.train_steps:
            with torch.no_grad():
                snapshots[step] = model(x).flatten().cpu().tolist()
    label = "raw coordinate" if args.features == "none" else f"{args.features} features, scale {args.scale:g}"
    target_name = "three sines (1, 4 and 16 periods)" if args.target == "three-sines" else "triangle wave, 8 teeth"
    draw_fits(x.flatten().cpu().tolist(), target.flatten().cpu().tolist(), dict(sorted(snapshots.items())[-3:]), run.path("fit.png"), f"{target_name}; {label}")

    print(f"features: {args.features if args.features == 'none' else f'{args.features}, scale {args.scale:g}'}   device: {device}")
    if args.target == "triangle":                                                # no three waves to look for: report the error itself
        constant = target.var(unbiased=False).item()
        print(f"target: a triangle wave with 8 teeth   (predicting its mean scores {constant:.3f})")
        print(f"{'step':>8s}{'squared error':>16s}")
        for step, error in errors.items():
            print(f"{step:8d}{error:16.5f}")
        return run.finish({"error_by_step": errors, "error": errors[max(errors)], "constant_error": round(constant, 4)})
    print("how much of each wave the network has drawn (1 = all of it):")
    print(f"{'step':>8s}" + "".join(f"{str(k) + ' periods':>13s}" for k in FREQUENCIES))
    for step, row in recovered.items():
        print(f"{step:8d}" + "".join(f"{v:13.2f}" for v in row))
    return run.finish({"recovered_by_step": recovered, "frequencies": list(FREQUENCIES)})


if __name__ == "__main__":
    main()
