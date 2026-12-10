"""Differentiate the program, module M5: gradients through chaos.

A double pendulum (``dllabs/inverse/pendulum.py``) is released from rest. Without --fit, the run
measures how much the position of the tip at time T depends on the starting angle of the first rod:
the gradient d tip(T) / d angle, for T from 0 to 20 seconds, from a regular start and from a chaotic
one. It draws gradient.png (log scale), and at 10 s compares the gradient with two throws a small
step either side, for several steps.

With --fit, the starting angle is unknown and is recovered from 8 seconds of recorded tip positions,
by gradient descent (Adam) through the simulator, from 5 initialisations within 0.2 rad of the truth:

    direct            the loss on the whole 8 s from the first iteration
    grow              the loss on the first H seconds, H growing 0.5, 1, 2, 4, 6, 8 s (25 iterations each)
    grow-and-shrink   the same, and Adam's step divided by 4 at each stage

    python -m dllabs.labs.differentiable.chaos
    python -m dllabs.labs.differentiable.chaos --fit direct
    python -m dllabs.labs.differentiable.chaos --fit direct --start regular
    python -m dllabs.labs.differentiable.chaos --fit grow
    python -m dllabs.labs.differentiable.chaos --fit grow-and-shrink

An initialisation counts as found when it ends within 0.001 rad of the true angle; the run also counts those within 0.01. --seed draws other initialisations.
The direct fit gets as many simulator steps as the growing horizon uses in all (67 iterations).

After the double-pendulum notebook of MIT 18.063 (2026) and Metz et al. (2021, arXiv 2111.05803); rewritten.

Before you run it: from the chaotic start, will the gradient after 20 s be about as large as after
10 s, twice as large, or something else?
"""
import time

import torch

from dllabs.common.cli import base_parser, start
from dllabs.inverse import pendulum
from dllabs.viz import sequences

STAGES = (0.5, 1, 2, 4, 6, 8)                 # seconds of recording used by the growing horizon
PER_STAGE = 25
FOUND = 1e-3


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--fit", default=None, choices=("direct", "grow", "grow-and-shrink"))
    p.add_argument("--start", default="chaotic", choices=("chaotic", "regular"))
    p.add_argument("--dt", type=float, default=0.05, help="time step of the simulator in seconds (default 0.05)")
    p.add_argument("--lr", type=float, default=0.01)
    return p.parse_args(argv)


def gradient_sizes(angles: tuple, seconds: float, dt: float) -> torch.Tensor:
    """|d tip(t) / d first angle| at every step up to ``seconds``, in one forward-mode pass."""
    first, second = angles
    _, tangent = torch.func.jvp(lambda a: pendulum.swing(a, second, round(seconds / dt), dt), (torch.tensor([first], dtype=torch.float64),),
                                (torch.ones(1, dtype=torch.float64),))
    return tangent[:, 0].norm(dim=-1)


def show_gradient(args, run) -> dict:
    sizes = {name: gradient_sizes(angles, 20.0, args.dt) for name, angles in (("regular", pendulum.REGULAR), ("chaotic", pendulum.CHAOTIC))}
    t = [k * args.dt for k in range(len(sizes["regular"]))]
    sequences.lines(t[::4], {f"{name} start": s[::4].tolist() for name, s in sizes.items()}, run.path("gradient.png"), "horizon T (seconds)",
                    "size of d tip(T) / d starting angle", "Gradient through the simulator, by horizon", log_y=True)
    result = {}
    print("size of the gradient d tip(T) / d starting angle")
    print("  T (s)        " + "".join(f"{T:>12g}" for T in (2, 6, 10, 20)))
    for name, s in sizes.items():
        values = {T: s[round(T / args.dt)].item() for T in (2, 6, 10, 20)}
        result[name] = {f"T={T}": float(f"{v:.3g}") for T, v in values.items()}
        print(f"  {name:12s} " + "".join(f"{v:12.3g}" for v in values.values()))

    first, second = pendulum.CHAOTIC                                    # at 10 s: the gradient against pairs of throws
    steps = round(10 / args.dt)
    a = torch.tensor([first], dtype=torch.float64, requires_grad=True)
    by_gradient = torch.autograd.grad(pendulum.swing(a, second, steps, args.dt)[-1, 0, 0], a)[0].item()
    print(f"chaotic start, T = 10 s: d (tip x) / d angle by the gradient: {by_gradient:.4g}")
    pairs = {}
    with torch.no_grad():
        for h in (1e-2, 1e-4, 1e-6, 1e-8):
            ends = pendulum.swing(torch.tensor([first + h, first - h], dtype=torch.float64), second, steps, args.dt)[-1, :, 0]
            pairs[f"{h:g}"] = float(f"{((ends[0] - ends[1]) / (2 * h)).item():.4g}")
            print(f"    finite difference, two throws {h:g} rad either side:   {pairs[f'{h:g}']:.4g}")
    result["at_10s"] = {"gradient": float(f"{by_gradient:.4g}"), "two_throws": pairs}
    return result


def fit(args, run) -> dict:
    first, second = pendulum.CHAOTIC if args.start == "chaotic" else pendulum.REGULAR
    total = round(STAGES[-1] / args.dt)
    recorded = pendulum.swing(torch.tensor([first], dtype=torch.float64), second, total, args.dt)[:, 0]       # (steps + 1, 2)
    guesses = first + 0.4 * torch.rand(5, generator=torch.Generator().manual_seed(args.seed), dtype=torch.float64) - 0.2
    angle = guesses.clone().requires_grad_(True)                     # five initialisations side by side; Adam treats each number separately
    opt = torch.optim.Adam([angle], lr=args.lr)
    simulated = sum(PER_STAGE * round(H / args.dt) for H in STAGES)
    iterations = PER_STAGE * len(STAGES) if args.fit != "direct" else round(simulated / total)     # direct: the same number of simulator steps
    errors, began = [], time.time()
    for it in range(iterations):
        stage = min(it // PER_STAGE, len(STAGES) - 1)
        horizon = STAGES[-1] if args.fit == "direct" else STAGES[stage]
        if args.fit == "grow-and-shrink":
            for group in opt.param_groups:
                group["lr"] = 2 * args.lr * 0.25 ** stage
        steps = round(horizon / args.dt)
        loss = ((pendulum.swing(angle, second, steps, args.dt) - recorded[: steps + 1, None]) ** 2).sum(-1).mean(0)     # one loss per guess
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        errors.append((angle.detach() - first).abs())
        run.log(iteration=it + 1, horizon=horizon, worst_error=round(errors[-1].max().item(), 8))
    final = errors[-1]
    sequences.lines(list(range(1, iterations + 1)), {f"guess {k + 1}": [max(e[k].item(), 1e-9) for e in errors] for k in range(5)}, run.path("fit.png"),
                    "iteration", "distance to the true angle (rad)", f"{args.fit}, {args.start} start, seed {args.seed}", log_y=True)
    found, near = int((final < FOUND).sum()), int((final < 10 * FOUND).sum())
    print(f"fit: {args.fit}   start: {args.start}   {iterations} iterations   recording: 8 s at steps of {args.dt:g} s")
    for k in range(5):
        print(f"  initialisation {k + 1}: started {abs(guesses[k].item() - first):.3f} rad away, ended {final[k].item():.1e} away")
    print(f"found (within {FOUND:g} rad): {found} of 5   within {10 * FOUND:g} rad: {near} of 5   ({time.time() - began:.0f} s)")
    return {"found": found, "within_0.01": near, "final_errors": [float(f"{e:.2e}") for e in final.tolist()], "iterations": iterations}


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "chaos")                             # the simulator runs on the CPU, in float64
    return run.finish(fit(args, run) if args.fit else show_gradient(args, run))


if __name__ == "__main__":
    main()
