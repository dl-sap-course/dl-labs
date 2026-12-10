"""Differentiate the program, Part 4: training on a physical law, without data (a physics-informed neural network).

A network u(t) should describe a swinging mass: its acceleration is minus (a constant times) its
position, and it starts at position 1 with speed 0. No measurements are given at all. The loss is
how badly the network violates that law at random moments, plus how badly it misses the start:

    loss = average of ( u''(t) + w^2 u(t) )^2   +   ( u(0) - 1 )^2 + ( u'(0) )^2

The derivatives u' and u'' are taken of the NETWORK, with respect to its input t.

    python -m dllabs.labs.differentiable.pinn --swings 1
    python -m dllabs.labs.differentiable.pinn --swings 6
    python -m dllabs.labs.differentiable.pinn --swings 6 --features fourier
    python -m dllabs.labs.differentiable.pinn --swings 6 --measurements 12
    python -m dllabs.labs.differentiable.pinn --swings 6 --until 0.1667

--swings N        the mass swings N times back and forth between t = 0 and t = 1 (the true answer is cos(2 pi N t))
--features        how the network sees t: raw (none) or through sines and cosines at many frequencies (fourier)
--measurements M  also give the network M measured values of the true motion
--until T         train and judge the network between t = 0 and t = T only, instead of t = 1. The mass swings as fast
                  as before: with --swings 6 --until 0.1667 the network sees the first of the six swings

Before you run it: does the function u = 0 obey the law? Does it meet the initial conditions?
"""
import argparse
import math

import torch

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.fields import encodings
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--swings", type=float, default=1.0)
    p.add_argument("--features", default="none", choices=("none", "fourier"))
    p.add_argument("--measurements", type=int, default=0)
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--until", type=float, default=argparse.SUPPRESS, metavar="T")       # recorded in config.json only when given, so that runs without it stay comparable with older ones
    return p.parse_args(argv)


def derivatives(model, t: torch.Tensor):
    """u, u' and u'' of the network at the times t, each of shape (n, 1)."""
    t = t.requires_grad_(True)
    u = model(t)
    du = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    ddu = torch.autograd.grad(du.sum(), t, create_graph=True)[0]
    return u, du, ddu


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "pinn")
    w = 2 * math.pi * args.swings
    truth = lambda t: torch.cos(w * t)
    model = encodings.field(args.features, dim=1, scale=3.0 * max(1.0, args.swings)).to(device)
    g = torch.Generator().manual_seed(args.seed)
    until = getattr(args, "until", 1.0)                                               # the end of the interval of time
    measured_t = (until * torch.rand(args.measurements, 1, generator=g)).to(device)
    terms = {}                                                                         # the parts of the loss at the last step

    def loss_fn(step):
        u, _, ddu = derivatives(model, until * torch.rand(256, 1, device=device))
        law = ((ddu + w ** 2 * u) ** 2).mean() / w ** 4                       # divided by w^4 so that the term has the size of u^2
        u0, du0, _ = derivatives(model, torch.zeros(1, 1, device=device))
        begin = (u0 - 1).pow(2).sum() + (du0 / w).pow(2).sum()
        data = ((model(measured_t) - truth(measured_t)) ** 2).mean() if args.measurements else 0.0
        terms.update(law=law.item(), start=begin.item(), measurements=data.item() if args.measurements else 0.0)
        return law + begin + data
    final = run_steps(model.parameters(), loss_fn, args.train_steps, lr=1e-3, on_log=lambda s, l: run.log(step=s, loss=round(l, 6)))

    t = torch.linspace(0, until, 500, device=device).unsqueeze(1)
    with torch.no_grad():
        u = model(t)
    error = ((u - truth(t)) ** 2).mean().sqrt().item()
    size = (truth(t) ** 2).mean().sqrt().item()                                        # what predicting 0 everywhere scores
    sequences.lines(t.flatten().tolist(), {"true motion": truth(t).flatten().tolist(), "network": u.flatten().tolist()}, run.path("motion.png"), "time", "position",
                    f"{args.swings:g} swing{'' if args.swings == 1 else 's'}, features: {args.features}, measurements: {args.measurements}" + (f", until t = {until:g}" if until != 1.0 else ""),
                    points={f"the {args.measurements} measurements": (measured_t.flatten().tolist(), truth(measured_t).flatten().tolist())} if args.measurements else None)
    print(f"swings: {args.swings:g}   features: {args.features}   measurements given: {args.measurements}{f'   until t = {until:g}' if until != 1.0 else ''}   device: {device}")
    print(f"final loss (violation of the law and of the initial conditions): {final:.5f}")
    print(f"    of which the law: {terms['law']:.5f}   the initial conditions: {terms['start']:.5f}" + (f"   the measurements: {terms['measurements']:.5f}" if args.measurements else ""))
    print(f"typical error against the true motion:                          {error:.3f}   (the motion itself has size {size:.2f}; predicting 0 everywhere scores {size:.2f})")
    return run.finish({"loss": round(final, 6), "error": round(error, 4), "law_term": round(terms["law"], 6), "start_term": round(terms["start"], 6)})


if __name__ == "__main__":
    main()
