"""Part 1 of "Inductive bias": it exists, but can you find it?

A 16-unit network with hand-written weights draws a triangle wave exactly. Networks of the same
kind are then trained on that wave from a random start.

    python -m dllabs.labs.inductive_bias.represent_vs_learn
    python -m dllabs.labs.inductive_bias.represent_vs_learn --units 512
    python -m dllabs.labs.inductive_bias.represent_vs_learn --deep
    python -m dllabs.labs.inductive_bias.represent_vs_learn --start-near 0.01
    python -m dllabs.labs.inductive_bias.represent_vs_learn --start-near 0.1

--units       hidden units of the one-hidden-layer network that is trained (16 are enough to be exact)
--deep        train a network with 4 layers of 32 units instead
--start-near  start from the hand-written weights with this much relative noise added

Before you run it: the 16-unit solution exists. Will training a 16-unit network find it, or
another one as good?
"""
import torch

from dllabs.bias import triangle_wave
from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--units", type=int, default=16)
    p.add_argument("--deep", action="store_true")
    p.add_argument("--start-near", type=float, default=None)
    p.add_argument("--train-steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=3e-3)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "represent_vs_learn")
    x = torch.linspace(0, 1, 801, device=device).unsqueeze(1)
    wave = triangle_wave.target(x)
    error = lambda m: ((m(x) - wave) ** 2).mean().item()
    exact = triangle_wave.hand_written().to(device)

    if args.start_near is not None:
        model = triangle_wave.hand_written().to(device)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(args.start_near * torch.randn_like(p) * p.abs().clamp(min=0.1))       # noise in proportion to each weight
        described, lr = f"16 units, started from the hand-written weights with {args.start_near:.0%} noise", 1e-3
    elif args.deep:
        model, described, lr = triangle_wave.deep().to(device), "4 layers of 32 units, random start", args.lr
    else:
        model, described, lr = triangle_wave.network(args.units).to(device), f"{args.units} units in one hidden layer, random start", args.lr
    before = error(model)
    run_steps(model.parameters(), lambda s: ((model(x) - wave) ** 2).mean(), args.train_steps, lr=lr, on_log=lambda s, l: run.log(step=s, loss=round(l, 6)))
    after = error(model)
    with torch.no_grad():
        sequences.lines(x.flatten().tolist(), {"triangle wave": wave.flatten().tolist(), "trained network": model(x).flatten().tolist()}, run.path("fit.png"), "x", "value", described)

    print(f"device: {device}")
    print(f"error of the hand-written 16-unit network:  {error(exact):.1e}")
    print(f"error of always predicting the average:     {wave.var().item():.4f}")
    print(f"trained network: {described}")
    print(f"  error before training: {before:.4f}")
    print(f"  error after {args.train_steps} steps: {after:.5f}")
    return run.finish({"hand_written_error": float(f"{error(exact):.1e}"), "constant_error": round(wave.var().item(), 4), "error_before": round(before, 5), "error_after": round(after, 6)})


if __name__ == "__main__":
    main()
