"""Differentiate the program, module M4: one equation, two roots.

The program here is the shortest there is: square a number. For every x between 0 and 1 we want a
y with y^2 = x. There are two answers, +sqrt(x) and -sqrt(x). A network f(x) is fitted in three ways:

    supervised   from 200 examples (x, y), each with one of the two roots, chosen at random:
                 loss = ( f(x) - y )^2
    program      through the program, with no example of y at all:
                 loss = ( f(x)^2 - x )^2
    flow         flow matching, which learns a velocity field that carries noise to a y for each x: one answer per sample

    python -m dllabs.labs.differentiable.parabola --fit supervised
    python -m dllabs.labs.differentiable.parabola --fit program
    python -m dllabs.labs.differentiable.parabola --fit program --seed 1
    python -m dllabs.labs.differentiable.parabola --fit program --start piecewise
    python -m dllabs.labs.differentiable.parabola --fit flow

--start piecewise   (program only) before training through the program, teach the network +sqrt(x) for
                    x below 0.5 and -sqrt(x) above, so that it starts with both roots
--train-steps N     steps of training through the program or on the examples (flow: --flow-steps)

After the "intro-teaser" of the TUM book Physics-based Deep Learning (Apache-2.0), rewritten.

Before you run it: draw the curve that the supervised fit will return.
"""
import torch
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.flows import flow_matching
from dllabs.flows.ode import euler_integrate
from dllabs.models.mlp import VelocityField
from dllabs.viz import curves

FLOW_XS = (0.05, 0.25, 0.5, 0.9)          # where the flow's samples are counted


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--fit", default="program", choices=("supervised", "program", "flow"))
    p.add_argument("--start", default="plain", choices=("plain", "piecewise"))
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--flow-steps", type=int, default=4000)
    p.add_argument("--examples", type=int, default=200)
    return p.parse_args(argv)


def network(width: int = 128) -> nn.Module:
    """The teaser's network: 1 -> 128 -> 128 -> 1 with ReLU."""
    return nn.Sequential(nn.Linear(1, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))


def program_loss(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """How far f(x) is from being a square root of x: the mean of (f^2 - x)^2."""
    return ((f ** 2 - x) ** 2).mean()


def describe(f: torch.Tensor, xs: torch.Tensor) -> dict:
    """What a curve f on the grid xs looks like: its sign, and how far it is from the nearer root."""
    sign = torch.sign(f)
    nearer = torch.minimum((f - xs.sqrt()).abs(), (f + xs.sqrt()).abs())
    away = xs > 0.1                                                        # near 0 the two roots meet
    share = (sign > 0).float().mean().item()
    return {"share_positive": round(share, 3), "sign_changes": int((sign[1:] != sign[:-1]).sum()),
            "root": "+" if share == 1 else "-" if share == 0 else "both",
            "mean_size": round(f[away].abs().mean().item(), 4),
            "max_error_beyond_0.1": round(nearer[away].max().item(), 4), "mean_error_beyond_0.1": round(nearer[away].mean().item(), 4),
            "max_squared_miss_beyond_0.1": round((f ** 2 - xs)[away].abs().max().item(), 4)}


def fit_network(args, x, y, g, run) -> tuple[nn.Module, dict]:
    model = network()
    xs = torch.linspace(0, 1, 501)
    batch = lambda: torch.randint(len(x), (64,), generator=g)
    extra = {}
    with torch.no_grad():
        extra["start_share_positive"] = describe(model(xs[:, None])[:, 0], xs)["share_positive"]
    if args.fit == "supervised":
        def loss_fn(step):
            i = batch()
            return ((model(x[i]) - y[i]) ** 2).mean()
    else:
        if args.start == "piecewise":                                      # first teach it +sqrt below 0.5 and -sqrt above
            both = torch.where(x < 0.5, 1.0, -1.0) * x.sqrt()
            def teach(step):
                i = batch()
                return ((model(x[i]) - both[i]) ** 2).mean()
            run_steps(model.parameters(), teach, 1000, lr=1e-3)
            with torch.no_grad():
                extra["start_share_positive"] = describe(model(xs[:, None])[:, 0], xs)["share_positive"]

        def loss_fn(step):
            i = batch()
            return program_loss(model(x[i]), x[i])
    final = run_steps(model.parameters(), loss_fn, args.train_steps, lr=1e-3, on_log=lambda s, l: run.log(step=s, loss=round(l, 6)))
    with torch.no_grad():
        result = describe(model(xs[:, None])[:, 0], xs)
        f = model(xs[:, None])[:, 0]
    switches = [round(xs[k + 1].item(), 3) for k in range(len(xs) - 1) if torch.sign(f[k]) != torch.sign(f[k + 1])]
    return model, {**result, **extra, "final_loss": round(final, 6), "sign_changes_at": switches[:10]}


def fit_flow(args, x, y, g, run, device) -> tuple[nn.Module, dict]:
    """Flow matching on the pairs (x, y). The noise point is (x, noise), so the first coordinate has nothing to move."""
    field = VelocityField(dim=2, width=64, depth=3).to(device)

    def sample(n):
        i = torch.randint(len(x), (n,), generator=g)
        return {"x1": torch.cat([x[i], y[i]], 1), "x0": torch.cat([x[i], torch.randn(n, 1, generator=g)], 1)}
    flow_matching.train(field, sample, args.flow_steps, device=device, on_log=lambda s, l: run.log(step=s, loss=round(l, 6)))
    evaluation = torch.Generator().manual_seed(1234)                       # the same noise for every run
    result = {}
    for xq in FLOW_XS:
        start_points = torch.cat([torch.full((2000, 1), xq), torch.randn(2000, 1, generator=evaluation)], 1).to(device)
        ys = euler_integrate(field, start_points, 100)[:, 1].cpu()
        nearer = torch.minimum((ys - xq ** 0.5).abs(), (ys + xq ** 0.5).abs())
        result[f"x={xq:g}"] = {"share_positive": round((ys > 0).float().mean().item(), 3), "mean_error": round(nearer.mean().item(), 4)}
    return field, result


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "parabola")
    g = torch.Generator().manual_seed(args.seed)
    x = torch.rand(args.examples, 1, generator=g)
    y = torch.where(torch.rand(args.examples, 1, generator=g) < 0.5, -1.0, 1.0) * x.sqrt()     # one of the two roots, at random
    grid = torch.linspace(0, 1, 201)
    roots = {"+sqrt(x)": (grid.tolist(), grid.sqrt().tolist()), "-sqrt(x)": (grid.tolist(), (-grid.sqrt()).tolist())}
    print(f"fit: {args.fit}" + (f"   start: {args.start}" if args.fit == "program" else "") + f"   seed: {args.seed}   device: {device}")

    if args.fit == "flow":
        field, result = fit_flow(args, x.to(device), y.to(device), g, run, device)
        show = torch.Generator().manual_seed(4321)
        xq = torch.linspace(0.02, 1, 50).repeat_interleave(40)[:, None]
        ys = euler_integrate(field, torch.cat([xq, torch.randn(len(xq), 1, generator=show)], 1).to(device), 100)[:, 1].cpu()
        curves.curves_and_points(run.path("fit.png"), f"flow matching, seed {args.seed}: 40 samples at each of 50 values of x", roots,
                                 points={"samples": (xq[:, 0].tolist(), ys.tolist())})
        for key, value in result.items():
            print(f"  {key:7s} fraction of samples on the + root: {value['share_positive']:.2f}   mean distance to the nearer root: {value['mean_error']:.3f}")
        print("half of the samples on each root would be 0.50")
        return run.finish(result)

    model, result = fit_network(args, x.to(device), y.to(device), g, run)
    with torch.no_grad():
        f = model(grid[:, None].to(device))[:, 0].cpu()
    curves.curves_and_points(run.path("fit.png"), f"{args.fit}" + (f" ({args.start} start)" if args.fit == "program" else "") + f", seed {args.seed}", roots,
                             curves={"network": (grid.tolist(), f.tolist())},
                             points={"examples": (x[:, 0].tolist(), y[:, 0].tolist())} if args.fit == "supervised" else None)
    if args.fit == "program":
        print(f"before training through the program, the network was positive on {100 * result['start_share_positive']:.0f}% of [0, 1]")
    print(f"after training: positive on {100 * result['share_positive']:.0f}% of [0, 1], {result['sign_changes']} change(s) of sign"
          + (f" (at x = {', '.join(str(s) for s in result['sign_changes_at'])})" if result["sign_changes"] else ""))
    print(f"for x > 0.1: average size of f(x) {result['mean_size']:.3f}   (either root has average size 0.72)")
    print(f"             distance to the nearer root: mean {result['mean_error_beyond_0.1']:.3f}, largest {result['max_error_beyond_0.1']:.3f}")
    return run.finish(result)


if __name__ == "__main__":
    main()
