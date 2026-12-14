"""Part 5 of "Inductive bias with a single example": a shape as a function, and its gradient with respect to the input.

A signed distance function gives, for every point, the distance to the boundary of a shape:
negative inside, positive outside. The network learns it; differentiating the network with
respect to its INPUT gives the direction away from the shape, which on the boundary is the
surface normal. For a true distance function that gradient has length exactly 1.

    python -m dllabs.labs.parameterisation.fit_sdf --shape keyhole
    python -m dllabs.labs.parameterisation.fit_sdf --shape keyhole --penalty 0.1
    python -m dllabs.labs.parameterisation.fit_sdf --shape keyhole --surface-only
    python -m dllabs.labs.parameterisation.fit_sdf --shape keyhole --surface-only --penalty 0.1
    python -m dllabs.labs.parameterisation.fit_sdf --shape keyhole --surface-only --penalty 1

--penalty       weight of a term that asks for a gradient of length 1 everywhere (the "eikonal" term
                of Gropp et al., 2020, who fit shapes from boundary points with the same weight 0.1).
--surface-only  the network is only told which points lie ON the boundary (distance 0), nothing else.

Before you run --surface-only without a penalty: what will the network learn from boundary points alone?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.fields import signals
from dllabs.models.mlp import MLP
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--shape", default="keyhole", choices=tuple(signals.SHAPES))
    p.add_argument("--penalty", type=float, default=0.0)
    p.add_argument("--surface-only", action="store_true")
    p.add_argument("--n-points", type=int, default=2000, help="training points with a known distance")
    p.add_argument("--train-steps", type=int, default=2000)
    return p.parse_args(argv)


def input_gradient(model, points: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
    points = points.detach().requires_grad_(True)
    return torch.autograd.grad(model(points).sum(), points, create_graph=create_graph)[0]


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "fit_sdf")
    shape = signals.SHAPES[args.shape]
    g = torch.Generator().manual_seed(args.seed)
    if args.surface_only:
        candidates = torch.rand(400000, 2, generator=g) * 2 - 1
        train_points = candidates[shape(candidates).abs() < 0.004][:3000].to(device)       # points very close to the boundary
    else:
        train_points = (torch.rand(args.n_points, 2, generator=g) * 2 - 1).to(device)
    targets = torch.zeros(len(train_points), device=device) if args.surface_only else shape(train_points)
    model = MLP(2, 1).to(device)

    def loss_fn(step):
        chosen = torch.randint(0, len(train_points), (256,), device=device)
        loss = (model(train_points[chosen]).squeeze(1) - targets[chosen]).abs().mean()
        if args.penalty > 0:
            anywhere = torch.rand(256, 2, device=device) * 2 - 1
            loss = loss + args.penalty * ((input_gradient(model, anywhere, create_graph=True).norm(dim=1) - 1) ** 2).mean()
        return loss
    run_steps(model.parameters(), loss_fn, args.train_steps, lr=2e-3, on_log=lambda s, l: run.log(step=s, loss=round(l, 5)))

    test = (torch.rand(5000, 2, generator=torch.Generator().manual_seed(1234)) * 2 - 1).to(device)
    truth = shape(test)
    with torch.no_grad():
        predicted = model(test).squeeze(1)
    gradient = input_gradient(model, test)
    length = gradient.norm(dim=1)
    probe = test.clone().requires_grad_(True)
    true_normal = torch.autograd.grad(shape(probe).sum(), probe)[0]
    near = truth.abs() < 0.05
    metrics = {"error against the true distance": (predicted - truth).abs().mean().item(),
               "error ignoring the sign": (predicted.abs() - truth.abs()).abs().mean().item(),
               "mean length of the input gradient": length.mean().item(),
               "share of points with length within 5% of 1": ((length - 1).abs() < 0.05).float().mean().item(),
               "agreement of normals near the surface": torch.nn.functional.cosine_similarity(gradient[near], true_normal[near], dim=1).mean().item(),
               "share of points called inside": (predicted < 0).float().mean().item(), "true share inside": (truth < 0).float().mean().item()}
    view = signals.grid(160).to(device)
    with torch.no_grad():
        images.panels({"true distance": shape(view).reshape(160, 160), "the network": model(view).squeeze(1).reshape(160, 160),
                       "inside according to the network (blue)": 0.5 - (model(view).squeeze(1) < 0).float().reshape(160, 160)}, run.path("distance.png"), cmap="coolwarm", value_range=(-0.7, 0.7))

    told = "points on the boundary only" if args.surface_only else f"{args.n_points} points with their distance"
    print(f"shape: {args.shape}   the network was given: {told}   unit-gradient penalty: {args.penalty}   device: {device}")
    for name, value in metrics.items():
        print(f"  {name:44s} {value:.3f}")
    return run.finish({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
