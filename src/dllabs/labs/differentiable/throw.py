"""Differentiate the program, Part 1: find what you cannot see by differentiating through a simulator.

A ball is thrown and simulated step by step (see dllabs/inverse/physics.py). No network is involved.

    python -m dllabs.labs.differentiable.throw --find velocity
    python -m dllabs.labs.differentiable.throw --find physics
    python -m dllabs.labs.differentiable.throw --find velocity --bounce 0.7
    python -m dllabs.labs.differentiable.throw --find velocity --bounce 0.7 --starts 20
    python -m dllabs.labs.differentiable.throw --find velocity --bounce 0.7 --slope-at 7
    python -m dllabs.labs.differentiable.throw --find velocity --bounce 0.7 --impact inside --starts 20 --slope-at 7

--find velocity   which launch velocity makes the ball be at the target after 2 seconds?
--find physics    a flight was observed; how strong are gravity and air drag?
--bounce E        add a floor that reflects the ball; E is the coefficient of restitution, the fraction of its vertical speed it keeps
--starts N        try N different initialisations (starting guesses) and report how many succeed
--impact          where the bounce happens: at the end of the time step in which the ball went through the
                  floor (step), or at the moment of impact inside that step (inside). With 20 starts, inside takes
                  about a minute
--slope-at VY     for the vertical launch speed VY, also print what the gradient says about the miss distance
                  next to the slope of the curve in landscape.png

Before you run it: the simulator has 200 steps. How does gradient descent know which way to
change the launch velocity?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.inverse.physics import simulate, simulate_with_impact_time
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--find", default="velocity", choices=("velocity", "physics"))
    p.add_argument("--bounce", type=float, default=None)
    p.add_argument("--starts", type=int, default=1)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--target", type=float, nargs=2, default=[6.0, 2.0], metavar=("X", "Y"))
    p.add_argument("--impact", default="step", choices=("step", "inside"))
    p.add_argument("--slope-at", type=float, default=None, metavar="VY")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "throw")
    g = torch.Generator().manual_seed(args.seed)
    drag = 0.05

    if args.find == "physics":
        launch = torch.tensor([5.0, 8.0])
        true_gravity, true_drag = 9.81, 0.08
        observed = simulate(launch, true_gravity, true_drag) + 0.02 * torch.randn(201, 2, generator=g)      # a noisy recording of one flight
        unknown = torch.tensor([5.0, 0.0], requires_grad=True)                                               # initial values for gravity and drag
        opt = torch.optim.Adam([unknown], lr=0.05)
        for _ in range(args.iterations):
            loss = ((simulate(launch, unknown[0], unknown[1]) - observed) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print("a flight was recorded (with measurement noise); gravity and drag are found by matching the simulation to it")
        print(f"  gravity: found {unknown[0].item():.3f}   true {true_gravity}")
        print(f"  drag:    found {unknown[1].item():.4f}   true {true_drag}")
        print(f"  remaining mismatch: {loss.item():.5f}   (the noise alone gives about {0.02 ** 2:.5f})")
        return run.finish({"gravity_found": round(unknown[0].item(), 3), "drag_found": round(unknown[1].item(), 4), "mismatch": round(loss.item(), 6)})

    target = torch.tensor(args.target)
    simulator = simulate if args.impact == "step" else simulate_with_impact_time
    miss = lambda v: (simulator(v, drag=drag, bounce=args.bounce)[-1] - target).norm(dim=-1)     # one distance per throw
    first = torch.tensor([3.0, 3.0]).repeat(args.starts, 1)
    if args.starts > 1:
        first = first + 4 * torch.rand(args.starts, 2, generator=g)                              # initialisations between (3, 3) and (7, 7)
    v = first.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=0.1)
    history = []
    for _ in range(args.iterations):                                                             # all initialisations are improved side by side
        distance = miss(v)
        opt.zero_grad()
        (distance ** 2).sum().backward()
        opt.step()
        history.append(distance.detach())
    final = miss(v).detach()
    history = torch.stack(history)
    sequences.lines(list(range(args.iterations)), {f"start ({a:.1f}, {b:.1f})": history[:, k].tolist() for k, (a, b) in enumerate(first[:5].tolist())},
                    run.path("miss_distance.png"), "iteration", "distance from the target at the end", log_y=True)
    # how the miss depends on ONE number, the vertical launch speed, with the horizontal speed fixed
    vertical = torch.linspace(1.0, 16.0, 301)
    with torch.no_grad():
        scan = miss(torch.stack([torch.full_like(vertical, 4.2), vertical], dim=1))
    sequences.lines(vertical.tolist(), {"miss distance": scan.tolist()}, run.path("landscape.png"), "vertical launch speed (horizontal speed 4.2)", "distance from the target at the end")
    valleys = int(((scan[1:-1] < scan[:-2]) & (scan[1:-1] < scan[2:])).sum())
    hits = int((final < 0.05).sum())

    print(f"target: ({target[0]:.1f}, {target[1]:.1f}) after 2 seconds   floor: {'none' if args.bounce is None else f'bounces, keeping {args.bounce:.0%}'}")
    for k in range(min(5, args.starts)):
        print(f"  start ({first[k, 0]:.1f}, {first[k, 1]:.1f})  ->  launch velocity ({v[k, 0].item():.2f}, {v[k, 1].item():.2f}),  misses by {final[k].item():.3f}")
    print(f"{hits} of {args.starts} initialisations end within 0.05 of the target")
    print(f"local minima (valleys) of the miss distance as the vertical launch velocity vy is varied: {valleys}   (among the {len(vertical)} values tried; see landscape.png)")
    numbers = {}                                                                                 # the page shows the first four numbers: the ones each run is about come first
    if args.starts == 1:
        numbers.update(vx_found=round(v[0, 0].item(), 3), vy_found=round(v[0, 1].item(), 3))
    numbers.update({"hits": hits, "starts": args.starts, "best_miss": round(final.min().item(), 4), "valleys_in_landscape": valleys})
    if args.starts == 1:
        numbers = {k: numbers[k] for k in ("vx_found", "vy_found", "best_miss", "hits", "starts", "valleys_in_landscape")}
    if args.slope_at is not None:
        # can the gradient be trusted? Compare it with the slope of the curve, measured with two throws 0.2 either side
        launch = torch.tensor([4.2, args.slope_at], requires_grad=True)
        from_gradient = torch.autograd.grad(miss(launch), launch)[0][1].item()
        with torch.no_grad():
            higher, lower = miss(torch.tensor([[4.2, args.slope_at + 0.2], [4.2, args.slope_at - 0.2]]))
        of_curve = ((higher - lower) / 0.4).item()
        print(f"launch velocity (4.2, {args.slope_at:g}): how does the miss distance change when the vertical launch speed is raised by 1?")
        print(f"  the gradient says:        {from_gradient:+.2f}")
        print(f"  the curve says:           {of_curve:+.2f}   (finite difference: two throws, 0.2 below and 0.2 above)")
        numbers = {"slope_from_gradient": round(from_gradient, 3), "slope_of_curve": round(of_curve, 3), **numbers}
    return run.finish(numbers)


if __name__ == "__main__":
    main()
