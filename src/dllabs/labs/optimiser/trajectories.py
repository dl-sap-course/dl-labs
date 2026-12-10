"""Part 2: learning rate and curvature, on a valley you can draw.

f(x, y) = (25 x^2 + y^2) / 2: steep across (curvature 25), shallow along (curvature 1).
Gradient descent, momentum and Adam start at (1, 1). The script counts the steps each needs to
bring the loss below 0.0001, and draws the paths.

    python -m dllabs.labs.optimiser.trajectories --lr 0.04
    python -m dllabs.labs.optimiser.trajectories --lr 0.076
    python -m dllabs.labs.optimiser.trajectories --lr 0.081

The limit eta < 2 / (largest curvature) is in Lecture 5 notes, section 2.2: 0.08 here. Look at which
side of it 0.076 and 0.081 fall, and at the way descent moves across the valley.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dllabs.viz  # noqa: F401  (the course's picture style)
import torch

from dllabs.common.cli import base_parser, start
from dllabs.optim import problems, updates


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--lr", type=float, default=0.04, help="learning rate of gradient descent (momentum uses a tenth of it)")
    p.add_argument("--adam-lr", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=500)
    return p.parse_args(argv)


def outcome(result, steps: int) -> str:
    if result == "diverges":
        return "diverges"
    return f"reaches the bottom in {result} steps" if isinstance(result, int) else f"not at the bottom after {steps} steps"


def draw(path_png, f, paths: dict, results: dict, steps: int, shown: int = 60, edge: float = 1.3) -> None:
    """One panel per method, side by side, the first 60 steps of each: the valley's level lines, the start, the bottom,
    and the path; a path that leaves the picture stops at its edge, marked as diverging."""
    fig, axes = plt.subplots(1, len(paths), figsize=(3.2 * len(paths), 4.4), layout="constrained", sharey=True)
    grid = torch.linspace(-edge, edge, 200)
    xs, ys = torch.meshgrid(grid, grid, indexing="xy")
    levels = f(torch.stack([xs, ys], dim=-1)).numpy()
    colours = ["#0072B2", "#E69F00", "#009E73"]
    for k, (ax, (name, path)) in enumerate(zip(axes, paths.items())):
        ax.contour(xs.numpy(), ys.numpy(), levels, levels=12, colors="lightgrey", linewidths=0.6)
        path = path[:shown + 1]
        inside = (path.abs() <= edge).all(dim=1)
        leaves = int((~inside).nonzero()[0]) if (~inside).any() else None
        kept = path[:leaves] if leaves is not None else path
        ax.plot(*kept.T.numpy(), marker="o", markersize=2.5, linewidth=0.9, color=colours[k % 3])
        if leaves is not None:
            last = kept[-1].numpy()
            ax.annotate("", xy=tuple(path[leaves].clamp(-edge, edge).numpy()), xytext=tuple(last), arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2))
            ax.text(0, -1.15, f"leaves the picture at step {leaves}", ha="center", color="#D55E00", fontsize=8)
        ax.plot(1, 1, "o", color="black", ms=6, zorder=5)
        ax.text(0.95, 1.12, "start", ha="right", fontsize=8)
        ax.plot(0, 0, "+", color="black", ms=10, mew=1.6, zorder=5)
        ax.set_xlim(-edge, edge)
        ax.set_ylim(-edge, edge)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\n{outcome(results[name], steps)}", fontsize=9, color="#D55E00" if results[name] == "diverges" else "black")
        ax.set_xlabel("x: steep (curvature 25)", fontsize=8)
    axes[0].set_ylabel("y: flat (curvature 1)", fontsize=8)
    fig.suptitle(f"the first {shown} steps on the valley (25 x² + y²) / 2; + marks the bottom", fontsize=9)
    fig.savefig(path_png)
    plt.close(fig)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "trajectories")
    f = problems.valley()
    rules = {f"gradient descent, step {args.lr}": updates.descent(args.lr), f"momentum 0.9, step {args.lr / 10:g}": updates.momentum(args.lr / 10),
             f"Adam, step {args.adam_lr}": updates.adam(args.adam_lr)}
    results, paths = {}, {}
    for name, rule in rules.items():
        _, path = updates.minimise(f, torch.tensor([1.0, 1.0]), rule, args.steps, record=True)
        losses = f(path)
        if not torch.isfinite(losses).all() or losses[-1] > 1e3:
            results[name] = "diverges"
        else:
            reached = (losses < 1e-4).nonzero()
            results[name] = int(reached[0]) if len(reached) else f"more than {args.steps}"
        paths[name] = path

    draw(run.path("paths.png"), f, paths, results, args.steps)
    print("valley with curvatures 25 and 1; plain gradient descent is stable for learning rates below 2 / 25 = 0.08")
    for name, value in results.items():
        print(f"  {name:36s} steps to reach a loss of 0.0001: {value}")
    plain = dict(zip(["gradient descent", "momentum 0.9 (step η / 10)", "Adam"], results.values()))      # the same names on every run, so runs with other steps line up
    return run.finish({"steps_to_reach_1e-4": plain, "stability_limit": 0.08})


if __name__ == "__main__":
    main()
