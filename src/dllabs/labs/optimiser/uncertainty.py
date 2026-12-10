"""Module M7: many solutions fit. Keep several, and let them disagree (ensembles and conformal prediction).

Part 1 showed that many models fit the same training data. Instead of picking one, train several
from different random starts. Where they agree, trust them; where they disagree, the data did not
decide. Conformal prediction then turns any model into intervals with a promised hit rate.

The data: y = sin(3x) plus noise, observed for x between -2 and -0.5 and between 0.5 and 2. There
is a GAP in the middle and nothing beyond 2.

    python -m dllabs.labs.optimiser.uncertainty
    python -m dllabs.labs.optimiser.uncertainty --members 1
    python -m dllabs.labs.optimiser.uncertainty --members 20
    python -m dllabs.labs.optimiser.uncertainty --splits 100 --calibration 50

Three kinds of interval are compared, each asked to contain the truth 90% of the time:
  fixed width          prediction +- q, with q chosen on held-out data (plain conformal prediction)
  scaled by spread     prediction +- q * (disagreement of the members), q chosen the same way
and they are checked in three places: where there was data, in the gap, and outside.

--splits 100 draws 100 fresh calibration sets of
--calibration points each, recomputes the fixed width each time, and measures its hit rate where
there was data. It prints the spread of the 100 hit rates next to the Beta law that theory gives
for it, and draws them in coverage_spread.png.

Before you run it: where will the members disagree most? And will an interval that is right 90%
of the time on held-out data be right 90% of the time in the gap?
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dllabs.viz  # noqa: F401  (the course's picture style)
import torch

from dllabs.common.cli import base_parser, start
from dllabs.metrics import conformal
from dllabs.models.mlp import MLP


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("--train-steps", type=int, default=1500)
    p.add_argument("--calibration", type=int, default=300, help="held-out points used to choose the width of the intervals")
    p.add_argument("--splits", type=int, default=0, help="if above 0: repeat the calibration on this many fresh held-out sets")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "uncertainty")
    g = torch.Generator().manual_seed(args.seed)
    truth = lambda x: torch.sin(3 * x)

    def observed(n, generator=g):                                 # points where data exists, with noisy values
        side = torch.where(torch.rand(n, 1, generator=generator) < 0.5, -1.0, 1.0)
        x = side * (0.5 + 1.5 * torch.rand(n, 1, generator=generator))
        return x, truth(x) + 0.1 * torch.randn(n, 1, generator=generator)
    x_train, y_train = observed(200)
    x_cal, y_cal = observed(args.calibration)                      # held out: used only to choose the width of the intervals
    members = []
    for k in range(args.members):
        torch.manual_seed(args.seed * 1000 + k)                    # the members differ only in their random start
        model = MLP(1, 1, width=64)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(args.train_steps):
            loss = ((model(x_train) - y_train) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        members.append(model)

    @torch.no_grad()
    def predict(x):
        outputs = torch.stack([m(x) for m in members])
        return outputs.mean(dim=0), (outputs.std(dim=0) if args.members > 1 else torch.ones_like(x)) + 1e-3
    mean_cal, spread_cal = predict(x_cal)
    q_fixed = held_out_quantile((y_cal - mean_cal).abs(), args.coverage)
    q_scaled = held_out_quantile((y_cal - mean_cal).abs() / spread_cal, args.coverage)

    regions = {"where there was data": observed(2000), "in the gap": None, "outside": None}
    x_gap = torch.rand(2000, 1, generator=g) - 0.5
    x_out = 2 + torch.rand(2000, 1, generator=g)
    regions["in the gap"] = (x_gap, truth(x_gap) + 0.1 * torch.randn(2000, 1, generator=g))
    regions["outside"] = (x_out, truth(x_out) + 0.1 * torch.randn(2000, 1, generator=g))
    table = {}
    for name, (x, y) in regions.items():
        mean, spread = predict(x)
        error = (y - mean).abs()
        table[name] = {"spread": spread.mean().item(), "error": error.mean().item(),
                       "fixed": (error <= q_fixed).float().mean().item(), "fixed_width": 2 * q_fixed,
                       "scaled": (error <= q_scaled * spread).float().mean().item(), "scaled_width": (2 * q_scaled * spread).mean().item()}

    grid = torch.linspace(-3, 3, 400).unsqueeze(1)
    mean, spread = predict(grid)
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot(grid.numpy(), truth(grid).numpy(), color="black", linewidth=1, label="truth")
    with torch.no_grad():
        for m in members[:10]:
            ax.plot(grid.numpy(), m(grid).numpy(), color="#d1603d", linewidth=0.6, alpha=0.6)
    ax.fill_between(grid.flatten().numpy(), (mean - q_scaled * spread).flatten().numpy(), (mean + q_scaled * spread).flatten().numpy(), color="#3b6fb6", alpha=0.2, label="interval scaled by spread")
    ax.scatter(x_train.numpy(), y_train.numpy(), s=4, color="grey", label="training data")
    ax.set_ylim(-3, 3)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(run.path("predictions.png"))
    plt.close(fig)

    results = {name: {k: round(v, 4) for k, v in r.items()} for name, r in table.items()}
    if args.splits > 0:
        results["spread"] = coverage_spread(args, predict, observed, run)

    print(f"members: {args.members}   intervals asked to contain the truth {args.coverage:.0%} of the time   device: {device}")
    print(f"{'':24s}{'disagreement':>14s}{'error':>8s}{'fixed width: hit rate':>24s}{'scaled by spread: hit rate (width)':>38s}")
    for name, r in table.items():
        print(f"  {name:22s}{r['spread']:14.3f}{r['error']:8.3f}{r['fixed']:17.0%} ({r['fixed_width']:.2f}){r['scaled']:26.0%} ({r['scaled_width']:.2f})")
    if args.splits > 0:
        print_spread(args, results["spread"])
    return run.finish(results)


def held_out_quantile(scores, coverage):
    """The quantile of the held-out scores at level coverage, raised a little for a finite sample."""
    return torch.quantile(scores, min(1.0, coverage * (1 + 1 / len(scores)))).item()


def coverage_spread(args, predict, observed, run, test_points=20000):
    """Recalibrate on --splits fresh held-out sets; measure each fixed width's hit rate where there was data."""
    g = torch.Generator().manual_seed(args.seed + 10_000)        # its own draws, so the table above does not change
    hits = []
    for _ in range(args.splits):
        x_cal, y_cal = observed(args.calibration, g)
        x_test, y_test = observed(test_points, g)
        q = held_out_quantile((y_cal - predict(x_cal)[0]).abs(), args.coverage)
        hits.append(((y_test - predict(x_test)[0]).abs() <= q).float().mean().item())
    hits = torch.tensor(hits)
    spread = {"calibration": args.calibration, "splits": args.splits, "mean": hits.mean().item(), "sd": hits.std().item(),
              "q5": torch.quantile(hits, 0.05).item(), "q50": hits.median().item(), "q95": torch.quantile(hits, 0.95).item(),
              "below_0.85": (hits < 0.85).float().mean().item()}
    law = conformal.hit_rate_law(args.calibration, args.coverage)
    if law is not None:
        a, b = law
        spread.update({"beta": [a, b], "beta_mean": a / (a + b), "beta_sd": conformal.beta_sd(a, b),
                       **{f"beta_q{int(100 * p)}": conformal.beta_quantile(p, a, b) for p in (0.05, 0.5, 0.95)}})

    fig, ax = plt.subplots(figsize=(5, 3.2), layout="constrained")
    ax.hist(hits.numpy(), bins=20, range=(min(0.7, hits.min().item()), 1.0), color="#3b6fb6", alpha=0.7,
            label=f"{args.splits} calibration sets of {args.calibration} points")
    if law is not None:
        for key, style in (("beta_q5", ":"), ("beta_q50", "-"), ("beta_q95", ":")):
            ax.axvline(spread[key], color="black", linestyle=style, linewidth=1)
        ax.plot([], [], color="black", linestyle=":", label=f"Beta({a}, {b}): 5% and 95% points (solid: median)")
    ax.axvline(args.coverage, color="#d1603d", linewidth=1.5, label=f"promised {args.coverage:.0%}")
    ax.set_xlabel("hit rate where there was data")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(run.path("coverage_spread.png"))
    plt.close(fig)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in spread.items()}


def print_spread(args, s):
    print(f"\nfixed width recalibrated on {s['splits']} fresh sets of {s['calibration']} held-out points; hit rate where there was data:")
    print(f"  measured:       5% {s['q5']:.3f}   median {s['q50']:.3f}   95% {s['q95']:.3f}   sd {s['sd']:.3f}   below 85%: {s['below_0.85']:.0%} of the sets")
    if "beta" in s:
        a, b = s["beta"]
        print(f"  Beta({a}, {b}):  5% {s['beta_q5']:.3f}   median {s['beta_q50']:.3f}   95% {s['beta_q95']:.3f}   sd {s['beta_sd']:.3f}   (the law for one calibration set)")


if __name__ == "__main__":
    main()
