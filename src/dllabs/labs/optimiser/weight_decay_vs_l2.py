"""Module M1: weight decay is not an L2 penalty (Loshchilov and Hutter, 2019).

Two ways to keep weights small:

    L2 penalty     add  (strength / 2) * |w|^2  to the loss; its gradient, strength * w, goes through the optimiser
    weight decay   after the optimiser's step, shrink the weights directly:  w <- w - lr * strength * w

    python -m dllabs.labs.optimiser.weight_decay_vs_l2

Each is run with plain gradient descent and with Adam on the same small regression problem.

Before you run it: with Adam, which of the two ends with the larger weights?
"""
import torch

from dllabs.common.cli import base_parser, start


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--strength", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=3000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "weight_decay_vs_l2")
    g = torch.Generator().manual_seed(args.seed)
    A = torch.randn(200, 20, generator=g) * torch.logspace(-1, 1, 20)          # inputs of very different sizes
    b = A @ torch.randn(20, generator=g)

    def solve(optimiser: str, how: str) -> torch.Tensor:
        w = torch.zeros(20, requires_grad=True)
        decay = args.strength if how == "weight decay" else 0.0
        opt = torch.optim.SGD([w], lr=0.001, weight_decay=decay) if optimiser == "gradient descent" else torch.optim.AdamW([w], lr=0.01, weight_decay=decay)
        for _ in range(args.steps):
            loss = ((A @ w - b) ** 2).mean()
            if how == "L2 penalty":
                loss = loss + 0.5 * args.strength * (w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return w.detach()
    results = {}
    print(f"strength: {args.strength}")
    for optimiser in ("gradient descent", "Adam"):
        penalised, decayed = solve(optimiser, "L2 penalty"), solve(optimiser, "weight decay")
        difference = (penalised - decayed).abs().max().item()
        results[optimiser] = {"largest difference between the two solutions": float(f"{difference:.1e}"), "size with L2 penalty": round(penalised.norm().item(), 3), "size with weight decay": round(decayed.norm().item(), 3)}
        print(f"  {optimiser:18s} largest difference between the two solutions: {difference:.1e}   sizes: {penalised.norm():.2f} (L2 penalty), {decayed.norm():.2f} (weight decay)")
    return run.finish(results)


if __name__ == "__main__":
    main()
