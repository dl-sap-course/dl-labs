"""Module M2: learn the learning rate, by differentiating through an update step.

One gradient step is itself a computation:  new weights = weights - lr * gradient.  The loss after
that step depends on lr, so it can be differentiated with respect to lr, and lr can be improved by
gradient descent like any other number. This is the idea behind meta-learning (Finn et al., 2017).

    python -m dllabs.labs.gradients.learn_lr
    python -m dllabs.labs.gradients.learn_lr --start 0.6

The problem is a small least-squares regression, for which the largest stable learning rate is known.

Before you run it: starting from a learning rate that is far too small, where will it settle?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--start", type=float, default=0.001, help="initial learning rate")
    p.add_argument("--steps", type=int, default=200)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "learn_lr")
    g = torch.Generator().manual_seed(args.seed)
    A = torch.randn(200, 10, generator=g) * torch.linspace(0.3, 1.5, 10)          # directions with different curvatures
    b = A @ torch.randn(10, generator=g)
    loss = lambda w: ((A @ w - b) ** 2).mean()
    largest_curvature = torch.linalg.eigvalsh(2 * A.T @ A / len(A)).max().item()
    limit = 2 / largest_curvature

    w = torch.zeros(10, requires_grad=True)
    log_lr = torch.tensor(args.start).log().requires_grad_(True)                   # learn the logarithm, so that lr stays positive
    meta_opt = torch.optim.Adam([log_lr], lr=0.05)
    history = []
    for _ in range(args.steps):
        gradient = torch.autograd.grad(loss(w), w, create_graph=True)[0]
        w_after = w - log_lr.exp() * gradient                                      # one training step, kept in the graph
        meta_opt.zero_grad()
        loss(w_after).backward()                                                   # d (loss after the step) / d lr
        meta_opt.step()
        w = w_after.detach().requires_grad_(True)                                  # then actually take the step
        history.append(log_lr.exp().item())
    sequences.lines(list(range(args.steps)), {"learned learning rate": history, "largest stable one": [limit] * args.steps}, run.path("learning_rate.png"), "step", "learning rate", log_y=True)
    print(f"learning rate: started at {args.start}, ended at {history[-1]:.3f}")
    print(f"largest stable learning rate for this problem: {limit:.3f}")
    print(f"final loss: {loss(w).item():.2e}")
    return run.finish({"start": args.start, "final_learning_rate": round(history[-1], 4), "largest_stable": round(limit, 4), "final_loss": float(f"{loss(w).item():.2e}")})


if __name__ == "__main__":
    main()
