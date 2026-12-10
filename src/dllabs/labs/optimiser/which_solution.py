"""Part 1 (and module M2): many solutions fit. Which one do you get?

20 equations, 100 unknowns. Infinitely many weight vectors solve the training problem exactly.
The true answer uses only 5 of the unknowns. Several optimisers are run until the training loss
is zero, and their solutions are compared.

    python -m dllabs.labs.optimiser.which_solution
    python -m dllabs.labs.optimiser.which_solution --with-sign-descent        (module M2)
    python -m dllabs.labs.optimiser.which_solution --with-sgd                 (Part 1, extra)

Every run uses all 20 examples at every step (full-batch). --with-sgd adds stochastic gradient
descent from zero: each step uses a random batch of 4 of the 20 examples.

Before you run it: all runs reach zero training loss. Do they find the same solution? Which one
is best on new data?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.optim import problems, updates
from dllabs.viz.curves import weight_bars


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--large-start", type=float, default=1.0, help="size of the random starting weights in the 'large start' run")
    p.add_argument("--with-sign-descent", action="store_true")
    p.add_argument("--with-sgd", action="store_true", help="add stochastic gradient descent from zero, on random batches")
    p.add_argument("--batch-size", type=int, default=4, help="examples per step of the --with-sgd run")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "which_solution")
    A, b, A_test, b_test, smallest, truth = problems.underdetermined_regression(seed=args.seed, with_truth=True)
    loss = lambda w: ((A @ w - b) ** 2).mean()
    zero = torch.zeros(A.shape[1])
    large = args.large_start * torch.randn(A.shape[1], generator=torch.Generator().manual_seed(args.seed + 1))
    runs = {"gradient descent from zero": (updates.descent(0.01), zero),
            "gradient descent from a large random start": (updates.descent(0.01), large),
            "Adam from zero": (updates.adam(0.01), zero)}
    if args.with_sgd:
        batches = torch.Generator().manual_seed(args.seed + 2)
        def batch_loss(w):
            pick = torch.randperm(A.shape[0], generator=batches)[: args.batch_size]
            return ((A[pick] @ w - b[pick]) ** 2).mean()
        runs[f"stochastic descent from zero, batch {args.batch_size}"] = (updates.descent(0.01), zero, batch_loss)
    if args.with_sign_descent:
        runs["sign descent from zero"] = (updates.sign_descent(0.01), zero)
        args.steps = max(args.steps, 20000)

    describe = lambda w: {"training loss": loss(w).item(), "size": w.norm().item(), "distance to the smallest solution": (w - smallest).norm().item(),
                          "test error": ((A_test @ w - b_test) ** 2).mean().item()}
    rows = {"no training (all weights zero)": describe(zero),                 # the baseline: a solution is good only if it beats this
            "the smallest solution (computed directly)": describe(smallest)}
    found = {}
    for name, (rule, w0, *own_loss) in runs.items():
        found[name] = updates.minimise(own_loss[0] if own_loss else loss, w0, rule, args.steps)
        rows[name] = describe(found[name])
    weight_bars(run.path("weights.png"), {"the rule that made the targets": truth, **found})
    print(f"{A.shape[0]} equations, {A.shape[1]} unknowns, {args.steps} steps")
    print(f"{'':44s}{'train loss':>12s}{'size':>8s}{'distance':>10s}{'test error':>12s}")
    for name, r in rows.items():
        print(f"  {name:42s}{r['training loss']:12.1e}{r['size']:8.2f}{r['distance to the smallest solution']:10.2f}{r['test error']:12.2f}")
    return run.finish({name: {k: (float(f"{v:.2e}") if k == "training loss" else round(v, 3)) for k, v in r.items()} for name, r in rows.items()})


if __name__ == "__main__":
    main()
