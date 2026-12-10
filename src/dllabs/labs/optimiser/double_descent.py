"""Part 3: test error against the number of random features.

100 noisy training points are fitted with more and more random features. Whenever several
solutions fit, the smallest one is taken. No gradient descent: the fit is computed directly.

    python -m dllabs.labs.optimiser.double_descent
    python -m dllabs.labs.optimiser.double_descent --ridge 1
    python -m dllabs.labs.optimiser.double_descent --noise 0
    python -m dllabs.labs.optimiser.double_descent --n-train 200

--noise sets the standard deviation of the noise on the training targets (0.3 by default;
the test targets have none). --n-train sets the number of training points; that number of
features is always among those tried.

Before you run it: draw the test error against the number of features, from 10 to 3,000.
"""
import math

import torch

from dllabs.common.cli import base_parser, start
from dllabs.optim import problems
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--features", type=int, nargs="+", default=[10, 30, 60, 90, 100, 110, 150, 300, 1000, 3000])
    p.add_argument("--ridge", type=float, default=0.0, help="a penalty on the size of the solution (0: none)")
    p.add_argument("--noise", type=float, default=0.3, help="standard deviation of the noise on the training targets")
    p.add_argument("--n-train", type=int, default=100, help="number of training points")
    p.add_argument("--repeats", type=int, default=5, help="random feature sets per size; the median is reported")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "double_descent")
    X, y, X_test, y_test = problems.random_features_regression(n_train=args.n_train, noise=args.noise, seed=args.seed)
    errors = {}
    for p in sorted(set(args.features) | {args.n_train}):
        tries = []
        for repeat in range(args.repeats):
            W = torch.randn(X.shape[1], p, generator=torch.Generator().manual_seed(repeat)) / math.sqrt(X.shape[1])
            F_train, F_test = torch.relu(X @ W), torch.relu(X_test @ W)               # p random features of each point
            if args.ridge > 0:
                weights = torch.linalg.solve(F_train.T @ F_train + args.ridge * torch.eye(p), F_train.T @ y)
            else:
                weights = torch.linalg.pinv(F_train) @ y                              # least squares; the smallest solution when there are many
            tries.append(((F_test @ weights - y_test) ** 2).mean().item())
        errors[p] = sorted(tries)[len(tries) // 2]
    sequences.lines(list(errors), {"test error": list(errors.values())}, run.path("test_error.png"), "number of features F", "test error", log_x=True, log_y=True,
                    title=f"{len(X)} training points, noise {args.noise:g}" + (f", ridge {args.ridge:g}" if args.ridge else ""), marks={f"F = {len(X)}, the number of training points": len(X)})
    print(f"training points: {len(X)}   noise: {args.noise}   ridge penalty: {args.ridge}")
    print(f"{'features':>10s}{'test error':>12s}")
    for p, e in errors.items():
        print(f"{p:10d}{e:12.3f}" + ("   <- as many features as training points" if p == len(X) else ""))
    return run.finish({"test_error_by_features": {str(k): round(v, 4) for k, v in errors.items()}})


if __name__ == "__main__":
    main()
