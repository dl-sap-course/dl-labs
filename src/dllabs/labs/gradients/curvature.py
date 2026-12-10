"""Module M1: how sharp is the minimum?

The shipped classifier has about 20,000 weights, so its Hessian (the table of all second
derivatives of the loss) would have 400 million entries. Its largest eigenvalue, the curvature in
the most curved direction, can still be found. How, without the table? Read
`hessian_vector_product` in `dllabs/grads/double_backprop.py`.

    python -m dllabs.labs.gradients.curvature
    python -m dllabs.labs.gradients.curvature --iterations 5

Before you run it with --iterations 5: will the printed curvature be larger, about the same, or
smaller than with the default 20? The estimate is v . H v for the current unit vector v.
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters
from dllabs.data import digits
from dllabs.grads import double_backprop
from dllabs.labs.gradients.train_classifier import load


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--n", type=int, default=500, help="examples the loss is computed on")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "curvature")
    model = load(device)
    x, y = digits.subset(args.n, seed=0)
    x, y = x.to(device), y.to(device)
    value = double_backprop.largest_curvature(lambda: F.cross_entropy(model(x), y), model.parameters(), args.iterations, torch.Generator().manual_seed(args.seed))
    n = count_parameters(model)
    print(f"weights: {n:,}   a full Hessian would have {n * n:,} entries   device: {device}")
    print(f"largest curvature of the loss, after {args.iterations} Hessian-vector products: {value:.2f}")
    print(f"plain gradient descent would be unstable here for learning rates above 2 / {value:.2f} = {2 / value:.3f}")
    return run.finish({"largest_curvature": round(value, 3), "largest_stable_step_size": round(2 / value, 4)})


if __name__ == "__main__":
    main()
