"""Module M5 (audit) of "Inductive bias": "this new network beats the MLP". Does it?

In 2024 Kolmogorov-Arnold networks (KAN) were announced as an alternative to the ordinary network
(MLP): every connection carries its own learned curve instead of one number. This script compares
the two, matched by width or by number of parameters, on two tasks.

    python -m dllabs.labs.inductive_bias.kan_audit --task formula --match width
    python -m dllabs.labs.inductive_bias.kan_audit --task formula --match parameters
    python -m dllabs.labs.inductive_bias.kan_audit --task digits --match width
    python -m dllabs.labs.inductive_bias.kan_audit --task digits --match parameters

--task formula      learn y = exp(sin(pi x1) + x2^2) from 1,000 points: a formula made of one-variable curves
--task digits       classify digit images (2,000 for training)
--match width       both networks have the same number of hidden units
--match parameters  the MLP is widened until it has as many numbers to learn as the KAN
--mlp-layers 2      the MLP gets two hidden layers instead of one
--train-steps N     train both for N steps (default 2,000)

Before you run it: what could make a comparison between the two unfair?
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters, run_steps
from dllabs.data import digits
from dllabs.models.kan import kan


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--task", default="formula", choices=("formula", "digits"))
    p.add_argument("--match", default="width", choices=("width", "parameters"))
    p.add_argument("--mlp-layers", type=int, default=1, choices=(1, 2))
    p.add_argument("--train-steps", type=int, default=2000)
    return p.parse_args(argv)


def mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1])


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "kan_audit")
    g = torch.Generator().manual_seed(args.seed)
    if args.task == "formula":
        formula = lambda x: torch.exp(torch.sin(math.pi * x[:, :1]) + x[:, 1:] ** 2)
        x_train, x_test = torch.rand(1000, 2, generator=g) * 2 - 1, torch.rand(2000, 2, generator=g) * 2 - 1
        y_train, y_test = formula(x_train), formula(x_test)
        sizes, loss_of, lr = [2, 5, 1], lambda out, y: ((out - y) ** 2).mean(), 1e-2
        score = lambda model: ((model(x_test.to(device)) - y_test.to(device)) ** 2).mean().sqrt().item()
        unit = "typical error on new points (lower is better)"
    else:
        (x_train, y_train), (x_test, y_test) = digits.subset(2000, seed=args.seed), digits.subset(2000, seed=0, split="test")
        x_train, x_test = x_train.flatten(1) * 2 - 1, x_test.flatten(1) * 2 - 1
        sizes, loss_of, lr = [784, 16, 10], F.cross_entropy, 2e-3
        score = lambda model: (model(x_test.to(device)).argmax(dim=1) == y_test.to(device)).float().mean().item()
        unit = "accuracy on new digits (higher is better)"
    x_train, y_train = x_train.to(device), y_train.to(device)

    torch.manual_seed(args.seed)
    kan_model = kan(sizes).to(device)
    mlp_sizes = [sizes[0]] + [sizes[1]] * args.mlp_layers + [sizes[-1]]
    if args.match == "parameters":                                    # widen the MLP until it has at least as many parameters as the KAN
        while count_parameters(mlp(mlp_sizes)) < count_parameters(kan_model):
            mlp_sizes[1:-1] = [mlp_sizes[1] + 1] * args.mlp_layers
    mlp_model = mlp(mlp_sizes).to(device)
    results = {}
    for name, model in (("KAN", kan_model), ("MLP", mlp_model)):
        def loss_fn(step):
            i = torch.randint(0, len(x_train), (128,), generator=g).to(device)
            return loss_of(model(x_train[i]), y_train[i])
        run_steps(model.parameters(), loss_fn, args.train_steps, lr=lr)
        with torch.no_grad():
            results[name] = score(model)
    print(f"task: {args.task}   matched by: {args.match}   device: {device}")
    print(f"  KAN  hidden units {sizes[1]:4d}   parameters {count_parameters(kan_model):7,}   {results['KAN']:.4f}")
    print(f"  MLP  hidden units {mlp_sizes[1]:4d}{' x 2' if args.mlp_layers == 2 else ''}   parameters {count_parameters(mlp_model):7,}   {results['MLP']:.4f}")
    print(f"the number is the {unit}")
    return run.finish({"kan": round(results["KAN"], 5), "mlp": round(results["MLP"], 5), "kan_parameters": count_parameters(kan_model), "mlp_parameters": count_parameters(mlp_model)})


if __name__ == "__main__":
    main()
