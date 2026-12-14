"""Module M2 of "Inductive bias": order does not matter.

The input is a SET of ten numbers; the target is the sum of their squares. The order in which the
numbers are listed carries no information. Two models:

    --model dense   an ordinary network that reads the ten numbers as a list
    --model sum     apply one small network to each number, add up the results, apply a final layer
                    (Zaheer et al., 2017)

    python -m dllabs.labs.inductive_bias.sets --model dense --n-train 30
    python -m dllabs.labs.inductive_bias.sets --model sum --n-train 30
    python -m dllabs.labs.inductive_bias.sets --model dense --n-train 1000

Before you run it: with only 30 training sets, which model will work? And which one can be given
a set of 20 numbers?
"""
import torch
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.models.mlp import MLP


class SumOverElements(nn.Module):
    def __init__(self):
        super().__init__()
        self.each = MLP(1, 32, width=64, depth=1)
        self.final = nn.Linear(32, 1)

    def forward(self, numbers: torch.Tensor) -> torch.Tensor:          # (batch, any number of elements)
        return self.final(self.each(numbers.unsqueeze(-1)).sum(dim=1))


def sets(n: int, size: int, generator: torch.Generator):
    numbers = torch.rand(n, size, generator=generator)
    return numbers, (numbers ** 2).sum(dim=1, keepdim=True)


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--model", default="sum", choices=("dense", "sum"))
    p.add_argument("--n-train", type=int, default=30)
    p.add_argument("--train-steps", type=int, default=3000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "sets")
    g = torch.Generator().manual_seed(args.seed + 10)
    numbers, targets = (t.to(device) for t in sets(args.n_train, 10, g))
    model = (SumOverElements() if args.model == "sum" else MLP(10, 1, width=128, depth=2)).to(device)

    def loss_fn(step):
        chosen = torch.randint(0, args.n_train, (min(128, args.n_train),), device=device)
        return ((model(numbers[chosen]) - targets[chosen]) ** 2).mean()
    run_steps(model.parameters(), loss_fn, args.train_steps, lr=2e-3, on_log=lambda s, l: run.log(step=s, loss=round(l, 6)))

    test_numbers, test_targets = (t.to(device) for t in sets(5000, 10, torch.Generator().manual_seed(2)))
    with torch.no_grad():
        # Each set gets its own new order, and the answer for the reordered set is compared with the answer for the set itself.
        order = torch.rand(test_numbers.shape[:2], generator=torch.Generator().manual_seed(4)).argsort(dim=1).to(device)
        reordered = torch.gather(test_numbers, 1, order)
        metrics = {"error on new sets of 10": ((model(test_numbers) - test_targets) ** 2).mean().item(),
                   "change of the answer when a set is reordered": ((model(reordered) - model(test_numbers)) ** 2).mean().item()}
        if args.model == "sum":
            big_numbers, big_targets = (t.to(device) for t in sets(5000, 20, torch.Generator().manual_seed(3)))
            metrics["error on sets of 20"] = ((model(big_numbers) - big_targets) ** 2).mean().item()
    print(f"model: {args.model}   training sets: {args.n_train}   device: {device}")
    print(f"(always predicting the average would score {test_targets.var().item():.3f})")
    for name, value in metrics.items():
        print(f"  {name:46s} {value:.4f}")
    if args.model == "dense":
        print("  a dense network on a list of 10 cannot be given 20 numbers at all")
    return run.finish({k: round(v, 5) for k, v in metrics.items()} | {"variance_of_target": round(test_targets.var().item(), 4)})


if __name__ == "__main__":
    main()
