"""Part 4: train the digit classifier with a penalty on the input gradient, first version.

This script is meant to train the digit classifier with a penalty on the size of the input
gradient, which should make it harder to attack. Run it with a large weight and with weight 0:

    python -m dllabs.labs.gradients.penalty_buggy --weight 10
    python -m dllabs.labs.gradients.penalty_buggy --weight 0

Compare the accuracies of the two runs with what the penalty is meant to do. If it does not do it, with
no error and no warning, look for TWO things wrong in the training loop below; each one alone is enough
to make the penalty useless. Find and fix both.

Hints, if you need them: does the penalty depend on the weights as far as PyTorch can tell? And
how large is it, compared with the loss? If that does not settle it: print the penalty for a batch
of 64 and for a batch of 8. How does it change?
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.labs.gradients.attacked import draw, evaluate
from dllabs.models import classifiers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--weight", type=float, default=10.0)
    p.add_argument("--train-steps", type=int, default=400)
    p.add_argument("--n-train", type=int, default=10000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "penalty_buggy")
    images, labels = digits.subset(args.n_train, seed=0)
    images, labels = images.to(device), labels.to(device)
    model = classifiers.build("conv").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.train_steps + 1):
        chosen = torch.randint(0, len(images), (64,), generator=g).to(device)
        x = images[chosen].clone().requires_grad_(True)
        loss = F.cross_entropy(model(x), labels[chosen])
        input_gradient = torch.autograd.grad(loss, x, retain_graph=True)[0]
        penalty = input_gradient.flatten(1).pow(2).sum(dim=1).mean()
        total = loss + args.weight * penalty
        opt.zero_grad()
        total.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            run.log(step=step, loss=round(loss.item(), 4), penalty=round(penalty.item(), 7))
    results = evaluate(model, device)
    draw(results, run.path("accuracy.png"), f"penalty_buggy --weight {args.weight:g}")
    print(f"penalty weight: {args.weight}   device: {device}")
    for name, value in results.items():
        print(f"  accuracy, {name:22s} {value:.1%}")
    return run.finish({k: round(v, 4) for k, v in results.items()})


if __name__ == "__main__":
    main()
