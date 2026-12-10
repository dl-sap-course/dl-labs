"""Module M3: seek flat regions (sharpness-aware minimisation, Foret et al., 2020).

An ordinary step uses the gradient where the weights are. A sharpness-aware step first moves the
weights a short distance UPHILL, takes the gradient there, and applies it to the original weights.
It therefore minimises, approximately, the loss of the worst point within the radius.

    python -m dllabs.labs.optimiser.flat_minima --radius 0
    python -m dllabs.labs.optimiser.flat_minima --radius 0.05
    python -m dllabs.labs.optimiser.flat_minima --radius 0.2

Before you run it: what will happen to the largest curvature at the end of training as the radius grows?
"""
import math

import torch
import torch.nn.functional as F

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import double_backprop
from dllabs.models import classifiers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--radius", type=float, default=0.05, help="how far uphill to look (0: ordinary training)")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--updates", type=int, default=1250)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "flat_minima")
    images, labels = digits.subset(2000, seed=0)
    images, labels = images.to(device), labels.to(device)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    model = classifiers.dense().to(device)
    parameters = list(model.parameters())
    g = torch.Generator().manual_seed(args.seed)
    for _ in range(args.updates):
        chosen = torch.randint(0, len(images), (64,), generator=g).to(device)
        batch_loss = lambda: F.cross_entropy(model(images[chosen]), labels[chosen])
        gradient = torch.autograd.grad(batch_loss(), parameters)
        if args.radius > 0:
            size = math.sqrt(sum((a * a).sum().item() for a in gradient)) + 1e-12
            with torch.no_grad():
                for p, a in zip(parameters, gradient):
                    p += args.radius * a / size                    # a short move uphill
            gradient_there = torch.autograd.grad(batch_loss(), parameters)
            with torch.no_grad():
                for p, a in zip(parameters, gradient):
                    p -= args.radius * a / size                    # back to where we were
            gradient = gradient_there
        with torch.no_grad():
            for p, a in zip(parameters, gradient):
                p -= args.lr * a
    curvature = double_backprop.largest_curvature(lambda: F.cross_entropy(model(images[:500]), labels[:500]), parameters, 20, torch.Generator().manual_seed(0))
    with torch.no_grad():
        train_loss = F.cross_entropy(model(images), labels).item()
    accuracy = classify.accuracy(model, test_images, test_labels)
    print(f"radius: {args.radius}   device: {device}")
    print(f"training loss:                {train_loss:.4f}")
    print(f"largest curvature at the end: {curvature:.2f}")
    print(f"test accuracy:                {accuracy:.1%}")
    return run.finish({"train_loss": round(train_loss, 4), "largest_curvature": round(curvature, 3), "test_accuracy": round(accuracy, 4)})


if __name__ == "__main__":
    main()
