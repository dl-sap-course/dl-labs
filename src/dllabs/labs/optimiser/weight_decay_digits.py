"""Module M5: how much weight decay, on digits? A contrast with modular addition.

A wide dense network is trained on only 500 digit images, with different amounts of weight decay.

    python -m dllabs.labs.optimiser.weight_decay_digits --weight-decay 0
    python -m dllabs.labs.optimiser.weight_decay_digits --weight-decay 3
    python -m dllabs.labs.optimiser.weight_decay_digits --weight-decay 30

Before you run it: how will training and test accuracy change with the weight decay?
"""
import math

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.data import digits
from dllabs.models import classifiers
import torch
import torch.nn.functional as F


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--n-train", type=int, default=500)
    p.add_argument("--train-steps", type=int, default=1500)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "weight_decay_digits")
    images, labels = digits.subset(args.n_train, seed=0)
    images, labels = images.to(device), labels.to(device)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    model = classifiers.dense(512).to(device)
    g = torch.Generator().manual_seed(args.seed)

    def loss_fn(step):
        chosen = torch.randint(0, args.n_train, (64,), generator=g).to(device)
        return F.cross_entropy(model(images[chosen]), labels[chosen])
    run_steps(model.parameters(), loss_fn, args.train_steps, lr=1e-3, weight_decay=args.weight_decay)
    train_acc, test_acc = classify.accuracy(model, images.cpu(), labels.cpu()), classify.accuracy(model, test_images, test_labels)
    size = math.sqrt(sum((p * p).sum().item() for p in model.parameters()))
    print(f"weight decay: {args.weight_decay}   training images: {args.n_train}   device: {device}")
    print(f"training accuracy: {train_acc:.1%}   test accuracy: {test_acc:.1%}   size of the weights: {size:.1f}")
    return run.finish({"train_accuracy": round(train_acc, 4), "test_accuracy": round(test_acc, 4), "weight_norm": round(size, 2)})


if __name__ == "__main__":
    main()
