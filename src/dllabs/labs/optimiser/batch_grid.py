"""Part 6: do small batches generalise better? One run of a comparison you must design.

Trains a dense digit classifier with plain stochastic gradient descent and reports its test
accuracy, the number of updates it made and the training loss it reached.

    python -m dllabs.labs.optimiser.batch_grid --batch-size 16 --lr 0.1
    python -m dllabs.labs.optimiser.batch_grid --batch-size 256 --lr 0.1
    python -m dllabs.labs.optimiser.batch_grid --batch-size 256 --lr 0.1 --updates N
    python -m dllabs.tools.collect runs/batch_grid --csv grid.csv

By default each run sees every training image 10 times (--epochs 10). --updates fixes the number
of updates instead.

Before you compare two runs: list everything that differs between them.
"""
import torch
import torch.nn.functional as F

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.models import classifiers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--updates", type=int, default=None, help="number of updates; overrides --epochs")
    p.add_argument("--n-train", type=int, default=2000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "batch_grid")
    images, labels = digits.subset(args.n_train, seed=0)
    images, labels = images.to(device), labels.to(device)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    updates = args.updates or args.epochs * args.n_train // args.batch_size
    model = classifiers.dense().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(args.seed)
    for step in range(1, updates + 1):
        chosen = torch.randint(0, args.n_train, (args.batch_size,), generator=g).to(device)
        loss = F.cross_entropy(model(images[chosen]), labels[chosen])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        train_loss = F.cross_entropy(model(images), labels).item()
    accuracy = classify.accuracy(model, test_images, test_labels)
    print(f"batch size: {args.batch_size}   learning rate: {args.lr}   device: {device}")
    print(f"updates made:           {updates}")
    print(f"images processed:       {updates * args.batch_size:,}")
    print(f"training loss reached:  {train_loss:.3f}")
    print(f"test accuracy:          {accuracy:.1%}")
    return run.finish({"test_accuracy": round(accuracy, 4), "train_loss": round(train_loss, 4), "updates": updates, "images_processed": updates * args.batch_size})


if __name__ == "__main__":
    main()
