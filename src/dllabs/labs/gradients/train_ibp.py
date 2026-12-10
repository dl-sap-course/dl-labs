"""Module M9: train the digit classifier with the certificate in the loss (slow: about 5 minutes).

The lab ships the result (checkpoints/ibp_classifier.pt), so running this is optional.
Same network and the same 10,000 training images as the shipped classifier. The loss mixes the
ordinary cross-entropy with the cross-entropy of the worst case that interval bounds allow
(dllabs/grads/bounds.py). The budget starts at 0 and grows to --budget over the first half of
training, while the weight of the worst case grows from 0 to one half (Gowal et al., 2018, shortened).

    python -m dllabs.labs.gradients.train_ibp
    python -m dllabs.labs.gradients.train_ibp --seed 1 --save my_ibp_classifier.pt

Before you run it: will training with the bound mostly make the network more robust, or mostly make
the bound tighter?
"""
import torch
import torch.nn.functional as F

from dllabs.common import checkpoints, classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import bounds
from dllabs.models import classifiers

FILE = "ibp_classifier.pt"


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--budget", type=float, default=0.1, help="the budget trained for, reached halfway through training")
    p.add_argument("--train-steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--save", default=None)
    return p.parse_args(argv)


def schedule(step: int, steps: int, budget: float) -> tuple[float, float]:
    """Budget and weight of the worst-case loss at a step: 0 for the first tenth, then a ramp to (budget, 0.5) by 60% of training."""
    ramp = min(1.0, max(0.0, (step - steps // 10) / max(1, steps // 2)))
    return budget * ramp, 0.5 * ramp


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "train_ibp")
    images, labels = digits.subset(args.n_train, seed=0)
    images, labels = images.to(device), labels.to(device)
    model = classifiers.build("conv").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(args.seed)
    for step in range(args.train_steps):
        budget, weight = schedule(step, args.train_steps, args.budget)
        chosen = torch.randint(0, len(images), (args.batch_size,), generator=g).to(device)
        x, y = images[chosen], labels[chosen]
        clean = F.cross_entropy(model(x), y)
        worst = bounds.worst_case_loss(model, x, y, budget) if budget > 0 else torch.zeros((), device=device)
        loss = (1 - weight) * clean + weight * worst
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.train_steps - 1:
            run.log(step=step, budget=round(budget, 4), clean_loss=round(clean.item(), 4), worst_case_loss=round(worst.item(), 4))
    model.eval()
    test_images, test_labels = digits.subset(1000, seed=0, split="test")
    clean_accuracy = classify.accuracy(model, test_images, test_labels)
    proven = bounds.certified_accuracy(model, test_images, test_labels, args.budget)
    file = checkpoints.save(model, args.save or run.path("model.pt"), {"kind": "conv"})
    print(f"trained for budget {args.budget}, {args.train_steps} steps   device: {device}")
    print(f"accuracy on 1,000 test images: {clean_accuracy:.1%}")
    print(f"certified at budget {args.budget}:      {proven:.1%}")
    print(f"checkpoint written to {file}")
    return run.finish({"clean_accuracy": round(clean_accuracy, 4), "certified_accuracy": round(proven, 4), "checkpoint": str(file)})


if __name__ == "__main__":
    main()
