"""Module M9: a lower bound. Attack the classifier, then prove what no attack can do.

For each budget it prints three accuracies on the same test images:
  clean       no change to the images;
  attacked    after the ten-step attack of Part 1. The attack may miss a better change, so the true
              accuracy under any change within the budget is at most this: an UPPER bound;
  certified   the fraction of images for which interval bounds (dllabs/grads/bounds.py) prove that no
              change within the budget alters the answer: a LOWER bound.
The true accuracy under the worst change lies between the two.

    python -m dllabs.labs.gradients.certify
    python -m dllabs.labs.gradients.certify --checkpoints ibp_classifier.pt --budgets 0.1 0.2

By default it checks the shipped classifier and the one trained with the bound in its loss
(train_ibp; shipped as ibp_classifier.pt). About 45 seconds.

Before you run it: at budget 0.01 the attack leaves about 95% of the shipped classifier's answers
right. What fraction can be proven safe? And at 0.05?
"""
from pathlib import Path

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import bounds, input_grad
from dllabs.labs.gradients.train_classifier import load


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--checkpoints", nargs="+", default=["digit_classifier.pt", "ibp_classifier.pt"])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1])
    p.add_argument("--steps", type=int, default=10, help="steps of the attack")
    p.add_argument("--n", type=int, default=1000, help="test images")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "certify")
    x, y = digits.subset(args.n, seed=0, split="test")
    x, y = x.to(device), y.to(device)
    results = {}
    print(f"test images: {args.n}   attack: {args.steps} steps   device: {device}")
    for checkpoint in args.checkpoints:
        model = load(device, checkpoint)
        name = Path(checkpoint).stem
        clean = classify.accuracy(model, x.cpu(), y.cpu())
        results[f"{name}, clean"] = round(clean, 4)
        print(f"\n{name}: clean {clean:.1%}")
        print(f"{'budget':>8s} {'attacked (at most)':>19s} {'certified (at least)':>21s}")
        for budget in args.budgets:
            attacked = classify.accuracy(model, input_grad.multi_step_attack(model, x, y, budget, args.steps).cpu(), y.cpu())
            proven = bounds.certified_accuracy(model, x, y, budget)
            results[f"{name}, attacked {budget}"], results[f"{name}, certified {budget}"] = round(attacked, 4), round(proven, 4)
            print(f"{budget:8.3f} {attacked:19.1%} {proven:21.1%}")
    return run.finish(results)


if __name__ == "__main__":
    main()
