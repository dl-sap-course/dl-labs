"""Part 1: sensitivity, and an attack.

Shows which pixels the shipped digit classifier is sensitive to, then changes every pixel of every
test image by at most --budget in the direction that raises the loss, and measures the accuracy.

    python -m dllabs.labs.gradients.attack --budget 0.1
    python -m dllabs.labs.gradients.attack --budget 0.2
    python -m dllabs.labs.gradients.attack --budget 0.2 --steps 10

Pixel values go from 0 to 1, so a budget of 0.1 changes each pixel by a tenth of its range.
--steps 10 takes ten smaller steps within the same budget.

Before you run it: the convnet of lecture 9.4 kept 68% of the test digits right at budget 0.1 and
17% at 0.2. Will this classifier keep more or less? Will you be able to see the change?
"""
import torch

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import input_grad
from dllabs.labs.gradients.train_classifier import load
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--budget", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--n", type=int, default=1000, help="test images")
    p.add_argument("--checkpoint", default="digit_classifier.pt")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "attack")
    model = load(device, args.checkpoint)
    x, y = digits.subset(args.n, seed=0, split="test")
    x, y = x.to(device), y.to(device)
    attack = input_grad.one_step_attack if args.steps == 1 else (lambda m, a, b, budget: input_grad.multi_step_attack(m, a, b, budget, args.steps))
    attacked = attack(model, x, y, args.budget)
    clean, after = classify.accuracy(model, x.cpu(), y.cpu()), classify.accuracy(model, attacked.cpu(), y.cpu())
    with torch.no_grad():
        new_label = model(attacked[:4]).argmax(dim=1)
    sal = input_grad.saliency(model, x[:4], y[:4])
    pictures = {}
    for i in range(4):
        pictures[f"a {int(y[i])}"] = x[i, 0]
        pictures[f"sensitivity"] = sal[i, 0] / sal[i, 0].max()
        pictures[f"attacked: read as {int(new_label[i])}"] = attacked[i, 0]
        images.panels(dict(pictures), run.path(f"example_{i}.png"))
        pictures = {}

    print(f"budget: {args.budget}   steps: {args.steps}   test images: {args.n}   device: {device}")
    print(f"accuracy on the original images: {clean:.1%}")
    print(f"accuracy on the attacked images: {after:.1%}")
    print(f"largest change to any pixel:     {(attacked - x).abs().max().item():.3f}")
    return run.finish({"clean_accuracy": round(clean, 4), "attacked_accuracy": round(after, 4)})


if __name__ == "__main__":
    main()
