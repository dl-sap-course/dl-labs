"""Part 4 (after the diagnosis): train with a penalty on the input gradient, done correctly.

Trains the digit classifier with an extra term in the loss, the squared size of the gradient of
the loss with respect to the input, then attacks it.

    python -m dllabs.labs.gradients.penalty --weight 0
    python -m dllabs.labs.gradients.penalty --weight 1
    python -m dllabs.labs.gradients.penalty --weight 10

Before you run it: as the weight grows, what happens to the accuracy on clean images, and to the
accuracy under attack?
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import double_backprop
from dllabs.labs.gradients.attacked import draw, evaluate
from dllabs.models import classifiers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--weight", type=float, default=1.0, help="weight of the penalty")
    p.add_argument("--train-steps", type=int, default=400)
    p.add_argument("--n-train", type=int, default=10000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "penalty")
    images, labels = digits.subset(args.n_train, seed=0)
    images, labels = images.to(device), labels.to(device)
    model = classifiers.build("conv").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.train_steps + 1):
        chosen = torch.randint(0, len(images), (64,), generator=g).to(device)
        loss = F.cross_entropy(model(images[chosen]), labels[chosen])
        penalty = double_backprop.input_gradient_penalty(model, images[chosen], labels[chosen]) if args.weight > 0 else torch.zeros(())
        total = loss + args.weight * penalty
        opt.zero_grad()
        total.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            run.log(step=step, loss=round(loss.item(), 4), penalty=round(penalty.item(), 5))
    results = evaluate(model, device)
    draw(results, run.path("accuracy.png"), f"penalty --weight {args.weight:g}")
    print(f"penalty weight: {args.weight}   device: {device}")
    for name, value in results.items():
        print(f"  accuracy, {name:22s} {value:.1%}")
    return run.finish({k: round(v, 4) for k, v in results.items()})


if __name__ == "__main__":
    main()
