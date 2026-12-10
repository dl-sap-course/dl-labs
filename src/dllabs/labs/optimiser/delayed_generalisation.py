"""Part 4 and module M6: training and test accuracy of modular addition over a long run.

A small network learns addition modulo 53 from half of all pairs (a, b). The other half is the test set.

    python -m dllabs.labs.optimiser.delayed_generalisation
    python -m dllabs.labs.optimiser.delayed_generalisation --weight-decay 0
    python -m dllabs.labs.optimiser.delayed_generalisation --weight-decay 0.3            (class sweep: 0, 0.1, 0.3, 1, 3, 10)
    python -m dllabs.labs.optimiser.delayed_generalisation --weight-decay 0 --remove-weight-direction     (module M6)

--remove-weight-direction  removes from every gradient its component along the weights themselves
                           (Prieto et al., 2025).

Each run takes about a minute and a half.

Before you run it: training accuracy reaches 100% within 200 steps. What does the test accuracy
do from then until step 5,000?
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.optim import problems
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--weight-decay", type=float, default=1.0)
    p.add_argument("--train-steps", type=int, default=5000)
    p.add_argument("--remove-weight-direction", action="store_true")
    p.add_argument("--modulus", type=int, default=53)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "delayed_generalisation")
    train_pairs, train_labels, test_pairs, test_labels = (t.to(device) for t in problems.modular_addition(args.modulus, seed=args.seed))
    embed = nn.Embedding(args.modulus, 64).to(device)
    net = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, args.modulus)).to(device)
    parameters = list(embed.parameters()) + list(net.parameters())
    scores = lambda pairs: net(embed(pairs).flatten(1))                       # the two numbers' embeddings side by side
    opt = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=args.weight_decay)

    weight_size = lambda: math.sqrt(sum((p * p).sum().item() for p in parameters))
    size_at_start = weight_size()                                             # the size of the weights before training
    trace, fitted_at, generalised_at = {}, None, None
    for step in range(1, args.train_steps + 1):
        loss = F.cross_entropy(scores(train_pairs), train_labels)
        opt.zero_grad()
        loss.backward()
        if args.remove_weight_direction:
            for p in parameters:
                if p.dim() > 1:
                    p.grad -= (p.grad * p).sum() / (p * p).sum() * p              # drop the component of the gradient along the weights themselves
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                train_acc = (scores(train_pairs).argmax(dim=1) == train_labels).float().mean().item()
                test_acc = (scores(test_pairs).argmax(dim=1) == test_labels).float().mean().item()
                largest = scores(train_pairs).abs().max().item()
            trace[step] = {"train": round(train_acc, 4), "test": round(test_acc, 4)}
            run.log(step=step, loss=round(loss.item(), 6), train_accuracy=round(train_acc, 4), test_accuracy=round(test_acc, 4), largest_score=round(largest, 2))
            fitted_at = fitted_at or (step if train_acc > 0.99 else None)
            generalised_at = generalised_at or (step if test_acc > 0.95 else None)
    size = weight_size()
    steps = list(trace)
    sequences.lines(steps, {"training accuracy": [trace[s]["train"] for s in steps], "test accuracy": [trace[s]["test"] for s in steps]}, run.path("accuracy.png"), "training step (log scale)", "accuracy", log_x=True,
                    title=f"addition modulo {args.modulus}, weight decay {args.weight_decay:g}", references={f"chance, 1 in {args.modulus}": 1 / args.modulus}, ylim=(-0.03, 1.05), label_above=True)

    print(f"weight decay: {args.weight_decay}   remove weight direction: {args.remove_weight_direction}   device: {device}")
    print(f"{'step':>6s}{'training':>10s}{'test':>8s}")
    for step in [s for s in steps if s in (200, 1000, 2000, 3000, 4000) or s == steps[-1]]:
        print(f"{step:6d}{trace[step]['train']:10.1%}{trace[step]['test']:8.1%}")
    print(f"training accuracy passed 99% at step {fitted_at};  test accuracy passed 95% at step {generalised_at}")
    print(f"size of the weights at the start: {size_at_start:.1f}, at the end: {size:.1f};  largest score on a training pair: {largest:.1f}")
    return run.finish({"fitted_at_step": fitted_at, "generalised_at_step": generalised_at, "final_train_accuracy": trace[steps[-1]]["train"], "final_test_accuracy": trace[steps[-1]]["test"],
                       "weight_norm": round(size, 2), "weight_norm_at_start": round(size_at_start, 2), "largest_score": round(largest, 2)})


if __name__ == "__main__":
    main()
