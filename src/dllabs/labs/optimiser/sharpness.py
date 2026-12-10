"""Part 2: does the curvature of the loss stay where it started?

A small network is trained on 500 digits with FULL-batch gradient descent (every step uses all
500), and the largest curvature of the loss is measured along the way and printed next to 2 / s,
with s the learning rate.

    python -m dllabs.labs.optimiser.sharpness --lr 0.5
    python -m dllabs.labs.optimiser.sharpness --lr 0.2 --train-steps 4000
    python -m dllabs.labs.optimiser.sharpness --lr 1.0
    python -m dllabs.labs.optimiser.sharpness --lr 0.5 --batch-size 32        (module: mini-batches)

With --batch-size, each step uses a random batch of that many digits instead of all 500 (stochastic
gradient descent); the sharpness is still measured on the loss over all 500.

Before you run it: during training, will the largest curvature fall, stay put, or rise? And what
does the limit 2 / s have to do with it?
"""
import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import double_backprop
from dllabs.models import classifiers
from dllabs.viz import sequences


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--train-steps", type=int, default=1200)
    p.add_argument("--measure-every", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=None, help="digits per step (default: all 500, full-batch gradient descent)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "sharpness")
    x, y = digits.subset(500, seed=0)
    x, targets = x.to(device), F.one_hot(y, 10).float().to(device)
    model = classifiers.dense(64, nn.Tanh).to(device)
    loss_fn = lambda: ((model(x) - targets) ** 2).mean()                       # squared error, as in Cohen et al. (2021), arXiv 2103.00065
    batches = torch.Generator().manual_seed(args.seed + 1)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    limit, trace = 2 / args.lr, {}
    at_start = double_backprop.largest_curvature(loss_fn, model.parameters(), 15, torch.Generator().manual_seed(0))      # before any step: above or below the limit?
    for step in range(1, args.train_steps + 1):
        if args.batch_size:
            pick = torch.randperm(len(x), generator=batches)[: args.batch_size].to(device)
            loss = ((model(x[pick]) - targets[pick]) ** 2).mean()
        else:
            loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            break
        if step % args.measure_every == 0 or step == 1:
            curvature = double_backprop.largest_curvature(loss_fn, model.parameters(), 15, torch.Generator().manual_seed(0))
            with torch.no_grad():
                full = loss_fn().item()
            trace[step] = {"curvature": round(curvature, 2), "loss": round(full, 4)}
            run.log(step=step, **trace[step])
    with torch.no_grad():
        diverged = not torch.isfinite(loss) or loss_fn().item() > 10
    print(f"{'batch of ' + str(args.batch_size) + ' digits per step' if args.batch_size else 'full batch (all 500 digits per step)'}")
    print(f"learning rate: {args.lr}   stability limit 2 / learning rate: {limit:.2f}   device: {device}")
    print(f"sharpness (largest curvature) before the first step: {at_start:.2f}")
    print(f"{'step':>6s}{'sharpness':>20s}{'loss':>10s}")
    for step, row in trace.items():
        print(f"{step:6d}{row['curvature']:20.2f}{row['loss']:10.4f}")
    if diverged:
        print("training diverged")
    if len(trace) > 1:
        steps = list(trace)
        values = [trace[s]["curvature"] for s in steps]
        sequences.lines(steps, {"sharpness (largest curvature)": values}, run.path("curvature.png"), "training step", "sharpness", title=(f"batches of {args.batch_size}" if args.batch_size else "full-batch gradient descent") + f", learning rate {args.lr:g}",
                        references={f"limit 2 / η = {limit:g}": limit}, ylim=(0, max(max(values), limit) * 1.15))
    end = trace[list(trace)[-1]]["curvature"] if trace else None
    return run.finish({"sharpness at the end": end, "limit": round(limit, 3), "curvature before the first step": round(at_start, 2), "by_step": trace, "diverged": bool(diverged)})


if __name__ == "__main__":
    main()
