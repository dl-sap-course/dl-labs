"""Module M2 of "Inductive bias with a single example": train the models that think in steps. A slow run: the tied models need a GPU.

The lab ships four checkpoints, so running this is optional.

    python -m dllabs.labs.thinking.train --train-steps 2000                      ("recipe, short": about a minute on a laptop GPU)
    python -m dllabs.labs.thinking.train --train-steps 10500                     ("recipe, long": about five minutes)
    python -m dllabs.labs.thinking.train --train-steps 2000 --no-progressive     (the plain loss only)
    python -m dllabs.labs.thinking.train --untied --length 16 --think-steps 20 --width 64 --train-steps 300 --device cpu

Before you run it: the model is trained on strings of 32 bits with 30 steps of thought. What do
you expect on strings of 64 bits with 30 steps? And with 45?
"""
import random
import time

import torch

from dllabs.common import checkpoints
from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters
from dllabs.data import prefix_sums
from dllabs.recursive import thinker


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--train-steps", type=int, default=2000)
    p.add_argument("--length", type=int, default=32, help="length of the training strings")
    p.add_argument("--think-steps", type=int, default=30, help="steps of thought during training")
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--untied", action="store_true", help="a different block at every step, like an ordinary deep network")
    p.add_argument("--no-progressive", action="store_true", help="train with the plain loss only")
    p.add_argument("--no-recall", action="store_true", help="do not show the input again at every step")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--save", default=None)
    return p.parse_args(argv)


def build(config: dict) -> thinker.Thinker:
    return thinker.Thinker(**config)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "think_train")
    random.seed(args.seed)
    config = {"width": args.width, "tied": not args.untied, "steps": args.think_steps, "recall": not args.no_recall}
    model = build(config).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = thinker.loss_at_the_end if (args.no_progressive or args.untied) else thinker.progressive_loss

    t0 = time.time()
    for step in range(1, args.train_steps + 1):
        bits, answers = prefix_sums.batch(args.batch_size, args.length)
        loss = loss_fn(model, bits.to(device), answers.to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step % 250 == 0 or step == 1:
            run.log(step=step, loss=round(loss.item(), 5))
            print(f"  step {step:6d}   loss {loss.item():.4f}   {time.time() - t0:5.0f} s")
    model.eval()
    g = torch.Generator().manual_seed(1234)
    table = {}
    for length in (args.length, int(1.5 * args.length), 2 * args.length):
        bits, answers = prefix_sums.batch(500, length, g)
        tries = (args.think_steps,) if args.untied else (args.think_steps, int(1.5 * args.think_steps), 100)
        table[f"{length} bits"] = {f"{s} steps": round(thinker.whole_string_accuracy(model, bits.to(device), answers.to(device), s), 3) for s in tries}
    file = checkpoints.save(model, args.save or run.path("model.pt"), config)
    print(f"model: {'untied' if args.untied else 'tied'}   parameters: {count_parameters(model):,}   device: {device}   training time: {time.time() - t0:.0f} s")
    for name, row in table.items():
        print(f"  {name:8s} " + "   ".join(f"{k}: {v:.1%}" for k, v in row.items()))
    print(f"checkpoint written to {file}")
    return run.finish({"whole_string_accuracy": table, "parameters": count_parameters(model), "checkpoint": str(file)})


if __name__ == "__main__":
    main()
