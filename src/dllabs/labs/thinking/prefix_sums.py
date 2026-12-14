"""Module M2 of "Inductive bias with a single example": how long should a network think?

Loads a shipped model and runs it on strings of a chosen length with a chosen number of steps.

    python -m dllabs.labs.thinking.prefix_sums --model untied --length 16
    python -m dllabs.labs.thinking.prefix_sums --model untied --length 24
    python -m dllabs.labs.thinking.prefix_sums --model long --length 48 --steps 20 30 40
    python -m dllabs.labs.thinking.prefix_sums --model long --length 64 --steps 30 45 100 300
    python -m dllabs.labs.thinking.prefix_sums --model short --length 64 --steps 30 45 100 300
    python -m dllabs.labs.thinking.prefix_sums --model plain-loss --length 64 --steps 30 45 100

Models:  long        tied block, published recipe, long training (on 32 bits with 30 steps)
         long-other-seed   exactly the same training with another random seed
         short       the same with a fifth of the training
         plain-loss  tied block trained without the progressive loss
         untied      20 different blocks, one per step, trained on 16 bits

Before you run it: the tied models never saw a string longer than 32 bits. How many steps will
64 bits need? And what happens with 300 steps?
"""
import torch

from dllabs.common import checkpoints
from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters
from dllabs.data import prefix_sums
from dllabs.labs.thinking.train import build
from dllabs.recursive import thinker
from dllabs.viz import sequences

FILES = {"long": "think_recipe_long.pt", "long-other-seed": "think_recipe_long_other_seed.pt", "short": "think_recipe_short.pt",
         "plain-loss": "think_plain_loss.pt", "untied": "think_untied.pt"}


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--model", default="long", help="long, long-other-seed, short, plain-loss, untied, or a path to your own checkpoint")
    p.add_argument("--length", type=int, default=48)
    p.add_argument("--steps", type=int, nargs="+", default=None, help="numbers of steps of thought to try (tied models only)")
    p.add_argument("--n", type=int, default=500, help="number of test strings")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "think_prefix_sums")
    model, config = checkpoints.load(FILES.get(args.model, args.model), build, device)
    bits, answers = prefix_sums.batch(args.n, args.length, torch.Generator().manual_seed(args.seed + 1234))
    bits, answers = bits.to(device), answers.to(device)
    if not config["tied"]:
        tries = [config["steps"]]
        if args.steps:
            print("an untied model has one block per step and cannot run more steps than it was built with")
    else:
        tries = args.steps or [20, 30, 40]
    results = {s: thinker.whole_string_accuracy(model, bits, answers, s) for s in tries}

    print(f"model: {args.model} ({'tied' if config['tied'] else 'untied'}, {count_parameters(model):,} parameters, trained with {config['steps']} steps)   string length: {args.length}   device: {device}")
    for s, a in results.items():
        print(f"  {s:4d} steps of thought: {a:6.1%} of strings entirely right")
    if len(tries) > 1:
        sequences.lines(tries, {f"{args.length} bits": [100 * a for a in results.values()]}, run.path("accuracy_by_steps.png"), "steps of thought", "strings entirely right (%)")
    return run.finish({"whole_string_accuracy": {f"{s} steps": round(a, 4) for s, a in results.items()}, "parameters": count_parameters(model)})


if __name__ == "__main__":
    main()
