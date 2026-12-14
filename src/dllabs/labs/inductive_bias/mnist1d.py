"""Module M6 of "Inductive bias": a dial for the assumption (MNIST-1D).

MNIST-1D (Greydanus and Kobak, 2020) has ten classes of signals, 40 numbers each, made from ten
hand-drawn shapes. Each shape is moved round by a random number of places before it is sampled.
--shift sets how far: 48 is the original data set, 0 leaves every shape where it was drawn.

A dense network and a small convolutional one (count their parameters first: module M6) are trained on the same
4,000 signals and tested on 1,000 others, for every shift you give.

    python -m dllabs.labs.inductive_bias.mnist1d
    python -m dllabs.labs.inductive_bias.mnist1d --shift 0
    python -m dllabs.labs.inductive_bias.mnist1d --shift 0 6 12 24 48         (about a minute and a half)

Writes signals.png (a few signals of four classes at the first shift given) and, with more than
one shift, dial.png (test accuracy of both models against the shift).

Before you run it: which model wins at shift 48, and by how much? And at shift 0?
"""
import torch

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters
from dllabs.data import mnist1d
from dllabs.models import classifiers
from dllabs.viz import sequences

MODELS = {"dense": classifiers.signal_dense, "conv": classifiers.signal_conv}


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--shift", type=int, nargs="+", default=[mnist1d.DEFAULT_SHIFT],
                   help="largest move of a shape, in places out of 72 (the original data set: 48; none: 0); several values trace the dial")
    p.add_argument("--train-steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-2)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "mnist1d")
    results = {}
    for shift in args.shift:
        x, y, test_x, test_y = mnist1d.make(shift)                    # the data are the same for every seed; the seed changes the networks
        if shift == args.shift[0]:
            sequences.signals_by_class(x, y, (0, 3, 5, 8), 4, run.path("signals.png"), f"MNIST-1D, {'no shift' if shift <= 1 else f'shifts of 0 to {shift - 1} places'}: four signals per class")
        results[shift] = {}
        for name, build in MODELS.items():
            torch.manual_seed(args.seed)                                # the same start for a model at every shift, however many shifts are run
            model = build().to(device)
            classify.train(model, x, y, args.train_steps, batch_size=100, lr=args.lr, seed=args.seed, device=device,
                           on_log=lambda s, l, name=name, shift=shift: run.log(shift=shift, model=name, step=s, loss=round(l, 4)))
            results[shift][name] = {"test": round(classify.accuracy(model, test_x, test_y), 4),
                                    "train": round(classify.accuracy(model, x, y), 4)}
        print(f"shift {shift:3d}:   dense {results[shift]['dense']['test']:.1%} on test ({results[shift]['dense']['train']:.1%} on training)"
              f"   conv {results[shift]['conv']['test']:.1%} on test ({results[shift]['conv']['train']:.1%} on training)")

    print(f"parameters: dense {count_parameters(classifiers.signal_dense()):,}   conv {count_parameters(classifiers.signal_conv()):,}   "
          f"training signals: {len(y):,}   test signals: {len(test_y):,}   guessing: 10%   device: {device}")
    if len(args.shift) > 1:
        sequences.lines(args.shift, {name: [results[s][name]["test"] for s in args.shift] for name in MODELS}, run.path("dial.png"),
                        "largest shift (places out of 72)", "test accuracy", "MNIST-1D: the value of an assumption against the data")
    return run.finish({"accuracy": {str(s): r for s, r in results.items()}})


if __name__ == "__main__":
    main()
