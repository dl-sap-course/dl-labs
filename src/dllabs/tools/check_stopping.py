"""Check early stopping that YOU wrote. Used in the lab "Build it, and prove it works", coding challenge.

    python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py
    python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py --stop-on test      (the way the Indaba practical does it)
    python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py --stop-on test --runs 10

If the first file does not exist yet, the checker writes a starter there (training for a fixed number of rounds,
with no early stopping) and checks it. The second file is your training script of Part 2.

Your file must define one function:

    fit(lab, images, labels, held_out, patience, seed) -> the trained model

    lab           your training script: lab.make_model(), lab.loss(...), lab.train(model, images, labels, steps, seed)
    images, labels  the 2,000 training digits
    held_out      a function: held_out(model) gives the loss of the model on held-out digits (in evaluation mode)
    patience      how many evaluations in a row without a new lowest held-out loss before training stops
    seed          the seed of the run

Train in rounds (for example 50 updates of lab.train each), call held_out after every round, keep the weights
with the lowest held-out loss, stop once `patience` evaluations in a row have not improved on it, and return the
model with the kept weights. The checker asks:

    keeps the best weights      the model you return has the lowest held-out loss of all the evaluations
    stops on time               exactly `patience` evaluations after the best one (or at the limit of 40)
    never reads the test split  while fit runs, nothing loads the test digits

and then prints accuracies: on the digits training stopped on, and on 9,500 test digits that nothing used.
With --stop-on test, held_out measures the loss on 500 test digits instead of on 1,000 held-out training
digits. With --runs 10, fit runs on seeds 0 to 9 and the run with the highest accuracy on the digits it
stopped on is kept, as a report that gives its best run does; the checks look at the first run. Like an
experiment, every run keeps its verdicts in runs/check_stopping/<date and time>/.
"""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.tools.check_training import accuracy, load as load_lab

PATIENCE = 3
LIMIT = 40                                       # evaluations at most
CHECKS = ("keeps the best weights", "stops on time", "never reads the test split")

STARTER = '''"""My early stopping, for the lab "Build it, and prove it works" (coding challenge).

Check it with:   python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py

lab: your training script (lab.make_model, lab.loss, lab.train).  images, labels: the training digits.
held_out(model): the loss of the model on held-out digits.  patience: evaluations in a row without a new
lowest held-out loss before training stops.  Return the model with the weights of the lowest held-out loss.
"""
import torch

ROUND = 50                     # updates of lab.train between two evaluations
ROUNDS = 12


def fit(lab, images, labels, held_out, patience, seed):
    torch.manual_seed(seed)
    model = lab.make_model()
    for r in range(ROUNDS):
        lab.train(model, images, labels, ROUND, seed * 1000 + r)       # another seed in every round: other batches
        value = held_out(model)
        print(f"round {r + 1:2d}: held-out loss {value:.3f}")
    return model
'''


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_stopping", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "fit"):
        raise SystemExit(f"{path} must define a function called fit")
    return module


@torch.no_grad()
def held_out_loss(model, images, labels) -> float:
    """Cross-entropy of the model's logits, in evaluation mode; the mode is put back afterwards."""
    was_training = model.training
    model.eval()
    try:
        return F.cross_entropy(model(images), labels).item()
    finally:
        model.train(was_training)


class Watch:
    """While fit runs: count the updates handed to lab.train, and note every load of the test split."""

    def __init__(self, lab):
        self.lab, self.updates, self.test_reads = lab, 0, 0

    def train(self, model, images, labels, steps, seed):
        self.updates += steps
        return self.lab.train(model, images, labels, steps, seed)

    def __getattr__(self, name):                                            # make_model, loss and anything else the script defines
        return getattr(self.lab, name)

    def __enter__(self):
        self.load = digits.load

        def load(split="train"):                                           # digits.subset goes through it too
            self.test_reads += split == "test"
            return self.load(split)
        digits.load = load
        return self

    def __exit__(self, *_):
        digits.load = self.load


def data(seed: int = 0):
    """2,000 training digits, 1,000 other training digits held out, and the test split cut into 500 and 9,500 (by seed)."""
    images, labels = digits.subset(3000, seed=0)
    test_images, test_labels = digits.load("test")
    order = torch.randperm(len(test_images), generator=torch.Generator().manual_seed(1000 + seed))
    stop, fresh = order[:500], order[500:]
    return ((images[:2000], labels[:2000]), (images[2000:], labels[2000:]),
            (test_images[stop], test_labels[stop]), (test_images[fresh], test_labels[fresh]))


def run_checks(stopping, lab, seed: int = 0, stop_on: str = "held-out", patience: int = PATIENCE):
    """Returns ({check: (passed, observed)}, {number: value})."""
    torch.set_num_threads(2)
    (x, y), (hx, hy), (sx, sy), (fx, fy) = data(seed)
    on_x, on_y = (sx, sy) if stop_on == "test" else (hx, hy)
    losses = []

    def held_out(model):
        losses.append(held_out_loss(model, on_x, on_y))
        return losses[-1]

    with Watch(lab) as watch:
        model = stopping.fit(watch, x, y, held_out, patience, seed)
    results, numbers = {}, {"evaluations": len(losses), "updates": watch.updates}
    if not losses:
        return {name: (False, "held_out was never called, so nothing decided when to stop") for name in CHECKS}, numbers
    best = min(range(len(losses)), key=losses.__getitem__)
    returned = held_out_loss(model, on_x, on_y)
    kept = abs(returned - losses[best]) < 1e-5
    last = abs(returned - losses[-1]) < 1e-5
    results[CHECKS[0]] = (kept, f"the model you return has held-out loss {returned:.4f}; the lowest of your {len(losses)} evaluations was {losses[best]:.4f}, at evaluation {best + 1}"
                          + ("" if kept else (": these are the weights of the last evaluation" if last else "")))
    after = len(losses) - 1 - best
    on_time = after == patience or (len(losses) >= LIMIT and after < patience)
    results[CHECKS[1]] = (on_time, f"{after} evaluation{'s' if after != 1 else ''} after the best one, then it stopped (patience {patience}"
                          + (f"; or at the limit of {LIMIT} evaluations)" if len(losses) >= LIMIT else ")")
                          + ("" if after <= patience or len(losses) < LIMIT else f": {len(losses)} evaluations, more than the limit of {LIMIT}"))
    results[CHECKS[2]] = (watch.test_reads == 0, "nothing loaded the test digits while fit ran" if not watch.test_reads else
                          f"the test split was loaded {watch.test_reads} time{'s' if watch.test_reads != 1 else ''} while fit ran")
    numbers["accuracy on the digits it stopped on"] = accuracy(model, on_x, on_y)
    numbers["accuracy on 9,500 unused test digits"] = accuracy(model, fx, fy)
    return results, numbers


def best_of(stopping, lab, runs: int, seed: int = 0, stop_on: str = "held-out", patience: int = PATIENCE):
    """fit on seeds seed .. seed + runs - 1; [(accuracy on the digits it stopped on, on the 9,500 unused)], and the index of the run with the highest first number."""
    (x, y), (hx, hy), (sx, sy), (fx, fy) = data(seed)
    on_x, on_y = (sx, sy) if stop_on == "test" else (hx, hy)
    rows = []
    for k in range(runs):
        with contextlib.redirect_stdout(io.StringIO()):                    # the rounds fit may print
            model = stopping.fit(lab, x, y, lambda m: held_out_loss(m, on_x, on_y), patience, seed + k)
        rows.append((accuracy(model, on_x, on_y), accuracy(model, fx, fy)))
    return rows, max(range(runs), key=lambda k: rows[k][0])


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your early stopping, a Python file with fit(...)")
    p.add_argument("lab", help="your training script of Part 2, for example my_lab/digits.py")
    p.add_argument("--stop-on", choices=("held-out", "test"), default="held-out",
                   help="the digits held_out measures: 1,000 held-out training digits (default) or 500 test digits")
    p.add_argument("--runs", type=int, default=1, help="run fit on this many seeds and keep the run that scores best on the digits it stopped on (default: 1)")
    p.add_argument("--patience", type=int, default=PATIENCE, help=f"(default: {PATIENCE})")
    for action in p._actions:
        if action.dest == "seed":
            action.help = "seed handed to fit, and the cut of the test split into 500 and 9,500 digits (default: 0)"
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter that trains for a fixed number of rounds. Change it, then run this again.\n")
    _, run = start(args, "check_stopping")
    results, numbers = run_checks(load(path), load_lab(args.lab), args.seed, args.stop_on, args.patience)
    print()
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:28s} {observed}")
    if "accuracy on the digits it stopped on" in numbers:
        where = "500 test digits" if args.stop_on == "test" else "1,000 held-out training digits"
        a, b = numbers["accuracy on the digits it stopped on"], numbers["accuracy on 9,500 unused test digits"]
        print(f"\n{numbers['evaluations']} evaluations, {numbers['updates']} updates of lab.train")
        print(f"accuracy on the digits it stopped on ({where}): {a:.1%}")
        print(f"accuracy on 9,500 test digits that nothing used:  {b:.1%}   (difference {100 * (a - b):+.1f} points)")
    if args.runs > 1:
        rows, chosen = best_of(load(path), load_lab(args.lab), args.runs, args.seed, args.stop_on, args.patience)
        print(f"\n{args.runs} runs, seeds {args.seed} to {args.seed + args.runs - 1}; kept: the one with the highest accuracy on the digits it stopped on")
        print("  seed   on the digits it stopped on   on 9,500 unused test digits")
        for k, (a, b) in enumerate(rows):
            print(f"  {args.seed + k:4d}   {a:27.1%}   {b:27.1%}" + ("   <- kept" if k == chosen else ""))
        a, b = rows[chosen]
        mean = sum(r[1] for r in rows) / len(rows)
        print(f"the kept run reports {a:.1%}; on unused digits it gets {b:.1%}, and the {args.runs} runs get {mean:.1%} on average there")
        numbers.update({"runs": args.runs, "kept run, on the digits it stopped on": a, "kept run, on unused digits": b, "all runs, on unused digits": mean})
        numbers.update({f"seed {args.seed + k}": f"{x:.1%} on the digits it stopped on, {y:.1%} on unused digits" + (" (kept)" if k == chosen else "")
                        for k, (x, y) in enumerate(rows)})          # the table, on the page too
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()},
                **{k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in numbers.items()}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
