"""Check a training script that YOU wrote. Used in the lab "Build it, and prove it works".

    python -m dllabs.tools.check_training my_lab/digits.py
    python -m dllabs.tools.check_training my_lab/digits.py --seed 3     (the same checks on another draw)

Like an experiment, every run keeps its verdicts in runs/check_training/<date and time>/, where the guided
page finds them; --name and --out choose that folder.

Your file must define three functions (write them however you like, with whatever help you like):

    make_model()                              -> a torch.nn.Module: images (n, 1, 28, 28) in, logits (n, 10) out
    loss(model, images, labels)               -> one number (a tensor): how wrong the model is on this batch
    train(model, images, labels, steps, seed) -> None: improve the model in place, using `steps` updates

The checker does not read your code. It runs it, and asks seven questions that any training code
should be able to answer. A "FAIL" comes with the symptom that was observed, not with the cause:
finding the cause is your job. A "FAIL" is evidence, not proof: the checker assumes things about how a
script is written, and a correct but unusual script can fail a check.

What your functions are given: images as floats between 0 and 1, shape (n, 1, 28, 28), and labels as integers
0 to 9, drawn from `dllabs.data.digits` (2,000 training images; the new digits come from its test split). `train`
is called with steps=300 to memorise 32 examples and steps=600 to learn the digits.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import torch

from dllabs.common.cli import base_parser, start
from dllabs.data import digits

CHECKS = ("shapes", "loss at the start", "gradient reaches every layer", "loss does not depend on the batch size", "can memorise 32 examples",
          "same seed, same result", "learns digits")


def load(path: str):
    """Import a student's file as a module."""
    spec = importlib.util.spec_from_file_location("student_lab", Path(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("make_model", "loss", "train"):
        if not hasattr(module, name):
            raise SystemExit(f"{path} must define a function called {name}")
    return module


@torch.no_grad()
def accuracy(model, images, labels) -> float:
    """Fraction of correct answers, with the model in evaluation mode. The mode the script left it in is put back afterwards."""
    was_training = model.training
    model.eval()
    try:
        return (model(images).argmax(dim=1) == labels).float().mean().item()
    finally:
        model.train(was_training)


def times(ratio: float) -> str:
    """A ratio as a reader would say it: 255, 10.0, 1.0."""
    return f"{ratio:.0f}" if ratio >= 20 else f"{ratio:.1f}"


def run_checks(lab, quick: bool = False, seed: int = 0) -> dict:
    """Run every check on a module with make_model, loss and train. Returns {check: (passed, what was observed)}.

    ``seed`` decides the starting weights and the seed handed to ``train``; the images are the same for every seed.
    """
    torch.set_num_threads(2)
    images, labels = digits.subset(600 if quick else 2000, seed=0)
    test_images, test_labels = digits.subset(500 if quick else 2000, seed=0, split="test")
    results = {}

    def check(name, function):
        try:
            results[name] = function()
        except Exception as error:                                  # a crash is a failed check, reported like any other
            results[name] = (False, f"it crashed: {type(error).__name__}: {error}")

    def shapes():
        out = lab.make_model()(images[:5])
        return tuple(out.shape) == (5, 10), f"5 images gave an output of shape {tuple(out.shape)}; expected (5, 10)"

    def loss_at_start():
        torch.manual_seed(seed)
        value = float(lab.loss(lab.make_model(), images[:256], labels[:256]).detach())
        guess = math.log(10)
        return abs(value - guess) < 0.5, f"an untrained model has loss {value:.2f}, {times(value / guess)} times the {guess:.2f} of a model that guesses among 10 classes"

    def gradient_everywhere():
        torch.manual_seed(seed)
        model = lab.make_model()
        lab.loss(model, images[:64], labels[:64]).backward()
        dead = [name for name, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        return not dead, ("every weight matrix and bias receives a gradient" if not dead else f"no gradient reaches: {', '.join(dead)}")

    def batch_size_free():
        torch.manual_seed(seed)
        model = lab.make_model()
        small, large = float(lab.loss(model, images[:32], labels[:32]).detach()), float(lab.loss(model, images[:320], labels[:320]).detach())
        return 0.5 < large / small < 2.0, (f"loss on 32 examples: {small:.2f}; on 320 examples: {large:.2f}: {times(large / small)} times larger for 10 times the examples"
                                           " (a loss per example: about 1 time)")

    def memorise():
        torch.manual_seed(seed)
        model = lab.make_model()
        lab.train(model, images[:32], labels[:32], steps=150 if quick else 300, seed=seed)
        value = accuracy(model, images[:32], labels[:32])
        return value >= 0.97, f"after training on 32 examples only, {round(value * 32)} of those 32 are right (guessing gives 3.2); expected all 32"

    def repeatable():
        def weights_after(train_seed, other_random_state=None, replaced=None, steps=20):
            torch.manual_seed(123)
            model = lab.make_model()
            x, y = images[:256].clone(), labels[:256].clone()
            if replaced is not None:                                # put other digits in place of 64 of the 256 examples
                x[replaced], y[replaced] = images[256:320], labels[256:320]
            if other_random_state is not None:                      # same starting weights, but torch's own random numbers start elsewhere
                torch.manual_seed(other_random_state)
            lab.train(model, x, y, steps=steps, seed=train_seed)
            return torch.cat([p.detach().flatten() for p in model.parameters()])
        a, b, c = weights_after(seed), weights_after(seed), weights_after(seed + 1)
        same, different = torch.allclose(a, b), not torch.allclose(a, c)
        observed = f"two runs with seed {seed} {'agree' if same else 'DIFFER'}; a run with seed {seed + 1} {'differs' if different else 'is IDENTICAL'}"
        if same and not different:
            # The seed changes nothing. That is right for one kind of script only: training that makes no random choice
            # and uses all the examples in every update (full-batch training). Two more observations tell it apart.
            makes_random_choices = not torch.allclose(a, weights_after(seed, other_random_state=321))
            one_update = weights_after(seed, steps=1)
            unused = [quarter for quarter in range(4) if torch.allclose(one_update, weights_after(seed, replaced=slice(64 * quarter, 64 * quarter + 64), steps=1))]
            if makes_random_choices:
                return False, observed + ", yet training makes random choices"
            if unused:
                return False, observed + ", and an update leaves some of the examples unused"
            return True, observed + ", as it must be when training makes no random choice and every update uses every example"
        return same and different, observed

    def learns():
        torch.manual_seed(seed)
        model = lab.make_model()
        before = float(lab.loss(model, images, labels).detach())
        lab.train(model, images, labels, steps=200 if quick else 600, seed=seed)
        after, value = float(lab.loss(model, images, labels).detach()), accuracy(model, test_images, test_labels)
        needed = 0.70 if quick else 0.85
        yardstick = "" if quick else "; a linear classifier on the same pixels: 89%"      # measured on the full setting only
        return value >= needed and after < before, f"your loss on the {len(images):,} training images went from {before:.2f} to {after:.2f}; accuracy on new digits {value:.0%} (needed: {needed:.0%}{yardstick})"

    for name, function in zip(CHECKS, (shapes, loss_at_start, gradient_everywhere, batch_size_free, memorise, repeatable, learns)):
        check(name, function)
    return results


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your Python file")
    p.add_argument("--quick", action="store_true", help="fewer examples and steps (for a slow computer)")
    for action in p._actions:
        if action.dest == "seed":
            action.help = "starting weights and the seed given to train (default: 0); try several to see whether a verdict depends on the draw"
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "check_training")
    results = run_checks(load(args.file), args.quick, args.seed)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:40s} {observed}")
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed" + ("" if not failed else ".  A FAIL is evidence, not proof: your mistake, or something the checker assumes about your script."))
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()}})
    return results

if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
