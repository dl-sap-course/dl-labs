"""Check interval bounds that YOU wrote. Used in the coding challenge of the lab "Gradients beyond training".

    python -m dllabs.tools.check_bounds my_lab/my_bounds.py
    python -m dllabs.tools.check_bounds my_lab/my_bounds.py --checkpoint ibp_classifier.pt     (the classifier trained with the bound)

If the file does not exist yet, the checker writes a starter there and checks it.

Your file must define

    through_layer(layer, lo, hi) -> (lo, hi)

the smallest box that holds the layer's output for every input between lo and hi, for the layers of the shipped
classifier: Conv2d, ReLU, MaxPool2d, Flatten and Linear. The checker pushes the box of all images within a budget
of 200 test digits through the network with your rule, and asks:

    sound                    no image inside the box (random ones, corners, attacked ones) gives an output outside your box, at any layer
    as tight as intervals    at every layer, your box is no wider than the smallest box (interval arithmetic)

It then prints the accuracy you can certify with your bounds, next to what the ten-step attack leaves.

Page 2 of the challenge: if your file also defines

    certify(model, images, labels, budget) -> True or False for each image

(True: no image within the budget can change the answer), the checker also asks:

    never certifies a broken image    no certified digit is misclassified, before or after the ten-step attack
    certifies as many as the margin   at budget 0.02, at least as many digits as the bound on the margins of the last layer

Like an experiment, every run keeps its verdicts in runs/check_bounds/<date and time>/.
"""
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import bounds, input_grad
from dllabs.labs.gradients.train_classifier import load as load_classifier

STARTER = '''"""My interval bounds, for the coding challenge of the lab "Gradients beyond training".

Check them with:   python -m dllabs.tools.check_bounds my_lab/my_bounds.py

through_layer gets one layer of the classifier and a box of inputs, every input between lo and hi
(two tensors with the shape of the layer's input). It returns the smallest box that holds the layer's
output for every input in the box.
"""
import torch
import torch.nn.functional as F
from torch import nn


def through_layer(layer, lo, hi):
    # Right for a layer whose output never decreases when an input increases.
    # Is that true of ReLU, MaxPool2d, Flatten? Of Linear and Conv2d, whose weights can be negative?
    return layer(lo), layer(hi)
'''

CHECKS = ("sound", "as tight as intervals")
CERTIFY_CHECKS = ("never certifies a broken image", "certifies as many as the margin")
BUDGETS = (0.005, 0.01, 0.02, 0.05)


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_bounds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "through_layer"):
        raise SystemExit(f"{path} must define a function called through_layer(layer, lo, hi)")
    return module


def name_of(i: int, layer: nn.Module) -> str:
    return f"layer {i + 1} ({type(layer).__name__})"


def ten_steps(model, x, y, budget) -> torch.Tensor:
    """The lab's ten-step attack, which needs gradients even where the checker turned them off."""
    with torch.enable_grad():
        return input_grad.multi_step_attack(model, x, y, budget, 10)


def images_in_box(model, x, y, budget, g: torch.Generator) -> list[torch.Tensor]:
    """Images within the budget: random ones, random corners of the box, and the ten-step attack."""
    inside = [(x + budget * (2 * torch.rand(x.shape, generator=g) - 1)).clamp(0, 1) for _ in range(3)]
    corners = [(x + budget * (2 * torch.randint(0, 2, x.shape, generator=g) - 1)).clamp(0, 1) for _ in range(3)]
    return inside + corners + [ten_steps(model, x, y, budget)]


@torch.no_grad()
def check_layers(through_layer, model, x, y, budget, g) -> tuple[list, list, list]:
    """Layer by layer: where some image's output leaves the student's box (unsound), where the box is wider than intervals, and where narrower."""
    unsound, loose, narrow = [], [], []
    lo, hi = (x - budget).clamp(0, 1), (x + budget).clamp(0, 1)
    samples = images_in_box(model, x, y, budget, g)
    for i, layer in enumerate(model):
        mine_lo, mine_hi = through_layer(layer, lo, hi)             # the student's rule on the exact box of this layer's input
        if not isinstance(mine_lo, torch.Tensor) or not isinstance(mine_hi, torch.Tensor):
            raise ValueError(f"through_layer must return two tensors, it returned {type(mine_lo).__name__} and {type(mine_hi).__name__} at {name_of(i, layer)}")
        true_lo, true_hi = bounds.through_layer(layer, lo, hi)
        if mine_lo.shape != true_lo.shape or mine_hi.shape != true_hi.shape:
            raise ValueError(f"at {name_of(i, layer)} through_layer returned shape {tuple(mine_lo.shape)}, the output has shape {tuple(true_lo.shape)}")
        samples = [layer(s) for s in samples]
        escape = max(max((mine_lo - s).max().item(), (s - mine_hi).max().item()) for s in samples)
        if escape > 1e-4:
            unsound.append(f"{name_of(i, layer)}: an image of the box gives an output {escape:.3g} outside your box")
        wider = max((true_lo - mine_lo).max().item(), (mine_hi - true_hi).max().item())
        narrower = max((mine_lo - true_lo).max().item(), (true_hi - mine_hi).max().item())
        if wider > 1e-4:
            loose.append(f"{name_of(i, layer)}: your box is wider by up to {wider:.3g}")
        if narrower > 1e-4:
            narrow.append(name_of(i, layer))
        lo, hi = true_lo, true_hi                                   # the next layer is checked on the exact box, so one mistake is reported once
    return unsound, loose, narrow


@torch.no_grad()
def certified_naive(through_layer, model, x, y, budget) -> torch.Tensor:
    """Certified with the student's bounds on the logits: the lowest value of the right logit above the highest of every other."""
    lo, hi = (x - budget).clamp(0, 1), (x + budget).clamp(0, 1)
    for layer in model:
        lo, hi = through_layer(layer, lo, hi)
    others = hi.scatter(1, y[:, None], float("-inf")).max(dim=1).values
    return lo.gather(1, y[:, None])[:, 0] > others


def run_checks(module, n: int = 200, seed: int = 0, checkpoint: str = "digit_classifier.pt") -> tuple[dict, dict]:
    model = load_classifier("cpu", checkpoint)
    x, y = digits.subset(n, seed=0, split="test")
    g = torch.Generator().manual_seed(seed)
    has_certify = hasattr(module, "certify")
    names = CHECKS + (CERTIFY_CHECKS if has_certify else ())
    numbers, results = {}, {}
    try:
        problems = [check_layers(module.through_layer, model, x, y, budget, g) for budget in (0.01, 0.05)]
    except Exception as error:
        said = f"it crashed: {type(error).__name__}: {error}"
        return {name: (False, said) for name in names}, numbers
    unsound = list(dict.fromkeys(p for pair in problems for p in pair[0]))
    loose = list(dict.fromkeys(p for pair in problems for p in pair[1]))
    narrow = list(dict.fromkeys(p for pair in problems for p in pair[2]))
    results["sound"] = (not unsound, "; ".join(unsound[:3]) if unsound else "every image tried stayed inside your box, at every layer (budgets 0.01 and 0.05)")
    if loose:
        said = "; ".join(loose[:3])
    elif narrow:
        said = "narrower than interval arithmetic at " + ", ".join(narrow[:3]) + ": interval arithmetic gives the smallest box, so a narrower one leaves some output out"
    else:
        said = "at every layer, the same box as interval arithmetic"
    results["as tight as intervals"] = (not loose and not narrow, said)
    with torch.no_grad():
        for budget in BUDGETS:
            attacked = ten_steps(model, x, y, budget)
            numbers[f"ten-step attack leaves, at {budget}"] = classify.accuracy(model, attacked, y)
            numbers[f"certified with your bounds, at {budget}"] = certified_naive(module.through_layer, model, x, y, budget).float().mean().item() if results["sound"][0] else float("nan")
    if has_certify:
        try:
            broken, mine, margin = [], {}, {}
            for budget in BUDGETS:
                proven = torch.as_tensor(module.certify(model, x.clone(), y.clone(), budget)).bool().reshape(-1)
                if proven.shape != y.shape:
                    raise ValueError(f"certify must return one True or False per image, shape {tuple(y.shape)}; it returned shape {tuple(proven.shape)}")
                with torch.no_grad():
                    wrong = (model(x).argmax(1) != y) | (model(ten_steps(model, x, y, budget)).argmax(1) != y)
                    margin[budget] = bounds.certified(model, x, y, budget).float().mean().item()
                broken.append((budget, (proven & wrong).sum().item()))
                mine[budget] = proven.float().mean().item()
                numbers[f"certified by your certify, at {budget}"] = mine[budget]
                numbers[f"certified by the margin bound, at {budget}"] = margin[budget]
        except Exception as error:
            said = f"certify crashed: {type(error).__name__}: {error}"
            results.update({name: (False, said) for name in CERTIFY_CHECKS})
            return results, numbers
        bad = [(b, k) for b, k in broken if k]
        results["never certifies a broken image"] = (not bad, "; ".join(f"{k} certified digit{'s are' if k != 1 else ' is'} misclassified by the attack at {b}" for b, k in bad) if bad
                                                     else "no certified digit was broken by the attack (budgets " + ", ".join(str(b) for b in BUDGETS) + ")")
        results["certifies as many as the margin"] = (not bad and mine[0.02] >= margin[0.02] - 1e-9,
                                                      f"{mine[0.02]:.1%} certified at 0.02 (the bound on the margins: {margin[0.02]:.1%})")
    return results, numbers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your file, which defines through_layer(layer, lo, hi), and for page 2 certify(model, images, labels, budget)")
    p.add_argument("--n", type=int, default=200, help="test digits")
    p.add_argument("--checkpoint", default="digit_classifier.pt", help="the classifier: digit_classifier.pt (shipped) or ibp_classifier.pt (trained with the bound in its loss)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter. Change it, then run this again.\n")
    _, run = start(args, "check_bounds")
    results, numbers = run_checks(load(path), args.n, args.seed, args.checkpoint)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:32s} {observed}")
    if numbers:
        print(f"\n{'budget':>8s}  {'attack leaves':>14s}  {'your bounds certify':>20s}" + (f"  {'your certify':>13s}" if any(k.startswith("certified by your") for k in numbers) else ""))
        for b in BUDGETS:
            yours = numbers[f"certified with your bounds, at {b}"]
            row = f"{b:8g}  {numbers[f'ten-step attack leaves, at {b}']:14.1%}  " + (f"{yours:20.1%}" if yours == yours else f"{'(not sound)':>20s}")
            if f"certified by your certify, at {b}" in numbers:
                row += f"  {numbers[f'certified by your certify, at {b}']:13.1%}"
            print(row)
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()},
                **{k: float(f"{v:.3g}") for k, v in numbers.items() if v == v}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
