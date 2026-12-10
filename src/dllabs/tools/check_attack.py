"""Check an attack that YOU wrote. Used in the lab "Gradients beyond training", after Part 1.

    python -m dllabs.tools.check_attack my_lab/my_attack.py
    python -m dllabs.tools.check_attack my_lab/my_attack.py --stronger      (the Extra: beat the lab's attack)

If the file does not exist yet, the checker writes a starter there (the one-step attack of Part 1) and checks it.

Your file must define one function:

    attack(model, images, labels, budget) -> the attacked images

    model    the shipped digit classifier (it returns ten logits per image)
    images   a batch of test digits, shape (n, 1, 28, 28), pixels from 0 to 1
    labels   their true classes, shape (n,)
    budget   how far each pixel may move, up or down

The checker attacks the same 1,000 test digits as `attack`, at budgets 0.1 and 0.2, and asks:

    stays within the budget        no pixel moved by more than the budget
    keeps valid pixels             every pixel still between 0 and 1
    as strong as the lab's         leaves at most 1 point more of the digits right than the lab's ten-step attack

With --stronger it also asks whether your attack leaves at least 2 points fewer right than the lab's
ten-step attack at budget 0.2. Like an experiment, every run keeps its verdicts in runs/check_attack/<date and time>/.
"""
import importlib.util
import sys
import time
from pathlib import Path

import torch

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import input_grad
from dllabs.labs.gradients.train_classifier import load as load_classifier

STARTER = '''"""My attack, for the lab "Gradients beyond training" (after Part 1).

Check it with:   python -m dllabs.tools.check_attack my_lab/my_attack.py

model: the digit classifier.  images: shape (n, 1, 28, 28), pixels from 0 to 1.  labels: shape (n,).
budget: how far each pixel may move. Return the attacked images, same shape as images.
"""
import torch
import torch.nn.functional as F


def loss_gradient(model, images, labels):
    """d loss / d images: how the cross-entropy changes when each pixel changes."""
    images = images.clone().requires_grad_(True)
    return torch.autograd.grad(F.cross_entropy(model(images), labels), images)[0]


def attack(model, images, labels, budget):
    # one step of size budget along the sign of the gradient, as in Part 1: change it into ten steps
    attacked = images + budget * loss_gradient(model, images, labels).sign()
    return attacked.clamp(0, 1).detach()
'''

BUDGETS = (0.1, 0.2)
CHECKS = ("stays within the budget", "keeps valid pixels", "as strong as the lab's")
STRONGER = "2 points stronger at 0.2"


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_attack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "attack"):
        raise SystemExit(f"{path} must define a function called attack(model, images, labels, budget)")
    return module.attack


def run_checks(attack, n: int = 1000, stronger: bool = False) -> tuple[dict, dict]:
    """The checks at budgets 0.1 and 0.2 on n test digits. Returns (results, numbers)."""
    model = load_classifier("cpu")
    x, y = digits.subset(n, seed=0, split="test")
    names = CHECKS + ((STRONGER,) if stronger else ())
    numbers, moved, outside = {}, [], []
    for budget in BUDGETS:
        started = time.time()
        try:
            attacked = attack(model, x.clone(), y.clone(), budget)
            if not isinstance(attacked, torch.Tensor) or attacked.shape != x.shape:
                raise ValueError(f"attack must return a tensor of shape {tuple(x.shape)}, it returned {type(attacked).__name__} {tuple(getattr(attacked, 'shape', ()))}")
        except Exception as error:                              # a crash fails every check, and says why
            said = f"it crashed at budget {budget}: {type(error).__name__}: {error}"
            return {name: (False, said) for name in names}, numbers
        attacked = attacked.detach().float()
        numbers[f"seconds at {budget}"] = time.time() - started
        numbers[f"yours at {budget}"] = classify.accuracy(model, attacked, y)
        numbers[f"lab's ten steps at {budget}"] = classify.accuracy(model, input_grad.multi_step_attack(model, x, y, budget, 10), y)
        moved.append((budget, (attacked - x).abs().max().item()))
        outside.append((budget, attacked.min().item(), attacked.max().item()))
    results = {}
    results["stays within the budget"] = (all(m <= b + 1e-5 for b, m in moved),
                                          "; ".join(f"largest change {m:.3f} at budget {b}" for b, m in moved))
    results["keeps valid pixels"] = (all(lo >= -1e-6 and hi <= 1 + 1e-6 for _, lo, hi in outside),
                                     "; ".join(f"pixels from {lo:.2f} to {hi:.2f} at budget {b}" for b, lo, hi in outside))
    gaps = [(b, numbers[f"yours at {b}"], numbers[f"lab's ten steps at {b}"]) for b in BUDGETS]
    results["as strong as the lab's"] = (all(mine <= lab + 0.01 + 1e-9 for _, mine, lab in gaps),
                                         "; ".join(f"{mine:.1%} right at {b} (lab's ten steps: {lab:.1%})" for b, mine, lab in gaps))
    if stronger:
        mine, lab = numbers["yours at 0.2"], numbers["lab's ten steps at 0.2"]
        fair = results["stays within the budget"][0] and results["keeps valid pixels"][0]
        results[STRONGER] = (fair and mine <= lab - 0.02 + 1e-9, f"{(lab - mine) * 100:+.1f} points below the lab's ten steps (needed: 2, within the budget and with valid pixels)")
    return results, numbers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your file, which defines attack(model, images, labels, budget)")
    p.add_argument("--stronger", action="store_true", help="also ask for 2 points fewer right than the lab's ten steps at budget 0.2")
    p.add_argument("--n", type=int, default=1000, help="test digits")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter, the one-step attack of Part 1. Change it, then run this again.\n")
    _, run = start(args, "check_attack")
    torch.manual_seed(args.seed)
    results, numbers = run_checks(load(path), args.n, args.stronger)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:26s} {observed}")
    if numbers:
        print("\nseconds your attack took: " + ", ".join(f"{numbers[f'seconds at {b}']:.1f} at {b}" for b in BUDGETS))
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()},
                **{k: float(f"{v:.3g}") for k, v in numbers.items()}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
