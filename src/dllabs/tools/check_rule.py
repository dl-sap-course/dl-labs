"""Check an update rule that YOU wrote. Used in the lab "The optimiser chooses the solution", after Part 1.

    python -m dllabs.tools.check_rule my_lab/my_rule.py
    python -m dllabs.tools.check_rule my_lab/my_rule.py --seed 3     (another problem of the same kind)

If the file does not exist yet, the checker writes a starter there (plain gradient descent) and checks it.

Your file must define one function:

    update(w, g, state, k) -> the new weights

    w      the 100 weights, a tensor
    g      the gradient of the training loss at w
    state  a dictionary that is kept from one step to the next (empty at the first step): store anything there
    k      the step number, from 1

The checker runs your rule on the problem of Part 1 (20 equations, 100 unknowns, the mean squared error),
started from zero, for 5,000 steps, and asks two questions:

    fits the 20 equations           training loss below 1e-6 at the end
    ends at the smallest solution   within 0.01 of the solution of smallest norm

It also says how much of what your rule moved lies outside the 20 rows of the data (the 80 directions that
plain descent never touches, as in the figure of Part 1), and where the same rule ends from Part 1's large
random start. Like an experiment, every run keeps its verdicts in runs/check_rule/<date and time>/.
"""
import importlib.util
import sys
from pathlib import Path

import torch

from dllabs.common.cli import base_parser, start
from dllabs.optim import problems, updates

STARTER = '''"""My update rule, for the lab "The optimiser chooses the solution" (after Part 1).

Check it with:   python -m dllabs.tools.check_rule my_lab/my_rule.py

w: the 100 weights.  g: the gradient of the training loss at w.
state: a dictionary kept from one step to the next (empty at the first step).  k: the step number, from 1.
Return the new weights.
"""
import torch

LR = 0.01


def update(w, g, state, k):
    # plain gradient descent, as in Part 1: change it into your rule
    return w - LR * g
'''

CHECKS = ("fits the 20 equations", "ends at the smallest solution")


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_rule", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "update"):
        raise SystemExit(f"{path} must define a function called update(w, g, state, k)")
    return module


def follow(rule, loss, w0: torch.Tensor, steps: int):
    """The rule applied from w0; stops at the first step whose weights are not finite. Returns the weights and that step (None: all went well)."""
    w, state = w0.clone(), {}
    for k in range(1, steps + 1):
        w = w.detach().requires_grad_(True)
        g = torch.autograd.grad(loss(w), w)[0]
        w = rule(w.detach(), g, state, k)
        if not isinstance(w, torch.Tensor) or w.shape != w0.shape:
            raise ValueError(f"update must return a tensor of shape {tuple(w0.shape)}, it returned {type(w).__name__} {tuple(getattr(w, 'shape', ()))}")
        if not torch.isfinite(w).all():
            return w.detach(), k
    return w.detach(), None


def run_checks(rule, seed: int = 0, steps: int = 5000) -> tuple[dict, dict]:
    """The two checks on Part 1's problem from zero, and what the same rule does from the large start. Returns (results, numbers)."""
    A, b, _, _, smallest = problems.underdetermined_regression(seed=seed)
    loss = lambda w: ((A @ w - b) ** 2).mean()
    along_rows = torch.linalg.pinv(A) @ A                       # projects onto the 20 directions of the rows of the data
    outside = lambda v: (v - along_rows @ v).norm().item()
    zero = torch.zeros(A.shape[1])
    large = torch.randn(A.shape[1], generator=torch.Generator().manual_seed(seed + 1))      # Part 1's large random start
    results, numbers = {}, {}
    try:
        w, broke = follow(rule, loss, zero, steps)
    except Exception as error:                                  # a crash fails both checks, and says why
        said = f"it crashed: {type(error).__name__}: {error}"
        return {name: (False, said) for name in CHECKS}, numbers
    if broke:
        said = f"the weights stopped being finite at step {broke} (a step too large?)"
        return {name: (False, said) for name in CHECKS}, numbers
    numbers.update({"training loss": loss(w).item(), "distance to the smallest solution": (w - smallest).norm().item(), "outside the rows": outside(w - zero)})
    results["fits the 20 equations"] = (numbers["training loss"] < 1e-6, f"training loss {numbers['training loss']:.1e} after {steps} steps (limit 1e-6)")
    results["ends at the smallest solution"] = (numbers["distance to the smallest solution"] < 0.01,
                                                f"distance {numbers['distance to the smallest solution']:.3f} (limit 0.01); of what it moved, {numbers['outside the rows']:.3f} lies outside the 20 rows of the data")
    try:
        w_large, broke = follow(rule, loss, large, steps)
        if broke is None:
            numbers["from the large start: distance"] = (w_large - smallest).norm().item()
            numbers["from the large start: training loss"] = loss(w_large).item()
    except Exception:
        pass
    return results, numbers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your file, which defines update(w, g, state, k)")
    p.add_argument("--steps", type=int, default=5000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter, plain gradient descent. Change it into your rule, then run this again.\n")
    _, run = start(args, "check_rule")
    results, numbers = run_checks(load(path).update, args.seed, args.steps)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:32s} {observed}")
    if "from the large start: distance" in numbers:
        print(f"\nfrom Part 1's large random start, the same rule ends {numbers['from the large start: distance']:.2f} from the smallest solution "
              f"(training loss {numbers['from the large start: training loss']:.1e})")
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()},
                **{k: float(f"{v:.3g}") for k, v in numbers.items()}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
