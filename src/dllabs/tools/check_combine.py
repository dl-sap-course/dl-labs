"""Check a way of combining two gradients that YOU wrote. The coding challenge of the lab "The optimiser chooses the solution".

    python -m dllabs.tools.check_combine my_lab/my_combine.py

If the file does not exist yet, the checker writes a starter there (the plain average) and checks it.

Your file must define one function:

    combine(g1, g2) -> the direction for the shared weights (a tensor of the same shape)

    g1, g2   the gradients of task 1 and task 2 on the shared weights, flattened into one vector each

The checker tries your function on 300 pairs of random vectors (some agreeing, some opposed, some
exactly opposite) and asks three questions:

    never against either task        the direction has a dot product of 0 or more with g1 and with g2
                                     (to first order, a small step along it raises neither loss)
    moves when the tasks agree       when g1 and g2 agree, it lowers both: dot product above 0 with each
    the same as PCGrad               it equals PCGrad (Yu et al., 2020), the lab's --surgery

The third is the first goal of the challenge; a design of your own may differ from PCGrad on purpose.
Then train with it:  python -m dllabs.labs.optimiser.two_tasks --width 2 --combine my_lab/my_combine.py
"""
import importlib.util
import sys
from pathlib import Path

import torch

from dllabs.common.cli import base_parser, start
from dllabs.labs.optimiser.two_tasks import pcgrad

STARTER = '''"""My way of combining two tasks' gradients, for the coding challenge of the lab "The optimiser chooses the solution".

Check it with:   python -m dllabs.tools.check_combine my_lab/my_combine.py
Train with it:   python -m dllabs.labs.optimiser.two_tasks --width 2 --combine my_lab/my_combine.py

g1, g2: the gradients of task 1 and task 2 on the shared weights, each flattened into one vector.
Return the direction for the shared weights (the optimiser then takes its step along it).
"""
import torch


def combine(g1, g2):
    # the plain average: the gradient of (loss1 + loss2) / 2. Change it.
    return 0.5 * (g1 + g2)
'''

CHECKS = ("never against either task", "moves when the tasks agree", "the same as PCGrad")


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_combine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "combine"):
        raise SystemExit(f"{path} must define a function called combine(g1, g2)")
    return module.combine


def pairs(seed: int = 0, size: int = 50, count: int = 300):
    """Random pairs of vectors: agreeing, opposed, exactly opposite, one much longer than the other."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for k in range(count):
        g1 = torch.randn(size, generator=g)
        kind = k % 4
        if kind == 0:
            g2 = torch.randn(size, generator=g)                                  # unrelated: about half agree, half conflict
        elif kind == 1:
            g2 = -0.7 * g1 + 0.5 * torch.randn(size, generator=g)                # opposed
        elif kind == 2:
            g2 = -g1 * (1 + torch.rand(1, generator=g).item())                    # exactly opposite directions
        else:
            g2 = 30 * (0.5 * g1 + torch.randn(size, generator=g))                 # agreeing, one far longer
        out.append((g1, g2))
    return out


def run_checks(combine, seed: int = 0) -> dict:
    results, worst_against, fails_agree, worst_pc, example = {}, 0.0, 0, 0.0, None
    try:
        for g1, g2 in pairs(seed):
            d = combine(g1.clone(), g2.clone())
            if not isinstance(d, torch.Tensor) or d.shape != g1.shape or not torch.isfinite(d).all():
                said = f"it returned {type(d).__name__} of shape {tuple(getattr(d, 'shape', ()))}, not a finite tensor of shape {tuple(g1.shape)}"
                return {name: (False, said) for name in CHECKS}
            size = min(g1.norm(), g2.norm()).item()                              # the scale of the problem: a direction far shorter than this is a zero
            if d.norm().item() > 1e-5 * size:                                       # exactly opposite tasks leave nothing to move along: a zero, up to rounding
                against = min((d @ g1).item() / (g1.norm() * d.norm()).item(), (d @ g2).item() / (g2.norm() * d.norm()).item())
                if against < worst_against:
                    worst_against, example = against, (g1 @ g2 / (g1.norm() * g2.norm())).item()
            if (g1 @ g2) > 0 and not ((d @ g1) > 0 and (d @ g2) > 0):
                fails_agree += 1
            reference = pcgrad(g1, g2)
            worst_pc = max(worst_pc, ((d - reference).norm() / max(reference.norm().item(), size)).item())
    except Exception as error:
        said = f"it crashed: {type(error).__name__}: {error}"
        return {name: (False, said) for name in CHECKS}
    results["never against either task"] = (worst_against > -1e-5, "never against either" if worst_against > -1e-5 else
                                            f"on one pair its cosine with a task's gradient was {worst_against:.2f} (the two gradients had cosine {example:.2f})")
    results["moves when the tasks agree"] = (fails_agree == 0, "it lowers both whenever they agree" if fails_agree == 0 else f"on {fails_agree} agreeing pairs it did not lower both")
    results["the same as PCGrad"] = (worst_pc < 1e-4, f"largest difference from PCGrad, relative to its size: {worst_pc:.1e} (limit 1e-4)")
    return results


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your file, which defines combine(g1, g2)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter, the plain average. Change it, then run this again.\n")
    _, run = start(args, "check_combine")
    results = run_checks(load(path), args.seed)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:28s} {observed}")
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
