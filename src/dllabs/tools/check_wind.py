"""Check a simulator step that YOU wrote. Used in the lab "Differentiate the program", Part 1.

    python -m dllabs.tools.check_wind my_lab/my_wind.py

If the file does not exist yet, the checker writes a starter there (the step of the lab's simulator, with no wind) and checks it.

Your file must define one function:

    step(position, velocity, wind, drag, dt) -> (new position, new velocity)

    position, velocity   the ball's, tensors of shape (2,)
    wind                 the velocity of the air, a tensor of shape (2,)
    drag                 the drag coefficient c
    dt                   the length of the step, 0.01 s

The checker throws the ball of "Find the physics instead" (launch velocity (5, 8), drag 0.08) for 200 steps
with your step, and asks:

    the lab's simulator when calm    with no wind, the same flight as simulate in dllabs/inverse/physics.py
    the gradient reaches the wind    the end point has a gradient with respect to the wind, finite and not zero
    finds the hidden wind            from a noisy recording of a flight in a wind it does not know, gradient descent
                                     through your 200 steps finds that wind within 0.2

It also prints the gradient with respect to the wind when there is no drag. Like an experiment, every run keeps
its verdicts in runs/check_wind/<date and time>/.
"""
import importlib.util
import sys
from pathlib import Path

import torch

from dllabs.common.cli import base_parser, start
from dllabs.inverse.physics import simulate

STARTER = '''"""My simulator step with wind, for the lab "Differentiate the program" (Part 1).

Check it with:   python -m dllabs.tools.check_wind my_lab/my_wind.py

position, velocity, wind: tensors of shape (2,).  drag: the drag coefficient c.  dt: the length of the step.
Return the new position and the new velocity.
"""
import torch

GRAVITY = 9.81
DOWN = torch.tensor([0.0, -1.0])


def step(position, velocity, wind, drag, dt):
    # one step of simulate in dllabs/inverse/physics.py, which knows nothing of the wind: add it
    speed = velocity.norm()
    velocity = velocity + dt * (GRAVITY * DOWN - drag * velocity * speed)
    position = position + dt * velocity
    return position, velocity
'''

CHECKS = ("the lab's simulator when calm", "the gradient reaches the wind", "finds the hidden wind")
LAUNCH, DRAG, HIDDEN_WIND, STEPS, DT = (5.0, 8.0), 0.08, (-3.0, 0.0), 200, 0.01


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_wind", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "step"):
        raise SystemExit(f"{path} must define a function called step(position, velocity, wind, drag, dt)")
    return module.step


def flight(step, wind: torch.Tensor, drag: float = DRAG) -> torch.Tensor:
    """The path of the ball with the student's step, shape (201, 2)."""
    position, velocity = torch.zeros(2), torch.tensor(LAUNCH)
    path = [position]
    for _ in range(STEPS):
        position, velocity = step(position, velocity, wind, drag, DT)
        if not isinstance(position, torch.Tensor) or position.shape != (2,):
            raise ValueError(f"step must return two tensors of shape (2,); the position was {type(position).__name__} {tuple(getattr(position, 'shape', ()))}")
        path.append(position)
    return torch.stack(path)


def wind_gradient(step, drag: float):
    """The gradient of the end point (x + y) with respect to the wind, at no wind; None if none reaches it."""
    wind = torch.zeros(2, requires_grad=True)
    end = flight(step, wind, drag)[-1]
    if not end.requires_grad:
        return None
    gradient = torch.autograd.grad(end.sum(), wind, allow_unused=True)[0]
    return gradient


def run_checks(step, seed: int = 0, iterations: int = 200) -> tuple[dict, dict]:
    results, numbers = {}, {}
    try:
        calm = flight(step, torch.zeros(2)).detach()
        gap = (calm - simulate(torch.tensor(LAUNCH), 9.81, DRAG, steps=STEPS, dt=DT)).abs().max().item()
        results[CHECKS[0]] = (gap < 1e-4, f"with no wind, your path is at most {gap:.2g} from the lab's (limit 1e-4)")
        gradient = wind_gradient(step, DRAG)
        if gradient is None:
            results[CHECKS[1]] = (False, "no gradient reaches the wind: somewhere the wind is used through a number Python computed (float, .item(), a NumPy array), or not at all")
        else:
            ok = bool(torch.isfinite(gradient).all()) and gradient.abs().max().item() > 1e-6
            results[CHECKS[1]] = (ok, f"d(x + y at the end) / d wind = ({gradient[0]:.3f}, {gradient[1]:.3f})")
            calm_gradient = wind_gradient(step, 0.0)
            if calm_gradient is not None:
                numbers["gradient with no drag, x"], numbers["gradient with no drag, y"] = calm_gradient[0].item(), calm_gradient[1].item()
        if not results[CHECKS[1]][0]:
            results[CHECKS[2]] = (False, "it cannot be searched for without a gradient")
            return results, numbers
        g = torch.Generator().manual_seed(seed)
        observed = true_flight(torch.tensor(HIDDEN_WIND)) + 0.02 * torch.randn(STEPS + 1, 2, generator=g)
        wind = torch.zeros(2, requires_grad=True)
        opt = torch.optim.Adam([wind], lr=0.2)
        for _ in range(iterations):
            loss = ((flight(step, wind) - observed) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        found = wind.detach()
        off = (found - torch.tensor(HIDDEN_WIND)).norm().item()
        numbers.update({"wind found, x": found[0].item(), "wind found, y": found[1].item(), "mismatch with the recording": loss.item()})
        results[CHECKS[2]] = (off < 0.2, f"found ({round(found[0].item(), 2) + 0.0:.2f}, {round(found[1].item(), 2) + 0.0:.2f}), {off:.2f} from the hidden wind (limit 0.2); mean squared mismatch {loss.item():.1e} (the noise alone gives about 4e-4)")
    except Exception as error:                                  # a crash fails what is left, and says why
        said = f"it crashed: {type(error).__name__}: {error}"
        for name in CHECKS:
            results.setdefault(name, (False, said))
    return results, numbers


def true_flight(wind: torch.Tensor) -> torch.Tensor:
    """The recording's physics: drag acts on the velocity of the ball relative to the air."""
    position, velocity = torch.zeros(2), torch.tensor(LAUNCH)
    down = torch.tensor([0.0, -1.0])
    path = [position]
    for _ in range(STEPS):
        relative = velocity - wind
        velocity = velocity + DT * (9.81 * down - DRAG * relative * relative.norm())
        position = position + DT * velocity
        path.append(position)
    return torch.stack(path)


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your file, which defines step(position, velocity, wind, drag, dt)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter, the lab's step with no wind. Change it, then run this again.\n")
    _, run = start(args, "check_wind")
    results, numbers = run_checks(load(path), args.seed)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:30s} {observed}")
    if "gradient with no drag, x" in numbers:
        print(f"\nwith no drag (c = 0), d(x + y at the end) / d wind = ({round(numbers['gradient with no drag, x'], 3) + 0.0:.3f}, {round(numbers['gradient with no drag, y'], 3) + 0.0:.3f})")
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()},
                **{k: float(f"{v:.3g}") for k, v in numbers.items()}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
