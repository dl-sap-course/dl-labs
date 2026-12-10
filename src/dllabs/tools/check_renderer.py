"""Check a renderer that YOU wrote. Used in the coding challenge of the lab "Differentiate the program".

    python -m dllabs.tools.check_renderer my_lab/my_renderer.py

If the file does not exist yet, the checker writes a starter there (the 50 Gaussians of Part 2) and checks it.

Your file must define two functions:

    init(generator) -> a dictionary of tensors: the parameters, at their starting values
    render(params, points) -> the brightness at each point, shape (p,)

    generator   a torch.Generator, for any random starting values
    points      the coordinates (x, y) of the pixels, shape (p, 2), between -1 and 1

The checker fits your parameters to the picture of Part 2 (64 x 64 pixels) exactly as `splat_image` does,
500 steps of Adam with learning rate 0.02 on the mean squared error, and asks:

    renders the picture              the output has one finite brightness per pixel
    at most 300 numbers              as many as 50 Gaussians of 6 parameters
    the gradient reaches every       at the start, every parameter tensor gets a gradient that is not zero
    parameter
    3 dB better than 50 Gaussians    the PSNR of your fit beats that of 50 Gaussians by at least 3 dB

It saves picture.png (the target, your fit and the fit of 50 Gaussians). Like an experiment, every run keeps its
verdicts in runs/check_renderer/<date and time>/.
"""
import importlib.util
import sys
from pathlib import Path

import torch

from dllabs.common.cli import base_parser, start
from dllabs.fields import signals
from dllabs.inverse.render import Blobs
from dllabs.labs.differentiable.splat_image import target_picture
from dllabs.viz import images

STARTER = '''"""My renderer, for the coding challenge of the lab "Differentiate the program".

Check it with:   python -m dllabs.tools.check_renderer my_lab/my_renderer.py

init(generator) returns the parameters, a dictionary of tensors, at their starting values (at most 300 numbers in all).
render(params, points) returns the brightness at each point; points has shape (p, 2), coordinates between -1 and 1.
"""
import math

import torch

N = 50


def init(generator):
    # the 50 Gaussians of Part 2, started as Blobs starts them
    return {
        "centre": torch.rand(N, 2, generator=generator) * 1.8 - 0.9,
        "log_width": torch.full((N, 2), math.log(0.15)),
        "angle": torch.zeros(N),
        "brightness": torch.full((N,), 0.1),
    }


def render(params, points):
    offset = points[:, None, :] - params["centre"][None, :, :]            # (p, N, 2)
    cos, sin = torch.cos(params["angle"]), torch.sin(params["angle"])
    along = offset[..., 0] * cos + offset[..., 1] * sin                   # coordinates in each Gaussian's own axes
    across = -offset[..., 0] * sin + offset[..., 1] * cos
    width = params["log_width"].exp()
    falloff = torch.exp(-0.5 * ((along / width[:, 0]) ** 2 + (across / width[:, 1]) ** 2))
    return (falloff * params["brightness"]).sum(dim=1)
'''

CHECKS = ("renders the picture", "at most 300 numbers", "the gradient reaches every parameter", "3 dB better than 50 Gaussians")
SIZE, ITERATIONS, LR, BUDGET, MARGIN_DB = 64, 500, 0.02, 300, 3.0


def load(path: Path):
    spec = importlib.util.spec_from_file_location("student_renderer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("init", "render"):
        if not hasattr(module, name):
            raise SystemExit(f"{path} must define two functions, init(generator) and render(params, points); {name} is missing")
    return module


def fit(render, params: dict, points, target, iterations: int | None = None) -> torch.Tensor:
    opt = torch.optim.Adam(list(params.values()), lr=LR)
    for _ in range(iterations or ITERATIONS):
        loss = ((render(params, points) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return render(params, points)


def gaussians_psnr(points, target, seed: int) -> tuple[float, torch.Tensor]:
    scene = Blobs(50, seed=seed)
    params = dict(scene.named_parameters())
    out = fit(lambda p, x: scene(x), params, points, target)
    return signals.psnr(out, target), out


def run_checks(module, seed: int = 0) -> tuple[dict, dict, dict]:
    points = signals.grid(SIZE)
    target = target_picture("waves", SIZE).reshape(-1)
    results, numbers, pictures = {}, {}, {"target": target.reshape(SIZE, SIZE)}
    try:
        params = module.init(torch.Generator().manual_seed(seed))
        if not isinstance(params, dict) or not all(isinstance(v, torch.Tensor) for v in params.values()):
            raise ValueError("init must return a dictionary of tensors")
        params = {k: v.detach().clone().float().requires_grad_(True) for k, v in params.items()}
        first = module.render(params, points)
        ok = isinstance(first, torch.Tensor) and first.shape == (SIZE * SIZE,) and bool(torch.isfinite(first).all())
        results[CHECKS[0]] = (ok, f"{SIZE * SIZE} finite values" if ok else
                              f"render must return shape ({SIZE * SIZE},) with finite values; it returned {type(first).__name__} {tuple(getattr(first, 'shape', ()))}")
        count = sum(v.numel() for v in params.values())
        numbers["numbers fitted"] = count
        results[CHECKS[1]] = (count <= BUDGET, f"{count} numbers in {len(params)} tensors (limit {BUDGET})")
        if not ok:
            raise ValueError("the picture could not be rendered")
        loss = ((first - target) ** 2).mean()
        grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
        dead = [k for k, gr in zip(params, grads) if gr is None or not bool(torch.isfinite(gr).all()) or gr.abs().max().item() == 0]
        results[CHECKS[2]] = (not dead, "every parameter tensor gets a gradient" if not dead else
                              "no gradient reaches " + ", ".join(dead) + ": a hard decision (a comparison, rounding, .item()) passes no gradient")
        mine = fit(module.render, params, points, target)
        numbers["your PSNR"] = signals.psnr(mine, target)
        pictures["your fit"] = mine.reshape(SIZE, SIZE)
        theirs, out = gaussians_psnr(points, target, seed)
        numbers["50 Gaussians PSNR"] = theirs
        pictures["50 Gaussians"] = out.reshape(SIZE, SIZE)
        better = numbers["your PSNR"] - theirs
        results[CHECKS[3]] = (count <= BUDGET and better >= MARGIN_DB,
                              f"your fit {numbers['your PSNR']:.1f} dB, 50 Gaussians {theirs:.1f} dB: {better:+.1f} dB (needed: +{MARGIN_DB:g}, with at most {BUDGET} numbers)")
    except Exception as error:                                  # a crash fails what is left, and says why
        said = f"it crashed: {type(error).__name__}: {error}"
        for name in CHECKS:
            results.setdefault(name, (False, said))
    return results, numbers, pictures


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your file, which defines init(generator) and render(params, points)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    path = Path(args.file)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STARTER)
        print(f"{path} did not exist: it now holds a starter, the 50 Gaussians of Part 2. Change it, then run this again.\n")
    _, run = start(args, "check_renderer")
    torch.manual_seed(args.seed)
    results, numbers, pictures = run_checks(load(path), args.seed)
    for name, (passed, observed) in results.items():
        print(f"{'pass' if passed else 'FAIL'}   {name:38s} {observed}")
    if len(pictures) > 1:
        images.panels({k: v.clamp(0, 1) for k, v in pictures.items()}, run.path("picture.png"))
    failed = [name for name, (passed, _) in results.items() if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    run.finish({"checks passed": len(results) - len(failed), **{name: ("pass" if passed else "FAIL") + ": " + observed for name, (passed, observed) in results.items()},
                **{k: float(f"{v:.3g}") for k, v in numbers.items()}})
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for passed, _ in main().values()) else 1)
