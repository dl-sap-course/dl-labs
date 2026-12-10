"""Part 5 and module M4: one network, two objectives.

A small network has a narrow layer shared by two unrelated regression tasks, and one output for each.
The loss is  weight * loss1 + (1 - weight) * loss2.

    python -m dllabs.labs.optimiser.two_tasks --width 1 --weight 0.5
    python -m dllabs.labs.optimiser.two_tasks --width 2 --weight 0.35
    python -m dllabs.labs.optimiser.two_tasks --width 4 --weight 0.5
    python -m dllabs.labs.optimiser.two_tasks --width 1 --weight 0.5 --scale-task-2 100
    python -m dllabs.labs.optimiser.two_tasks --width 2 --surgery            (module M4)
    python -m dllabs.labs.optimiser.two_tasks --width 2 --combine my_lab/my_combine.py   (the coding challenge)

--width         units in the shared layer
--scale-task-2  multiply the second task's loss by this number (as if it were measured in other units)
--surgery       instead of a weighted sum: when the two tasks' gradients on the shared weights point
                against each other, remove from each the part that opposes the other (Yu et al., 2020)
--combine FILE  instead of a weighted sum: your own function combine(g1, g2) in FILE decides the direction
                of the shared weights from the two tasks' gradients (check it first with
                python -m dllabs.tools.check_combine FILE)

Before you run it: with a shared layer of ONE unit and equal weights, will both tasks be learned half-well?
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.optim import problems
from dllabs.viz.curves import curves_and_points


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--weight", type=float, default=0.5, help="weight of task 1; task 2 gets one minus this")
    p.add_argument("--scale-task-2", type=float, default=1.0)
    p.add_argument("--surgery", action="store_true")
    p.add_argument("--combine", default=None, help="a file that defines combine(g1, g2): your own direction for the shared weights")
    p.add_argument("--train-steps", type=int, default=1500)
    return p.parse_args(argv)


def flatten(gradients) -> torch.Tensor:
    return torch.cat([g.flatten() for g in gradients])


def pcgrad(g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
    """PCGrad for two tasks (Yu et al., 2020): if the gradients conflict (negative dot product), remove from each
    the part that opposes the other, both computed from the original gradients; then average."""
    if g1 @ g2 < 0:
        g1, g2 = g1 - (g1 @ g2) / (g2 @ g2) * g2, g2 - (g1 @ g2) / (g1 @ g1) * g1
    return 0.5 * (g1 + g2)


def load_combine(path: str):
    """The function combine(g1, g2) of a student's file."""
    spec = importlib.util.spec_from_file_location("student_combine", Path(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "combine"):
        raise SystemExit(f"{path} must define a function called combine(g1, g2)")
    return module.combine


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "two_tasks")
    X, target1, target2 = (t.to(device) for t in problems.two_tasks())
    shared = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, args.width), nn.Tanh()).to(device)
    head1, head2 = nn.Linear(args.width, 1).to(device), nn.Linear(args.width, 1).to(device)
    shared_parameters, head_parameters = list(shared.parameters()), list(head1.parameters()) + list(head2.parameters())
    opt = torch.optim.Adam(shared_parameters + head_parameters, lr=3e-3)
    combine = load_combine(args.combine) if args.combine else None
    cosines, history = [], {"step": [], "task 1": [], "task 2": []}
    for step in range(1, args.train_steps + 1):
        z = shared(X)
        loss1 = ((head1(z).squeeze(1) - target1) ** 2).mean()
        loss2 = args.scale_task_2 * ((head2(z).squeeze(1) - target2) ** 2).mean()
        g1 = flatten(torch.autograd.grad(loss1, shared_parameters, retain_graph=True))      # each task's gradient on the shared weights
        g2 = flatten(torch.autograd.grad(loss2, shared_parameters, retain_graph=True))
        if step % 50 == 0:
            cosines.append(F.cosine_similarity(g1, g2, dim=0).item())
        opt.zero_grad()
        if args.surgery or combine:
            (loss1 + loss2).backward(inputs=head_parameters)                                 # the two outputs are trained as usual
            combined, position = (combine or pcgrad)(g1.detach(), g2.detach()), 0             # surgery: on conflict, remove from each the part that opposes the other
            if not isinstance(combined, torch.Tensor) or combined.shape != g1.shape:
                raise SystemExit(f"combine must return a tensor of shape {tuple(g1.shape)}")
            for p in shared_parameters:
                p.grad = combined[position:position + p.numel()].view_as(p)
                position += p.numel()
        else:
            (args.weight * loss1 + (1 - args.weight) * loss2).backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            run.log(step=step, loss_task_1=round(loss1.item(), 5), loss_task_2=round(loss2.item() / args.scale_task_2, 5))
            for key, value in (("step", step), ("task 1", loss1.item()), ("task 2", loss2.item() / args.scale_task_2)):
                history[key].append(value)
    l1, l2 = loss1.item(), loss2.item() / args.scale_task_2
    curves_and_points(run.path("losses.png"), f"shared layer of {args.width} unit{'' if args.width == 1 else 's'}, weight on task 1: {args.weight:g}" + (f", task 2 loss x {args.scale_task_2:g}" if args.scale_task_2 != 1 else ""),
                      {"predicting the mean (about 0.5)": ([1, args.train_steps], [0.5, 0.5])},
                      curves={"task 1": (history["step"], history["task 1"]), "task 2": (history["step"], history["task 2"])}, xlabel="training step", ylabel="error (MSE) on each task")
    mean_cosine = sum(cosines) / len(cosines)
    how = f"your combine, {args.combine}" if args.combine else "gradient surgery" if args.surgery else f"weights {args.weight:g} and {1 - args.weight:g}"
    print(f"shared layer: {args.width} unit{'' if args.width == 1 else 's'}   combination: {how}   task 2 loss multiplied by: {args.scale_task_2:g}   device: {device}")
    print(f"loss on task 1: {l1:.3f}     loss on task 2: {l2:.3f}     (predicting the average would score about 0.5 on each)")
    print(f"average cosine between the two tasks' gradients on the shared weights: {mean_cosine:+.2f}   (-1 = exactly opposed)")
    return run.finish({"loss_task_1": round(l1, 4), "loss_task_2": round(l2, 4), "mean_gradient_cosine": round(mean_cosine, 3)})


if __name__ == "__main__":
    main()
