"""Module M6: a network that writes the weights of another network (a hypernetwork).

There is a family of tasks: fit the curve y = a * sin(x + shift), for some loudness a and some shift.
A small "target" network with 49 weights can fit any one of them, if it is trained on it. A second
network, the hypernetwork, is trained to OUTPUT those 49 weights when told a and the shift. After
that, the weights for a new task come from one pass through the hypernetwork, with no training on that task.

    python -m dllabs.labs.gradients.hypernetwork
    python -m dllabs.labs.gradients.hypernetwork --outside

--outside  test on tasks with a larger loudness than any seen during training

Gradients here flow from the loss, through the target network, into the weights that produced
its weights. The same idea is used today to generate adapters for language models in one step.

Before you run it: how many training steps would the target network need to fit a new curve from
scratch? How many does the hypernetwork need?
"""
import math

import torch

from dllabs.common.cli import base_parser, start
from dllabs.models.mlp import MLP

HIDDEN = 16
N_WEIGHTS = HIDDEN + HIDDEN + HIDDEN + 1          # first layer weights and biases, second layer weights and bias


def target_network(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """A network 1 -> 16 -> 1 whose weights are GIVEN as one vector of 49 numbers. x has shape (n, 1)."""
    w1, b1, w2, b2 = weights[:HIDDEN], weights[HIDDEN:2 * HIDDEN], weights[2 * HIDDEN:3 * HIDDEN], weights[-1]
    return torch.tanh(x * w1 + b1) @ w2[:, None] + b2


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--outside", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "hypernetwork")
    g = torch.Generator().manual_seed(args.seed)
    curve = lambda x, a, shift: a * torch.sin(x + shift)
    def task(outside=False):
        a = (2.0 + torch.rand((), generator=g)) if outside else (0.5 + 1.5 * torch.rand((), generator=g))
        return a.to(device), (math.pi * torch.rand((), generator=g)).to(device)
    hyper = MLP(2, N_WEIGHTS, width=64, depth=2).to(device)
    opt = torch.optim.Adam(hyper.parameters(), lr=1e-3)
    for step in range(1, args.train_steps + 1):
        a, shift = task()
        x = (torch.rand(64, 1, generator=g) * 6 - 3).to(device)
        weights = hyper(torch.stack([a, shift])[None])[0]                      # the hypernetwork writes the 49 weights for this task
        loss = ((target_network(x, weights) - curve(x, a, shift)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            run.log(step=step, loss=round(loss.item(), 5))

    x_test = torch.linspace(-3, 3, 200, device=device).unsqueeze(1)
    generated, scratch = [], {0: [], 30: [], 300: []}
    for _ in range(20):                                                        # twenty new tasks
        a, shift = task(args.outside)
        y = curve(x_test, a, shift)
        with torch.no_grad():
            generated.append(((target_network(x_test, hyper(torch.stack([a, shift])[None])[0]) - y) ** 2).mean().item())
        weights = (0.5 * torch.randn(N_WEIGHTS, generator=g)).to(device).requires_grad_(True)       # the ordinary way: train the target network on the task
        own = torch.optim.Adam([weights], lr=1e-2)
        for k in range(301):
            if k in scratch:
                scratch[k].append(((target_network(x_test, weights) - y) ** 2).mean().item())
            x = (torch.rand(64, 1, generator=g) * 6 - 3).to(device)
            step_loss = ((target_network(x, weights) - curve(x, a, shift)) ** 2).mean()
            own.zero_grad()
            step_loss.backward()
            own.step()
    mean = lambda values: sum(values) / len(values)
    print(f"twenty new tasks{' with a loudness never seen in training' if args.outside else ''}   device: {device}")
    print(f"error of the network written by the hypernetwork (0 training steps on the task): {mean(generated):.4f}")
    for k, values in scratch.items():
        print(f"error of a target network trained from scratch for {k:3d} steps:                  {mean(values):.4f}")
    return run.finish({"generated": round(mean(generated), 5), **{f"scratch_{k}_steps": round(mean(v), 5) for k, v in scratch.items()}})


if __name__ == "__main__":
    main()
