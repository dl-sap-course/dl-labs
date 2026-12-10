"""Module M7: training through a step that has no gradient (spiking neurons and surrogate gradients).

A spiking neuron collects its input over time in a "potential". When the potential passes 1 the
neuron emits a spike (output 1, otherwise 0) and the potential is reset. Brains and low-power
chips compute this way. The spike is a step function: its derivative is 0 everywhere except at
the threshold, where it does not exist. Backpropagation gets nothing.

The surrogate gradient trick: in the forward pass use the true step; in the backward pass PRETEND
its derivative was that of a smooth curve of similar shape.

    python -m dllabs.labs.gradients.surrogate --backward true
    python -m dllabs.labs.gradients.surrogate --backward surrogate
    python -m dllabs.labs.gradients.surrogate --backward surrogate --slope 100

--slope  how steep the pretended curve is; a very steep one is close to the true step

A digit is shown for 10 time steps; each pixel fires at random with a probability equal to its
brightness. 100 spiking neurons read the pixels, and 10 output units count their spikes.

Before you run it: the gradient used for training is deliberately wrong. Why could it still point
in a useful direction?
"""
import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.data import digits


class Spike(torch.autograd.Function):
    """Forward: 1 if the potential is above the threshold, else 0. Backward: the slope of a smooth stand-in."""

    @staticmethod
    def forward(ctx, potential, slope):
        ctx.save_for_backward(potential)
        ctx.slope = slope
        return (potential > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (potential,) = ctx.saved_tensors
        if ctx.slope is None:
            return torch.zeros_like(potential), None                       # the true derivative of a step: zero
        return grad_output / (1 + ctx.slope * potential.abs()) ** 2, None  # the derivative of a "fast sigmoid"


class SpikingNetwork(nn.Module):
    def __init__(self, hidden: int = 100, slope: float | None = 5.0, leak: float = 0.9):
        super().__init__()
        self.into, self.out = nn.Linear(784, hidden), nn.Linear(hidden, 10)
        self.slope, self.leak = slope, leak

    def forward(self, spikes_in: torch.Tensor):
        """spikes_in: (time, batch, 784) of 0s and 1s. Returns class logits and the average firing rate of the hidden neurons."""
        potential = torch.zeros(spikes_in.shape[1], self.into.out_features, device=spikes_in.device)
        scores, fired = 0, 0
        for now in spikes_in:
            potential = self.leak * potential + self.into(now)             # leak a little, add the new input
            spike = Spike.apply(potential - 1.0, self.slope)
            potential = potential * (1 - spike.detach())                   # a neuron that fired starts again from 0
            scores = scores + self.out(spike)
            fired = fired + spike.mean()
        return scores / len(spikes_in), fired / len(spikes_in)


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--backward", default="surrogate", choices=("true", "surrogate"))
    p.add_argument("--slope", type=float, default=5.0)
    p.add_argument("--time-steps", type=int, default=10)
    p.add_argument("--train-steps", type=int, default=600)
    p.add_argument("--n-train", type=int, default=5000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "surrogate")
    images, labels = digits.subset(args.n_train, seed=args.seed)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    g = torch.Generator().manual_seed(args.seed)
    encode = lambda batch: (torch.rand(args.time_steps, *batch.flatten(1).shape, generator=g) < batch.flatten(1)).float().to(device)
    model = SpikingNetwork(slope=None if args.backward == "true" else args.slope).to(device)
    first_layer_gradient = []

    def loss_fn(step):
        i = torch.randint(0, args.n_train, (64,), generator=g)
        scores, _ = model(encode(images[i]))
        return F.cross_entropy(scores, labels[i].to(device))

    def note(step, loss):
        run.log(step=step, loss=round(loss, 4))
    probe = loss_fn(0)
    probe.backward()
    first_layer_gradient = model.into.weight.grad.norm().item()
    model.zero_grad()
    run_steps(model.parameters(), loss_fn, args.train_steps, lr=2e-3, on_log=note)
    with torch.no_grad():
        scores, rate = model(encode(test_images))
        accuracy = (scores.argmax(dim=1).cpu() == test_labels).float().mean().item()
    print(f"backward pass: {args.backward}{'' if args.backward == 'true' else f' (slope {args.slope:g})'}   device: {device}")
    print(f"size of the gradient reaching the first layer, before training: {first_layer_gradient:.5f}")
    print(f"accuracy on new digits: {accuracy:.1%}")
    print(f"a hidden neuron fires in {rate.item():.0%} of the time steps")
    return run.finish({"accuracy": round(accuracy, 4), "first_layer_gradient": round(first_layer_gradient, 6), "firing_rate": round(rate.item(), 4)})


if __name__ == "__main__":
    main()
