"""Optional module M8: a server that chooses the weights.

In Part 3 the optimisation attack recovers almost nothing from a batch of 32 images. That attacker only
observed. In federated learning the server also SENDS the model. Here it sets the first layer so that each
unit fires for the images brighter than its own threshold, and then reads the batch off one gradient with
the ratio of Part 3's by-hand item. No optimisation.

    python -m dllabs.labs.gradients.chosen_weights
    python -m dllabs.labs.gradients.chosen_weights --hidden 1024
    python -m dllabs.labs.gradients.chosen_weights --batch-size 8

--hidden   number of units in the first layer, which is the number of brightness thresholds

Responsible use: as in the rest of the lab, this is a small model and the lab's own digit images. The point
is what a gradient reveals, not a recipe against anyone's system.
The count below compares each candidate with the true images; a real attacker would still have to tell the
clean candidates from the mixtures.

Before you run it: the server cannot change the batch, only the weights. Of 32 images, how many can it read exactly? Why not all?
"""
import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import leakage
from dllabs.viz import images

EXACT = 60        # decibels: above this a recovered image equals the private one up to rounding


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "chosen_weights")
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, args.hidden), nn.ReLU(), nn.Linear(args.hidden, 10)).to(device)
    pool, pool_labels = digits.subset(4000, seed=0)
    private, labels = pool[:args.batch_size].to(device), pool_labels[:args.batch_size].to(device)    # as they come, as in `leak --batch-size 32`

    def shared_gradient():                                                                # this is all the server receives
        return torch.autograd.grad(F.cross_entropy(model(private), labels), list(model.parameters()))

    def read_exactly(candidates):                                                         # quality of the closest candidate, for each private image
        return leakage.quality_of_recovery(candidates.reshape(-1, 1, 28, 28).clamp(0, 1), private)

    weight_gradient, bias_gradient, *_ = shared_gradient()
    observer = read_exactly(leakage.inputs_from_each_row(weight_gradient, bias_gradient))            # random weights: the server only looks

    leakage.choose_first_layer(model[1], model[3], pool[1000:].flatten(1).mean(dim=1).to(device))   # thresholds from OTHER digits than the private ones
    weight_gradient, bias_gradient, *_ = shared_gradient()
    candidates = leakage.inputs_from_chosen_first_layer(weight_gradient, bias_gradient).reshape(-1, 1, 28, 28).clamp(0, 1)
    chooser = read_exactly(candidates)

    closest = ((private.flatten(1)[:, None] - candidates.flatten(1)[None]) ** 2).mean(-1).argmin(dim=1)
    shown = min(4, args.batch_size)
    images.panels({**{f"private {i}": private[i, 0] for i in range(shown)}, **{f"read, {min(chooser[i].item(), 999):.0f} dB": candidates[closest[i], 0] for i in range(shown)}}, run.path("read.png"), columns=shown)

    n = args.batch_size
    print(f"batch: {n}   units in the first layer: {args.hidden}   activation: relu   optimisation steps: 0   device: {device}")
    print(f"random weights, the server only looks:  {int((observer > EXACT).sum())} of {n} images read exactly")
    print(f"weights chosen by the server:           {int((chooser > EXACT).sum())} of {n} images read exactly   (candidates: {len(candidates)})")
    print("to compare: `leak --batch-size 32 --repeat-labels` is Part 3's optimisation attack on the same 32 images")
    return run.finish({"read_exactly_by_observer": int((observer > EXACT).sum()), "read_exactly_with_chosen_weights": int((chooser > EXACT).sum()), "candidates": len(candidates), "batch_size": n})


if __name__ == "__main__":
    main()
