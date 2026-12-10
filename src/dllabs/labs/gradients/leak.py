"""Part 3: what a gradient gives away.

Someone computes a gradient on private images and shares only the gradient. How much of the
images can be recovered from it?

    python -m dllabs.labs.gradients.leak --batch-size 1 --exact
    python -m dllabs.labs.gradients.leak --batch-size 8
    python -m dllabs.labs.gradients.leak --batch-size 8 --repeat-labels
    python -m dllabs.labs.gradients.leak --batch-size 8 --repeat-labels --steps 12000
    python -m dllabs.labs.gradients.leak --batch-size 8 --unknown-labels
    python -m dllabs.labs.gradients.leak --batch-size 32 --repeat-labels
    python -m dllabs.labs.gradients.leak --batch-size 8 --activation relu

--exact           one image: read the image and its label straight off the gradient, with no optimisation
--repeat-labels   take the images as they come, so that several may show the same digit
--unknown-labels  the attacker does not know the labels either
--steps           number of optimisation steps of the attacker

Quality is the PSNR, 10 log10(1 / MSE) in decibels (dB): a grey image scores about 10; above 20 dB the script
counts the digit as recognisable.

Before you run it: which of these makes recovery impossible, and which only makes it slower?
"""
import torch
import torch.nn.functional as F
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import leakage
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--exact", action="store_true")
    p.add_argument("--repeat-labels", action="store_true")
    p.add_argument("--unknown-labels", action="store_true")
    p.add_argument("--activation", default="sigmoid", choices=("sigmoid", "relu"))
    p.add_argument("--steps", type=int, default=600)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "leak")
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.Sigmoid() if args.activation == "sigmoid" else nn.ReLU(), nn.Linear(128, 10)).to(device)
    pool, pool_labels = digits.subset(4000, seed=0)
    if args.repeat_labels or args.batch_size > 10:
        chosen = list(range(args.batch_size))                                            # as they come: labels may repeat
    else:
        chosen = [int((pool_labels == digit).nonzero()[0]) for digit in range(args.batch_size)]     # one image of each digit
    private, labels = pool[chosen].to(device), pool_labels[chosen].to(device)
    shared = torch.autograd.grad(F.cross_entropy(model(private), labels), list(model.parameters()))   # this is all the attacker sees

    if args.exact:
        assert args.batch_size == 1, "--exact works for one image"
        recovered = leakage.input_from_linear_layer(shared[0], shared[1]).reshape(1, 1, 28, 28)
        guessed_label = leakage.label_from_last_layer(shared[3])
        error = (recovered - private).abs().max().item()
        images.panels({"private image": private[0, 0], "read off the gradient": recovered[0, 0]}, run.path("recovered.png"))
        print(f"largest error in any pixel: {error:.1e}")
        print(f"label read off the last layer's bias gradient: {guessed_label}   (true label: {int(labels[0])})")
        return run.finish({"largest_pixel_error": float(f"{error:.1e}"), "label_recovered": guessed_label == int(labels[0])})

    g = torch.Generator().manual_seed(args.seed)
    recovered = leakage.recover_batch(model, shared, args.batch_size, (1, 28, 28), None if args.unknown_labels else labels, args.steps, generator=g)
    quality = leakage.quality_of_recovery(recovered, private)
    closest = ((private.flatten(1)[:, None] - recovered.flatten(1)[None]) ** 2).mean(-1).argmin(dim=1)
    shown = min(4, args.batch_size)
    images.panels({**{f"private {i}": private[i, 0] for i in range(shown)}, **{f"recovered, {quality[i]:.0f} dB": recovered[closest[i], 0] for i in range(shown)}}, run.path("recovered.png"), columns=shown)

    print(f"batch: {args.batch_size}   labels repeat: {args.repeat_labels or args.batch_size > 10}   labels known: {not args.unknown_labels}   activation: {args.activation}   optimisation steps: {args.steps}   device: {device}")
    print(f"median PSNR of the recovered images: {quality.median().item():.1f} dB")
    print(f"recognisable (above 20 dB):         {(quality > 20).float().mean().item():.0%}")
    return run.finish({"median_quality_db": round(quality.median().item(), 2), "recognisable_share": round((quality > 20).float().mean().item(), 4)})


if __name__ == "__main__":
    main()
