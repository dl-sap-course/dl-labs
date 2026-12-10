"""Module M4: how much of the image is still inside the network? (Mahendran and Vedaldi, 2014)

Take the activations of one layer of the shipped classifier for some images. Then start from noise
and adjust an image until ITS activations at that layer match. The better the result, the more of
the image that layer still holds.

    python -m dllabs.labs.gradients.invert_features

Before you run it: the classifier's ten outputs are enough to name the digit. Are they enough to draw it?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.labs.gradients.train_classifier import load
from dllabs.viz import images

LAYERS = {"after the first convolution and pooling": 3, "after the second convolution and pooling": 6, "the ten outputs": 8}


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--steps", type=int, default=500)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "invert_features")
    model = load(device)
    x, _ = digits.subset(args.n, seed=0, split="test")
    x = x.to(device)
    results, pictures = {}, {"original": x[0, 0]}
    for name, cut in LAYERS.items():
        part = model[:cut]
        with torch.no_grad():
            target = part(x)
        torch.manual_seed(args.seed)
        guess = (0.5 + 0.05 * torch.randn_like(x)).requires_grad_(True)
        opt = torch.optim.Adam([guess], lr=0.05)
        for _ in range(args.steps):
            loss = ((part(guess) - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            guess.data.clamp_(0, 1)
        error = ((guess.detach() - x) ** 2).flatten(1).mean(dim=1)
        with torch.no_grad():
            same = (model(guess).argmax(dim=1) == model(x).argmax(dim=1)).float().mean().item()
        results[name] = {"numbers kept by the layer": int(target[0].numel()), "quality (dB)": (10 * torch.log10(1 / error)).median().item(), "classified like the original": same}
        pictures[name.replace(" and pooling", "")] = guess.detach()[0, 0]
    images.panels(pictures, run.path("reconstructions.png"))
    print(f"images: {args.n}   device: {device}   (a grey image scores about 10 dB)")
    for name, r in results.items():
        print(f"  {name:42s} {r['numbers kept by the layer']:5d} numbers   {r['quality (dB)']:6.1f} dB   classified like the original: {r['classified like the original']:.0%}")
    return run.finish({k: {a: round(b, 3) for a, b in v.items()} for k, v in results.items()})


if __name__ == "__main__":
    main()
