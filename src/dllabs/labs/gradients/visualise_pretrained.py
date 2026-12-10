"""Module M5: activation maximisation on a real image network. A slow run: use a GPU (for example on Colab).

The same procedure as in Part 2, on a ResNet-18 trained on a million photographs. This module needs
the extra library torchvision (already present on Colab) and downloads the network once (45 MB).

    python -m dllabs.labs.gradients.visualise_pretrained
    python -m dllabs.labs.gradients.visualise_pretrained --classes 1 76 950 --no-prior

Class numbers are ImageNet classes: 1 goldfish, 76 tarantula, 309 bee, 417 balloon, 950 orange.

Before you run it: recall what the prior produced on the digit classifier in Part 2. What will it
produce on a network that had to tell a thousand kinds of photographs apart?
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.grads import input_grad
from dllabs.viz import images

NAMES = {1: "goldfish", 76: "tarantula", 309: "bee", 417: "balloon", 950: "orange"}


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--classes", type=int, nargs="+", default=[1, 76, 950])
    p.add_argument("--no-prior", action="store_true", help="no smoothness term and no random shifts")
    p.add_argument("--steps", type=int, default=300)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "visualise_pretrained")
    try:
        import torchvision
    except ImportError:
        raise SystemExit("this module needs torchvision:  pip install torchvision   (it is already installed on Colab)")
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    normalise = lambda image: (image - mean) / std
    g = torch.Generator().manual_seed(args.seed)
    pictures, confidences = {}, {}
    for target in args.classes:
        image = input_grad.maximise_class(model, target, args.steps, 0.0 if args.no_prior else 40.0, (1, 3, 224, 224), jitter=0 if args.no_prior else 16, normalise=normalise, raw_score=True, generator=g)
        with torch.no_grad():
            confidence = F.softmax(model(normalise(image)), dim=1)[0, target].item()
        name = NAMES.get(target, f"class {target}")
        pictures[f"{name}, confidence {confidence:.0%}"] = image[0].permute(1, 2, 0)
        confidences[name] = round(confidence, 4)
        print(f"  {name}: confidence {confidence:.1%}")
    images.panels(pictures, run.path("what_it_wants.png"))
    print(f"prior (smoothness and random shifts): {not args.no_prior}   device: {device}")
    return run.finish({"confidence": confidences})


if __name__ == "__main__":
    main()
