"""Part 2: activation maximisation, the image the classifier scores highest.

Start from grey noise and change the IMAGE, by gradient ascent, until the shipped digit classifier
is sure it sees the class --target.

    python -m dllabs.labs.gradients.visualise --target 3
    python -m dllabs.labs.gradients.visualise --target 3 --smoothness 8
    python -m dllabs.labs.gradients.visualise --target 0 --smoothness 8

--smoothness adds a prior, a total variation penalty: neighbouring pixels should be alike.

Lecture 9.4 (What our MNIST network "imagines") shows such images; this run checks them on the lab's
classifier. Before you run it: on a plain grey image, will the classifier spread its probability over
the ten classes, or put most of it on one?
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.grads import input_grad
from dllabs.labs.gradients.train_classifier import load
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--target", type=int, default=3)
    p.add_argument("--smoothness", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=300)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "visualise")
    model = load(device)
    g = torch.Generator().manual_seed(args.seed)
    image = input_grad.maximise_class(model, args.target, args.steps, args.smoothness, generator=g)
    with torch.no_grad():
        confidence = F.softmax(model(image), dim=1)[0, args.target].item()
        grey = F.softmax(model(torch.full((1, 1, 28, 28), 0.5, device=device)), dim=1)[0]
    images.panels({f"what excites class {args.target}\nconfidence {confidence:.0%}": image[0, 0]}, run.path("image.png"))
    print(f"target class: {args.target}   smoothness prior: {args.smoothness}   device: {device}")
    print(f"the classifier's confidence that this image is a {args.target}: {confidence:.1%}")
    print(f"fraction of pixels far from grey: {((image - 0.5).abs() > 0.2).float().mean().item():.0%}")
    print(f"for comparison, a plain grey image is called a {int(grey.argmax())} with confidence {grey.max().item():.1%}")
    return run.finish({"confidence": round(confidence, 4), "grey_image_class": int(grey.argmax()), "grey_image_confidence": round(grey.max().item(), 4)})


if __name__ == "__main__":
    main()
