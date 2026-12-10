"""Module M3: does a saliency map explain the model? (Adebayo et al., 2018)

A saliency map highlights the pixels a model's answer is sensitive to. If it explains THE MODEL, it
should change when the model changes. This script compares the map of the shipped classifier with
the maps of other models, using rank correlation (1 = the same ranking of pixels, 0 = unrelated).

    python -m dllabs.labs.gradients.saliency_check

The plain gradient with all weights random is a check of Lecture 9.3 (Sanity check: randomize the
weights). Before you run it: how similar will the "gradient times input" maps of the trained and
of the untrained classifier be?
"""
import torch

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import input_grad
from dllabs.labs.gradients.train_classifier import load
from dllabs.models import classifiers
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=300)
    return p.parse_args(argv)


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Average over images of the correlation between the pixel rankings of two maps."""
    ra, rb = a.flatten(1).argsort(dim=1).argsort(dim=1).float(), b.flatten(1).argsort(dim=1).argsort(dim=1).float()
    ra, rb = ra - ra.mean(dim=1, keepdim=True), rb - rb.mean(dim=1, keepdim=True)
    return ((ra * rb).sum(dim=1) / (ra.norm(dim=1) * rb.norm(dim=1))).mean().item()


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "saliency_check")
    model = load(device)
    x, y = digits.subset(args.n, seed=0, split="test")
    x, y = x.to(device), y.to(device)
    train_images, train_labels = digits.subset(10000, seed=0)
    torch.manual_seed(args.seed + 1)
    another = classify.train(classifiers.build("conv").to(device), train_images, train_labels, 400, seed=args.seed + 1, device=device)
    random_model = classifiers.build("conv").to(device)
    last_layer_random = load(device)
    torch.nn.init.normal_(last_layer_random[-1].weight, std=0.02)

    reference = input_grad.saliency(model, x, y)
    results = {"the same model, asked about another class": rank_correlation(reference, input_grad.saliency(model, x, (y + 1) % 10)),
               "another model trained the same way": rank_correlation(reference, input_grad.saliency(another, x, y)),
               "the last layer replaced by random weights": rank_correlation(reference, input_grad.saliency(last_layer_random, x, y)),
               "all weights random (an untrained model)": rank_correlation(reference, input_grad.saliency(random_model, x, y)),
               "the image itself": rank_correlation(reference, x),
               "gradient times input: trained against untrained": rank_correlation(reference * x, input_grad.saliency(random_model, x, y) * x)}
    images.panels({"image": x[0, 0], "saliency, trained model": reference[0, 0] / reference[0, 0].max(),
                   "saliency, untrained model": (lambda s: s / s.max())(input_grad.saliency(random_model, x[:1], y[:1])[0, 0])}, run.path("maps.png"))
    print(f"rank correlation with the saliency map of the trained classifier ({args.n} test images)   device: {device}")
    for name, value in results.items():
        print(f"  {name:50s} {value:5.2f}")
    return run.finish({k: round(v, 4) for k, v in results.items()})


if __name__ == "__main__":
    main()
