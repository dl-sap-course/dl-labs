"""Train the small digit classifier that the other experiments load.

The lab ships the result, so running this is optional. It takes about ten seconds.

    python -m dllabs.labs.gradients.train_classifier
    python -m dllabs.labs.gradients.train_classifier --flip-labels 0.05 --save my_noisy_classifier.pt
"""
import torch

from dllabs.common import checkpoints, classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.models import classifiers

FILE = "digit_classifier.pt"


def build(config: dict):
    return classifiers.build(config["kind"])


def load(device="cpu", name: str = FILE):
    """The shipped classifier: two convolutions and one linear layer, about 96% accurate."""
    return checkpoints.load(name, build, device)[0]


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--kind", default="conv", choices=classifiers.KINDS)
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--train-steps", type=int, default=400)
    p.add_argument("--flip-labels", type=float, default=0.0, help="replace this fraction of the training labels by wrong ones")
    p.add_argument("--save", default=None)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "train_classifier")
    images, labels = digits.subset(args.n_train, seed=0)
    if args.flip_labels > 0:
        g = torch.Generator().manual_seed(args.seed + 7)
        flipped = torch.rand(len(labels), generator=g) < args.flip_labels
        labels = torch.where(flipped, (labels + torch.randint(1, 10, labels.shape, generator=g)) % 10, labels)
    model = classify.train(classifiers.build(args.kind).to(device), images, labels, args.train_steps, seed=args.seed, device=device,
                           on_log=lambda s, l: run.log(step=s, loss=round(l, 4)))
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    accuracy = classify.accuracy(model, test_images, test_labels)
    file = checkpoints.save(model, args.save or run.path("model.pt"), {"kind": args.kind})
    print(f"classifier: {args.kind}   training images: {args.n_train}   device: {device}")
    print(f"accuracy on 2,000 test images: {accuracy:.1%}")
    print(f"checkpoint written to {file}")
    return run.finish({"test_accuracy": round(accuracy, 4), "checkpoint": str(file)})


if __name__ == "__main__":
    main()
