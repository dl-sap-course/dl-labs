"""Parts 2 and 3 and module M3 of "Inductive bias": the same data, two models with different assumptions.

Trains one digit classifier on a chosen number of training images and reports its accuracy.
Run it for several sizes and both models, then collect the runs into one table. Each run also draws
``examples.png``: eight test images as the model receives them, each with the class it gives.

    python -m dllabs.labs.inductive_bias.learning_curve --model dense --n-train 100
    python -m dllabs.labs.inductive_bias.learning_curve --model conv --n-train 100
    python -m dllabs.labs.inductive_bias.learning_curve --model conv --n-train 10000 --train-steps 3000  (slow: a few minutes)
    python -m dllabs.labs.inductive_bias.learning_curve --model conv --n-train 1000 --shuffle-pixels     (Part 3)
    python -m dllabs.labs.inductive_bias.learning_curve --model dense --hidden 26 --n-train 1000         (module M3: 20,680 parameters, like the conv model)
    python -m dllabs.tools.collect runs/learning_curve --csv curve.csv

A step is a batch of 64 images, so the default 300 steps show the model 19,200 images. That is
enough up to 1,000 training images. With 3,000 or 10,000 use --train-steps 3000, or the result
measures how long you trained, not how much data you had.

Before you run it: with only 100 training images, which model does better, and by how much?
And which model changes when the pixels of every image are shuffled in the same fixed way?
"""
import matplotlib.pyplot as plt
import torch

from dllabs import viz  # noqa: F401  (the course's picture style)
from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters
from dllabs.data import digits
from dllabs.models import classifiers


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--model", default="dense", choices=classifiers.KINDS)
    p.add_argument("--hidden", type=int, default=128, help="dense only: number of hidden units")
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--shuffle-pixels", action="store_true", help="apply one fixed random permutation to the pixels of every image, in training and in test")
    p.add_argument("--train-steps", type=int, default=300)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "learning_curve")
    images, labels = digits.subset(args.n_train, seed=args.seed)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    if args.shuffle_pixels:
        images, test_images = digits.shuffle_pixels(images), digits.shuffle_pixels(test_images)
    model = classifiers.build(args.model, args.hidden).to(device)
    classify.train(model, images, labels, args.train_steps, seed=args.seed, device=device, on_log=lambda s, l: run.log(step=s, loss=round(l, 4)))
    accuracy = classify.accuracy(model, test_images, test_labels)
    draw_examples(model, test_images[:8], test_labels[:8], run.path("examples.png"),
                  f"{args.model}, {args.n_train:,} training images{', pixels shuffled' if args.shuffle_pixels else ''}: {accuracy:.1%} of 2,000 test images right")
    print(f"model: {args.model}   parameters: {count_parameters(model):,}   training images: {args.n_train}   pixels shuffled: {args.shuffle_pixels}   device: {device}")
    print(f"accuracy on 2,000 test images: {accuracy:.1%}")
    return run.finish({"test_accuracy": round(accuracy, 4), "parameters": count_parameters(model)})


@torch.no_grad()
def draw_examples(model, images, labels, path, title: str) -> None:
    """The images as the model receives them (shuffled, if they are), each titled with the class the model gives."""
    device = next(model.parameters()).device
    given = model(images.to(device)).argmax(dim=1).cpu()
    fig, axes = plt.subplots(1, len(images), figsize=(7.2, 1.6), layout="constrained")
    for ax, image, label, guess in zip(axes.flatten(), images, labels, given):
        ax.imshow(image[0].numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        right = int(guess) == int(label)
        ax.set_title(f"gives {int(guess)}" + ("" if right else f"\nis {int(label)}"), fontsize=9, color="#009E73" if right else "#D55E00")
    fig.suptitle(title, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
