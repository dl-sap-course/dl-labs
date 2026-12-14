"""Part 4 of "Inductive bias": equivariant or invariant?

A classifier is trained on centred digits and tested on digits moved by a few pixels. The run draws
``shifted.png``: the accuracy against the largest shift, and two test digits at each shift with the
class the model gives them.

    python -m dllabs.labs.inductive_bias.shifted_test --model conv
    python -m dllabs.labs.inductive_bias.shifted_test --model dense
    python -m dllabs.labs.inductive_bias.shifted_test --model conv --augment-shift 5
    python -m dllabs.labs.inductive_bias.shifted_test --model conv-global-pool
    python -m dllabs.labs.inductive_bias.shifted_test --model conv-no-downsampling --wrap           (slow: over a minute)
    python -m dllabs.labs.inductive_bias.shifted_test --model conv-no-downsampling-wrap --wrap      (slow: over a minute)

--augment-shift N   train on digits shifted by up to N pixels (teach the symmetry)
--wrap              shift so that what leaves on one side comes back on the other

Before you run it: a convolution gives the same response wherever a pattern appears. So does a
convolutional classifier trained on centred digits recognise shifted ones?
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
    p.add_argument("--model", default="conv", choices=classifiers.KINDS)
    p.add_argument("--augment-shift", type=int, default=0)
    p.add_argument("--wrap", action="store_true")
    p.add_argument("--shifts", type=int, nargs="+", default=[2, 5, 8], help="largest shifts to test, in pixels")
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--train-steps", type=int, default=600)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "shifted_test")
    images, labels = digits.subset(args.n_train, seed=args.seed)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    g = torch.Generator().manual_seed(args.seed)
    augment = (lambda batch: digits.shift(batch.cpu(), args.augment_shift, g, args.wrap).to(device)) if args.augment_shift else None
    model = classify.train(classifiers.build(args.model).to(device), images, labels, args.train_steps, seed=args.seed, augment=augment, device=device,
                           on_log=lambda s, l: run.log(step=s, loss=round(l, 4)))
    results = {"centred": classify.accuracy(model, test_images, test_labels)}
    tested = {0: test_images}
    for s in args.shifts:
        tested[s] = digits.shift(test_images, s, torch.Generator().manual_seed(1), args.wrap)
        results[f"shifted by up to {s}"] = classify.accuracy(model, tested[s], test_labels)
    setting = f"{args.model}" + (f", trained on shifts up to {args.augment_shift}" if args.augment_shift else ", trained on centred digits") + (", circular shifts" if args.wrap else "")
    draw(model, tested, test_labels, list(results.values()), run.path("shifted.png"), setting)

    print(f"model: {args.model}   parameters: {count_parameters(model):,}   trained on shifts up to: {args.augment_shift}   wrap-around shifts: {args.wrap}   device: {device}")
    for name, value in results.items():
        print(f"  test digits {name:22s} {value:.1%}")
    return run.finish({k: round(v, 4) for k, v in results.items()})


@torch.no_grad()
def draw(model, tested: dict, labels, accuracies: list, path, setting: str) -> None:
    """Accuracy against the largest shift, with chance (10%) drawn; under it, two test digits at each shift and the class given."""
    device = next(model.parameters()).device
    shifts, shown = list(tested), 2
    fig = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    grid = fig.add_gridspec(1 + shown, len(shifts), height_ratios=[2.2] + [1] * shown)
    top = fig.add_subplot(grid[0, :])
    top.plot(shifts, [100 * a for a in accuracies], marker="o", color="#0072B2")
    for x, a in zip(shifts, accuracies):
        top.annotate(f"{a:.1%}", (x, 100 * a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    top.axhline(10, color="#7f7f7f", ls="--", lw=1)
    top.text(shifts[0], 12, "chance: 10%", ha="left", color="#7f7f7f", fontsize=9)
    top.set_ylim(0, 108)
    top.set_xticks(shifts, ["centred"] + [f"up to {s}" for s in shifts[1:]])
    top.set_xlabel("largest shift of the test digits, in pixels")
    top.set_ylabel("test accuracy (%)")
    top.set_title(setting)
    for k, s in enumerate(shifts):
        given = model(tested[s][:shown].to(device)).argmax(dim=1).cpu()
        for i in range(shown):
            ax = fig.add_subplot(grid[1 + i, k])
            ax.imshow(tested[s][i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            right = int(given[i]) == int(labels[i])
            ax.set_title(f"gives {int(given[i])}", fontsize=9, color="#009E73" if right else "#D55E00")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
