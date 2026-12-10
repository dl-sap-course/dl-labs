"""The accuracy of a digit classifier on clean test digits and under the attacks of Part 1, for the training scripts of Part 4."""
import matplotlib.pyplot as plt

from dllabs import viz  # noqa: F401  (the course style for pictures)
from dllabs.common import classify
from dllabs.data import digits
from dllabs.grads import input_grad


def evaluate(model, device) -> dict:
    x, y = digits.subset(1000, seed=0, split="test")
    x, y = x.to(device), y.to(device)
    accuracy = lambda images: classify.accuracy(model, images.cpu(), y.cpu())
    # accuracy on clean images, and under the one-step and ten-step attacks of Part 1 at two budgets
    return {"clean": accuracy(x), "one step, budget 0.1": accuracy(input_grad.one_step_attack(model, x, y, 0.1)),
            "one step, budget 0.2": accuracy(input_grad.one_step_attack(model, x, y, 0.2)), "ten steps, budget 0.1": accuracy(input_grad.multi_step_attack(model, x, y, 0.1)),
            "ten steps, budget 0.2": accuracy(input_grad.multi_step_attack(model, x, y, 0.2))}


def draw(results: dict, path, title: str) -> None:
    """The accuracies of ``evaluate`` as bars, clean first, then the attacks grouped by budget."""
    names = ["clean", "one step, budget 0.1", "ten steps, budget 0.1", "one step, budget 0.2", "ten steps, budget 0.2"]
    colours = ["#7f7f7f", "#E69F00", "#D55E00", "#E69F00", "#D55E00"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
    bars = ax.bar(range(len(names)), [100 * results[n] for n in names], color=colours, width=0.7)
    for bar, n in zip(bars, names):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{100 * results[n]:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(names)), ["clean", "one step\nε = 0.1", "ten steps\nε = 0.1", "one step\nε = 0.2", "ten steps\nε = 0.2"], fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("accuracy on 1,000 test digits (%)")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(path)
    plt.close(fig)
