"""Pictures for sequence models."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def attention_of_last_position(maps: list[torch.Tensor], tokens: torch.Tensor, path, title: str = "") -> None:
    """For one sequence: how much the last position attends to every position, one row per layer.

    ``maps`` holds one tensor (heads, query, key) per layer; ``tokens`` is the sequence (0 = blank).
    """
    rows = torch.stack([m.mean(dim=0)[-1] for m in maps]).cpu()           # (layers, length), averaged over heads
    fig, ax = plt.subplots(figsize=(max(6.0, 0.22 * rows.shape[1]), 1.0 + 0.6 * len(maps)), layout="constrained")
    image = ax.imshow(rows.numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(maps)), [f"layer {i + 1}" for i in range(len(maps))])
    ax.set_xticks(range(len(tokens)), ["." if t == 0 else ("?" if t == 8 else str(int(t))) for t in tokens], fontsize=7)
    ax.set_xlabel("input sequence (. is a blank, ? is the query)")
    ax.set_title(title, fontsize=10)
    fig.colorbar(image, ax=ax, label="attention weight")
    fig.savefig(path)
    plt.close(fig)


def _plain(axis) -> None:
    """Tick labels of a log axis as plain numbers (200, 1,000, 5,000) between 0.001 and 100,000, powers of ten (10⁸) outside. An axis shorter than two decades
    also labels its minor ticks at 2 and 5 of each decade, so that it has several labels; a longer one labels the decades only."""
    import math
    from matplotlib.ticker import FuncFormatter

    def plain(v, _):
        if v > 0 and not 1e-3 <= v < 1e5:
            k = math.log10(v)
            return f"$10^{{{round(k)}}}$" if abs(k - round(k)) < 1e-6 else f"{v:.0e}"
        return f"{v:,.10g}"

    def minor(v, _):
        low, high = sorted(axis.get_view_interval())
        if low <= 0 or math.log10(high / low) >= 2:
            return ""
        first = round(v / 10 ** math.floor(math.log10(v) + 1e-9), 6)
        return plain(v, _) if first in (2, 5) else ""

    axis.set_major_formatter(FuncFormatter(plain))
    axis.set_minor_formatter(FuncFormatter(minor))


def lines(x, series: dict, path, xlabel: str, ylabel: str, title: str = "", log_x: bool = False, log_y: bool = False, points: dict | None = None,
          references: dict | None = None, marks: dict | None = None, ylim: tuple | None = None, label_above: bool = False) -> None:
    """A plain line plot: one line per entry of ``series`` (label -> values), and ``points`` (label -> (xs, ys)) drawn as large dots.
    ``references`` (label -> y) are dashed horizontal lines, labelled at the left, under the line (over it with ``label_above``, where the curves pass under);
    ``marks`` (label -> x) are dotted vertical lines, labelled at the top."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    for label, values in series.items():
        ax.plot(x, values, marker="o", markersize=3, label=label)
    for label, (xs, ys) in (points or {}).items():
        ax.scatter(xs, ys, s=40, color="black", zorder=3, label=label)
    if log_x:
        ax.set_xscale("log")
        _plain(ax.xaxis)
    if log_y:
        ax.set_yscale("log")
        _plain(ax.yaxis)
    if ylim:
        ax.set_ylim(*ylim)
    for label, y in (references or {}).items():
        ax.axhline(y, color="#555555", linestyle="--", linewidth=1.2)
        ax.annotate(label, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(6, 4 if label_above else -4), textcoords="offset points", ha="left",
                    va="bottom" if label_above else "top", fontsize=8, color="#555555")
    for label, at in (marks or {}).items():
        ax.axvline(at, color="#555555", linestyle=":", linewidth=1.2)
        ax.annotate(label, xy=(at, 1), xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points", ha="left", va="top", fontsize=8, color="#555555")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    if len(series) + len(points or {}) > 1:
        ax.legend()
    fig.savefig(path)
    plt.close(fig)


def attention_grid(maps: list[torch.Tensor], path, title: str = "", first_copy: tuple[int, int] | None = None) -> None:
    """For one sequence: the full attention map of every head, one row of panels per layer.

    ``maps`` holds one tensor (heads, query, key) per layer. Rows of a panel are queries (where the
    model is), columns are keys (where it looks); the causal mask leaves the upper right empty.
    ``first_copy = (start, size)`` marks a repeated block: the second copy is shaded on the query
    side, and the first copy on the key side, so a stripe of attention from one to the other stands out.
    """
    layers, heads = len(maps), maps[0].shape[0]
    fig, axes = plt.subplots(layers, heads, figsize=(2.4 * heads, 2.5 * layers), squeeze=False, layout="constrained")
    for layer, weights in enumerate(maps):
        for head in range(heads):
            ax = axes[layer][head]
            ax.imshow(weights[head].cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
            if first_copy is not None:
                start, size = first_copy
                ax.axhspan(start + size - 0.5, start + 2 * size - 0.5, xmin=0, xmax=0.02, color="white")     # rows of the second copy
                ax.axvspan(start - 0.5, start + size - 0.5, ymin=0.98, ymax=1.0, color="white")               # columns of the first copy
            ax.set_title(f"layer {layer + 1}, head {head}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    for layer in range(layers):
        axes[layer][0].set_ylabel("query (position now)", fontsize=7)
    for head in range(heads):
        axes[-1][head].set_xlabel("key (position looked at)", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def signals_by_class(x: torch.Tensor, y: torch.Tensor, classes, per_class: int, path, title: str = "") -> None:
    """One panel per class, with the first ``per_class`` signals of that class drawn on top of each other."""
    fig, axes = plt.subplots(1, len(classes), figsize=(2.6 * len(classes), 2.2), sharey=True, layout="constrained")
    for ax, label in zip(axes, classes):
        for signal in x[y == label][:per_class]:
            ax.plot(signal.numpy(), linewidth=1)
        ax.set_title(f"class {label}", fontsize=9)
        ax.set_xlabel("position", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path)
    plt.close(fig)
