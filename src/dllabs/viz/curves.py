"""A curve y = f(x) drawn over points, with reference curves dashed ("Differentiate the program", module M4)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def curves_and_points(path, title: str, references: dict, curves: dict | None = None, points: dict | None = None,
                      xlabel: str = "x", ylabel: str = "y") -> None:
    """``references``, ``curves`` and ``points`` map a label to ``(xs, ys)``: dashed grey lines, solid lines, dots."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8), layout="constrained")
    for label, (xs, ys) in references.items():
        ax.plot(xs, ys, linestyle="--", color="grey", linewidth=1, label=label)
    for label, (xs, ys) in (points or {}).items():
        ax.scatter(xs, ys, s=4, alpha=0.4, label=label)
    for label, (xs, ys) in (curves or {}).items():
        ax.plot(xs, ys, linewidth=2, label=label)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def weight_bars(path, panels: dict) -> None:
    """One bar chart per weight vector, stacked, on one shared scale: ``panels`` maps a label to a 1-D vector."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.4, 1.25 * len(panels) + 0.4), sharex=True, sharey=True, layout="constrained")
    for ax, (label, w) in zip(axes, panels.items()):
        w = [float(x) for x in w]
        ax.bar(range(len(w)), w, width=0.8, color=["#D55E00" if x < 0 else "#0072B2" for x in w])
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(label, fontsize=9, loc="left")
        ax.grid(axis="y", alpha=0.3)
    axes[-1].set_xlabel("index of the weight (0 to %d)" % (len(w) - 1))
    fig.savefig(path)
    plt.close(fig)
