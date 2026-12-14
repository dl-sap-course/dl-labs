"""Pictures written by the experiments of "Structure beyond grids"."""
import matplotlib.pyplot as plt
import torch

from dllabs.viz import OKABE_ITO

BLUE, ORANGE, GREEN, RED = OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[2], OKABE_ITO[3]


def nodes(x: torch.Tensor, group: torch.Tensor, guess: torch.Tensor, known: torch.Tensor, path, title: str) -> None:
    """Every node at its own two numbers, coloured by its true group; a cross marks a node the network puts in the wrong group, a ring a labelled node."""
    fig, ax = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
    for g, colour, name in ((0, BLUE, "group with centre (1, 0)"), (1, ORANGE, "group with centre (-1, 0)")):
        mask = group == g
        ax.scatter(x[mask, 0], x[mask, 1], s=14, color=colour, alpha=0.85, linewidths=0, label=name)
    wrong = guess != group
    ax.scatter(x[wrong, 0], x[wrong, 1], s=30, marker="x", color="black", linewidths=1.0, label=f"put in the wrong group ({int(wrong.sum())})")
    ax.scatter(x[known, 0], x[known, 1], s=70, facecolors="none", edgecolors="black", linewidths=0.9, label="labelled node")
    ax.axvline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("first number of the node (group centres at +1 and -1)")
    ax.set_ylabel("second number")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def layers(profile: list[tuple[float, float]], path, title: str, step: str) -> None:
    """Layer by layer: the distance between the two groups' centres and the average distance of a node from its group's centre (log scale).

    Below about 1e-7 of the input's size, 32-bit numbers hold only rounding noise: that band is shaded, and values under it are drawn on its floor."""
    from matplotlib.ticker import LogLocator, NullFormatter
    noise, floor = 1e-7, 1e-9
    apart = [max(a, floor) for a, _ in profile]
    wide = [max(w, floor) for _, w in profile]
    k = list(range(len(profile)))
    fig, ax = plt.subplots(figsize=(5.6, 3.4), layout="constrained")
    ax.plot(k, apart, marker="o", ms=3, color=BLUE, label="distance between the centres of the two groups")
    ax.plot(k, wide, marker="s", ms=3, color=ORANGE, label="distance of a node from the centre of its group")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_formatter(NullFormatter())
    if min(apart + wide) < noise:
        ax.axhspan(floor / 2, noise, color="grey", alpha=0.15, lw=0)
        ax.text(0.3, floor * 1.6, "rounding noise of 32-bit numbers (0 is drawn at the bottom)", color="dimgrey", fontsize=7)
        ax.set_ylim(bottom=floor / 2)
    ax.set_xlabel(f"{step} (0: the input numbers)")
    ax.set_ylabel("distance (log scale)")
    ax.set_title(f"{title}: the groups apart (blue) and wide (orange)", loc="left", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def two_graphs(contributions: list[torch.Tensor], marked: int | None, path, title: str) -> None:
    """Graph A (one ring of six) and graph B (two triangles), each node coloured by what it adds to the score "graph B" minus the score "graph A".

    The readout adds up the node embeddings before its linear map, so a graph's score difference is the sum of its nodes' contributions.
    """
    import math
    from matplotlib.colors import TwoSlopeNorm
    ring = [(math.cos(math.pi / 2 - 2 * math.pi * k / 6), math.sin(math.pi / 2 - 2 * math.pi * k / 6)) for k in range(6)]
    triangle = [(math.cos(math.pi / 2 - 2 * math.pi * k / 3) * 0.75, math.sin(math.pi / 2 - 2 * math.pi * k / 3) * 0.75) for k in range(3)]
    places = [ring, [(x - 1.05, y) for x, y in triangle] + [(x + 1.05, y) for x, y in triangle]]
    edges = [[(k, (k + 1) % 6) for k in range(6)], [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]]
    every = torch.cat(contributions)
    top = max(float(every.abs().max()), 1e-6)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-top, vmax=top)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    for ax, name, where, links, c in zip(axes, ("graph A: one ring of six", "graph B: two triangles"), places, edges, contributions):
        for p, q in links:
            ax.plot([where[p][0], where[q][0]], [where[p][1], where[q][1]], color="grey", lw=1.2, zorder=1)
        dots = ax.scatter([p[0] for p in where], [p[1] for p in where], c=c.numpy(), cmap="PuOr", norm=norm, s=720, edgecolors="black", linewidths=0.8, zorder=2)
        if marked is not None:
            ax.scatter([where[marked][0]], [where[marked][1]], s=1150, facecolors="none", edgecolors="black", linewidths=2.2, zorder=3)
        for k, (x, y) in enumerate(where):
            ax.text(x, y, f"{c[k]:.2g}", ha="center", va="center", fontsize=6, zorder=4, color="white" if abs(float(c[k])) > 0.6 * top else "black")
        ax.set_title(f"{name}\nsum {float(c.sum()):.3g}", fontsize=9)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
    bar = fig.colorbar(dots, ax=axes, shrink=0.8)
    bar.set_label("added to score B\nminus score A", fontsize=8)
    fig.suptitle(title, fontsize=10, x=0.02, ha="left")
    fig.savefig(path)
    plt.close(fig)


def rotated_digits(results: dict, examples: dict, path, title: str) -> None:
    """Top: one test digit in several orientations, with the label the model gives each. Bottom: accuracy on each test set, with chance (10%)."""
    fig = plt.figure(figsize=(6.6, 4.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.4])
    axes = top.subplots(1, len(examples))
    for ax, (name, (image, label)) in zip(axes, examples.items()):
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"{name}\nmodel says {label}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    ax = bottom.subplots()
    names = list(results)
    values = [100 * results[n] for n in names]
    bars = ax.barh(range(len(names)), values, color=BLUE)
    for b, v in zip(bars, values):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax.axvline(10, color="grey", lw=1.0, ls="--")
    ax.set_yticks(range(len(names)), [f"test digits {n}" for n in names], fontsize=8)
    ax.set_ylim(len(names) - 0.5, -0.9)
    ax.text(10.5, -0.85, "chance", color="grey", fontsize=8, va="top")
    ax.set_xlim(0, 105)
    ax.set_xlabel("accuracy on 2,000 test digits (%)")
    fig.suptitle(title, fontsize=10, x=0.02, ha="left")
    fig.savefig(path)
    plt.close(fig)
