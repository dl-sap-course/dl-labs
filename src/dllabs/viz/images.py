"""Pictures of images."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def panels(pictures: dict, path, cmap: str = "gray", value_range=(0.0, 1.0), columns: int | None = None) -> None:
    """One panel per entry of ``pictures`` (title -> 2-D tensor, or 3-D with the colour channel last)."""
    n = len(pictures)
    columns = columns or n
    rows = (n + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.9 * rows), layout="constrained", squeeze=False)
    for ax in axes.flatten():
        ax.axis("off")
    for ax, (title, picture) in zip(axes.flatten(), pictures.items()):
        ax.imshow(picture.detach().cpu().numpy(), cmap=cmap, vmin=value_range[0], vmax=value_range[1])
        ax.set_title(title, fontsize=9)
    fig.savefig(path)
    plt.close(fig)
