"""Interval bounds: what a network can output when every pixel may move by up to a budget.

An attack searches for a bad image and may miss one, so the accuracy it leaves is an UPPER bound on
the accuracy under any change within the budget. Here we push the whole box of allowed images through
the network, one layer at a time, and get a LOWER bound: an image counts as certified when even the
worst case of the box keeps the right answer on top. This is interval bound propagation (IBP;
Kolter and Madry, NeurIPS 2018 tutorial, ch. 3; Gowal et al., 2018).

A box is kept as a lower and an upper end, ``lo`` and ``hi``, with the shape of the layer's input.
"""
import torch
import torch.nn.functional as F
from torch import nn


def through_layer(layer: nn.Module, lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The smallest box that holds the layer's output for every input in [lo, hi]."""
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        # W x + b over a box: the centre goes through as usual, the radius through |W| (no bias).
        # Each output takes its worst case on its own, as if the inputs could move independently.
        centre, radius = (hi + lo) / 2, (hi - lo) / 2
        centre = layer(centre)
        if isinstance(layer, nn.Linear):
            radius = F.linear(radius, layer.weight.abs())
        else:
            if layer.padding_mode != "zeros":
                raise ValueError("only zero padding is supported")
            radius = F.conv2d(radius, layer.weight.abs(), None, layer.stride, layer.padding, layer.dilation, layer.groups)
        return centre - radius, centre + radius
    if isinstance(layer, (nn.ReLU, nn.MaxPool2d, nn.AdaptiveMaxPool2d, nn.Flatten)):
        # These never decrease when an input increases, so the ends of the box map to the ends.
        return layer(lo), layer(hi)
    raise TypeError(f"no interval rule for {type(layer).__name__}")


def output_bounds(model: nn.Sequential, x: torch.Tensor, budget: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounds on every output of ``model`` over all images within ``budget`` of ``x`` (pixels kept in [0, 1])."""
    lo, hi = (x - budget).clamp(0, 1), (x + budget).clamp(0, 1)
    for layer in model:
        lo, hi = through_layer(layer, lo, hi)
    return lo, hi


def margin_lower_bounds(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, budget: float) -> torch.Tensor:
    """For each image and each class c, a number below logit[y] - logit[c] for every allowed image. Shape (n, classes).

    The last layer is linear, so the margin logit[y] - logit[c] = (w_y - w_c) . h + (b_y - b_c) is itself
    one linear function of h, the last layer's input. Bounding it directly is tighter than subtracting
    two separately bounded logits (Gowal et al., 2018). The entry for c = y is 0.
    """
    lo, hi = (x - budget).clamp(0, 1), (x + budget).clamp(0, 1)
    *body, last = list(model)
    for layer in body:
        lo, hi = through_layer(layer, lo, hi)
    w = last.weight[y][:, None, :] - last.weight[None, :, :]       # (n, classes, features): row c is w_y - w_c
    b = last.bias[y][:, None] - last.bias[None, :]                 # (n, classes)
    # The smallest value of a linear function over a box: positive weights at the low end, negative at the high end.
    return (w.clamp(min=0) * lo[:, None, :]).sum(-1) + (w.clamp(max=0) * hi[:, None, :]).sum(-1) + b


def certified(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, budget: float) -> torch.Tensor:
    """True where no image within the budget can change the answer: every margin's lower bound is above 0."""
    low = margin_lower_bounds(model, x, y, budget).scatter(1, y[:, None], float("inf"))
    return low.min(dim=1).values > 0


@torch.no_grad()
def certified_accuracy(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, budget: float, batch_size: int = 500) -> float:
    device = next(model.parameters()).device
    proven = sum(certified(model, x[i:i + batch_size].to(device), y[i:i + batch_size].to(device), budget).sum().item() for i in range(0, len(x), batch_size))
    return proven / len(x)


def worst_case_loss(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, budget: float) -> torch.Tensor:
    """Cross-entropy computed as if every other class reached its worst-case margin: a bound to train with."""
    return F.cross_entropy(-margin_lower_bounds(model, x, y, budget), y)
