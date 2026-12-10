"""What a gradient with respect to the WEIGHTS reveals about the data it was computed on.

In some training set-ups (federated learning) participants share gradients instead of data.
A gradient is a function of the data, and sometimes that function can be inverted.
"""
import torch
import torch.nn.functional as F


def input_from_linear_layer(weight_gradient: torch.Tensor, bias_gradient: torch.Tensor) -> torch.Tensor:
    """Recover the input of a linear layer z = W x + b from its weight and bias gradients for ONE example:
    one row of the weight gradient divided by the matching entry of the bias gradient."""
    row = bias_gradient.abs().argmax()               # any row with a non-zero delta works; take the largest
    return weight_gradient[row] / bias_gradient[row]


def label_from_last_layer(bias_gradient: torch.Tensor) -> int:
    """Recover the label of ONE example from the gradient of the last layer's bias (Zhao et al., 2020):
    the index of its smallest entry."""
    return int(bias_gradient.argmin())


def recover_batch(model, target_gradients, n: int, input_shape, labels: torch.Tensor | None, steps: int = 600, lr: float = 0.05,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Find images whose gradient matches an observed gradient (Zhu et al., 2019).

    Start from random images and adjust them by gradient descent until the gradient THEY would
    produce equals the one that was observed. This differentiates through a gradient. If
    ``labels`` is None the labels are unknown and are optimised too.
    """
    parameters = list(model.parameters())
    device = parameters[0].device
    guess = torch.rand(n, *input_shape, generator=generator).to(device).requires_grad_(True)
    soft_labels = torch.zeros(n, target_gradients[-1].shape[0], device=device, requires_grad=True)
    opt = torch.optim.Adam([guess] + ([] if labels is not None else [soft_labels]), lr=lr)
    for _ in range(steps):
        scores = model(guess)
        if labels is not None:
            loss = F.cross_entropy(scores, labels)
        else:
            loss = -(F.softmax(soft_labels, dim=1) * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        gradients = torch.autograd.grad(loss, parameters, create_graph=True)                 # keep the graph: we differentiate THROUGH this gradient
        mismatch = sum(((g - t) ** 2).sum() for g, t in zip(gradients, target_gradients))
        opt.zero_grad()
        mismatch.backward()
        opt.step()
    return guess.detach().clamp(0, 1)


def quality_of_recovery(recovered: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """For each true image, the quality (in dB) of the closest recovered one. About 10 dB is what a grey image scores."""
    error = ((truth.flatten(1)[:, None, :] - recovered.flatten(1)[None, :, :]) ** 2).mean(dim=-1).min(dim=1).values
    return 10 * torch.log10(1 / error)


def inputs_from_each_row(weight_gradient: torch.Tensor, bias_gradient: torch.Tensor) -> torch.Tensor:
    """The ratio of ``input_from_linear_layer``, tried on every row of a first layer, for the gradient of a
    BATCH of examples (Boenisch et al., 2021).

    Returns one candidate per row whose bias gradient is not zero, shape (candidates, inputs).
    """
    rows = bias_gradient.abs() > 1e-9
    return weight_gradient[rows] / bias_gradient[rows, None]


def choose_first_layer(first: torch.nn.Linear, second: torch.nn.Linear, brightness: torch.Tensor) -> None:
    """Set the weights as a server would that wants to read a batch off its gradient (Fowl et al., 2021).

    Every unit of ``first`` computes the same thing, the mean brightness of the image, and unit i fires when
    that brightness is above its own threshold. The thresholds rise with i and split the values in
    ``brightness`` (taken from OTHER images than the private ones) into equally likely bins. ``second`` is
    made to treat all the units alike, so an example sends the same delta to every unit it fires.
    An example whose brightness lies between thresholds i and i + 1 then fires units 0 to i and no other.
    """
    units = first.out_features
    with torch.no_grad():
        first.weight.fill_(1 / first.in_features)                                             # every row: mean brightness
        first.bias.copy_(-torch.quantile(brightness, torch.linspace(0, 1, units + 1)[:-1].to(brightness)))   # unit i fires above threshold i
        second.weight.copy_(second.weight[:, :1].expand(-1, units).clone())                   # all units weigh the same in the output


def inputs_from_chosen_first_layer(weight_gradient: torch.Tensor, bias_gradient: torch.Tensor) -> torch.Tensor:
    """Read a batch off the gradient of a first layer set by ``choose_first_layer``.

    Row i minus row i + 1 is taken for every i (the last row as it is), and the ratio of
    ``input_from_linear_layer`` is applied to each difference. Returns one candidate per non-empty bin,
    shape (candidates, inputs).
    """
    weight_steps = torch.cat([weight_gradient[:-1] - weight_gradient[1:], weight_gradient[-1:]])
    bias_steps = torch.cat([bias_gradient[:-1] - bias_gradient[1:], bias_gradient[-1:]])
    return inputs_from_each_row(weight_steps, bias_steps)
