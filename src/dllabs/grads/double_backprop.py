"""A loss that contains a gradient, and the second-order tools built on the same trick.

To train with a loss that contains a gradient, the optimiser must differentiate that gradient.
This is called double backpropagation (Drucker and LeCun, 1992).
"""
import torch
import torch.nn.functional as F


def input_gradient_penalty(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The average over the batch of the squared size of each example's input gradient.

    A small input gradient means the loss changes little when the input changes a little, which
    is what an attack exploits.
    """
    x = x.clone().requires_grad_(True)
    summed_loss = F.cross_entropy(model(x), y, reduction="sum")
    gradient = torch.autograd.grad(summed_loss, x, create_graph=True)[0]
    return gradient.flatten(1).pow(2).sum(dim=1).mean()


def hessian_vector_product(loss: torch.Tensor, parameters, vector):
    """H v, the Hessian of ``loss`` times a vector, without ever forming the Hessian (Pearlmutter, 1994).

    The gradient of (gradient . v) with respect to the parameters is H v. ``loss`` must still have its graph.
    """
    gradients = torch.autograd.grad(loss, parameters, create_graph=True)
    dot = sum((g * v).sum() for g, v in zip(gradients, vector))
    return torch.autograd.grad(dot, parameters)


def largest_curvature(loss_fn, parameters, iterations: int = 20, generator: torch.Generator | None = None) -> float:
    """The largest eigenvalue of the Hessian of ``loss_fn()``: how sharply the loss bends in its most curved direction.

    Power iteration: multiply a random vector by H again and again; it turns towards the most
    curved direction, and the factor by which it grows is the curvature there.
    """
    parameters = list(parameters)
    vector = [torch.randn(p.shape, generator=generator).to(p.device) for p in parameters]
    value = 0.0
    for _ in range(iterations):
        norm = torch.sqrt(sum((v * v).sum() for v in vector))
        vector = [v / norm for v in vector]
        product = hessian_vector_product(loss_fn(), parameters, vector)
        value = sum((h * v).sum() for h, v in zip(product, vector)).item()
        vector = [h.detach() for h in product]
    return value


def per_example_output_gradient_size(model_features, model_head, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """For each example, the size of the loss gradient with respect to the last layer's weights.

    For a last layer  logits = W h + b  with cross-entropy, that gradient is (p - onehot(y)) h^T, whose
    size is |p - onehot(y)| * |h|.
    """
    with torch.no_grad():
        h = model_features(x)
        p = F.softmax(model_head(h), dim=1)
        disagreement = p - F.one_hot(y, p.shape[1]).float()
        return disagreement.norm(dim=1) * h.norm(dim=1)
