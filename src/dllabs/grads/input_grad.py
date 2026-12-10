"""Gradients with respect to the INPUT of a network, and two things to do with them.

Training differentiates the loss with respect to the weights. Nothing stops us from differentiating
with respect to the input instead: the result says how the output would change if each pixel changed.
"""
import torch
import torch.nn.functional as F


def loss_gradient(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """d loss / d input, same shape as ``x``."""
    x = x.clone().requires_grad_(True)
    return torch.autograd.grad(F.cross_entropy(model(x), y), x)[0]


def saliency(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """|d score of class y / d input|: which pixels the class score is most sensitive to (Simonyan et al., 2013)."""
    x = x.clone().requires_grad_(True)
    score = model(x).gather(1, y[:, None]).sum()
    return torch.autograd.grad(score, x)[0].abs()


def one_step_attack(model, x, y, budget: float) -> torch.Tensor:
    """Move every pixel by ``budget`` in the direction that raises the loss (Goodfellow et al., 2014).

    Only the SIGN of the gradient is used, so every pixel moves by the same small amount.
    """
    return (x + budget * loss_gradient(model, x, y).sign()).clamp(0, 1).detach()


def multi_step_attack(model, x, y, budget: float, steps: int = 10) -> torch.Tensor:
    """Several smaller signed steps, never straying more than ``budget`` from the original.

    It starts at the original image: the iterative attack of Kurakin et al. (2016). The attack of
    Madry et al. (2017) is the same loop started from a random point within the budget.
    """
    attacked = x.clone()
    for _ in range(steps):
        attacked = attacked + (budget / 4) * loss_gradient(model, attacked, y).sign()
        attacked = (x + (attacked - x).clamp(-budget, budget)).clamp(0, 1).detach()      # stay within the budget and within valid pixel values
    return attacked


def maximise_class(model, target: int, steps: int = 300, smoothness: float = 0.0, shape=(1, 1, 28, 28), lr: float = 0.05, jitter: int = 0,
                   normalise=None, raw_score: bool = False, generator: torch.Generator | None = None) -> torch.Tensor:
    """Start from grey noise and change the IMAGE so that the model's belief in class ``target`` grows.

    ``smoothness`` > 0 adds a prior: neighbouring pixels should be similar. ``jitter`` > 0 shifts the
    image by a few random pixels at every step, which favours structure that does not depend on
    exact position. ``normalise`` is applied before the model (for networks that expect it).
    ``raw_score`` maximises the class score itself instead of the model's belief in the class: the
    belief stops growing once it reaches 100%, the score does not, so the image keeps developing.
    """
    device = next(model.parameters()).device
    image = (0.5 + 0.05 * torch.randn(shape, generator=generator)).to(device).requires_grad_(True)
    opt = torch.optim.Adam([image], lr=lr)
    for _ in range(steps):
        shown = image
        if jitter:
            dx, dy = torch.randint(-jitter, jitter + 1, (2,), generator=generator).tolist()
            shown = torch.roll(image, (dy, dx), dims=(2, 3))
        scores = model(shown if normalise is None else normalise(shown))
        variation = (shown[..., 1:, :] - shown[..., :-1, :]).abs().mean() + (shown[..., :, 1:] - shown[..., :, :-1]).abs().mean()
        wanted = -scores[0, target] if raw_score else F.cross_entropy(scores, torch.tensor([target], device=device))
        loss = wanted + smoothness * variation
        opt.zero_grad()
        loss.backward()
        opt.step()
        image.data.clamp_(0, 1)
    return image.detach()
