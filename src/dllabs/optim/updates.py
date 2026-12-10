"""The update rules of four optimisers, written out for a single tensor of weights.

Each function takes the weights w, the gradient g, a dictionary ``state`` it may store things in,
and the step number k (starting at 1), and returns the new weights.
"""
import torch


def descent(lr: float):
    """Plain gradient descent:  w <- w - lr * g."""
    return lambda w, g, state, k: w - lr * g


def momentum(lr: float, beta: float = 0.9):
    """Keep a running sum of past gradients and move along it: steady directions build up speed."""
    def update(w, g, state, k):
        state["velocity"] = beta * state.get("velocity", torch.zeros_like(w)) + g
        return w - lr * state["velocity"]
    return update


def adam(lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
    """Adam (Kingma and Ba, 2014): a running average of the gradient, divided coordinate by coordinate by the
    square root of a running average of its square, both corrected for their start at zero."""
    def update(w, g, state, k):
        state["m"] = beta1 * state.get("m", torch.zeros_like(w)) + (1 - beta1) * g
        state["v"] = beta2 * state.get("v", torch.zeros_like(w)) + (1 - beta2) * g * g
        m_hat, v_hat = state["m"] / (1 - beta1 ** k), state["v"] / (1 - beta2 ** k)
        return w - lr * m_hat / (v_hat.sqrt() + eps)
    return update


def sign_descent(lr: float):
    """Use only the sign of each coordinate of the gradient, with a step that shrinks like 1 / sqrt(k)."""
    return lambda w, g, state, k: w - lr / k ** 0.5 * g.sign()


RULES = {"descent": descent, "momentum": momentum, "adam": adam, "sign": sign_descent}


def minimise(loss_fn, w0: torch.Tensor, rule, steps: int, record: bool = False):
    """Apply an update rule ``steps`` times to minimise ``loss_fn(w)``. Returns the final weights (and the path)."""
    w, state, path = w0.clone(), {}, [w0.clone()]
    for k in range(1, steps + 1):
        w = w.detach().requires_grad_(True)
        gradient = torch.autograd.grad(loss_fn(w), w)[0]
        w = rule(w.detach(), gradient, state, k)
        if record:
            path.append(w.clone())
        if not torch.isfinite(w).all():
            break
    return (w, torch.stack(path)) if record else w
