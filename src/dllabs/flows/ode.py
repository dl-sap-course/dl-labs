"""Following a velocity field with small steps."""
import torch


@torch.no_grad()
def euler_integrate(velocity, x0: torch.Tensor, steps: int, t0: float = 0.0, t1: float = 1.0, return_path: bool = False):
    """Move points ``x0`` along ``velocity(x, t)`` from time ``t0`` to ``t1`` using ``steps`` Euler steps.

    One Euler step is the simplest possible rule: "wherever you are, walk in the direction the field
    points, for a short time":

        x  <-  x + (step size) * velocity(x, t)

    Returns the final points, or the whole path of shape (steps + 1, n, dim) when ``return_path`` is true.
    """
    x = x0.clone()
    dt = (t1 - t0) / steps
    path = [x.clone()] if return_path else None
    for i in range(steps):
        t = torch.full((1, 1), t0 + i * dt, device=x.device)
        x = x + dt * velocity(x, t)
        if return_path:
            path.append(x.clone())
    return torch.stack(path) if return_path else x
