"""Flow matching: learn a velocity field that carries noise to data.

Convention used throughout the course (the same as Lipman et al., 2023, and the MIT 6.S184 notes):

* time runs from t = 0 (pure noise) to t = 1 (data);
* x0 is a noise point, x1 is a data point;
* the straight path between them is  x_t = (1 - t) * x0 + t * x1;
* along that path the velocity is constant:  x1 - x0.
"""
import torch

from dllabs.flows.ode import euler_integrate


def flow_matching_loss(model, x1: torch.Tensor, x0: torch.Tensor | None = None, label: torch.Tensor | None = None) -> torch.Tensor:
    """The flow-matching loss for one batch of data points ``x1``.

    For each data point draw one noise point and one time, stand somewhere on the straight line
    between them, and ask the network for the velocity there. The target is the velocity of that
    line, and the loss is the mean squared error between the prediction and the target.

    ``x0`` fixes the noise point paired with each data point (used by reflow); by default it is fresh
    noise. ``label`` is passed on to a conditional model.
    """
    if x0 is None:
        x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), 1, device=x1.device)
    xt = (1 - t) * x0 + t * x1
    target = x1 - x0
    prediction = model(xt, t) if label is None else model(xt, t, label)
    return ((prediction - target) ** 2).mean()


def train(model, sample_data, steps: int, batch_size: int = 256, lr: float = 2e-3, device="cpu", log_every: int = 100, on_log=None):
    """Train ``model`` with the flow-matching loss.

    ``sample_data(n)`` returns n data points, or a dictionary with the keyword arguments of
    ``flow_matching_loss`` (``x1`` and optionally ``x0`` and ``label``).
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for step in range(1, steps + 1):
        batch = sample_data(batch_size)
        batch = batch if isinstance(batch, dict) else {"x1": batch}
        loss = flow_matching_loss(model, **{k: v.to(device) for k, v in batch.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()
        if on_log and (step % log_every == 0 or step == 1):
            on_log(step, loss.item())
    model.eval()
    return model


def generate(model, n: int, steps: int, device="cpu", generator: torch.Generator | None = None, return_path: bool = False, end_time: float = 1.0):
    """Generate ``n`` points: start from noise at t = 0 and follow the learned field to t = 1.

    ``end_time`` stops earlier or later than 1, with the same number of steps. It only makes sense for
    a field that does not read the time (Part 3 of "Generation as transport"): a field trained with time never saw t > 1.
    """
    x0 = torch.randn(n, 2, generator=generator).to(device)
    return euler_integrate(model, x0, steps, t1=end_time, return_path=return_path)
