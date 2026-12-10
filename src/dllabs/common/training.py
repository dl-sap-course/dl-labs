"""One training loop, written out, used by experiments that have nothing special to add to it."""
import torch


def run_steps(parameters, loss_fn, steps: int, lr: float = 1e-3, weight_decay: float = 0.0, clip: float | None = None,
              optimiser: str = "adam", on_log=None, log_every: int = 100):
    """Call ``loss_fn(step)`` and take one optimiser step, ``steps`` times.

    ``loss_fn`` draws its own batch and returns a scalar loss. ``clip`` limits the size of the gradient,
    which keeps recurrent models from blowing up. Returns the last loss as a number.
    """
    parameters = [p for p in parameters if p.requires_grad]
    if optimiser == "adam":
        opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)       # decoupled weight decay; plain Adam when it is 0
    elif optimiser == "sgd":
        opt = torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"unknown optimiser {optimiser!r}")
    value = float("nan")
    for step in range(1, steps + 1):
        loss = loss_fn(step)
        opt.zero_grad()
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(parameters, clip)
        opt.step()
        value = loss.item()
        if on_log and (step % log_every == 0 or step == 1):
            on_log(step, value)
    return value


def train_until(parameters, loss_fn, score_fn, max_steps: int, lr: float = 1e-3, target: float = 0.95, check_every: int = 100, clip: float | None = None, on_log=None):
    """Train until ``score_fn()`` passes ``target``. Returns the number of steps that took, or None if ``max_steps`` was not enough.

    "How many steps until it works?" is a fairer question than "how good is it after N steps?":
    the second depends on the N someone happened to choose.
    """
    parameters = [p for p in parameters if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)
    for step in range(1, max_steps + 1):
        loss = loss_fn(step)
        opt.zero_grad()
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(parameters, clip)
        opt.step()
        if on_log and (step % 100 == 0 or step == 1):
            on_log(step, loss.item())
        if step % check_every == 0 and score_fn() > target:
            return step
    return None


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
