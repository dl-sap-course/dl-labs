"""Conformal prediction: the threshold, the sets, and how far one calibration can land from its promise.

Split conformal prediction scores held-out examples (a larger score means a worse fit), takes a
high quantile of the scores as a threshold, and keeps every answer whose score is below it. On
average over calibration sets, the answer is right with the promised probability. One calibration
set is a random draw, so its hit rate is random too: for n calibration points it follows a Beta
law (Angelopoulos and Bates, 2021, section 3.2), which ``hit_rate_law`` and ``beta_quantile`` give.
"""
import math

import torch


def conformal_quantile(scores: torch.Tensor, coverage: float) -> float:
    """The ceil((n + 1) * coverage)-th smallest of n scores. With more than n, every answer is kept."""
    n = len(scores)
    k = math.ceil((n + 1) * coverage - 1e-9)                      # the 1e-9 guards against 0.9 * 51 = 45.900000000000006
    return math.inf if k > n else scores.sort().values[k - 1].item()


def hit_rate_law(n: int, coverage: float) -> tuple[int, int] | None:
    """The hit rate of one calibration set of n points follows Beta(n + 1 - l, l), l = floor((n + 1)(1 - coverage)).

    Returns the two numbers of the Beta law, or None when l = 0 (too few points: every answer is kept).
    """
    l = math.floor((n + 1) * (1 - coverage) + 1e-9)
    return None if l == 0 else (n + 1 - l, l)


def beta_cdf(x: float, a: int, b: int) -> float:
    """P(Beta(a, b) <= x) for whole numbers a and b.

    For whole numbers it is a binomial tail: the a-th smallest of a + b - 1 uniform numbers is
    below x exactly when at least a of them are.
    """
    m = a + b - 1
    return sum(math.comb(m, j) * x ** j * (1 - x) ** (m - j) for j in range(a, m + 1))


def beta_quantile(p: float, a: int, b: int) -> float:
    """The value below which a Beta(a, b) number falls with probability p (by halving the interval)."""
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if beta_cdf(middle, a, b) < p else (low, middle)
    return (low + high) / 2


def beta_sd(a: int, b: int) -> float:
    return math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))


def naive_sets(probs: torch.Tensor, threshold: float) -> torch.Tensor:
    """Keep every class whose probability is at least ``threshold``. probs: (examples, classes); returns booleans of that shape."""
    return probs >= threshold


def cumulative_probability(probs: torch.Tensor) -> torch.Tensor:
    """For each class: the total probability of the classes ranked above it, plus its own."""
    order = probs.argsort(dim=1, descending=True)
    total = probs.gather(1, order).cumsum(dim=1)
    return torch.empty_like(probs).scatter(1, order, total)


def aps_scores(probs: torch.Tensor, labels: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Randomised APS score of the true class: probability above it, plus a random fraction u of its own (Romano et al., 2020)."""
    own = probs.gather(1, labels[:, None]).flatten()
    above = cumulative_probability(probs).gather(1, labels[:, None]).flatten() - own
    return above + (1 - u) * own


def aps_sets(probs: torch.Tensor, threshold: float, u: torch.Tensor) -> torch.Tensor:
    """Take the classes from the most probable down, until their total passes ``threshold``.

    The random fraction u (one number per example) decides whether the class that crosses the
    threshold is kept; without it the sets cover more than promised.
    """
    return cumulative_probability(probs) - u[:, None] * probs <= threshold


def summarise(sets: torch.Tensor, labels: torch.Tensor) -> dict:
    """Hit rate (the true class is in the set), mean set size, and fraction of empty sets."""
    size = sets.sum(dim=1).float()
    return {"coverage": sets.gather(1, labels[:, None]).float().mean().item(),
            "size": size.mean().item(), "empty": (size == 0).float().mean().item()}
