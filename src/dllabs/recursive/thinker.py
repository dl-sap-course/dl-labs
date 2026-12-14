"""A small network that computes its answer by applying the same block again and again.

``Thinker`` holds a state with one vector per position of the input. One "step of thought" is a
small convolutional block that updates the state, looking at each position and its neighbours.
With ``tied=True`` the SAME block is used at every step. With ``tied=False`` each step has its
own block, like the layers of an ordinary deep network.
"""
import random

import torch
import torch.nn.functional as F
from torch import nn


class Thinker(nn.Module):
    def __init__(self, width: int = 96, tied: bool = True, steps: int = 30, recall: bool = True):
        super().__init__()
        self.tied, self.steps, self.recall = tied, steps, recall
        self.start = nn.Conv1d(1, width, 3, padding=1)

        def block():
            return nn.Sequential(nn.Conv1d(width + 1, width, 3, padding=1), nn.ReLU(), nn.Conv1d(width, width, 3, padding=1), nn.ReLU())
        self.blocks = nn.ModuleList([block() for _ in range(1 if tied else steps)])
        self.head = nn.Sequential(nn.Conv1d(width, width, 3, padding=1), nn.ReLU(), nn.Conv1d(width, 2, 1))

    def encode(self, bits: torch.Tensor):
        """Return the input as the network sees it, (batch, 1, length), and the first state."""
        x = (bits.float() * 2 - 1).unsqueeze(1)
        return x, F.relu(self.start(x))

    def think(self, state: torch.Tensor, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """One step of thought. With ``recall`` the input itself is shown again at every step, so it cannot be forgotten."""
        block = self.blocks[0] if self.tied else self.blocks[min(step, len(self.blocks) - 1)]
        shown = x if self.recall else torch.zeros_like(x)
        return state + block(torch.cat([state, shown], dim=1))

    def forward(self, bits: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """Logits for the two possible answers at every position, shape (batch, 2, length)."""
        x, state = self.encode(bits)
        for i in range(steps or self.steps):
            state = self.think(state, x, i)
        return self.head(state)


def loss_at_the_end(model: Thinker, bits, answers) -> torch.Tensor:
    """The plain loss: run all the steps, compare the final answer."""
    return F.cross_entropy(model(bits), answers)


def progressive_loss(model: Thinker, bits, answers) -> torch.Tensor:
    """The progressive loss of Bansal et al. (2022), added to the plain one.

    Run a random number of steps WITHOUT gradient, then a random number of further steps WITH
    gradient, and ask for the right answer there. The block is thereby trained to improve
    whatever state it is handed, without being able to rely on which step it is at.
    """
    x, first = model.encode(bits)
    state = first
    for i in range(model.steps):
        state = model.think(state, x, i)
    plain = F.cross_entropy(model.head(state), answers)

    warm_up = random.randint(0, model.steps - 1)
    trained = random.randint(1, model.steps - warm_up)
    with torch.no_grad():
        state = first
        for i in range(warm_up):
            state = model.think(state, x, i)
    state = state.detach()
    for i in range(trained):
        state = model.think(state, x, warm_up + i)
    return 0.5 * plain + 0.5 * F.cross_entropy(model.head(state), answers)


@torch.no_grad()
def whole_string_accuracy(model: Thinker, bits, answers, steps: int | None = None) -> float:
    """Fraction of strings on which EVERY position is right."""
    return (model(bits, steps).argmax(dim=1) == answers).all(dim=1).float().mean().item()
