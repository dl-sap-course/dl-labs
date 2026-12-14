"""A neural cellular automaton (Mordvintsev et al., 2020): a picture that grows itself.

A grid of cells. Every cell holds a small vector of numbers; the first is its visible brightness,
the others are hidden. At each tick every cell looks at its 3 x 3 neighbourhood and changes its
vector according to ONE small network, the same for all cells. Each cell sees only its
neighbours.

Structurally this is a convolutional network applied to its own output again and again, with tied
weights (compare the recursive model in "Inductive bias with a single example").
"""
import torch
import torch.nn.functional as F
from torch import nn


class CellularAutomaton(nn.Module):
    def __init__(self, channels: int = 12, hidden: int = 64, update_chance: float = 0.5):
        super().__init__()
        self.channels, self.update_chance = channels, update_chance
        self.look = nn.Conv2d(channels, hidden, 3, padding=1)          # each cell reads its 3 x 3 neighbourhood
        self.decide = nn.Conv2d(hidden, channels, 1)                    # and proposes a change to its own vector
        nn.init.zeros_(self.decide.weight)                              # at the start the rule is "do nothing"
        nn.init.zeros_(self.decide.bias)

    def seed(self, n: int, size: int, device="cpu") -> torch.Tensor:
        """An empty grid with one live cell in the middle."""
        state = torch.zeros(n, self.channels, size, size, device=device)
        state[:, 1:, size // 2, size // 2] = 1.0
        return state

    def step(self, state: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        change = self.decide(torch.relu(self.look(state)))
        awake = (torch.rand(state.shape[0], 1, *state.shape[2:], generator=generator) < self.update_chance).to(state.device)    # cells do not tick in step
        state = state + change * awake
        alive = F.max_pool2d(state[:, 1:2], 3, stride=1, padding=1) > 0.1                                                     # a cell lives if it or a neighbour is "alive"
        return state * alive

    def grow(self, state: torch.Tensor, ticks: int, generator: torch.Generator | None = None) -> torch.Tensor:
        for _ in range(ticks):
            state = self.step(state, generator)
        return state
