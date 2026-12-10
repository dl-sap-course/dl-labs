"""A double pendulum: two rods of length 1 with a mass of 1 at each end, hanging from a fixed point.

The state is (angle 1, angle 2, angular speed 1, angular speed 2), angles from the vertical. One step
is the classic fourth-order Runge-Kutta rule, so the simulator is a loop of plain tensor operations
and gradients flow through it like through Part 1's throw. Everything is in float64: after a few
seconds of chaos, float32 rounding alone changes the answer.

Two starts from Crilly's AIMS 2026 notebook on this pendulum: a regular one and a chaotic one.
"""
import math

import torch

GRAVITY = 9.81
REGULAR = (math.pi / 3, math.pi / 3)          # both rods at 60 degrees: the motion stays regular
CHAOTIC = (2 * math.pi / 3, math.pi / 3)      # first rod at 120 degrees: the motion is chaotic


def acceleration(state: torch.Tensor) -> torch.Tensor:
    """Time derivative of the state (..., 4), from the equations of motion for equal masses and rods."""
    a1, a2, w1, w2 = state.unbind(-1)
    d = a1 - a2
    below = 3 - torch.cos(2 * d)
    dw1 = (-3 * GRAVITY * torch.sin(a1) - GRAVITY * torch.sin(a1 - 2 * a2) - 2 * torch.sin(d) * (w2 ** 2 + w1 ** 2 * torch.cos(d))) / below
    dw2 = 2 * torch.sin(d) * (2 * w1 ** 2 + 2 * GRAVITY * torch.cos(a1) + w2 ** 2 * torch.cos(d)) / below
    return torch.stack([w1, w2, dw1, dw2], -1)


def step(state: torch.Tensor, dt: float) -> torch.Tensor:
    """One Runge-Kutta step: four looks at the slope, averaged."""
    k1 = acceleration(state)
    k2 = acceleration(state + dt / 2 * k1)
    k3 = acceleration(state + dt / 2 * k2)
    k4 = acceleration(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def tip(state: torch.Tensor) -> torch.Tensor:
    """Position (x, y) of the lower mass."""
    a1, a2 = state[..., 0], state[..., 1]
    return torch.stack([torch.sin(a1) + torch.sin(a2), -torch.cos(a1) - torch.cos(a2)], -1)


def swing(first_angle: torch.Tensor, second_angle: float, steps: int, dt: float) -> torch.Tensor:
    """Release from rest at the given angles and record the tip. ``first_angle`` has shape (n,).

    Returns the tip positions, shape (steps + 1, n, 2).
    """
    first_angle = torch.as_tensor(first_angle, dtype=torch.float64).reshape(-1)
    still = torch.zeros_like(first_angle)
    state = torch.stack([first_angle, torch.full_like(first_angle, second_angle), still, still], -1)
    path = [tip(state)]
    for _ in range(steps):
        state = step(state, dt)
        path.append(tip(state))
    return torch.stack(path)
