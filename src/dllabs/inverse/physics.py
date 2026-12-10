"""A tiny physics simulator written so that it can be differentiated.

A ball is thrown. Each small time step updates its velocity from the forces (gravity, air drag)
and its position from the velocity. Every operation is ordinary arithmetic on tensors, so the
final position is a differentiable function of everything that went in: the launch velocity, the
strength of gravity, the amount of drag. Nothing here is a neural network.
"""
import torch


def simulate(velocity: torch.Tensor, gravity=9.81, drag=0.0, steps: int = 200, dt: float = 0.01, bounce: float | None = None) -> torch.Tensor:
    """Throw a ball from the origin with launch velocity (vx, vy). Returns its path, shape (steps + 1, 2).

    ``velocity`` may also hold several throws at once, shape (n, 2); the path then has shape (steps + 1, n, 2).
    ``drag`` slows the ball in proportion to the square of its speed. With ``bounce`` set to a
    number between 0 and 1, the ground at height 0 reflects the ball and keeps that fraction of its
    vertical speed.
    """
    position = torch.zeros_like(velocity)
    down = torch.tensor([0.0, -1.0], dtype=velocity.dtype)
    path = [position]
    for _ in range(steps):
        speed = velocity.norm(dim=-1, keepdim=True)
        velocity = velocity + dt * (gravity * down - drag * velocity * speed)
        position = position + dt * velocity
        if bounce is not None:                                   # where the ball went through the ground during this step, reflect it
            below = position[..., 1:] < 0
            position = torch.where(below, position * torch.tensor([1.0, -1.0]), position)
            velocity = torch.where(below, velocity * torch.tensor([1.0, -bounce]), velocity)
        path.append(position)
    return torch.stack(path)


def simulate_with_impact_time(velocity: torch.Tensor, gravity=9.81, drag=0.0, steps: int = 200, dt: float = 0.01, bounce: float | None = None) -> torch.Tensor:
    """The same simulator, with the bounce placed at the moment the ball reaches the ground.

    ``simulate`` reflects the ball at the end of the step in which it went through the ground.
    Here the step in which the ball lands is cut in two at the moment of impact: fly to the ground,
    reflect, fly for the rest of the step. That moment is computed from the state (after Hu et al.,
    2019, "DiffTaichi", section 4). Between bounces the two simulators are the same. The steps are still 0.01 s long, so the bounces come
    a little early and the curve of the end point is slightly shifted against the exact physics.
    """
    position = torch.zeros_like(velocity)
    down = torch.tensor([0.0, -1.0], dtype=velocity.dtype)
    acceleration = lambda v: gravity * down - drag * v * v.norm(dim=-1, keepdim=True)

    def fly(position, velocity, time):                               # one step of ``simulate``, of any length
        velocity = velocity + time * acceleration(velocity)
        return position + time * velocity, velocity

    path = [position]
    for _ in range(steps):
        landed, landed_velocity = fly(position, velocity, dt)
        below = landed[..., 1:] < 0
        if bounce is not None and below.any():                       # some ball went through the ground during this step
            # the time h at which the height y + h (vy + h ay) is zero: the root of a quadratic, written so that neither form divides by zero
            y, vy, ay = position[..., 1:], velocity[..., 1:], acceleration(velocity)[..., 1:]
            root = (vy * vy - 4 * ay * y).clamp(min=1e-18).sqrt()
            until_impact = torch.where(vy > 0, (vy + root) / (-2 * ay).clamp(min=1e-9), 2 * y / (root - vy).clamp(min=1e-9)).clamp(0, dt)
            at_ground, impact_velocity = fly(position, velocity, until_impact)
            after, after_velocity = fly(at_ground, impact_velocity * torch.tensor([1.0, -bounce], dtype=velocity.dtype), dt - until_impact)
            after = torch.cat([after[..., :1], after[..., 1:].clamp(min=0)], dim=-1)          # a ball that has almost stopped bouncing stays on the ground
            landed = torch.where(below, after, landed)
            landed_velocity = torch.where(below, after_velocity, landed_velocity)
        position, velocity = landed, landed_velocity
        path.append(position)
    return torch.stack(path)
