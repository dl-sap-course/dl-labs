"""Graph neural networks in a few lines.

A graph is a set of nodes and a list of which nodes are connected. Images have a grid and text has
an order; a graph has neither. Its nodes can be listed in any order, and a model must give the
same answer whichever order is used.

Message passing repeats one operation: every node replaces its vector by a function of its own
vector and the AVERAGE (or sum) of its neighbours' vectors.
"""
import torch
from torch import nn


def normalised(adjacency: torch.Tensor) -> torch.Tensor:
    """Add an edge from every node to itself (a self-loop) and divide each row by its number of edges: an averaging matrix."""
    with_self = adjacency + torch.eye(adjacency.shape[-1], device=adjacency.device)
    return with_self / with_self.sum(dim=-1, keepdim=True)


class GraphLayer(nn.Module):
    """One message-passing layer: mix each node's vector with its neighbours', then apply a linear map."""

    def __init__(self, in_size: int, out_size: int, aggregate: str = "mean"):
        super().__init__()
        self.aggregate = aggregate
        self.linear = nn.Linear(in_size, out_size)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if self.aggregate == "mean":
            gathered = normalised(adjacency) @ x                 # average over the node itself and its neighbours
        else:
            gathered = x + adjacency @ x                         # the node itself plus the SUM over its neighbours
        return self.linear(gathered)


class GraphNetwork(nn.Module):
    """``layers`` message-passing layers. With ``layers`` = 0 it is an ordinary network applied to each node alone.

    With ``skip``, every layer after the first ADDS its result to what the node already held, instead
    of replacing it: the skip connection of deep image networks. The layer itself is unchanged.
    """

    def __init__(self, in_size: int, hidden: int, out_size: int, layers: int = 2, aggregate: str = "mean", activation=torch.relu, skip: bool = False):
        super().__init__()
        self.activation = activation
        self.skip = skip
        sizes = [in_size] + [hidden] * layers
        self.rounds = nn.ModuleList([GraphLayer(a, b, aggregate) for a, b in zip(sizes[:-1], sizes[1:])])
        self.alone = nn.Linear(in_size, hidden) if layers == 0 else None
        self.out = nn.Linear(hidden, out_size)

    def embed(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return self.states(x, adjacency)[-1]

    def states(self, x: torch.Tensor, adjacency: torch.Tensor) -> list[torch.Tensor]:
        """The node vectors before the first layer and after each layer: ``layers`` + 1 matrices."""
        if self.alone is not None:
            return [x, self.activation(self.alone(x))]
        found = [x]
        for number, layer in enumerate(self.rounds):
            after = self.activation(layer(x, adjacency))
            x = x + after if self.skip and number > 0 else after          # the first layer changes the size of the vectors, so it cannot be added
            found.append(x)
        return found

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """One output per node."""
        return self.out(self.embed(x, adjacency))

    def whole_graph(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """One output for the whole graph: add up the node vectors, then read out."""
        return self.out(self.embed(x, adjacency).sum(dim=-2))


def two_communities(n: int = 200, inside: float = 0.08, between: float = 0.01, noise: float = 2.0, generator: torch.Generator | None = None):
    """A graph with two groups of nodes. Edges are much more common inside a group than between the groups.

    Each node carries two numbers: the centre of its group, (1, 0) or (-1, 0), plus Gaussian noise
    of standard deviation ``noise``. Returns (features, adjacency, group of each node).
    """
    group = (torch.arange(n) >= n // 2).long()
    same = group[:, None] == group[None, :]
    linked = torch.rand(n, n, generator=generator) < torch.where(same, inside, between)
    adjacency = torch.triu(linked, diagonal=1).float()
    adjacency = adjacency + adjacency.T                                           # edges have no direction
    centre = torch.where(group[:, None] == 0, torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0]))
    return centre + noise * torch.randn(n, 2, generator=generator), adjacency, group


def ring(n: int) -> torch.Tensor:
    """The adjacency matrix of n nodes joined in a circle."""
    a = torch.zeros(n, n)
    i = torch.arange(n)
    a[i, (i + 1) % n] = 1
    return a + a.T


def one_ring_or_two(two: bool, size: int = 6) -> torch.Tensor:
    """Either one ring of ``size`` nodes, or two separate rings of ``size / 2`` nodes each."""
    if not two:
        return ring(size)
    a = torch.zeros(size, size)
    half = size // 2
    a[:half, :half], a[half:, half:] = ring(half), ring(half)
    return a
