"""A task on a tree that needs one leaf picked out of many ("Structure beyond grids", module M3).

After Alon and Yahav (2021, arXiv 2006.05205), "Tree-NeighborsMatch", as used in the EEML 2024
geometric deep learning tutorial; rewritten. A binary tree of depth ``d`` has 2^d leaves. Leaf p
carries a key (p) and a value; the values are a shuffle of 0 .. 2^d - 1. The root carries one key,
and the answer is the value of the leaf with that key. Edges point towards the root, so everything
the root learns has come up through the tree.
"""
import itertools
import math

import torch
from torch import nn

from dllabs.graphs.message_passing import GraphNetwork
from dllabs.models.attention import attention


def tree(depth: int, root_links: bool = False) -> tuple[torch.Tensor, list[int]]:
    """Adjacency of a binary tree, nodes numbered as in a heap (children of i are 2i + 1 and 2i + 2).

    ``adjacency[parent, child] = 1``: a node gathers from its children. With ``root_links`` every leaf
    also has an edge straight to the root (node 0). Returns the adjacency and the list of leaves.
    """
    n = 2 ** (depth + 1) - 1
    adjacency = torch.zeros(n, n)
    for i in range(n):
        for child in (2 * i + 1, 2 * i + 2):
            if child < n:
                adjacency[i, child] = 1
    leaves = list(range(2 ** depth - 1, n))
    if root_links:
        adjacency[0, leaves] = 1
    return adjacency, leaves


def examples(depth: int, n_examples: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Node inputs of shape (examples, nodes, 2 L) and answers, with L = 2^depth leaves.

    The first L numbers of a node are its key (one-hot), the last L its value (one-hot, leaves only).
    """
    _, leaves = tree(depth)
    n, count = 2 ** (depth + 1) - 1, len(leaves)
    shuffles = n_examples // count
    if math.factorial(count) <= shuffles:
        orders = [torch.tensor(p) for p in itertools.permutations(range(count))]
    else:
        orders = [torch.randperm(count, generator=generator) for _ in range(max(1, shuffles))]
    inputs, answers = [], []
    for order in orders:
        for key in range(count):                                     # each shuffle once with every key asked
            x = torch.zeros(n, 2 * count)
            x[0, key] = 1
            for p, leaf in enumerate(leaves):
                x[leaf, p] = 1
                x[leaf, count + order[p]] = 1
            inputs.append(x)
            answers.append(int(order[key]))
    return torch.stack(inputs), torch.tensor(answers)


class LinkAttention(nn.Module):
    """One layer of attention restricted to the edges (and the node itself): each node WEIGHS its neighbours."""

    def __init__(self, width: int):
        super().__init__()
        self.query, self.key, self.value, self.mix = (nn.Linear(width, width) for _ in range(4))

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        cannot_see = (adjacency + torch.eye(len(adjacency), device=adjacency.device)) == 0
        gathered, _ = attention(self.query(h), self.key(h), self.value(h), mask=cannot_see)
        return self.mix(gathered)


class TreeModel(nn.Module):
    """A per-node encoder, ``rounds`` message-passing layers (sum, as in Part 3) or attention layers, and a read-out at the root.

    The encoder (one linear map and a ReLU per node) lets each leaf bind its key to its value before
    anything is added up; without it the task cannot be solved by a sum at all.
    """

    def __init__(self, inputs: int, width: int, rounds: int, answers: int, layer: str = "sum"):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(inputs, width), nn.ReLU())
        self.layer = layer
        if layer == "sum":
            self.graph = GraphNetwork(width, width, answers, layers=rounds, aggregate="sum")
        else:
            self.rounds = nn.ModuleList([LinkAttention(width) for _ in range(rounds)])
            self.out = nn.Linear(width, answers)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        if self.layer == "sum":
            return self.graph(h, adjacency)[:, 0]
        for layer in self.rounds:
            h = h + torch.relu(layer(h, adjacency))
        return self.out(h[:, 0])
