"""Module M3: can a node pick one neighbour out? A sum, and attention.

A binary tree of depth 3 has 8 leaves. Each leaf carries a key and a value, the root carries one key,
and the root must answer with the value of the leaf whose key matches. Edges point towards the root.
Four message-passing layers are just enough to bring every leaf to the root.

    python -m dllabs.labs.structure.tree
    python -m dllabs.labs.structure.tree --wiring root-links
    python -m dllabs.labs.structure.tree --wiring root-links --layer attention
    python -m dllabs.labs.structure.tree --wiring root-links --rounds 1     (one message-passing layer)

--wiring    tree: the tree alone. root-links: an extra edge from every leaf straight to the root
--layer     sum: the message passing of Part 3 (a node adds up its neighbours).
            attention: each node weighs its neighbours, as in a Transformer restricted to the edges

The measure is accuracy on the training examples: can the network fit them at all?
After Alon and Yahav (2021) and the EEML 2024 tutorial on geometric deep learning; rewritten.

Before you run it: with an edge from every leaf to the root, the root receives all eight leaves in one layer.
Will the network of Part 3 now fit the task? And with one layer instead of four?
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.graphs import trees


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--wiring", default="tree", choices=("tree", "root-links"))
    p.add_argument("--layer", default="sum", choices=("sum", "attention"))
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--examples", type=int, default=1000)
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--rounds", type=int, default=None, help="message-passing layers (default: depth + 1, just enough for the tree alone)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "tree")
    g = torch.Generator().manual_seed(args.seed)
    x, y = trees.examples(args.depth, args.examples, g)
    adjacency, leaves = trees.tree(args.depth, root_links=args.wiring == "root-links")
    x, y, adjacency = x.to(device), y.to(device), adjacency.to(device)
    rounds = args.rounds or args.depth + 1
    model = trees.TreeModel(x.shape[-1], args.width, rounds, len(leaves), args.layer).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, args.train_steps + 1):
        i = torch.randint(len(x), (128,), generator=g).to(device)
        loss = F.cross_entropy(model(x[i], adjacency), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            run.log(step=step, loss=round(loss.item(), 4))
    with torch.no_grad():
        accuracy = (model(x, adjacency).argmax(dim=1) == y).float().mean().item()
    print(f"tree of depth {args.depth} ({len(leaves)} leaves)   wiring: {args.wiring}   layer: {args.layer}   message-passing layers: {rounds}   device: {device}")
    print(f"examples: {len(x)}   final loss: {loss.item():.3f}")
    print(f"training examples answered correctly: {accuracy:.1%}   (guessing: {1 / len(leaves):.1%})")
    return run.finish({"train_accuracy": round(accuracy, 4), "chance": round(1 / len(leaves), 4), "loss": round(loss.item(), 4)})


if __name__ == "__main__":
    main()
