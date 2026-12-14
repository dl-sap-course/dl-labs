"""Parts 1 and 2: let neighbours talk (message passing on a graph).

A graph of 200 nodes in two groups. Edges are common inside a group and rare between groups.
Every node carries two numbers that hint at its group, buried in noise. The labels of 20 nodes
are known; the task is to classify the others.

    python -m dllabs.labs.structure.communities --rounds 0
    python -m dllabs.labs.structure.communities --rounds 2
    python -m dllabs.labs.structure.communities --rounds 32
    python -m dllabs.labs.structure.communities --rounds 2 --shuffle-links
    python -m dllabs.labs.structure.communities --rounds 32 --average-only
    python -m dllabs.labs.structure.communities --rounds 32 --no-links
    python -m dllabs.labs.structure.communities --rounds 32 --skip

--rounds N        message-passing layers; 0 means each node is classified from its own two features
--shuffle-links   keep the number of edges but connect nodes at random
--average-only    N rounds of averaging over the neighbours with no learned layer in between; the averaged
                  numbers are rescaled to standard deviation 1, then classified as with --rounds 0
--no-links        remove every edge: the same network, just as deep, in which no node receives anything from any other
--skip            every layer after the first adds its output to its input (a residual, or skip, connection)

Pictures: nodes.png draws every node at its own two numbers, coloured by the group the network
gives it; layers.png (from 4 layers on) draws, layer by layer, how far apart the two groups are and how wide each is.
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.graphs import message_passing as mp
from dllabs.viz import structure as pictures


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--shuffle-links", action="store_true")
    p.add_argument("--average-only", action="store_true")
    p.add_argument("--no-links", action="store_true")
    p.add_argument("--skip", action="store_true")
    p.add_argument("--noise", type=float, default=2.0, help="standard deviation of the noise on each node's own numbers")
    p.add_argument("--labelled", type=int, default=20)
    p.add_argument("--train-steps", type=int, default=300)
    return p.parse_args(argv)


def apart_and_wide(vectors: torch.Tensor, group: torch.Tensor) -> tuple[float, float]:
    """Distance between the centres of the two groups, and the average distance of a node from the centre of its own group."""
    centres = torch.stack([vectors[group == 0].mean(dim=0), vectors[group == 1].mean(dim=0)])
    return (centres[0] - centres[1]).norm().item(), (vectors - centres[group]).norm(dim=1).mean().item()


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "communities")
    g = torch.Generator().manual_seed(args.seed)
    x, adjacency, group = mp.two_communities(noise=args.noise, generator=g)
    known = torch.randperm(len(x), generator=g)[: args.labelled]          # drawn first, so that every option labels the same 20 nodes
    if args.shuffle_links:
        order = torch.randperm(len(x), generator=g)
        adjacency = adjacency[order][:, order]                     # the same edges, attached to the wrong nodes
    unknown = torch.ones(len(x), dtype=torch.bool)
    unknown[known] = False
    x, adjacency, group = x.to(device), adjacency.to(device), group.to(device)
    links = int(adjacency.sum().item() / 2)
    inside = (adjacency * (group[:, None] == group[None, :])).sum().item() / adjacency.sum().item()
    if args.no_links:
        adjacency = torch.zeros_like(adjacency)                    # every node is alone: the averaging matrix is the identity
    if args.average_only:
        states, averaging = [x], mp.normalised(adjacency)
        for _ in range(args.rounds):
            states.append(averaging @ states[-1])
        h = states[-1]
        inputs = (h - h.mean(dim=0)) / h.std(dim=0)                # only the shape of the averaged numbers is kept, not their size
        model = mp.GraphNetwork(2, 16, 2, layers=0).to(device)
    else:
        inputs = x
        model = mp.GraphNetwork(2, 16, 2, layers=args.rounds, skip=args.skip).to(device)
    run_steps(model.parameters(), lambda s: F.cross_entropy(model(inputs, adjacency)[known], group[known]), args.train_steps, lr=1e-2, weight_decay=1e-3)
    with torch.no_grad():
        guess = model(inputs, adjacency).argmax(dim=1)
        accuracy = (guess == group)[unknown].float().mean().item()
        fitted = (guess == group)[known].float().mean().item()
        if not args.average_only:
            states = model.states(x, adjacency)[: args.rounds + 1]    # the input and the vectors after each message-passing layer
        profile = [apart_and_wide(s, group) for s in states]
    distance, spread = profile[-1]
    ratio = distance / spread if spread > 0 else float("nan")
    removed = "   ALL EDGES REMOVED for this run" if args.no_links else ""
    if args.average_only:
        layers = f"rounds of averaging, with no learned layer in between: {args.rounds}"
    else:
        layers = f"message-passing layers: {args.rounds}{'   with residual connections' if args.skip else ''}"
    print(f"nodes: {len(x)}   edges: {links} ({inside:.0%} of them inside a group){removed}   labelled nodes: {args.labelled}   {layers}   device: {device}")
    print(f"accuracy on the unlabelled nodes: {accuracy:.1%}   (guessing: 50%)   labelled nodes fitted: {fitted:.0%}")
    what = "the averaged numbers" if args.average_only else ("the node embeddings" if args.rounds > 0 else "the nodes' own two numbers")
    print(f"in {what}: distance between the centres of the two groups {distance:.2g}, average distance of a node from the centre of its group {spread:.2g}"
          f" (ratio {ratio:.2g})")
    title = ("averaging only, " if args.average_only else "") + (f"{args.rounds} rounds" if args.average_only else f"{args.rounds} layer{'s' if args.rounds != 1 else ''}") \
        + (", residual" if args.skip else "") + (", no edges" if args.no_links else "") + (", random edges" if args.shuffle_links else "")
    pictures.nodes(x.cpu(), group.cpu(), guess.cpu(), known, run.path("nodes.png"), f"{title}: {accuracy:.0%} of unlabelled nodes right")
    if len(profile) > 4:                                           # from 4 layers or rounds on: fewer points draw no trend
        pictures.layers(profile, run.path("layers.png"), title, "round of averaging" if args.average_only else "message-passing layer")
    return run.finish({"accuracy": round(accuracy, 4), "edges_inside_groups": round(inside, 3), "labelled_fitted": round(fitted, 3),
                       "group_distance": float(f"{distance:.4g}"), "spread_inside_groups": float(f"{spread:.4g}"),
                       "distance_over_spread": float(f"{ratio:.3g}") if ratio == ratio else None})


if __name__ == "__main__":
    main()
