"""Part 3: two graphs that message passing cannot tell apart.

Graph A is one ring of six nodes. Graph B is two separate rings of three nodes each. The nodes
carry no information of their own: every node has the feature 1.

    python -m dllabs.labs.structure.rings
    python -m dllabs.labs.structure.rings --mark-one-node
    python -m dllabs.labs.structure.rings --mark-one-node --rounds 1

--mark-one-node    give one node a different number from all the others

Picture: graphs.png draws the two graphs, each node coloured by what it adds to the difference
between the two scores; the readout adds up the nodes, so each graph's difference is the sum.
"""
import torch
import torch.nn.functional as F

from dllabs.common.cli import base_parser, start
from dllabs.graphs import message_passing as mp
from dllabs.viz import structure as pictures


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--mark-one-node", action="store_true")
    p.add_argument("--rounds", type=int, default=4, help="message-passing layers")
    p.add_argument("--train-steps", type=int, default=600)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "rings")
    graphs = [mp.one_ring_or_two(False).to(device), mp.one_ring_or_two(True).to(device)]
    labels = torch.tensor([0, 1], device=device)

    def numbers():
        x = torch.ones(6, 1)
        if args.mark_one_node:
            x[0] = 2.0
        return x.to(device)
    # tanh, not ReLU: all inputs here are positive, and a ReLU network fed only positive numbers can behave like a linear one
    model = mp.GraphNetwork(1, 32, 2, layers=args.rounds, aggregate="sum", activation=torch.tanh).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(1, args.train_steps + 1):
        scores = torch.stack([model.whole_graph(numbers(), a) for a in graphs])
        loss = F.cross_entropy(scores, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        right = (torch.stack([model.whole_graph(numbers(), a) for a in graphs]).argmax(dim=1) == labels).float().mean().item()
        gap = (model.whole_graph(numbers(), graphs[0]) - model.whole_graph(numbers(), graphs[1])).abs().max().item()
        if gap < 1e-4:
            right = 0.5                                               # identical outputs: one answer for both graphs, right for one of them
        direction = model.out.weight[1] - model.out.weight[0]          # score "graph B" minus score "graph A", per unit of the summed embeddings
        contributions = [(model.embed(numbers(), a) @ direction).cpu() for a in graphs]
    what = "one node marked" if args.mark_one_node else "every node identical"
    print(f"nodes carry: {what}   message-passing layers: {args.rounds}   device: {device}")
    print(f"final loss: {loss.item():.3f}   (guessing between two graphs gives 0.693)")
    print(f"graphs recognised: {right:.0%}")
    print(f"largest difference between the model's outputs for the two graphs: {gap:.4f}")
    pictures.two_graphs(contributions, 0 if args.mark_one_node else None, run.path("graphs.png"),
                        f"{what}, {args.rounds} message-passing layer{'s' if args.rounds != 1 else ''}: outputs differ by {gap:.4f}")
    return run.finish({"recognised": round(right, 4), "loss": round(loss.item(), 4), "output_difference": round(gap, 5)})


if __name__ == "__main__":
    main()
