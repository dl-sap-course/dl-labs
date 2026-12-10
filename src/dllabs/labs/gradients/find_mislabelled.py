"""Part 5: gradients as data. Find the training examples whose labels are wrong.

Some of the training labels are replaced by wrong ones. A classifier is trained on the noisy set.
Then, for every training example, the script computes how large the loss gradient at the output
layer is, and looks at the examples with the largest ones. For comparison it also ranks the examples by
their loss alone, which needs no gradient.

    python -m dllabs.labs.gradients.find_mislabelled
    python -m dllabs.labs.gradients.find_mislabelled --flip 0.2

Before you run it: where will the examples with wrong labels sit in that ranking?
"""
import torch
import torch.nn.functional as F

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.grads import double_backprop
from dllabs.models import classifiers
from dllabs.viz import images as pictures


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--flip", type=float, default=0.05, help="fraction of training labels replaced by wrong ones")
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--train-steps", type=int, default=300)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "find_mislabelled")
    images, true_labels = digits.subset(args.n_train, seed=0)
    g = torch.Generator().manual_seed(args.seed + 7)
    wrong = torch.rand(args.n_train, generator=g) < args.flip
    labels = torch.where(wrong, (true_labels + torch.randint(1, 10, true_labels.shape, generator=g)) % 10, true_labels)
    model = classify.train(classifiers.build("conv").to(device), images, labels, args.train_steps, seed=args.seed, device=device)

    features, head = model[:-1], model[-1]                                    # everything before the last layer, and the last layer
    size = double_backprop.per_example_output_gradient_size(features, head, images.to(device), labels.to(device)).cpu()
    k = int(wrong.sum())
    suspects = size.argsort(descending=True)[:k]                              # as many suspects as there are wrong labels
    found = wrong[suspects].float().mean().item()
    with torch.no_grad():                                                     # the simplest baseline: the loss of each example, no gradient
        loss = F.cross_entropy(model(images.to(device)), labels.to(device), reduction="none").cpu()
    by_loss = loss.argsort(descending=True)[:k]
    found_by_loss = wrong[by_loss].float().mean().item()
    shared = len(set(suspects.tolist()) & set(by_loss.tolist()))              # examples that both rankings put in their top k
    pictures.panels({f"labelled {int(labels[i])}, really {int(true_labels[i])}": images[i, 0] for i in suspects[:8].tolist()}, run.path("top_suspects.png"), columns=4)

    print(f"training examples: {args.n_train}   wrong labels: {k} ({args.flip:.0%})   device: {device}")
    print(f"among the {k} examples with the largest output-layer gradient, {found:.0%} have a wrong label")
    print(f"among the {k} examples with the largest loss,                  {found_by_loss:.0%} have a wrong label")
    print(f"the two lists share {shared} of their {k} examples")
    print(f"picking {k} examples at random would find {args.flip:.0%}")
    return run.finish({"share_of_suspects_with_wrong_label": round(found, 4), "share_of_largest_losses_with_wrong_label": round(found_by_loss, 4),
                       "shared_by_the_two_rankings": shared, "base_rate": args.flip, "wrong_labels": k})


if __name__ == "__main__":
    main()
