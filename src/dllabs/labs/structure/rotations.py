"""Part 4: build a symmetry in, or learn it from examples?

A digit classifier is trained on upright digits and tested on turned ones.

    python -m dllabs.labs.structure.rotations --model plain
    python -m dllabs.labs.structure.rotations --model plain --augment quarter-turns
    python -m dllabs.labs.structure.rotations --model plain --augment any-angle
    python -m dllabs.labs.structure.rotations --model built-in
    python -m dllabs.labs.structure.rotations --model built-in --augment any-angle
    python -m dllabs.labs.structure.rotations --model plain --augment quarter-turns --average-at-test

--model built-in          the network looks at every image in four orientations and averages: turning the image
                          by 90, 180 or 270 degrees CANNOT change its answer
--augment quarter-turns   train on digits turned by 0, 90, 180 or 270 degrees
--augment any-angle       train on digits turned by any angle
--average-at-test         train the plain network as usual, then, for the tests only, let it look at every image
                          in four orientations and average: the built-in construction, added after training

Picture: digits.png shows one test digit (a 6) in five orientations with the label the model gives
each, and the accuracy on every test set.
"""
import torch

from dllabs.common import classify
from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.models import classifiers
from dllabs.viz import structure as pictures


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--model", default="plain", choices=("plain", "built-in"))
    p.add_argument("--augment", default="none", choices=("none", "quarter-turns", "any-angle"))
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--train-steps", type=int, default=800)
    p.add_argument("--average-at-test", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "rotations")
    images, labels = digits.subset(args.n_train, seed=args.seed)
    test_images, test_labels = digits.subset(2000, seed=0, split="test")
    g = torch.Generator().manual_seed(args.seed)
    model = classifiers.build("conv-global-pool")
    if args.model == "built-in":
        model = classifiers.QuarterTurnInvariant(model)

    def augment(batch):
        if args.augment == "quarter-turns":
            return digits.rotate(batch, 90.0 * torch.randint(0, 4, (len(batch),), generator=g))
        return digits.rotate(batch, 360.0 * torch.rand(len(batch), generator=g))
    classify.train(model.to(device), images, labels, args.train_steps, seed=args.seed, augment=None if args.augment == "none" else augment, device=device,
                   on_log=lambda s, l: run.log(step=s, loss=round(l, 4)))
    if args.average_at_test and args.model == "plain":
        model = classifiers.QuarterTurnInvariant(model)                       # the same trained weights, averaged over four orientations from here on
    tests = {"upright": test_images, "turned by 90, 180 or 270 degrees": digits.rotate(test_images, 90.0 * torch.randint(1, 4, (len(test_images),), generator=torch.Generator().manual_seed(1))),
             "turned by 45 degrees": digits.rotate(test_images, 45.0), "turned by any angle": digits.rotate(test_images, 360.0 * torch.rand(len(test_images), generator=torch.Generator().manual_seed(2)))}
    results = {name: classify.accuracy(model, batch, test_labels) for name, batch in tests.items()}
    with torch.no_grad():
        a, b = model(test_images[:200].to(device)), model(torch.rot90(test_images[:200], 1, dims=(2, 3)).to(device))
        change = (a - b).abs().max().item()
        six = test_images[(test_labels == 6).nonzero()[0, 0]][None]
        turns = {"upright": six, "90 degrees": torch.rot90(six, 1, dims=(2, 3)), "180 degrees": torch.rot90(six, 2, dims=(2, 3)),
                 "270 degrees": torch.rot90(six, 3, dims=(2, 3)), "45 degrees": digits.rotate(six, 45.0)}
        examples = {name: (image[0, 0].cpu(), model(image.to(device)).argmax(dim=1).item()) for name, image in turns.items()}
    print(f"model: {args.model}{', averaged over four orientations at test time' if args.average_at_test and args.model == 'plain' else ''}   training digits turned: {args.augment}   device: {device}")
    for name, value in results.items():
        print(f"  test digits {name:34s} {value:.1%}")
    print(f"largest change in any output when an image is turned by exactly 90 degrees: {change:.3g}")
    title = f"{args.model}{', averaged at test time' if args.average_at_test and args.model == 'plain' else ''}, training digits turned: {args.augment}"
    pictures.rotated_digits({name.replace("turned by ", "").replace("90, 180 or 270 degrees", "quarter turns"): value for name, value in results.items()},
                            examples, run.path("digits.png"), title)
    return run.finish({k: round(v, 4) for k, v in results.items()} | {"output_change_under_quarter_turn": round(change, 6)})


if __name__ == "__main__":
    main()
