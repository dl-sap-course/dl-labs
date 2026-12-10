"""Module M7: conformal sets for digits that turn away from the calibration data.

A conformal set lists every digit the classifier cannot rule out, with a threshold chosen on
1,000 upright test digits so that 90% of sets hold the true digit. Here the sets are built for
2,000 other test digits turned by 0 to 90 degrees, which the classifier never saw during
calibration. The classifier is the shipped checkpoint digit_classifier.pt: two convolutions and one linear layer,
about 96% accurate on upright digits.

Two scores are compared:
  naive            keep every digit whose probability is above a threshold
  randomised APS   keep the most probable digits, from the top down, until their total probability
                   passes a threshold (Romano et al., 2020)
For each angle it prints the hit rate (the true digit is in the set), the mean set size and the
fraction of empty sets.

    python -m dllabs.labs.optimiser.conformal_digits
    python -m dllabs.labs.optimiser.conformal_digits --angles 0 15 30 45 60 75 90

Before you run it: as the digits turn, do the 90% sets grow or shrink?
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dllabs.viz  # noqa: F401  (the course's picture style)
import torch

from dllabs.common.cli import base_parser, start
from dllabs.data import digits
from dllabs.labs.gradients.train_classifier import load
from dllabs.metrics import conformal


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--angles", type=float, nargs="+", default=[0, 30, 60, 90])
    p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("--calibration", type=int, default=1000, help="upright test digits used to choose the thresholds")
    p.add_argument("--n", type=int, default=2000, help="test digits that are turned and judged")
    p.add_argument("--checkpoint", default="digit_classifier.pt")
    return p.parse_args(argv)


@torch.no_grad()
def probabilities(model, images, device):
    return torch.cat([model(images[i:i + 500].to(device)).softmax(dim=1).cpu() for i in range(0, len(images), 500)])


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "conformal_digits")
    model = load(device, args.checkpoint)
    images, labels = digits.subset(args.calibration + args.n, seed=0, split="test")
    cal_images, cal_labels = images[:args.calibration], labels[:args.calibration]
    test_images, test_labels = images[args.calibration:], labels[args.calibration:]
    g = torch.Generator().manual_seed(args.seed)                  # the random shares u of randomised APS

    p_cal = probabilities(model, cal_images, device)
    naive_q = conformal.conformal_quantile(1 - p_cal.gather(1, cal_labels[:, None]).flatten(), args.coverage)
    naive_threshold = 1 - naive_q                                 # score 1 - p(true) below q means p(true) above 1 - q
    aps_q = conformal.conformal_quantile(conformal.aps_scores(p_cal, cal_labels, torch.rand(len(cal_labels), generator=g)), args.coverage)

    rows = {}
    for angle in args.angles:
        p = probabilities(model, digits.rotate(test_images, angle), device)
        naive = conformal.summarise(conformal.naive_sets(p, naive_threshold), test_labels)
        aps = conformal.summarise(conformal.aps_sets(p, aps_q, torch.rand(len(test_labels), generator=g)), test_labels)
        rows[angle] = {"accuracy": (p.argmax(dim=1) == test_labels).float().mean().item(), "top_probability": p.max(dim=1).values.mean().item(),
                       "naive": naive, "aps": aps}

    fig, ax = plt.subplots(figsize=(5, 3.2), layout="constrained")
    ax.plot(args.angles, [r["naive"]["size"] for r in rows.values()], "o-", color="#d1603d", label="naive: mean set size")
    ax.plot(args.angles, [r["aps"]["size"] for r in rows.values()], "o-", color="#3b6fb6", label="randomised APS: mean set size")
    ax.plot(args.angles, [r["naive"]["empty"] for r in rows.values()], "o--", color="#d1603d", alpha=0.5, label="naive: fraction of empty sets")
    ax.set_xlabel("rotation (degrees)")
    ax.set_xticks(args.angles)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(run.path("set_size.png"))
    plt.close(fig)

    print(f"sets asked to hold the true digit {args.coverage:.0%} of the time, chosen on {args.calibration} upright digits   device: {device}")
    print(f"naive: keep digits with probability >= {naive_threshold:.3f}   randomised APS: keep the top digits until their total passes {aps_q:.4f}")
    print(f"{'angle':>6s}{'accuracy':>10s}{'top prob.':>11s} | {'naive: hit rate':>15s}{'size':>6s}{'empty':>7s} | {'APS: hit rate':>13s}{'size':>6s}{'empty':>7s}")
    for angle, r in rows.items():
        n, a = r["naive"], r["aps"]
        print(f"{angle:6g}{r['accuracy']:10.1%}{r['top_probability']:11.2f} | {n['coverage']:15.1%}{n['size']:6.2f}{n['empty']:7.1%} | "
              f"{a['coverage']:13.1%}{a['size']:6.2f}{a['empty']:7.1%}")
    print("(the thresholds were chosen on upright digits)")
    rounded = {f"{angle:g}": {k: (round(v, 4) if isinstance(v, float) else {kk: round(vv, 4) for kk, vv in v.items()}) for k, v in r.items()} for angle, r in rows.items()}
    return run.finish({"naive_threshold": round(naive_threshold, 4), "aps_threshold": round(aps_q, 4), "angles": rounded})


if __name__ == "__main__":
    main()
