"""Part 4 of "Inductive bias with a single example": the way a network produces its output is a prior.

One noisy picture. A network is trained to reproduce THAT NOISY PICTURE and nothing else: it never
sees the clean picture or any other data. The script tracks how close its output is to the clean
picture, which it was never shown.

    python -m dllabs.labs.parameterisation.image_prior --model conv
    python -m dllabs.labs.parameterisation.image_prior --model coordinates
    python -m dllabs.labs.parameterisation.image_prior --model coordinates-fourier
    python -m dllabs.labs.parameterisation.image_prior --model fixed-vector
    python -m dllabs.labs.parameterisation.image_prior --model conv --noise-kind smooth

conv                 convolutions applied to a fixed random input
coordinates          a small network asked for each pixel's brightness from its coordinates
coordinates-fourier  the same, with Fourier features of the coordinates
fixed-vector         a network that outputs all pixels at once from one fixed vector

--noise-kind smooth  the same noise, blurred into blobs 8 pixels wide and brought back to the same strength.
                     The noise then varies as slowly as the picture (as in Chakrabarty and Maji, 2019).

Before you run it: the network is trained to output a noisy picture. Can its output ever be
CLEANER than what it is trained on? For which of the four?
"""
import torch

from dllabs.bias import image_prior
from dllabs.common.cli import base_parser, start
from dllabs.fields.signals import psnr
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--model", default="conv", choices=image_prior.KINDS)
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--noise-kind", default="white", choices=("white", "smooth"), help="independent in every pixel, or blurred into blobs 8 pixels wide")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "image_prior")
    clean = image_prior.clean_picture().to(device)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(0))
    if args.noise_kind == "smooth":                                              # keep every 8th value, enlarge smoothly, rescale to standard deviation 1
        noise = torch.nn.functional.interpolate(noise[None, None, ::8, ::8], size=clean.shape[-1], mode="bicubic", align_corners=False)[0, 0]
        noise = noise / noise.std()
    noisy = (clean + args.noise * noise.to(device)).clamp(0, 1)
    model = image_prior.Generator(args.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_step, best_picture, trace = 0.0, 0, None, {}
    for step in range(1, args.train_steps + 1):
        output = model()
        loss = ((output - noisy) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        quality = psnr(output.detach(), clean)
        if quality > best:
            best, best_step, best_picture = quality, step, output.detach().clone()
        if step in (10, 25, 50, 100, 200, 500, 1000, 2000, args.train_steps):
            trace[step] = round(quality, 2)
            run.log(step=step, quality_against_clean=round(quality, 2), fit_to_noisy=round(psnr(output.detach(), noisy), 2))
    final = output.detach()
    images.panels({"clean (never shown)": clean, "noisy (the training target)": noisy, f"best output, step {best_step}": best_picture, f"output at step {args.train_steps}": final}, run.path("pictures.png"))

    print(f"model: {args.model}   noise: {args.noise_kind}   device: {device}")
    print(f"the noisy picture against the clean one:   {psnr(noisy, clean):5.1f} dB")
    print("the network's output against the clean one:")
    for step, quality in trace.items():
        print(f"  step {step:5d}: {quality:5.1f} dB")
    print(f"best: {best:.1f} dB at step {best_step}.   At the end it matches the noisy picture to {psnr(final, noisy):.1f} dB.")
    return run.finish({"noisy_psnr": round(psnr(noisy, clean), 2), "best_psnr": round(best, 2), "best_step": best_step, "final_psnr": trace[args.train_steps], "by_step": trace})


if __name__ == "__main__":
    main()
