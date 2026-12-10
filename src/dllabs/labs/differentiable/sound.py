"""Differentiate the program, module M1 (second half): what gradient descent can and cannot find in a sound (differentiable signal processing).

The "model" is a tiny synthesiser: a note is a sum of four sine waves (a pitch and its overtones),
each with its own loudness. The target is a recorded note of pitch 100. Two things can be unknown:

    --learn loudness   the pitch is known; find the loudness of each of the four waves
    --learn pitch      the loudnesses are known; find the pitch, from a first guess (--start)

and the two sounds can be compared sample by sample (--compare wave) or by how much energy each
has at each frequency (--compare spectrum).

    python -m dllabs.labs.differentiable.sound --learn loudness
    python -m dllabs.labs.differentiable.sound --learn pitch --start 100.5
    python -m dllabs.labs.differentiable.sound --learn pitch --start 103
    python -m dllabs.labs.differentiable.sound --learn pitch --start 130 --compare spectrum

This is the idea of DDSP (Engel et al., 2020): keep the synthesiser, learn its controls.

Before you run it: sine waves of pitch 100 and 103 are subtracted, sample by sample. Does changing
the second one to 102 make the difference smaller?
"""
import math

import torch

from dllabs.common.cli import base_parser, start
from dllabs.viz import sequences

TRUE_PITCH, RATE = 100.0, 2000
TRUE_LOUDNESS = torch.tensor([1.0, 0.5, 0.25, 0.6])          # of the pitch itself and of its three overtones


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--learn", default="loudness", choices=("loudness", "pitch"))
    p.add_argument("--compare", default="wave", choices=("wave", "spectrum"))
    p.add_argument("--start", type=float, default=103.0, help="first guess for the pitch")
    p.add_argument("--iterations", type=int, default=1500)
    return p.parse_args(argv)


def note(pitch, loudness: torch.Tensor) -> torch.Tensor:
    """One second of sound: sine waves at the pitch and at 2, 3 and 4 times the pitch, added up."""
    t = torch.arange(RATE) / RATE
    overtones = torch.arange(1, len(loudness) + 1)
    return (loudness[:, None] * torch.sin(2 * math.pi * pitch * overtones[:, None] * t[None, :])).sum(dim=0)


def spectrum(wave: torch.Tensor) -> torch.Tensor:
    """Energy at each frequency, measured in short overlapping windows."""
    return torch.stft(wave, n_fft=64, hop_length=16, window=torch.hann_window(64), return_complex=True).abs()


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "sound")
    target = note(TRUE_PITCH, TRUE_LOUDNESS)
    distance = (lambda a, b: ((a - b) ** 2).mean()) if args.compare == "wave" else (lambda a, b: ((spectrum(a) - spectrum(b)) ** 2).mean())

    if args.learn == "loudness":
        loudness = torch.full((4,), 0.1, requires_grad=True)             # not exactly 0: a silent note has no gradient under the spectrum comparison
        opt = torch.optim.Adam([loudness], lr=0.02)
        for _ in range(args.iterations):
            loss = distance(note(TRUE_PITCH, loudness), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"the pitch is known ({TRUE_PITCH:g}); compared by: {args.compare}")
        print("loudness found: " + ", ".join(f"{v:.2f}" for v in loudness.tolist()))
        print("loudness true:  " + ", ".join(f"{v:.2f}" for v in TRUE_LOUDNESS.tolist()))
        return run.finish({"loudness_found": [round(v, 3) for v in loudness.tolist()], "largest_error": round((loudness.detach() - TRUE_LOUDNESS).abs().max().item(), 4)})

    pitch = torch.tensor(args.start, requires_grad=True)
    opt = torch.optim.Adam([pitch], lr=0.2)
    for _ in range(args.iterations):
        loss = distance(note(pitch, TRUE_LOUDNESS), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    guesses = torch.linspace(60, 160, 801)
    with torch.no_grad():
        landscape = [distance(note(f, TRUE_LOUDNESS), target).item() for f in guesses]
    sequences.lines(guesses.tolist(), {f"distance to the target ({args.compare})": landscape}, run.path("landscape.png"), "guessed pitch", "distance")
    valleys = sum(landscape[i] < landscape[i - 1] and landscape[i] < landscape[i + 1] for i in range(1, len(landscape) - 1))
    found = abs(pitch.item() - TRUE_PITCH) < 0.2
    print(f"the loudnesses are known; compared by: {args.compare}   first guess for the pitch: {args.start:g}   true pitch: {TRUE_PITCH:g}")
    print(f"pitch after {args.iterations} iterations: {pitch.item():.1f}   ({'found' if found else 'NOT found'})")
    print(f"valleys in the distance for pitches between 60 and 160: {valleys}   (see landscape.png)")
    return run.finish({"pitch_found": round(pitch.item(), 2), "success": found, "valleys": valleys})


if __name__ == "__main__":
    main()
