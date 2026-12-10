"""Differentiate the program, module M1: learn an instrument from a recording, and listen to it.

A two-second tune was "recorded" (see dllabs/inverse/synth.py). You have a synthesiser that adds
up sine waves at the pitch and its multiples, and you know which note is played when. What you do
not know is the timbre: how loud each of the 6 harmonics is at each moment, 1,200 numbers in all.
Gradient descent finds them by making the synthesiser's output match the recording.

    python -m dllabs.labs.differentiable.melody --compare wave
    python -m dllabs.labs.differentiable.melody --compare spectrum
    python -m dllabs.labs.differentiable.melody --compare spectrum --harmonics 1
    python -m dllabs.labs.differentiable.melody --compare spectrum --out-of-tune 2
    python -m dllabs.labs.differentiable.melody --compare wave --out-of-tune 2

--compare wave      subtract the two sounds, sample by sample
--compare spectrum  compare how much energy each has at each frequency, in short windows
--harmonics H       the synthesiser has only H sine waves per note
--out-of-tune P     the pitch you were told is P per cent too high

Three sound files are written: target.wav, start.wav and result.wav. Listen to them.

Before you run it: the recorded instrument does not start its harmonics in step with yours (their
phases differ). You cannot hear that. Which of the two comparisons can?
"""
import torch

from dllabs.common.cli import base_parser, start
from dllabs.inverse import synth
from dllabs.viz import images


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--compare", default="spectrum", choices=("wave", "spectrum"))
    p.add_argument("--harmonics", type=int, default=6)
    p.add_argument("--out-of-tune", type=float, default=0.0)
    p.add_argument("--iterations", type=int, default=400)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "melody")
    pitch, true_loudness, phase = synth.melody(generator=torch.Generator().manual_seed(args.seed))
    target = synth.harmonic_sound(pitch, true_loudness, phase)
    told = pitch * (1 + args.out_of_tune / 100)
    raw = torch.full((len(pitch), args.harmonics), -3.0, requires_grad=True)
    loudness = lambda: torch.nn.functional.softplus(raw)                        # a loudness cannot be negative
    if args.compare == "wave":
        distance = lambda a, b: ((a - b) ** 2).mean()
    else:
        distance = lambda a, b: sum(((synth.spectrogram(a, w) - synth.spectrogram(b, w)) ** 2).mean() for w in (128, 512))
    first = synth.harmonic_sound(told, loudness()).detach()
    opt = torch.optim.Adam([raw], lr=0.05)
    for step in range(1, args.iterations + 1):
        loss = distance(synth.harmonic_sound(told, loudness()), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            run.log(step=step, loss=round(loss.item(), 6))
    with torch.no_grad():
        found = torch.zeros_like(true_loudness)
        found[:, : args.harmonics] = loudness()[:, : true_loudness.shape[1]]
        result = synth.harmonic_sound(told, loudness())
        timbre_error = ((found - true_loudness).abs().sum() / true_loudness.abs().sum()).item()
        heard = sum(((synth.spectrogram(result, w) - synth.spectrogram(target, w)) ** 2).mean() for w in (128, 512)).item()
        silence = sum((synth.spectrogram(target, w) ** 2).mean() for w in (128, 512)).item()
    for name, sound in (("target", target), ("start", first), ("result", result)):
        synth.write_wav(run.path(f"{name}.wav"), sound)
    show = lambda sound: (synth.spectrogram(sound, 512)[:160].flip(0) / 40).clamp(0, 1) ** 0.5
    images.panels({"recording (frequency against time)": show(target), "synthesiser after fitting": show(result),
                   "true loudness of the harmonics": true_loudness.T.repeat_interleave(12, dim=0), "loudness found": found.T.repeat_interleave(12, dim=0)}, run.path("sound.png"), columns=2)
    print(f"compared by: {args.compare}   harmonics in the synthesiser: {args.harmonics}   pitch told: {'right' if not args.out_of_tune else f'{args.out_of_tune:g}% too high'}")
    print(f"error in the loudness of the harmonics (0 = the true timbre, 1 = as wrong as silence): {timbre_error:.2f}")
    print(f"difference you can hear (spectra; silence scores 1.00):                               {heard / silence:.3f}")
    print("listen: target.wav, start.wav, result.wav")
    return run.finish({"timbre_error": round(timbre_error, 4), "audible_difference": round(heard / silence, 5)})


if __name__ == "__main__":
    main()
