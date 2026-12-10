"""A small synthesiser that can be differentiated (the idea of DDSP, Engel et al., 2020).

A note played by an instrument is, to a good approximation, a sum of sine waves at the pitch and
at 2, 3, 4, ... times the pitch (the harmonics). What makes a flute a flute and a string a string
is how loud each harmonic is and how that changes while the note sounds: the timbre.

The synthesiser below takes the pitch at every moment and the loudness of every harmonic at every
moment, and returns the sound. It is ordinary arithmetic on tensors.
"""
import math
import wave

import torch

RATE = 8000          # samples per second
FRAMES = 100         # control values per second


def harmonic_sound(pitch: torch.Tensor, loudness: torch.Tensor, phase: torch.Tensor | None = None) -> torch.Tensor:
    """pitch: (frames,) in Hz. loudness: (frames, harmonics). Returns the sound, one value per sample."""
    samples = len(pitch) * RATE // FRAMES
    stretch = lambda x: torch.nn.functional.interpolate(x.T[None], size=samples, mode="linear", align_corners=False)[0].T     # from frames to samples
    angle = 2 * math.pi * torch.cumsum(stretch(pitch[:, None])[:, 0], dim=0) / RATE                                           # the pitch, added up: where in its cycle the wave is
    harmonics = torch.arange(1, loudness.shape[1] + 1, device=pitch.device)
    waves = torch.sin(angle[:, None] * harmonics + (0 if phase is None else phase))
    return (stretch(loudness) * waves).sum(dim=1)


def melody(notes=(220, 262, 330, 262, 294, 349, 440, 330), seconds_per_note: float = 0.25, harmonics: int = 6, generator: torch.Generator | None = None):
    """A short tune played by a made-up plucked instrument. Returns (pitch, true loudness, phase offsets).

    Each note starts loud and dies away; its higher harmonics die away faster, as on a real string.
    """
    per_note = int(seconds_per_note * FRAMES)
    t = torch.arange(per_note) / FRAMES
    h = torch.arange(1, harmonics + 1)
    one_note = torch.exp(-t[:, None] * (3 + 4 * h[None, :])) / h[None, :] * (1 - torch.exp(-t[:, None] * 200))      # (frames in a note, harmonics)
    pitch = torch.tensor(notes, dtype=torch.float32).repeat_interleave(per_note)
    phase = 2 * math.pi * torch.rand(harmonics, generator=generator)             # a real instrument does not start its harmonics in step
    return pitch, one_note.repeat(len(notes), 1), phase


def spectrogram(sound: torch.Tensor, window: int) -> torch.Tensor:
    """How much energy the sound has at each frequency, in short overlapping windows: the magnitude of the short-time Fourier transform."""
    return torch.stft(sound, n_fft=window, hop_length=window // 4, window=torch.hann_window(window, device=sound.device), return_complex=True).abs()


def write_wav(path, sound: torch.Tensor) -> None:
    """Save as a 16-bit WAV file, which any player opens."""
    data = (sound.detach().cpu() / max(1e-6, sound.abs().max().item()) * 0.9 * 32767).to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(data)
