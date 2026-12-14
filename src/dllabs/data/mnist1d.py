"""MNIST-1D: ten digit-like signals of 40 numbers each, made on the spot.

Greydanus and Kobak, "Scaling down deep learning with MNIST-1D" (2020, arXiv 2011.14439). Each class
starts from one hand-drawn template of 12 points. A sample is that template padded with zeros,
stretched, scaled, moved round in a circle by a random amount, filled with smooth noise where the
template is not, sheared and finally resampled to 40 numbers.

Written for this course with numpy from the paper and the description of the original generator
(github.com/greydanus/mnist1d, Apache-2.0), with the paper's default settings. It needs no download
and no extra package; the samples are not the same numbers as the original data set's.

``shift`` is our dial: the move is a random number of places from 0 to ``shift - 1`` (out of 72),
and ``shift=0`` turns it off. The original uses 48. Every other random draw is the same whatever
the shift, so two data sets with the same seed differ only in where each template lands.
"""
import numpy as np
import torch

# one row per class: 12 points of a hand-drawn shape (from the paper's generator)
TEMPLATES = np.array([
    [5, 6, 6.5, 6.75, 7, 7, 7, 7, 6.75, 6.5, 6, 5],
    [5, 3, 3, 3.4, 3.8, 4.2, 4.6, 5, 5.4, 5.8, 5, 5],
    [5, 6, 6.5, 6.5, 6, 5.25, 4.75, 4, 3.5, 3.5, 4, 5],
    [5, 6, 6.5, 6.5, 6, 5, 5, 6, 6.5, 6.5, 6, 5],
    [5, 4.4, 3.8, 3.2, 2.6, 2.6, 5, 5, 5, 5, 5, 5],
    [5, 3, 3, 3, 3, 5, 6, 6.5, 6.5, 6, 4.5, 5],
    [5, 4, 3.5, 3.25, 3, 3, 3, 3, 3.25, 3.5, 4, 5],
    [5, 7, 7, 6.6, 6.2, 5.8, 5.4, 5, 4.6, 4.2, 5, 5],
    [5, 4, 3.5, 3.5, 4, 5, 5, 4, 3.5, 3.5, 4, 5],
    [5, 4, 3.5, 3.5, 4, 5, 5, 5, 5, 4.7, 4.3, 5],
])
LENGTH = 40                     # numbers per sample
WORK_LENGTH = 72                # the template is drawn, padded and moved on 72 places, then resampled to 40
DEFAULT_SHIFT = 48


def templates() -> np.ndarray:
    """The ten shapes, each scaled to unit spread and starting and ending at 0."""
    t = TEMPLATES - TEMPLATES.mean(axis=1, keepdims=True)
    t = t / t.std(axis=1, keepdims=True)
    return (t - t[:, :1]) / 6.0


def resample(signal: np.ndarray, n: int) -> np.ndarray:
    """Linear interpolation of ``signal`` at ``n`` evenly spaced points."""
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(signal)), signal)


def smooth(noise: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """A Gaussian blur of width ``sigma``, with the ends mirrored so the edges are not darker."""
    reach = int(4 * sigma + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    padded = np.concatenate([noise[:reach][::-1], noise, noise[-reach:][::-1]])
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def sample(label: int, shift: int, rng: np.random.RandomState) -> np.ndarray:
    """One signal of class ``label``."""
    padding = 36 + int(rng.rand() * 25)                                          # 36 to 60 zeros after the shape
    x = resample(np.concatenate([templates()[label] + 1e-8, np.zeros(padding)]), WORK_LENGTH)   # the more padding, the narrower the shape
    x = x * (1 + 0.4 * (rng.rand() - 0.5))                                        # height: 80% to 120%
    places = int(rng.rand() * shift)                                              # the dial: 0 to shift - 1 places
    x = np.roll(x, places)                                                        # moved round in a circle
    background = x == 0
    x = np.where(background, smooth(0.25 * rng.randn(WORK_LENGTH)), x)            # smooth noise where the shape is not
    x = x + 0.02 * rng.randn(WORK_LENGTH)                                         # a little noise everywhere
    x = x - 0.75 * (rng.rand() - 0.5) * np.linspace(-0.5, 0.5, WORK_LENGTH)       # a random tilt
    return resample(x, LENGTH)


def make(shift: int = DEFAULT_SHIFT, n: int = 5000, seed: int = 42, train_share: float = 0.8):
    """``n`` signals, as many of each class, shuffled and split. Returns train x (n_train, 40), train y, test x, test y.

    The signals are standardised with the mean and spread of the whole set, as in the original.
    """
    rng = np.random.RandomState(seed)
    signals, labels = [], []
    for label in range(10):
        for _ in range(n // 10):
            signals.append(sample(label, shift, rng))
            labels.append(label)
    order = rng.permutation(len(labels))
    x, y = np.stack(signals)[order], np.array(labels)[order]
    x = (x - x.mean()) / x.std()
    cut = int(len(y) * train_share)
    as_tensor = lambda a, dtype: torch.tensor(a, dtype=dtype)
    return as_tensor(x[:cut], torch.float32), as_tensor(y[:cut], torch.long), as_tensor(x[cut:], torch.float32), as_tensor(y[cut:], torch.long)
