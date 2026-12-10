"""Handwritten digits (MNIST): 28 x 28 grey images of the digits 0 to 9.

Downloaded once (about 11 MB) into ``data/mnist/`` and read with nothing but the standard library.
"""
import gzip
import os
import struct
import urllib.request
from pathlib import Path

import torch

FOLDER = Path(__file__).resolve().parents[3] / "data" / "mnist"     # data/ at the top of the project, wherever a command is started from
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"), "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}
_cache: dict = {}


def _read(name: str) -> bytes:
    path = FOLDER / name
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} to {FOLDER}/ (once)")
        partial = path.with_name(f"{name}.{os.getpid()}.part")         # written aside and renamed: a run started meanwhile never reads half a file
        urllib.request.urlretrieve(MIRROR + name, partial)
        os.replace(partial, path)
    return gzip.decompress(path.read_bytes())


def load(split: str = "train"):
    """All images of a split as floats between 0 and 1, shape (n, 1, 28, 28), and their labels (n,)."""
    if split not in _cache:
        image_bytes, label_bytes = (_read(name) for name in FILES[split])
        n, rows, columns = struct.unpack(">III", image_bytes[4:16])
        images = torch.frombuffer(bytearray(image_bytes[16:]), dtype=torch.uint8).reshape(n, 1, rows, columns).float() / 255
        labels = torch.frombuffer(bytearray(label_bytes[8:]), dtype=torch.uint8).long()
        _cache[split] = (images, labels)
    return _cache[split]


def subset(n: int, seed: int = 0, split: str = "train"):
    """``n`` images chosen at random with ``seed`` (the same seed always gives the same images), and their labels."""
    images, labels = load(split)
    chosen = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))[:n]
    return images[chosen], labels[chosen]


def shuffle_pixels(images: torch.Tensor, seed: int = 123) -> torch.Tensor:
    """Apply one fixed random permutation to the pixels of every image."""
    order = torch.randperm(images[0].numel(), generator=torch.Generator().manual_seed(seed))
    return images.flatten(1)[:, order].reshape(images.shape)


def shift(images: torch.Tensor, max_shift: int, generator: torch.Generator | None = None, wrap: bool = False) -> torch.Tensor:
    """Move every image by a random number of pixels (up to ``max_shift``) in each direction.

    Pixels pushed over an edge are lost and replaced by black, unless ``wrap`` is true, in which
    case they come back in on the opposite side.
    """
    out = torch.zeros_like(images)
    size = images.shape[-1]
    for i in range(len(images)):
        dx, dy = torch.randint(-max_shift, max_shift + 1, (2,), generator=generator).tolist()
        if wrap:
            out[i] = torch.roll(images[i], (dy, dx), dims=(1, 2))
        else:
            out[i, :, max(dy, 0):size + min(dy, 0), max(dx, 0):size + min(dx, 0)] = images[i, :, max(-dy, 0):size + min(-dy, 0), max(-dx, 0):size + min(-dx, 0)]
    return out


def rotate(images: torch.Tensor, degrees) -> torch.Tensor:
    """Turn each image about its centre. ``degrees`` is one number, or one angle per image."""
    import math
    angle = torch.as_tensor(degrees, dtype=torch.float32).expand(len(images)) * math.pi / 180
    cos, sin = torch.cos(angle), torch.sin(angle)
    zero = torch.zeros_like(cos)
    matrix = torch.stack([torch.stack([cos, -sin, zero], dim=1), torch.stack([sin, cos, zero], dim=1)], dim=1)       # one 2 x 3 rotation per image
    where = torch.nn.functional.affine_grid(matrix.to(images.device), list(images.shape), align_corners=False)
    return torch.nn.functional.grid_sample(images, where, mode="bilinear", padding_mode="zeros", align_corners=False)
