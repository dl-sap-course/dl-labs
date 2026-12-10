"""Choosing a device and fixing random seeds."""
import random

import numpy as np
import torch


def pick_device(requested: str = "auto") -> torch.device:
    """Return the device to run on.

    "auto" uses a GPU when one is available and the CPU otherwise, so the same command
    works on a laptop and on Colab. Pass "cpu" or "cuda" to force a choice.
    """
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Make a run repeatable. Two runs with the same seed on the same machine give the same numbers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
