"""Saving and loading trained models.

A checkpoint is one file holding the weights and the settings needed to rebuild the model.
Small checkpoints (a few megabytes at most) are shipped in the ``checkpoints/`` folder of the
repository so that a lab can start from a trained model without training in class.
"""
from pathlib import Path

import torch

SHIPPED = Path(__file__).resolve().parents[3] / "checkpoints"


def save(model: torch.nn.Module, path: str | Path, config: dict) -> Path:
    """Write the weights (moved to the CPU) and the settings that describe the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": config, "state": state}, path)
    return path


def load(path: str | Path, build, device: torch.device | str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Rebuild a model with ``build(config)`` and load its weights.

    ``path`` may be a file, or the bare name of a checkpoint shipped with the repository.
    Only tensors and plain settings are read from the file, never code.
    """
    path = Path(path)
    if not path.exists() and (SHIPPED / path.name).exists():
        path = SHIPPED / path.name
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = build(blob["config"])
    model.load_state_dict(blob["state"])
    return model.to(device).eval(), blob["config"]
