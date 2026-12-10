"""Command-line options that every experiment shares.

An experiment builds its parser with ``base_parser`` and adds its own options, then calls
``start`` to get the device and the results folder. This keeps ``--seed``, ``--device``,
``--name``, ``--out`` and ``--threads`` identical everywhere.
"""
import argparse

import torch

from dllabs.common.device import pick_device, seed_everything
from dllabs.common.runs import Run

# Measured on a 14-core laptop: the default flow-matching run takes 6 s with 1 thread, 7 s with 2,
# 15 s with 8 and 24 s when PyTorch picks the number itself. Small models lose more to thread
# coordination than they gain, so every experiment starts with two threads unless told otherwise.
DEFAULT_THREADS = 2


def base_parser(doc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    shared = p.add_argument_group("options shared by all experiments")
    shared.add_argument("--seed", type=int, default=0, help="random seed; the same seed gives the same numbers on the same machine")
    shared.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    shared.add_argument("--name", default=None, help="name of the results folder (default: date and time)")
    shared.add_argument("--out", default="runs", help="where results folders are created")
    shared.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                        help="CPU threads to use (default: 2; the models here are small, and more threads make them slower)")
    return p


def start(args: argparse.Namespace, experiment: str) -> tuple[torch.device, Run]:
    """Fix the seed, choose the device and open the results folder."""
    torch.set_num_threads(max(1, args.threads))
    seed_everything(args.seed)
    device = pick_device(args.device)
    config = {**vars(args), "device_used": str(device), "torch": torch.__version__}
    return device, Run(experiment, args.name, root=args.out, config=config)
