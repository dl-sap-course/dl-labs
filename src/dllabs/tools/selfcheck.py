"""Check that this computer is ready for the labs, and how fast it is.

    python -m dllabs.tools.selfcheck

Run it once before the first lab. It prints the versions in use, the device the experiments
will choose, and how long a small standard training job takes compared with the computer
the labs were timed on.
"""
import platform
import sys
import time

import torch

from dllabs.common.cli import DEFAULT_THREADS
from dllabs.common.device import pick_device, seed_everything
from dllabs.models.mlp import MLP

REFERENCE_SECONDS = 3.5      # this job on two threads of the laptop the lab timings were measured on


def standard_job(device: torch.device, steps: int = 1500) -> float:
    """Train a small network on random data and return the seconds it took."""
    seed_everything(0)
    model = MLP(16, 16, width=128, depth=3).to(device)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    x, y = torch.randn(4096, 16, device=device), torch.randn(4096, 16, device=device)
    start = time.perf_counter()
    for _ in range(steps):
        i = torch.randint(0, len(x), (256,), device=device)
        loss = ((model(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start


def main() -> dict:
    torch.set_num_threads(DEFAULT_THREADS)
    device = pick_device("auto")
    print(f"Python   {platform.python_version()}  ({sys.platform})")
    print(f"PyTorch  {torch.__version__}")
    print(f"device   {device}" + (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"threads  {torch.get_num_threads()}")
    if sys.version_info < (3, 10):
        print("PROBLEM: Python 3.10 or newer is needed.")
    cpu = standard_job(torch.device("cpu"))
    ratio = cpu / REFERENCE_SECONDS
    print(f"\nstandard job on the CPU: {cpu:.1f} s  ({ratio:.1f} times the reference computer)")
    if ratio <= 2:
        verdict = "fine: experiments will take about as long as the handouts say"
    elif ratio <= 5:
        verdict = "usable: expect experiments to take a few times longer than the handouts say"
    else:
        verdict = "slow: use Colab for anything the handout marks as longer than a few seconds"
    print(verdict)
    result = {"cpu_seconds": round(cpu, 2), "ratio": round(ratio, 2), "device": str(device)}
    if device.type != "cpu":
        result["accelerator_seconds"] = round(standard_job(device), 2)
        print(f"standard job on {device}: {result['accelerator_seconds']:.1f} s")
    return result


if __name__ == "__main__":
    main()
