"""Module M1 of "Inductive bias": outside the data.

A network is fitted to sin(3x) for x between -3 and 3, then asked about x between 3 and 9.

    python -m dllabs.labs.inductive_bias.extrapolate --activation relu
    python -m dllabs.labs.inductive_bias.extrapolate --activation tanh
    python -m dllabs.labs.inductive_bias.extrapolate --activation sine
    python -m dllabs.labs.inductive_bias.extrapolate --activation snake
    python -m dllabs.labs.inductive_bias.extrapolate --activation fan

snake is x + sin(x)^2, an activation proposed to make networks continue periodic patterns
(Ziyin et al., 2020). The paper's snake has a frequency a, x + sin(a x)^2 / a, and recommends a
between 5 and 50 for periodic targets; this file tests a = 1 only. fan is a Fourier analysis network (Dong et al., 2024): in every layer a
quarter of the units are cos(w x) and a quarter sin(w x), with learned frequencies w.

Before you run it: draw what each network will do to the right of x = 3.
"""
import torch
from torch import nn

from dllabs.common.cli import base_parser, start
from dllabs.common.training import run_steps
from dllabs.models.kan import FANLayer
from dllabs.viz import sequences


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class Snake(nn.Module):
    def forward(self, x):
        return x + torch.sin(x) ** 2


ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sine": Sine, "snake": Snake}


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--activation", default="relu", choices=tuple(ACTIVATIONS) + ("fan",))
    p.add_argument("--train-steps", type=int, default=4000)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "extrapolate")
    function = lambda x: torch.sin(3 * x)
    inside = torch.linspace(-3, 3, 400, device=device).unsqueeze(1)
    outside = torch.cat([torch.linspace(-9, -3, 300), torch.linspace(3, 9, 300)]).to(device).unsqueeze(1)
    if args.activation == "fan":
        model = nn.Sequential(FANLayer(1, 64), FANLayer(64, 64), nn.Linear(64, 1)).to(device)
    else:
        act = ACTIVATIONS[args.activation]
        model = nn.Sequential(nn.Linear(1, 64), act(), nn.Linear(64, 64), act(), nn.Linear(64, 1)).to(device)
    run_steps(model.parameters(), lambda s: ((model(inside) - function(inside)) ** 2).mean(), args.train_steps, lr=2e-3, on_log=lambda s, l: run.log(step=s, loss=round(l, 6)))
    with torch.no_grad():
        error_inside = ((model(inside) - function(inside)) ** 2).mean().item()
        error_outside = ((model(outside) - function(outside)) ** 2).mean().item()
        everywhere = torch.linspace(-9, 9, 900, device=device).unsqueeze(1)
        sequences.lines(everywhere.flatten().tolist(), {"sin(3x)": function(everywhere).flatten().tolist(), "network": model(everywhere).flatten().clamp(-4, 4).tolist()},
                        run.path("fit.png"), "x (trained between -3 and 3)", "value", f"activation: {args.activation}")
    print(f"activation: {args.activation}   device: {device}")
    print(f"error inside the training interval:   {error_inside:.4f}")
    print(f"error outside it:                     {error_outside:.2f}   (always predicting 0 scores {(function(outside) ** 2).mean().item():.2f})")
    return run.finish({"error_inside": round(error_inside, 5), "error_outside": round(error_outside, 3), "error_of_predicting_zero": round((function(outside) ** 2).mean().item(), 3)})


if __name__ == "__main__":
    main()
