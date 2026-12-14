"""Module M4 of "Inductive bias with a single example": a picture that grows from one cell (a neural cellular automaton).

A grid of cells, one small rule shared by all of them, and one live cell in the middle. The rule
was trained so that the grid shows a digit after about 40 ticks. See dllabs/automata/neural_ca.py.
Two trained rules are shipped:

  --rule grown       trained only to show the digit 32 to 48 ticks after starting from one cell
  --rule persistent  trained also from grids that had already grown, and from damaged ones

    python -m dllabs.labs.parameterisation.grow --rule grown
    python -m dllabs.labs.parameterisation.grow --rule grown --keep-going
    python -m dllabs.labs.parameterisation.grow --rule grown --damage
    python -m dllabs.labs.parameterisation.grow --rule persistent --keep-going --damage

--keep-going   let the rule run for 200 ticks instead of 40
--damage       after the picture has grown, erase its lower half and let the rule run 80 more ticks
--train        train the rule again instead of loading it (slow: 3 minutes for grown, 9 for persistent)

Before you run it: the rule has about 7,700 parameters and each cell sees only its 3 x 3
neighbourhood. Where is the picture stored? What will the first rule do after tick 48, about
which it was never asked?
"""
import torch

from dllabs.automata.neural_ca import CellularAutomaton
from dllabs.common import checkpoints
from dllabs.common.cli import base_parser, start
from dllabs.common.training import count_parameters
from dllabs.data import digits
from dllabs.viz import images

SIZE = 20
FILES = {"grown": "grow_grown.pt", "persistent": "grow_persistent.pt"}


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--rule", default="grown", choices=tuple(FILES))
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--damage", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-steps", type=int, default=None, help="default: 1200 for grown, 3000 for persistent")
    p.add_argument("--save", default=None, help="with --train: write the trained rule to this file")
    p.add_argument("--digit", type=int, default=3, help="with --train: which example image to grow")
    return p.parse_args(argv)


def erase_lower_half(state: torch.Tensor) -> torch.Tensor:
    state = state.clone()
    state[:, :, SIZE // 2:] = 0
    return state


def target_picture(digit: int) -> torch.Tensor:
    image, _ = digits.subset(20, seed=0)
    return torch.nn.functional.interpolate(image[digit:digit + 1], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]


def train(rule, target, persistent: bool, steps: int, g: torch.Generator, device, on_log=None) -> None:
    opt = torch.optim.Adam(rule.parameters(), lr=1e-3 if persistent else 2e-3)
    error = lambda state: ((state[:, 0] - target) ** 2).mean(dim=(1, 2))
    pool = rule.seed(64, SIZE, device)                                     # grids at various stages of life, kept between steps
    for step in range(1, steps + 1):
        if persistent:
            chosen = torch.randperm(64, generator=g)[:8]
            state = pool[chosen].clone()
            worst = int(error(state).argmax())
            state[worst] = rule.seed(1, SIZE, device)[0]                   # the worst grid starts again from a single cell
            if step > steps // 4:
                others = [i for i in range(8) if i != worst][:2]
                state[others] = erase_lower_half(state[others])            # two of the others are damaged
        else:
            state = rule.seed(8, SIZE, device)
        state = rule.grow(state, int(torch.randint(32, 49, (1,), generator=g)), g)
        loss = error(state).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rule.parameters(), 1.0)
        opt.step()
        if persistent:
            pool[chosen] = state.detach()
        if on_log and step % 100 == 0:
            on_log(step, loss.item())


def main(argv=None) -> dict:
    args = parse_args(argv)
    device, run = start(args, "grow")
    g = torch.Generator().manual_seed(args.seed)
    if args.train:
        torch.manual_seed(args.seed)
        rule, digit = CellularAutomaton().to(device), args.digit
        steps = args.train_steps or (3000 if args.rule == "persistent" else 1200)
        train(rule, target_picture(digit).to(device), args.rule == "persistent", steps, g, device, lambda s, l: run.log(step=s, loss=round(l, 5)))
        if args.save:
            checkpoints.save(rule, args.save, {"digit": digit, "rule": args.rule, "train_steps": steps})
    else:
        rule, config = checkpoints.load(FILES[args.rule], lambda config: CellularAutomaton(), device)
        digit = config["digit"]
    target = target_picture(digit).to(device)
    error = lambda state: ((state[:, 0] - target) ** 2).mean().item()

    with torch.no_grad():
        early = rule.grow(rule.seed(1, SIZE, device), 10, g)
        grown = rule.grow(early, 30, g)
        later = rule.grow(grown, 160, g)
        damaged = erase_lower_half(grown)
        healed = rule.grow(damaged, 80, g)
    blank = (target ** 2).mean().item()
    pictures = {"target": target, "after 10 ticks": early[0, 0], "after 40 ticks": grown[0, 0]}
    results = {"error_after_40_ticks": error(grown), "error_of_a_blank_grid": blank}
    print(f"rule: {args.rule}, {count_parameters(rule):,} parameters shared by all {SIZE * SIZE} cells   device: {device}")
    print(f"error after 40 ticks from one cell:       {error(grown):.4f}   (a blank grid scores {blank:.4f})")
    if args.keep_going:
        pictures["after 200 ticks"] = later[0, 0]
        results["error_after_200_ticks"] = error(later)
        print(f"error after 200 ticks:                    {error(later):.4f}")
    if args.damage:
        pictures["at 40 ticks, lower half erased"], pictures["80 ticks after erasing"] = damaged[0, 0], healed[0, 0]
        results["error_after_damage"], results["error_after_healing"] = error(damaged), error(healed)
        print(f"error just after erasing the lower half:  {error(damaged):.4f}")
        print(f"error 80 ticks later:                     {error(healed):.4f}")
    images.panels({k: v.clamp(0, 1) for k, v in pictures.items()}, run.path("growth.png"))
    return run.finish({k: round(v, 5) for k, v in results.items()})


if __name__ == "__main__":
    main()
