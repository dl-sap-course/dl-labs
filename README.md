# Deep learning labs

Lab experiments for the Deep Learning course (ACSAI, Sapienza University of Rome). This is an ordinary Python project, not a collection of notebooks: each experiment is one command that trains or loads a small model, writes its numbers and pictures to a folder, and stops. A page in your browser guides you through each lab.

The labs are released one session at a time. **Released so far:**

- **Session 1, Fri 11 Dec: What training does.** *The optimiser chooses the solution*; *Gradients beyond training*; *Differentiate the program*.
- **Session 2, Mon 14 Dec: Building models and what they assume.** *Build it, and prove it works*; *Inductive bias*; *Inductive bias with a single example*; *Structure beyond grids*.

## Set it up, once

You need Python 3.10 or newer and git; take 3.11 or 3.12 if you can, since the exam project's kit needs 3.11 or newer. A GPU is not needed: the experiments are sized for a laptop CPU.

```bash
git clone https://github.com/dl-sap-course/dl-labs dl-labs
cd dl-labs
python -m venv .venv && source .venv/bin/activate      # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip                     # an old pip cannot install the CPU build of PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux without an NVIDIA GPU only: see below
pip install -e .
python -m dllabs.tools.selfcheck                         # is this computer ready, and how fast is it?
```

**On Linux without an NVIDIA GPU**, run the `pip install torch` line before `pip install -e .`: it installs the CPU build of PyTorch. Without it `pip` downloads several gigabytes of GPU libraries you cannot use. On Windows, macOS or a computer with an NVIDIA GPU, leave that line out.

## Start a lab

From the top of the project, with the environment active:

```bash
dllabs
```

opens the list of the labs in your browser (if the command is not found, `python -m dllabs.tools.guide`). Click a lab: it opens as a sequence of pages, with a cell that runs each experiment and a place for your predictions and answers. Every experiment also runs from a terminal, and explains its options with `--help`. Before your first lab, the *Settings* page lets you choose whether an AI assistant may answer questions on the pages.

## Follow the class

When the instructor leads a lab live, the address of the class page is on the projector. On a phone, open it and answer there. On a laptop with the labs, your own guide can follow the class: it opens the lab the instructor is on, turns its pages with theirs, and shows the class's questions in a panel, while you can still run experiments and write code:

```bash
dllabs --follow <the address on the projector>
```

If you leave the class's page to look at something else, *Back to the class* brings you back.

## Get the next session's labs

Before each session, from the top of the project:

```bash
git pull --autostash
```

This brings the new labs and any corrections to the earlier ones. **Your work is never touched:** your runs, predictions and answers are in `runs/`, and the code you write in the labs is in `my_lab/`, and git ignores both folders. If you changed one of the course's own files (some labs ask you to fix one), `--autostash` puts your change back after the update; if git reports a conflict in that file, keep the version you want and run `git stash drop`.

## Run it on a Colab GPU

Open `colab/launcher.ipynb` in Colab and run its cells: it clones this repository, installs it and runs an experiment. Use it for the few runs a handout marks as slow, or if `selfcheck` says your computer is slow.

## Where things are

| Folder | What it holds |
|---|---|
| `handouts/` | each lab's text (the guided page shows it), its theory note in `theory/`, a printable prediction sheet in `predictions/` |
| `src/dllabs/labs/<lab>/` | the experiments of each lab: short files, meant to be read |
| `src/dllabs/` | what the experiments use: models, data, training loops |
| `runs/` | your results, one folder per run: `config.json`, `metrics.json`, `log.csv`, pictures |
| `my_lab/` | the code you write in the labs |
| `checkpoints/` | small trained models that some labs start from |

`AGENTS.md` holds the rules for AI assistants working in this project: your prediction comes first, and answers are not read out to you.
