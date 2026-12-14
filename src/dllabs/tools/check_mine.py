"""Run a check that YOU wrote, and keep its verdicts like the checker's. Used where a lab asks you to write a test.

    python -m dllabs.tools.check_mine my_lab/my_check.py my_lab/digits.py
    python -m dllabs.tools.check_mine my_lab/symmetry.py

Your file is run as a script, from the top of the project, with the file names that follow it in
sys.argv (so `sys.argv[1]` is my_lab/digits.py above). Every line it prints that starts with "pass"
or "FAIL" is a verdict, for example

    print(f"pass  loss after memorising: {value:.3f} (limit 0.1)")
    print("FAIL  built-in model: change 2e-07, limit 0")

A word or name before a colon names the check ("loss after memorising"); without one the checks are
numbered. Everything else your file prints is shown as it is. Like an experiment, each run keeps its
verdicts in runs/check_mine/<date and time>/, where the guided page finds them.

To load a training script given on the command line, the same way the checker does:

    from dllabs.tools.check_training import load
    lab = load(sys.argv[1])          # lab.make_model, lab.loss, lab.train
"""
import contextlib
import io
import re
import runpy
import sys
import traceback
from pathlib import Path

from dllabs.common.cli import base_parser, start

VERDICT = re.compile(r"^\s*(pass|FAIL)\b[\s:]*(.*)$")


class Tee(io.TextIOBase):
    """Write to the terminal and keep a copy."""
    def __init__(self, stream):
        self.stream, self.kept = stream, []

    def write(self, text):
        self.stream.write(text)
        self.kept.append(text)
        return len(text)

    def flush(self):
        self.stream.flush()


def verdicts(printed: str) -> dict:
    """The lines that start with pass or FAIL, as {check name: "pass: what was observed"}."""
    found = {}
    for line in printed.splitlines():
        match = VERDICT.match(line)
        if not match:
            continue
        word, rest = match.groups()
        name, _, observed = rest.partition(":") if ":" in rest[:60] else (f"check {len(found) + 1}", "", rest)
        name, observed = name.strip() or f"check {len(found) + 1}", observed.strip() or rest.strip()
        while name in found:
            name += " (again)"
        found[name] = f"{word}: {observed}"
    return found


def parse_args(argv=None):
    p = base_parser(__doc__)
    p.add_argument("file", help="your check, a Python file")
    p.add_argument("targets", nargs="*", help="files your check is run on: they reach it as sys.argv[1:]")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    _, run = start(args, "check_mine")
    tee, crashed = Tee(sys.stdout), None
    saved_argv = sys.argv
    sys.argv = [args.file] + list(args.targets)
    sys.path.insert(0, str(Path(args.file).resolve().parent))     # as a script would: files next to it can be imported
    try:
        with contextlib.redirect_stdout(tee):
            runpy.run_path(args.file, run_name="__main__")
    except SystemExit as stop:
        crashed = None if stop.code in (None, 0) else f"it stopped with exit code {stop.code}"
    except Exception as error:                               # a crash is a verdict too, with its message
        traceback.print_exc()
        crashed = f"it crashed: {type(error).__name__}: {error}"
    finally:
        sys.argv = saved_argv
    found = verdicts("".join(tee.kept))
    if crashed and crashed.startswith("it stopped") and found:      # a check that exits with 1 after printing its FAIL lines has said what it had to say
        crashed = None
    if crashed:
        found["your check ran to the end"] = f"FAIL: {crashed}"
    if not found:
        print('\nno verdicts: print lines that start with "pass" or "FAIL", for example  print("pass  loss: 0.02 (limit 0.1)")')
    passed = sum(v.startswith("pass") for v in found.values())
    print(f"\n{passed} of {len(found)} of your checks passed")
    run.finish({"checks passed": passed, **found})
    return found


if __name__ == "__main__":
    main()                 # a FAIL is a verdict, not an error: the run itself succeeded, and the page shows it as a result
