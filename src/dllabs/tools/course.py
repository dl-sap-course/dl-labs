"""The labs as a course: the four sessions and the labs in each, the optional modules of each lab, and what a student has done so far.

The order is decided here and nowhere else. The hands-on sessions of December 2026 are four (``SESSIONS``). Each
has a first lab that every pair does, and follow-on labs, in a fixed order, for the pairs that finish early; all
twelve labs have a place, each exactly once. Labs are written to stand on their own and are named by their titles,
never by a letter or a number, so that they can be moved freely: change ``SESSIONS`` and nothing else needs to change.

Derived from it, for the code that needs a flat list:

- ``LABS``: all twelve labs, in session order (first lab, then its follow-ons, session after session). The list of
  all labs, the editor tasks and the prediction sheets follow it.
- ``CORE``: the first labs of the sessions, in session order, which every pair does in class.
- ``EXTRA``: the follow-on labs, in session order. A follow-on is done by a pair ahead of the class, so the guided
  page shows it the reference value of a class-sweep row the pair has predicted but not run (``is_follow_on``).

``CORE + EXTRA`` holds every lab once, but not in the order of ``LABS``; use ``LABS`` where the order matters.

The students' copy of the project is released one session at a time (``release/release.py``): a lab whose handout
is not in ``handouts/`` is not released yet. It keeps its place in ``SESSIONS``, and the list of all labs shows it
by its title (``TITLE``) as still to come; ``released`` tells the two apart.

Which labs a student has opened is kept on their own computer, in ``runs/_guide/progress.json``: when each lab was
first and last opened, and the part they were on. How far they are is not stored here: the guide reads it from their
runs, predictions and answers (``guide.parts_of``). Nothing is sent anywhere.
"""
import json
import re
import time
from pathlib import Path

SESSIONS = [          # the last is a remote session or home material
    {"date": "Fri 11 Dec", "theme": "What training does", "first": "optimiser", "follow_ons": ["gradients", "differentiable"]},
    {"date": "Mon 14 Dec", "theme": "Building models and what they assume", "first": "build", "follow_ons": ["inductive_bias", "parameterisation", "structure"]},
    {"date": "Mon 21 Dec", "theme": "Sequences", "first": "sequences", "follow_ons": ["unmasking"]},
    {"date": "Remote, or at home", "theme": "Generating and representing", "first": "transport", "follow_ons": ["score", "without_labels"]},
]
LABS = [lab for session in SESSIONS for lab in [session["first"], *session["follow_ons"]]]
CORE = [session["first"] for session in SESSIONS]
EXTRA = [lab for session in SESSIONS for lab in session["follow_ons"]]
TITLE = {
    "optimiser": "The optimiser chooses the solution",
    "gradients": "Gradients beyond training",
    "differentiable": "Differentiate the program",
    "build": "Build it, and prove it works",
    "inductive_bias": "Inductive bias",
    "parameterisation": "Inductive bias with a single example",
    "structure": "Structure beyond grids",
    "sequences": "Sequence backbones after attention",
    "unmasking": "Generating text by unmasking",
    "transport": "Generation as transport",
    "score": "From a score to a diffusion model",
    "without_labels": "Learning without labels",
}
HANDOUTS = Path(__file__).resolve().parents[3] / "handouts"
QUESTION = {
    "transport": "How do you turn noise into data by following a velocity field, and what did the network learn?",
    "sequences": "What does attention cost, and what does a state-space model give up for being cheap?",
    "unmasking": "Can you generate a sequence by unmasking in any order?",
    "without_labels": "What is training without labels worth, and which features does each objective keep?",
    "score": "How do you get from the gradient of a log-density to a diffusion model?",
    "inductive_bias": "What does an architecture assume about the data?",
    "parameterisation": "Which functions does a network fit easily, before it sees any data?",
    "gradients": "What else can you differentiate, and with respect to what?",
    "optimiser": "When many solutions fit, what decides which one you get?",
    "build": "You can get training code written for you. How do you know it is right?",
    "differentiable": "What must be true of a simulator or a renderer for gradient descent through it to work?",
    "structure": "How do you compute on a graph, and should a symmetry be built in or learned?",
}


def session_of(stem: str) -> dict | None:
    """The session a lab belongs to, with its labs in order (``labs``: the first lab, then the follow-ons)."""
    for number, session in enumerate(SESSIONS):
        labs = [session["first"], *session["follow_ons"]]
        if stem in labs:
            return {**session, "number": number + 1, "labs": labs, "place": labs.index(stem)}
    return None


def released(stem: str) -> bool:
    """Is the lab in this copy of the project? The students' copy gets the labs one session at a time."""
    return (HANDOUTS / f"{stem}.md").exists()


def is_follow_on(stem: str) -> bool:
    """A lab that is not the first of its session: a pair doing it is ahead of the class."""
    found = session_of(stem)
    return found is not None and found["place"] > 0


def next_in_session(stem: str) -> str | None:
    """The lab after this one in its session, or None for the last released lab of a session."""
    found = session_of(stem)
    if found is None:
        return None
    return next((lab for lab in found["labs"][found["place"] + 1:] if released(lab)), None)


def modules_of(text: str) -> list[dict]:
    """The optional modules of a handout: "- **M1. Title.**" under "## Optional modules", and modules with a heading of their own ("## Module M4. Title")."""
    found, inside = {}, False
    for line in text.split("\n"):
        if line.startswith("## "):
            inside = line.startswith("## Optional modules")
            own = re.match(r"^## Module (M\d+)\. (.*?)(?: \((\d+) min\))?$", line)
            if own:
                found[own.group(1)] = {"id": own.group(1), "title": own.group(2).rstrip("."), "minutes": int(own.group(3)) if own.group(3) else None}
            continue
        item = re.match(r"^- \*\*(M\d+)\. (.+?)\*\*", line) if inside else None
        if item and item.group(1) not in found:
            title = re.sub(r"\s*\((slow|GPU)\)", r" (\1)", item.group(2)).rstrip(".")
            found[item.group(1)] = {"id": item.group(1), "title": title, "minutes": None}
    return sorted(found.values(), key=lambda m: int(m["id"][1:]))


def minutes_of(text: str) -> int:
    """The planned length of the core session: the minutes of the route the session plan gives ("If the session is
    2 hours: Warm-up (10 min), Part 1 (18), ..."), up to what it leaves for later; without such a line, the minutes in
    the headings of the parts, modules left out."""
    route = re.search(r"\*\*If the session is 2 hours:\*\*(.*?)(?:\*\*Leave|\*\*If |\n\n|$)", text, re.S)
    if route:
        minutes = [int(m) for m in re.findall(r"\((\d+)(?: min)?\)", route.group(1))]
        if minutes:
            return sum(minutes)
    return sum(int(m.group(1)) for m in re.finditer(r"^## (?!Module|Optional).*\((\d+) min\)\s*$", text, re.M))


# ---------------------------------------------------------------- what the student has done, on their own computer

def progress_path(runs: Path) -> Path:
    return runs / "_guide" / "progress.json"


def load_progress(runs: Path) -> dict:
    path = progress_path(runs)
    try:
        saved = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):            # a damaged file is set aside, not lost
        saved = {}
        if path.exists():
            path.rename(path.with_suffix(f".damaged-{int(time.time())}.json"))
    return {"labs": {stem: {k: entry.get(k) for k in ("first_opened", "last_opened", "last_slide")} for stem, entry in saved.get("labs", {}).items()}}


def save_progress(runs: Path, progress: dict) -> None:
    path = progress_path(runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=1) + "\n")
    temporary.replace(path)                  # never a half-written file, even if the server is stopped mid-way


def lab_entry(progress: dict, stem: str) -> dict:
    return progress["labs"].setdefault(stem, {"first_opened": None, "last_opened": None, "last_slide": 0})


def visit(runs: Path, stem: str, slide: int) -> None:
    progress = load_progress(runs)
    entry, now = lab_entry(progress, stem), time.time()
    if entry["first_opened"] is None:
        entry["first_opened"] = now
    entry["last_opened"], entry["last_slide"] = now, max(0, int(slide or 0))
    save_progress(runs, progress)


def forget_lab(runs: Path, stem: str) -> None:
    """After a lab is started again: it counts as never opened."""
    progress = load_progress(runs)
    if stem in progress["labs"]:
        progress["labs"].pop(stem)
        save_progress(runs, progress)
