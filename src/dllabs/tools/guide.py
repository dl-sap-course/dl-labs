"""The guided labs: one page that lists every lab in order, and each lab as slides in your browser that follow what you run.

    dllabs                                              the list of all the labs (the same as python -m dllabs.tools.guide):
                                                        the four sessions, each with its first lab and the labs for a pair
                                                        that finishes, the optional modules of each, and how far you are
    python -m dllabs.tools.guide differentiable                  open one lab directly (its slides stay in step with the runs/ folder)
                                                        in VS Code's terminal: Ctrl+click the address it prints, and the
                                                        page opens in a tab of the editor, beside the code
    dllabs --follow ADDRESS                             follow the class: open the lab the instructor is on, turn the pages
                                                        with them, and answer the class's questions in a panel of the page
    python -m dllabs.tools.guide build --live           (instructors) lead a lab live: a panel that opens votes and reveals
                                                        answers, and a public page for the class (see live.py)
    python -m dllabs.tools.guide differentiable --status         the same information as text, for an AI assistant to read
    python -m dllabs.tools.guide differentiable --export J.html  the slides as one file, with no live results
    python -m dllabs.tools.guide differentiable --reset          start the lab again: delete your runs of this lab and your predictions
    python -m dllabs.tools.guide differentiable --build-reference   (instructors) run every command once, and a command with a value
                                                        to choose once per value the handout offers, and store what it gives

What you have done is kept on this computer only, under runs/: your runs, your predictions and answers
(runs/_guide/<lab>.json), and which labs you opened (runs/_guide/progress.json). How far you are is read from that
work, never ticked by hand: a part is done when its predictions are written (or skipped), its commands run and its
questions answered, and a lab is finished when all its core parts are. The sessions and the order of the labs are set in dllabs/tools/course.py (SESSIONS). A lab without
reference results (handouts/reference/<lab>.json) follows your runs without a reference to compare with.

The slides are the handout, cut at its headings. Under each slide there is one card per command.
A card shows the command, whether you have run it, your numbers and pictures, and, once you have
written your prediction and run it yourself, the reference numbers and pictures next to yours.
In a follow-on lab (not the first of its session) a pair is ahead of the class, so a class sweep has
nobody to share it with: once you have predicted, the values or rows of the sweep you did not run show
the reference's result, marked "reference, not your run".

Short experiments can be run from the card itself: the command is shown, and only a value left
to choose (`--seed S`) can be typed in (only this lab's experiments and their own options are
accepted, never other commands); its output appears under the card while it runs, and your runs
of one experiment are lined up in a table and a chart. A table of predictions whose rows each run
a command is drawn as numbered steps instead, each with its own "Save and run", and the run fills
its step. Long runs, and anything that means reading or writing code, are for your editor.

Once it has a result, a card has buttons that put a question to an AI assistant, together with your prediction, your
numbers and the reference. Which assistant answers is chosen once, on the settings page (/settings,
the Settings button at the top, which also downloads your work, starts a lab again or deletes everything): a coding assistant installed on this computer (Claude Code,
Antigravity, Codex, Gemini CLI) with its model and reasoning effort, or the clipboard, or off.
Until then the buttons start nothing and say why. An installed assistant is started on the
question, read-only, under your own account, and its answer is shown under the card, with what it
used; you can ask follow-up questions there. With the clipboard, the question is made
self-contained for a chat window (ChatGPT, Gemini, Claude.ai): the part as you see it, the open
sections of the theory note it needs, your answers and numbers, and the experiment's code when it
helps, with no file paths; it also goes to runs/_guide/question_for_chat.md.
The Theory button opens the lab's theory note (handouts/theory/<lab>.md): the standard names,
definitions and formulas behind the lab. Links in the handout open it at the right section, and
every question sent to an assistant tells it to read the note first.
AGENTS.md at the top of the project tells assistants how to behave in a lab, and the skill in
.agents/skills/lab-tutor does the same for an assistant you talk to in your own terminal.
"""
import argparse
import errno
import functools
import hashlib
import itertools
import html
import importlib
import importlib.util
import json
import os
import re
import shlex
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from dllabs.tools import agents, course, mathtext
from dllabs.tools import live as live_mode

PROJECT = Path(__file__).resolve().parents[3]
HANDOUTS, REFERENCE = PROJECT / "handouts", PROJECT / "handouts" / "reference"
THEORY = HANDOUTS / "theory"                                  # one theory note per lab: background, standard names, formulas (see its README)
FIGURES = THEORY / "figures"                                  # the pictures the notes show, as ![alt](figures/name.svg)
ALL_PACKAGES = {"transport": ["transport"], "sequences": ["sequences"], "unmasking": ["unmasking"], "without_labels": ["without_labels"],
            "score": ["score", "transport"], "inductive_bias": ["inductive_bias"], "parameterisation": ["parameterisation", "inductive_bias", "thinking"], "gradients": ["gradients"], "optimiser": ["optimiser"],
            "build": ["build"], "differentiable": ["differentiable"], "structure": ["structure", "inductive_bias"]}
PACKAGES = {stem: packages for stem, packages in ALL_PACKAGES.items() if course.released(stem)}      # the students' copy holds the labs released so far
NOT_SETTINGS = {"seed", "name", "out", "device", "threads", "device_used", "torch", "save"}     # options that do not change what an experiment is
TOOLS_RUN_LIKE_EXPERIMENTS = {"dllabs.tools.check_training", "dllabs.tools.check_mine", "dllabs.tools.check_rule", "dllabs.tools.check_combine",
                              "dllabs.tools.check_attack", "dllabs.tools.check_bounds", "dllabs.tools.check_wind", "dllabs.tools.check_renderer",
                              "dllabs.tools.check_stopping"}     # tools that keep their results in runs/ as experiments do, so the page can start them
PREDICT_FORM = re.compile(r"\s*<!--\s*predict:\s*(.*?)\s*-->\s*$")     # "<!-- predict: number key=accuracy unit=% -->" at the end of a Predict bullet


def prediction_form(text: str) -> tuple[str, dict | None]:
    """A Predict bullet's question without its comment, and the structured answer the comment asks for (None: words only)."""
    found = PREDICT_FORM.search(text)
    if not found:
        return text, None
    words = shlex.split(found.group(1))
    form = {"type": words[0] if words and words[0] in ("number", "choice") else "number", "multi": "multi" in words[1:]}
    for word in words[1:]:
        if "=" in word:
            k, v = word.split("=", 1)
            form[k] = [o.strip() for o in v.split(";") if o.strip()] if k == "options" else v
    return text[:found.start()].rstrip(), form


PREDICT = re.compile(r"^- \*\*([^*]*[Pp]redict[^*]*)\*\*\s*(.*)$")


# ---------------------------------------------------------------- the handout, as slides

def find_module(name: str, packages: list[str]):
    for package in packages:
        try:
            return importlib.import_module(f"dllabs.labs.{package}.{name}")
        except ModuleNotFoundError:
            continue
    return None


def merge(before: list[str], extra: list[str]) -> list[str]:
    """`--views 4` said after `shadows --views 2` means `shadows --views 4`: later options replace earlier ones of the same name, new ones are added."""
    def groups(words):
        out = []
        for word in words:
            if word.startswith("--") or not out:
                out.append([word])
            else:
                out[-1].append(word)
        return out
    new = groups(extra)
    names = {g[0] for g in new}
    return [w for g in groups(before) if g[0] not in names for w in g] + [w for g in new for w in g]


def accepts(module, args: list[str]) -> bool:
    import contextlib
    import io
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            module.parse_args(["1" if re.fullmatch(r"[A-Za-z]", a) else a for a in args])
        return True
    except SystemExit:
        return False


def commands_in(text: str, packages: list[str], last=None):
    """Every command between backticks in a piece of handout: (module, arguments). Options given on their own continue the command before."""
    found, last = commands_and_places(text, packages, last)
    return [(module, args) for module, args, _ in found], last


def commands_and_places(text: str, packages: list[str], last=None):
    """As ``commands_in``, with the position of each command in the text: (module, arguments, position)."""
    found = []
    for match in re.finditer(r"`([^`\n]+)`", text):
        snippet = re.sub(r"\s+\(.*$", "", match.group(1).strip())
        try:
            words = shlex.split(snippet)
        except ValueError:
            continue
        if not words or text[match.end():].startswith(" in `dllabs/"):        # "`shadows` in `dllabs/inverse/render.py`" names a function
            continue
        if words[:2] == ["python", "-m"] and len(words) > 2 and (words[2].startswith("dllabs.labs.") or words[2] in TOOLS_RUN_LIKE_EXPERIMENTS) and not words[2].endswith("."):
            module, args = importlib.import_module(words[2]), words[3:]
        elif re.fullmatch(r"[a-z_0-9]+", words[0]) and (len(words) == 1 or words[1].startswith("-")) and find_module(words[0], packages):
            module, args = find_module(words[0], packages), words[1:]
        elif words[0].startswith("--") and last is not None and not any(ch in snippet for ch in "|,") and " or " not in snippet:
            module, args = last[0], merge(last[1], words)
        else:
            continue
        if not accepts(module, args):
            continue                                                  # an option named without its value, or prose that looks like a command
        last = (module, args)
        found.append((module, args, match.start()))
    return found, last


def code_or_formula(match) -> str:
    inside = html.unescape(match.group(1))
    if mathtext.is_formula(inside):                         # typeset by KaTeX in the page; the plain text stays as the fallback
        return f'<span class="tex" data-tex="{html.escape(mathtext.to_latex(inside), quote=True)}">{html.escape(inside)}</span>'
    return f"<code>{match.group(1)}</code>"


RUN_STEPS = {"Run", "Then", "Class sweep", "Find"}
LEADING_COMMANDS = re.compile(r"^(?:`[^`]+`(?:\s*(?:,\s*then|,\s*and|,|and|then)\s+)?)+[.:;,]?\s*")
LABELS = {"Predict": "primary", "Run": "success", "Then": "success", "Class sweep": "success", "Find": "success", "Diagnose": "danger", "Edit it.": "success",
          "Question": "warning", "Questions": "warning", "On the board": "info", "By hand.": "info", "Audit": "danger", "Look at": "secondary"}


def link(match) -> str:
    """A Markdown link. One into the lab's theory note opens the Theory panel at that section; a web address opens in a new tab."""
    label, target = match.group(1), html.unescape(match.group(2))
    theory = re.fullmatch(r"theory/([\w-]+)\.md(?:#([\w-]+))?", target)
    if theory:                                              # the glossary opens in its own tab of the panel
        return f'<a href="#" data-{"glossary" if theory.group(1) == "glossary" else "theory"}="{theory.group(2) or ""}">{label}</a>'
    if re.match(r"https?://", target):
        return f'<a href="{html.escape(target, quote=True)}" target="_blank" rel="noopener">{label}</a>'
    part = re.fullmatch(r"#([\w-]+)(?:/([\w-]+))?", target)
    if part:                                                # another slide of this lab, "#part-2", and optionally a figure on it, "#part-2/adam_first_step"
        return f'<a href="#" data-part="{part.group(1)}" data-widget-name="{part.group(2) or ""}">{label}</a>'
    return label


def theory_text(stem: str) -> str | None:
    """The lab's theory note, or None if it has none."""
    path = THEORY / f"{stem}.md"
    return path.read_text() if path.exists() else None


def glossary_text() -> str | None:
    """The course-wide glossary (handouts/theory/glossary.md): one line per term, with links to the notes that cover it. None until it exists."""
    path = THEORY / "glossary.md"
    return path.read_text() if path.exists() else None


THEORY_GATE = re.compile(r"^<!--\s*after:\s*(.+?)\s*-->[ \t]*$")       # "<!-- after: rings -->" just under a ## heading of a note: the section waits for that block's answer
FIGURE = re.compile(r"!\[[^\]]*\]\((?:\./)?figures/([^)\s]+)\)")        # "![alt](figures/name.svg)" in a note, relative to it so that it shows on GitHub too
FIGURE_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}


def github_anchor(heading: str) -> str:
    """The anchor GitHub gives a heading, as the page's slug() does."""
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", heading.strip().lower()))


def theory_sections(stem: str) -> list[dict]:
    """The ## sections of a lab's note, in order: title, anchor, the block it waits for (or None) and its text."""
    text, out = theory_text(stem), []
    if text is None:
        return out
    pieces = re.split(r"^## (.*)$", text, flags=re.M)
    for title, body in zip(pieces[1::2], pieces[2::2]):
        first = next((line for line in body.split("\n") if line.strip()), "")
        gate = THEORY_GATE.match(first.strip())
        out.append({"title": title.strip(), "anchor": github_anchor(title), "after": gate.group(1) if gate else None, "text": body})
    return out


def gate_slide(stem: str, after: str, slides: list | None = None) -> int | None:
    """The slide a theory gate waits for: the one holding the block named, or for "runs:Part 3" the first page of Part 3 with a command."""
    slides = slides or slides_of(stem)
    if after.startswith("runs:"):
        pages = [slide for slide in slides if re.match(re.escape(after[5:].strip()) + r"\b", slide["title"])]
        return next((slide["index"] for slide in pages if slide["commands"]), pages[0]["index"] if pages else None)
    for slide in slides:
        if any(b["id"] == after for b in slide["blocks"]):
            return slide["index"]
    return None


def figure_file(name: str) -> Path | None:
    """A figure of the theory notes, by its file name: only pictures, only from handouts/theory/figures/ itself."""
    if not re.fullmatch(r"[\w-][\w.-]*", name) or Path(name).suffix.lower() not in FIGURE_TYPES:
        return None
    target = (FIGURES / name).resolve()
    return target if target.parent == FIGURES.resolve() and target.is_file() else None


def module_link(match) -> str:
    return f'<a href="#" data-module="{match.group(2)}" title="Open optional module {match.group(2)}">{match.group(1)}{match.group(2)}</a>'


def inline(text: str) -> str:
    text, kept = html.escape(text, quote=False), []

    def keep(match):                                        # code and formulas are set aside, so that a * inside them is not read as emphasis
        kept.append(code_or_formula(match))
        return f"\x00{len(kept) - 1}\x00"
    text = re.sub(r"`([^`]+)`", keep, text)
    text = re.sub(r"\[([^\]\n]+)\]\(([^)\s]+)\)", lambda m: (kept.append(link(m)), f"\x00{len(kept) - 1}\x00")[1], text)
    text = re.sub(r"(?<!\*\*)\b((?:[Mm]odules? )?)(M\d{1,2})\b", module_link, text)      # "module M9", "M3": a link to that optional module, so a student can find it
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], text)


HANDOUT_FIGURE = re.compile(r"^!\[([^\]]*)\]\((?:\./)?theory/figures/([\w-][\w.-]*)\)\s*$")
FIGURE_URL = "@@FIGURES@@"                     # replaced by the page's address of the theory figures


def to_html(markdown: str, slide: int, predictions: list, commands: list = ()) -> str:
    """Enough Markdown for the handouts: paragraphs, lists (two levels), tables, code blocks.

    The page reads like a lesson: text, then the cell that runs what the text just described. So each
    command gets a slot right after the line that names it, and "Predict" bullets are left out of the
    text: their question is asked in the cell, when the command is run.
    """
    out, lines, i, depth, kinds = [], markdown.split("\n"), 0, 0, []
    stepped = False                                                  # "<!-- steps -->" before a numbered list: the page shows its items one at a time
    starts, placed = [0], set()
    for text_line in lines:
        starts.append(starts[-1] + len(text_line) + 1)

    def slot(upto: int) -> str:
        """The run cells of the commands named before this point of the text and not placed yet."""
        here = [c["id"] for c in commands if c["place"] < upto and c["id"] not in placed]
        placed.update(here)
        return f'<div class="cell-slot" data-cards="{",".join(here)}"></div>' if here else ""

    def close_lists(to: int = 0):
        nonlocal depth
        while depth > to:
            out.append(f"</{kinds.pop()}>")
            depth -= 1
    while i < len(lines):
        line = lines[i]
        if line.startswith("<!--"):                         # a comment: not for the reader
            stepped = stepped or line.strip() == "<!-- steps -->"
            i += 1
            continue
        if line.startswith("```"):
            close_lists()
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append(f'<pre><code class="language-{html.escape(line[3:].strip() or "plaintext")}">' + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        bullet = re.match(r"^(\s*)(- |\d+\. )(.*)$", line)
        if bullet:
            level = 1 + len(bullet.group(1)) // 2
            kind = "ul" if bullet.group(2) == "- " else "ol"
            first = int(bullet.group(2)[:-2]) if kind == "ol" else 1
            while depth < level:
                start = f' start="{first}"' if first != 1 and depth == level - 1 else ""      # a numbered list broken by a figure goes on at its own number (the derivation's steps 2 and 3)
                out.append(f'<{kind} class="stepper"{start}>' if stepped and kind == "ol" and depth == 0 else f"<{kind}{start}>")
                stepped = stepped and not (kind == "ol" and depth == 0)
                kinds.append(kind)
                depth += 1
            close_lists(level)
            bullet = re.match(r"^(\s*)(?:- |\d+\. )(.*)$", line)
            predict = PREDICT.match(line)
            if predict:
                pid = f"{slide}-{len(predictions)}"
                question, form = prediction_form(re.sub(r"^:\s*", "", predict.group(2)).strip())
                predictions.append({"id": pid, "question": question, "form": form})
            else:
                label = re.match(r"^\*\*([^*]{2,24}?):?\*\*:?\s*(.*)$", bullet.group(2))
                name = label.group(1).rstrip(":") if label else ""
                cells = slot(starts[i + 1]) if name in RUN_STEPS and level == 1 else ""
                if cells:                                   # "Run: `cmd`. Then look at X": the cell below IS the command, so the sentence keeps only what to do with it
                    said = LEADING_COMMANDS.sub("", label.group(2)).strip()
                    said = said[:1].upper() + said[1:]
                    out.append(f'<li class="step said">{f"<div>{inline(said)}</div>" if said else ""}{cells}</li>')
                elif label and name in LABELS and level == 1:
                    out.append(f'<li class="step"><span class="badge text-bg-{LABELS[name]}">{html.escape(name.rstrip("."))}</span><div class="flex-grow-1">{inline(label.group(2))}{slot(starts[i + 1])}</div></li>')
                else:
                    out.append(f"<li>{inline(bullet.group(2))}{slot(starts[i + 1])}</li>")
        elif line.startswith("|"):
            close_lists()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            body = "".join("<tr>" + "".join(f"<{'th' if k == 0 else 'td'}>{inline(c)}</{'th' if k == 0 else 'td'}>" for c in row) + "</tr>" for k, row in enumerate(rows) if not set("".join(row)) <= set("-: "))
            out.append(f'<div class="table-responsive"><table class="table table-sm table-bordered w-auto">{body}</table></div>')
            continue
        elif HANDOUT_FIGURE.match(line):                  # "![what it shows](theory/figures/name.svg)" on its own line: the figure, at the width of the text
            close_lists()
            alt, name = HANDOUT_FIGURE.match(line).groups()
            out.append(f'<figure class="hfig"><img src="{FIGURE_URL}/{html.escape(name)}" alt="{html.escape(alt)}" data-zoom="{html.escape(alt)}"></figure>')
        elif line.strip():
            close_lists()
            paragraph = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(\s*- |\d+\. |\||```)", lines[i + 1]):
                i += 1
                paragraph.append(lines[i])
            out.append("<p>" + inline(" ".join(paragraph)) + "</p>" + slot(starts[i + 1]))
        else:
            close_lists()
        i += 1
    close_lists()
    return "\n".join(out) + slot(len(markdown) + 1)


# ---------------------------------------------------------------- blocks: the standard kinds of step a lab is made of (see handouts/BLOCKS.md)

BLOCK = re.compile(r"^<!-- block: ([a-z-]+)(.*?) -->[ \t]*$", re.M)
BLOCK_KINDS = {"read": "", "by-hand": "On paper", "predict-run": "", "sweep": "Sweep", "explore": "Explore", "discuss": "Think it over", "derive": "Derivation",
               "quiz": "Check yourself", "editor": "In your editor", "grid": "Predict, row by row", "implement": "Your code", "diagnose": "Find the flaw"}
TABLE_ROW = re.compile(r"^\|.*\|\s*$", re.M)
GRID_HERE = "GRIDTABLEHERE"
QUIZ_ITEM = re.compile(r"^\d+\. (.*?):? \(a\) (.*?); \(b\) (.*?); \(c\) (.*?); \(d\) (.*?)\.?(?: \[(?:Warm-up|Part \d+)\])?$", re.M)      # a closing check ends each question with the part it tests
ANSWERS = HANDOUTS / "answers"


def split_blocks(body: str) -> list[tuple]:
    """Cut a section of a handout at its block markers: (kind, attributes, start, end). Text before the first marker, or a section with none, is a "read" block."""
    marks = list(BLOCK.finditer(body))
    out = [("read", {}, 0, marks[0].start() if marks else len(body))] if not marks or body[: marks[0].start()].strip() else []
    for k, mark in enumerate(marks):
        if mark.group(1) not in BLOCK_KINDS:
            raise ValueError(f"unknown block kind {mark.group(1)!r} in a handout; the kinds are {', '.join(BLOCK_KINDS)}")
        attrs = dict(word.split("=", 1) if "=" in word else (word, "") for word in shlex.split(mark.group(2)))      # a bare word is a flag, such as multi
        out.append((mark.group(1), attrs, mark.end(), marks[k + 1].start() if k + 1 < len(marks) else len(body)))
    return out


def load_answers(stem: str) -> dict:
    path = ANSWERS / f"{stem}.json"
    return json.loads(path.read_text()) if path.exists() else {}


RUN_BULLET = re.compile(r"^- \*\*(?:Run|Then|Find|Class sweep):?\*\*")
PREDICT_BULLET = re.compile(r"^- \*\*[^*\n]*[Pp]redict[^*\n]*\*\*")


def run_bullets(body: str) -> list[tuple[int, int, int | None]]:
    """The Run bullets of a section: (start, end, number of the Predict bullet they answer, or None).

    Only a command in a Run bullet (or Then, Find, Class sweep) becomes a card. A Run bullet answers the
    Predict bullet directly before it; Run bullets that follow one another share that Predict. Any other
    line in between (a paragraph, a "Look at" bullet) ends it, so a question is never asked on a later,
    unrelated run.
    """
    out, place, asked, current = [], 0, -1, None
    for line in body.split("\n"):
        if PREDICT_BULLET.match(line):
            asked += 1
            current = asked
        elif RUN_BULLET.match(line):
            out.append((place, place + len(line), current))
        elif line.strip() and not line.startswith((" ", "\t")):
            current = None
        place += len(line) + 1
    return out


ROUTE_HERE = "@@ROUTE@@"
ROUTE_LINE = re.compile(r"\*\*If the session is 2 hours:\*\*(.*?)(?:\*\*Leave for later or for home:\*\*(.*?))?(?:\. The handout below|\Z)", re.S)
PREFIX_SENTENCE = re.compile(r"\s*(?:All commands|Commands) start with `[^`]+`(?: unless another package is named)?\.?")
AHEAD_LINE = re.compile(r"\*\*If you come to this lab after the session's first lab \((.*?)\):\*\*\s*(.*)", re.S)


def route_of(intro: str) -> dict | None:
    """The two-hour plan of a handout, for the page: the items done in class, in order; what is left for home, or for a
    pair that finishes early; whether some cards are marked "Extra"; and the shorter route for a pair that comes to
    the lab after the session's first lab ("ahead", from the paragraph "If you come to this lab after …")."""
    found, ahead = None, None
    for paragraph in re.split(r"\n\s*\n", intro):
        text = paragraph.strip()
        short = AHEAD_LINE.match(text)
        if short:
            ahead = {"time": short.group(1).strip(), "text": re.sub(r"\s+", " ", short.group(2)).strip()}
        route = ROUTE_LINE.match(text)
        if not route or found:
            continue
        today = [re.sub(r"\s+", " ", name).strip(" ,") for name in re.split(r"\(\d+(?: min)?\)", route.group(1))[:-1]]
        done = set(re.findall(r"Part \d+", route.group(1)))
        later = [item for item in re.findall(r"Part \d+|module M\d+|the derivation|the modules", route.group(2) or "") if item not in done]
        found = {"today": today, "later": list(dict.fromkeys(later)), "if_time": "Extra" in text}
    if found:
        found["ahead"] = ahead
    return found


def for_students(intro: str) -> str:
    """The opening of a handout as the page shows it. The paper handout also carries notes for planning a session
    (which parts fit in two hours, what the slot is) and the prefix every command starts with; on the page each card
    shows its whole command, and the plan is drawn by ``route_html`` where the marker stands."""
    kept = []
    for paragraph in re.split(r"\n\s*\n", intro):
        text = paragraph.strip()
        if text.startswith("All commands start with") or AHEAD_LINE.match(text):   # the shorter route is drawn by route_html
            continue
        paragraph = PREFIX_SENTENCE.sub("", paragraph)                     # the prefix in the middle of a paragraph, as in "… is shipped. All commands start with …"
        if paragraph.strip():
            kept.append(ROUTE_HERE if ROUTE_LINE.match(text) else paragraph)
    return "\n\n".join(kept)


def when_of(title: str, route: dict | None) -> str | None:
    """Where a slide belongs in the plan: "class", "home" (or for a pair that finishes early), "extra" (modules and
    reading), or None (the opening)."""
    if route is None:
        return None
    if re.match(r"(Optional modules|Names you will meet|Module |Reading)", title):
        return "extra"
    if title.startswith("Extra"):
        return "home"
    today = " ".join(route["today"]).lower()
    part = re.match(r"(Part \d+)", title)
    if part:
        return "class" if part.group(1).lower() in re.findall(r"part \d+", today) else "home"
    if title.startswith("Warm-up"):
        return "class" if "warm-up" in today else "home"
    if title.startswith("Closing check"):
        return "class"
    if title.startswith("One derivation"):
        return "class" if "derivation" in today else "home"
    return None


def route_html(route: dict, titles: list[str]) -> str:
    """The plan of the session as two rows of links: today in class, then at home or if you finish early."""
    def target(item: str) -> int | None:
        key = re.match(r"(Warm-up|Part \d+|closing check|the derivation|module M\d+|the modules)", item, re.I)
        if not key:
            return None
        word = {"closing check": "Closing check", "the derivation": "One derivation", "the modules": "Optional modules"}.get(key.group(1).lower(), key.group(1))
        word = re.sub(r"^module (M\d+)", r"Module \1", word)
        for k, title in enumerate(titles):
            if title.startswith(word) or (word.startswith("Module M") and title.startswith("Optional modules")):
                return k
        return None

    def chip(item: str, style: str) -> str:
        label = html.escape(item[0].upper() + item[1:])
        k = target(item)
        attrs = f'href="#{k}" data-go="{k}"' if k is not None else 'href="#"'
        return f'<a class="route-chip {style}" {attrs}>{label}</a>'

    rows = [f'<div class="route-row"><span class="route-label"><i class="bi bi-people"></i> Today in class</span>{"".join(chip(i, "today") for i in route["today"])}</div>']
    if route["later"]:
        rows.append(f'<div class="route-row"><span class="route-label"><i class="bi bi-house"></i> At home, or if you finish early</span>{"".join(chip(i, "later") for i in route["later"])}</div>')
    if route["if_time"]:
        rows.append('<div class="route-note">Steps marked <strong>Extra</strong> are the first to skip.</div>')
    if route.get("ahead"):
        ahead = route["ahead"]
        rows.append(f'<div class="route-row route-ahead"><span class="route-label"><i class="bi bi-skip-forward"></i> After the session\'s first lab ({html.escape(ahead["time"])})</span><span class="route-text">{inline(ahead["text"][:1].upper() + ahead["text"][1:])}</span></div>')
    return '<div class="route">' + "".join(rows) + "</div>"


def slides_of(stem: str) -> list[dict]:
    text = (HANDOUTS / f"{stem}.md").read_text()
    title, rest = text.split("\n", 1)
    pieces = re.split(r"^## (.*)$", rest, flags=re.M)
    route = route_of(pieces[0])
    pieces[0] = for_students(pieces[0])
    parts = [(title.lstrip("# ").strip(), pieces[0])] + [(pieces[k], pieces[k + 1]) for k in range(1, len(pieces), 2)]
    sections = []                                                    # (part heading, page heading or None, text): a part with "### " headings is cut into short pages
    for heading, body in parts:
        cut = re.split(r"^### (.*)$", body, flags=re.M)
        if len(cut) == 1:
            sections.append((heading, None, body))
            continue
        if cut[0].strip():                                          # the part's opening text, before its first page heading
            sections.append((heading, None, cut[0]))
        sections += [(heading, cut[k].strip(), cut[k + 1]) for k in range(1, len(cut), 2)]
    slides = []
    for index, (heading, page, body) in enumerate(sections):
        predictions = []
        found = []                                                   # (module, arguments, place, the Predict it answers, from a Class sweep bullet); options continue a command only inside one bullet
        for start, end, answers in run_bullets(body.strip()):
            inside, _ = commands_and_places(body.strip()[start:end], PACKAGES[stem], None)
            swept = body.strip()[start:end].startswith("- **Class sweep")
            found += [(module, args, start + place, answers, swept) for module, args, place in inside]
        commands, seen = [], set()
        for module, args, place, answers, swept in found:
            line = " ".join(["python", "-m", module.__name__] + [shlex.quote(a) for a in args])
            if line in seen:
                continue
            seen.add(line)
            template = any(re.fullmatch(r"[A-Za-z]", a) for a in args)                # `--blobs N`: the student chooses the value
            suggested = []
            if template:                                                             # "... with 5, 10, 20, 50, 100 and 200 blobs": the values the handout proposes
                snippet = " ".join(args)
                for text_line in body.split("\n"):
                    if snippet in text_line:
                        after = text_line.split(snippet, 1)[1].split(". ")[0]
                        suggested = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?!\w|\.\d)", re.sub(r"\([^)]*\)", "", after))[:8]
                        break
            commands.append({"id": hashlib.sha1(line.encode()).hexdigest()[:10], "module": module.__name__, "args": args, "line": line, "template": template, "suggested": suggested, "place": place, "class_sweep": swept,
                             "predict": f"{index}-{answers}" if answers is not None else None})      # the question of the Predict bullet directly before this Run bullet
        body, parts, blocks = body.strip(), [], []
        for number, (kind, attrs, a, b) in enumerate(split_blocks(body)):
            text = body[a:b].strip("\n")
            offset = a + (len(body[a:b]) - len(body[a:b].lstrip("\n")))
            inside = [{**c, "place": c["place"] - offset} for c in commands if a <= c["place"] < b]
            block = {"id": attrs.get("id", f"s{index}b{number}"), "kind": kind, "text": text, "modules": sorted({c["module"] for c in inside}), "start": a, "after": attrs.get("after")}
            if kind == "quiz" and QUIZ_ITEM.search(text):                 # the questions become buttons; the list itself is not shown again
                block["questions"] = [{"html": inline(m.group(1)), "options": [inline(o) for o in m.groups()[1:]]} for m in QUIZ_ITEM.finditer(text)]
                text = QUIZ_ITEM.sub("", text)
            if kind == "by-hand":
                block["fields"] = [f.strip() for f in attrs.get("fields", "").split(";") if f.strip()]
            if kind == "derive":
                block["steps"] = len(re.findall(r"^\d+\. ", text, re.M))
            if kind == "explore":
                block["widget"] = attrs.get("widget", "")
            if kind == "sweep":
                block["key"] = attrs.get("key")
                block["cards"] = [c["id"] for c in inside]
            if kind == "by-hand":
                block["reveal"] = attrs.get("reveal")                 # reveal=runs: the worked answer opens only once the slide's cards have results
            if kind in ("editor", "implement", "diagnose"):
                block["file"] = attrs.get("file", "")
                block["file_abs"] = str(PROJECT / block["file"])
            if kind in ("implement", "diagnose", "grid"):
                block["cards"] = [c["id"] for c in inside]
                if kind == "diagnose" and not inside:                # a flaw found by running again the cards above it
                    block["cards"] = [c["id"] for c in commands if c["place"] < a]
            if kind == "grid":
                block["each"] = "each" in attrs                    # row k takes its result from the k-th Run card of the block
                block["key"] = attrs.get("key")                    # the number of the run that the rows are about, shown as the result
            if kind == "grid":                                        # the table's first column is the list of rows; the page draws the rest
                table = [line for line in text.split("\n") if TABLE_ROW.match(line)]
                cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table if not set(line.strip()) <= set("|-: ")]
                block["header"] = cells[0] if cells else []
                block["rows"] = [inline(row[0]) for row in cells[1:]]
                block["choices"] = [c.strip() for c in attrs.get("choices", "").split(";") if c.strip()]
                block["multi"] = "multi" in attrs
                block["slide"] = index
                by_id, row_cards = {c["id"]: c for c in commands}, []
                for start, end, _ in run_bullets(text):              # the commands of the Run bullets in order, repeats included: row k runs the k-th, even one already run above the table
                    for module, args, _ in commands_and_places(text[start:end], PACKAGES[stem], None)[0]:
                        row_cards.append(hashlib.sha1(" ".join(["python", "-m", module.__name__] + [shlex.quote(a) for a in args]).encode()).hexdigest()[:10])
                block["shared"] = "shared" in attrs and len(inside) == 1                # one run answers every row
                if block["each"] and len(row_cards) == len(block["rows"]):
                    block["cards"] = row_cards
                block["repeat"] = not block["each"] and not block["shared"] and len(inside) == 1 and len(block["rows"]) > 1      # one command run again after a different change for each row: a run goes to the row it was started from
                block["inline"] = block["shared"] or block["repeat"] or (block["each"] and len(block["cards"]) == len(block["rows"]))      # the rows run their commands themselves: no cards below the table
                lines, first = text.split("\n"), True
                for k, line in enumerate(lines):                     # blanked, not removed, so that the places of the commands stay right; the first row marks where the table is drawn
                    if TABLE_ROW.match(line):
                        lines[k] = (GRID_HERE.ljust(len(line)) if first and len(line) >= len(GRID_HERE) else " " * len(line))
                        first = False
                    elif block["inline"] and RUN_BULLET.match(line):  # the row shows its command: the Run bullet is not shown again
                        lines[k] = " " * len(line)
                text = "\n".join(lines)
            html_text = to_html(text, index, predictions, [] if block.get("inline") else inside)
            blocks.append(block)
            tag = f'<div class="blk-tag">{BLOCK_KINDS[kind]}</div>' if BLOCK_KINDS[kind] else ""
            ui = "" if kind in ("read", "predict-run") else f'<div class="block-ui" data-ui="{block["id"]}"></div>'
            gate = ""
            if block["after"]:                                       # a soft gate: folded until the runs above have results, or the block named has an answer
                waiting_for = ("you have run the experiment above and written your prediction" if commands else "you have run the experiment on the page before and written your prediction") if block["after"] == "runs" else "you have answered the question above"
                what = ("A figure that checks your answer" if kind == "explore" else "The next questions" if kind == "discuss" else BLOCK_KINDS[kind] or "This part") if block["after"] != "runs" else (BLOCK_KINDS[kind] or "This part")
                gate = f'<div class="gate small text-body-secondary"><i class="bi bi-lock"></i> <span class="gtext">{what} {"open" if what.endswith("questions") else "opens"} once {waiting_for}.</span> <button class="btn btn-sm btn-link p-0 align-baseline" data-ungate="{block["id"]}">Show it now</button></div>'
            here = re.search(rf"<p>{GRID_HERE}\s*</p>", html_text) if kind == "grid" else None
            if here:                                                  # the grid's table where the handout has it, above the runs that fill it
                html_text, ui = html_text[:here.start()] + ui + html_text[here.end():], ""
            parts.append(f'<section class="blk blk-{kind}" data-block="{block["id"]}">{gate}{tag}{html_text}{ui}</section>')
        marks = [(m.start(), m.group(1)) for m in re.finditer(r"^- \*\*(M\d+)\.", body, re.M)]      # where each optional module of a list starts, so that its work can be told apart
        slides.append({"index": index, "title": heading, "page": page, "html": "\n".join(parts), "predictions": predictions, "commands": commands, "blocks": blocks, "when": when_of(heading, route), "marks": marks})
    for slide in slides:                                              # "page 2 of 4" within a part cut into pages
        same = [t for t in slides if t["title"] == slide["title"]]
        slide["pages"] = len(same)
        slide["page_no"] = same.index(slide) + 1
    if route:                                                         # the plan on the opening slide, linking to the slides it names
        slides[0]["html"] = re.sub(rf"<p>{ROUTE_HERE}\s*</p>", lambda m: route_html(route, [s["title"] for s in slides]), slides[0]["html"])
    return slides


# ---------------------------------------------------------------- runs on disk, and the reference

def settings(config: dict) -> dict:
    return {k: v for k, v in config.items() if k not in NOT_SETTINGS}


def flatten(value, prefix="") -> dict:
    """{"a": {"b": 1}, "c": [2, 3]} -> {"a.b": 1, "c[0]": 2, "c[1]": 3}"""
    if isinstance(value, dict):
        return {k2: v2 for k, v in value.items() for k2, v2 in flatten(v, f"{prefix}.{k}" if prefix else str(k)).items()}
    if isinstance(value, list):
        return {k2: v2 for k, v in enumerate(value) for k2, v2 in flatten(v, f"{prefix}[{k}]").items()}
    return {prefix: value}


def compare(mine: dict, reference: dict) -> list[dict]:
    """One row per number: yours, the reference, and whether they are close (within 10%, or 0.01 for small numbers)."""
    rows, mine, reference = [], flatten(mine), flatten(reference)
    for key in reference:
        if key == "seconds" or key not in mine:
            continue
        a, b = mine[key], reference[key]
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            verdict = "same" if a == b else "differs"
        else:
            verdict = "same" if a == b else ("close" if abs(a - b) <= max(0.01, 0.1 * abs(b)) else "differs")
        rows.append({"key": key, "mine": a, "reference": b, "verdict": verdict})
    return rows


@functools.lru_cache(maxsize=None)
def experiment_name(module_name: str) -> str | None:
    """The results folder an experiment writes to: the name it gives ``start(args, "...")``. Read from its source, so that no run is needed."""
    spec = importlib.util.find_spec(module_name)
    found = re.search(r'start\(args,\s*"([^"]+)"\)', Path(spec.origin).read_text()) if spec and spec.origin else None
    return found.group(1) if found else None


def expected_settings(module_name: str, args: list[str]) -> dict | None:
    """The settings a run of this command records in its config.json, as JSON gives them back."""
    try:
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):          # a checker without its file argument: no usage message in the terminal
            parsed = importlib.import_module(module_name).parse_args(args)
        return json.loads(json.dumps(settings(vars(parsed))))
    except SystemExit:
        return None


def runs_of(experiment: str, root: Path) -> list[dict]:
    found = []
    for folder in sorted((root / experiment).glob("*")) if (root / experiment).is_dir() else []:
        config, metrics = folder / "config.json", folder / "metrics.json"
        if config.exists() and metrics.exists():
            found.append({"dir": str(folder), "config": json.loads(config.read_text()), "metrics": json.loads(metrics.read_text()), "when": metrics.stat().st_mtime,
                          "files": sorted(f.name for f in folder.iterdir() if f.suffix in (".png", ".svg", ".wav"))})
    return sorted(found, key=lambda r: r["when"])


def curve_of(folder: Path) -> dict | None:
    """The training curve a run logged, if any: its first column against its first other numeric column."""
    path = folder / "log.csv"
    if not path.exists():
        return None
    import csv
    rows = list(csv.DictReader(path.open()))
    if len(rows) < 3:
        return None
    def numbers(key):
        try:
            return [float(r[key]) for r in rows]
        except (TypeError, ValueError):
            return None
    keys = list(rows[0])
    x = numbers(keys[0])
    for key in keys[1:]:
        y = numbers(key)
        if x and y:
            return {"x_name": keys[0], "y_name": key, "x": x, "y": y}
    return None


def load_reference(stem: str) -> dict:
    path = REFERENCE / f"{stem}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def template_variants(command: dict) -> list[dict]:
    """The runs that stand for a command with a value to choose (`attack --budget b`): one per value the handout offers for it.

    The values are those the page offers as buttons (``command["suggested"]``), for the first letter that is not a
    seed; a seed to choose (`--seed S`) is 0, the default seed. A command with a second value to choose, or one the
    handout offers no values for, gives nothing. Each variant is {"key", "folder", "values" (option: value), "args"}.
    """
    args = command["args"]
    places = [k for k, a in enumerate(args) if re.fullmatch(r"[A-Za-z]", a)]
    choices, offered = [], False
    for k in places:
        option = args[k - 1] if k else ""
        if option == "--seed":
            choices.append(["0"])
        elif not offered and command["suggested"]:
            choices.append(list(command["suggested"]))
            offered = True
        else:
            return []
    out = []
    for values in itertools.product(*choices) if places else []:
        filled = list(args)
        for k, value in zip(places, values):
            filled[k] = value
        key = command["id"] + "@" + ",".join(values)
        out.append({"key": key, "folder": command["id"] + "_" + "_".join(values), "values": {args[k - 1]: v for k, v in zip(places, values)}, "args": filled})
    return out


def build_reference(stem: str) -> None:
    """Run every command of the handout once, with default seed, and keep its numbers and pictures.

    A command with a value to choose is run once per value the handout offers for it (``template_variants``), each
    kept as its own entry, keyed "<command id>@<values>", with the command's id under "template" and its values under
    "values", so that a card finds the reference for the value a pair ran, or did not run. A command that fails, such
    as one that checks a file the student writes, gets no reference and is listed at the end."""
    reference, target, skipped = {}, REFERENCE / stem, []
    shutil.rmtree(target, ignore_errors=True)
    began = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for slide in slides_of(stem):
            for command in slide["commands"]:
                variants = template_variants(command) if command["template"] else [{"key": command["id"], "folder": command["id"], "values": None, "args": command["args"]}]
                for variant in variants:
                    if variant["key"] in reference:
                        continue
                    line = " ".join(["python", "-m", command["module"]] + [shlex.quote(a) for a in variant["args"]])
                    print(f"\n=== {line}", flush=True)
                    started = time.time()
                    missing = [a for a in variant["args"] if a.endswith(".py") and not (PROJECT / a).exists()]
                    if missing:                                    # the student's own file (my_lab/...): a checker would store its crash as a result
                        skipped.append(f"{line}: the student's file {missing[0]} does not exist here")
                        print(f"--- skipped, no reference: {missing[0]} is the student's file", flush=True)
                        continue
                    try:
                        importlib.import_module(command["module"]).main(variant["args"] + ["--out", tmp, "--name", variant["folder"], "--device", "cpu"])      # the CPU's numbers, as the instructor sheets say: with --device auto a machine with a GPU gives other numbers and timings
                        folder = next(Path(tmp).glob(f"*/{variant['folder']}"))
                    except (Exception, SystemExit) as error:      # e.g. a command that checks the student's own file
                        skipped.append(f"{line}: {type(error).__name__}: {error}")
                        print(f"--- skipped, no reference: {type(error).__name__}: {error}", flush=True)
                        continue
                    (target / variant["folder"]).mkdir(parents=True)
                    files = []
                    for f in folder.iterdir():
                        if f.suffix in (".png", ".svg", ".wav"):
                            shutil.copy(f, target / variant["folder"] / f.name)
                            files.append(f.name)
                        elif f.name == "log.csv":
                            shutil.copy(f, target / variant["folder"] / f.name)
                    config = json.loads((folder / "config.json").read_text())
                    entry = {"line": line, "experiment": folder.parent.name, "settings": settings(config), "metrics": json.loads((folder / "metrics.json").read_text()), "files": sorted(files)}
                    if variant["values"] is not None:
                        entry.update(template=command["id"], values=variant["values"], folder=variant["folder"], seed=config.get("seed"))
                    reference[variant["key"]] = entry
                    print(f"--- {time.time() - started:.0f} s", flush=True)
    (REFERENCE / f"{stem}.json").write_text(json.dumps(reference, indent=1) + "\n")
    print(f"\nreference for {stem}: {len(reference)} runs, written to {REFERENCE}/, in {time.time() - began:.0f} s")
    for line in skipped:
        print(f"no reference (the command failed): {line}")


def reference_folder(stem: str, key: str, entry: dict) -> Path:
    return REFERENCE / stem / entry.get("folder", key)


def predicted(saved: dict, pid: str | None) -> bool:
    """A prediction actually written (words, a number or a choice), not skipped."""
    detail = saved.get("details", {}).get(pid, {})
    return pid is not None and (bool(saved["predictions"].get(pid, "").strip()) or detail.get("value") is not None or bool(detail.get("choice")))


def outcome_of(metrics: dict, key: str | None) -> str:
    """A run's result in a few words: the number a block names (key=), or its first numbers."""
    value = metric_at(metrics, key) if key else None
    named = (key if key in metrics else key.replace(".", ", ")) if key else ""         # a nested key, "energy_distance.100 steps", reads "energy distance, 100 steps"
    return f"{words(named)}: {value:.3g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else summary_of(metrics)


def state(stem: str, runs: Path) -> dict:
    """Everything the slides show: for each command, your latest matching run, the reference, and how they compare."""
    reference, saved = load_reference(stem), load_saved(stem, runs)
    experiment_of = {}
    for entry in reference.values():
        experiment_of[entry["line"].split()[2]] = entry["experiment"]
    variants_of = {}                                                  # a command with a value to choose: its reference runs, one per value the handout offers
    for key, entry in reference.items():
        if entry.get("template"):
            variants_of.setdefault(entry["template"], []).append((key, entry))
    ahead = course.is_follow_on(stem)                                  # a pair doing a follow-on lab is ahead of the class: no class to share a sweep with
    out, earlier = [], {}                                             # runs of cards with no value to choose, by the slide they are on
    part_cards = {}                                                   # the cards of each part's latest page with commands
    for slide in slides_of(stem):
        for command in slide["commands"]:
            if not command["template"]:
                belongs, experiment = matcher(command), experiment_of.get(command["module"]) or experiment_name(command["module"])
                earlier.setdefault(slide["index"], set()).update(r["dir"] for r in (runs_of(experiment, runs) if experiment and belongs else []) if belongs(r["config"]))
    for slide in slides_of(stem):
        fixed_runs = set().union(*(found for index, found in earlier.items() if index < slide["index"]))      # a card with a value to choose ("--rounds R") does not show an earlier part's run as its own
        unlocked = all(settled(saved, p["id"]) for p in slide["predictions"])
        cards, seen_modules, covered = [], {}, set()
        for command in slide["commands"]:
            ref = reference.get(command["id"])
            experiment = experiment_of.get(command["module"]) or experiment_name(command["module"])
            all_runs = runs_of(experiment, runs) if experiment else []
            same = matcher(command)                                     # the command's options, with today's defaults for the rest
            belongs = (lambda config, wanted=ref["settings"], same=same: settings(config) == wanted or bool(same and same(config))) if ref else same      # also a run of a new option's default value, when the reference was built before the option existed
            matching = [r for r in all_runs if belongs is not None and belongs(r["config"]) and not (command["template"] and r["dir"] in fixed_runs)]
            seed = seed_of(command)
            exact = [r for r in matching if seed is None or r["config"].get("seed") == seed]      # a run with the card's own seed first: "the same seed on both sides" must hold
            mine = exact[-1] if exact else (matching[-1] if matching else None)
            variants = variants_of.get(command["id"], []) if command["template"] else []
            times = sorted(e["metrics"].get("seconds") for _, e in variants if isinstance(e["metrics"].get("seconds"), (int, float)))
            expected = ref["metrics"].get("seconds") if ref else (times[len(times) // 2] if times else None)
            known = ref is not None or bool(variants)
            card = {"id": command["id"], "line": command["line"], "template": command["template"], "has_reference": known, "locked": known and not settled(saved, command["predict"]), "mine": None, "reference": None, "rows": [],
                    "class_sweep": command["class_sweep"], "others": [], "others_waiting": 0,
                    "predict": command["predict"], "waiting": not settled(saved, command["predict"]),      # waiting: its question is neither answered nor skipped, so its results stay covered
                    "module": command["module"], "args": " ".join(shlex.quote(a) for a in command["args"]), "suggested": command["suggested"], "expected_seconds": expected,
                    "long": expected is not None and expected > LONG}
            card["has_runs"] = bool(all_runs)
            card["other_seed"] = seed if (mine is not None and not exact) else None
            seen_modules.setdefault(command["module"], experiment)
            if card["waiting"] and (mine or (command["template"] and all_runs)):
                covered.add(command["module"])            # an open question about this experiment: its runs are not lined up yet either
            if mine:
                card["mine"] = {"dir": mine["dir"], "metrics": mine["metrics"], "files": mine["files"], "seed": mine["config"].get("seed"), "settings": settings(mine["config"]), "when": mine["when"], "curve": curve_of(Path(mine["dir"]))}
                asked = next((q for q in slide["predictions"] if q["id"] == command["predict"]), None)
                card["compared"] = compared(asked, saved["details"].get(command["predict"], {}), mine["metrics"]) if settled(saved, command["predict"]) else None
            own = (command["id"], ref) if ref else next(((k, e) for k, e in variants if mine and settings(mine["config"]) == e["settings"]), (None, None))      # a value to choose: the reference run of the value you ran
            if own[1] and settled(saved, command["predict"]) and mine:        # the reference is shown only for what you predicted (or skipped) AND ran yourself
                folder = reference_folder(stem, *own)
                card["reference"] = {"metrics": own[1]["metrics"], "files": own[1]["files"], "settings": own[1].get("settings"), "dir": str(folder.relative_to(PROJECT)), "curve": curve_of(folder), "seed": own[1].get("seed", 0)}
                card["rows"] = compare(mine["metrics"], own[1]["metrics"])
            if ahead and command["class_sweep"] and variants:              # D7: in a follow-on, the values of a class sweep you did not run come from the reference, once you have predicted
                block = next((b for b in slide["blocks"] if command["id"] in b.get("cards", [])), {})
                asked = next((q for q in slide["predictions"] if q["id"] == command["predict"]), None)
                key = block.get("key") or ((asked or {}).get("form") or {}).get("key")
                unrun = [(k, e) for k, e in variants if not any(settings(r["config"]) == e["settings"] for r in all_runs)]
                if predicted(saved, command["predict"]) if command["predict"] else bool(matching):       # no question before it: once you have run one value yourself
                    card["others"] = [{"values": {o: v for o, v in e["values"].items() if o != "--seed"}, "seed": e.get("seed", 0), "outcome": outcome_of(e["metrics"], key)} for k, e in unrun]
                else:
                    card["others_waiting"] = len(unrun)
            cards.append(card)
        keys = {m: b["key"] for b in slide["blocks"] if b["kind"] == "sweep" and b.get("key") for m in b["modules"]}      # a sweep's key=: the number its chart shows
        for command in slide["commands"]:                     # else the number a prediction of these runs names (key=), so the panel leads with what was asked
            asked = next((q for q in slide["predictions"] if q["id"] == command.get("predict")), None)
            if ((asked or {}).get("form") or {}).get("key"):
                keys.setdefault(command["module"], asked["form"]["key"])
        side_by_side = [c for c in (safe_comparison(module, experiment, runs, keys.get(module)) for module, experiment in seen_modules.items() if experiment and module not in covered) if c]
        states = gated(slide, cards, saved, block_states(stem, slide, saved, runs), part_cards.get(slide["title"]))
        if slide["commands"]:
            part_cards[slide["title"]] = cards                         # a later page of the part with no runs of its own waits for these
        if ahead:
            revealed_rows(slide, reference, variants_of, saved, states)
        out.append({"index": slide["index"], "title": slide["title"], "unlocked": unlocked, "cards": cards, "compare": side_by_side, "blocks": states})
    for slide, live in zip(slides_of(stem), out):
        items = work_items(slide, live, saved)
        live["work"] = {"done": sum(1 for _, done in items if done), "total": len(items)}
    found = {"lab": stem, "slides": out, "predictions": saved["predictions"], "skipped": saved["skipped"], "details": saved["details"], "revisions": saved.get("revisions", {})}
    found["parts"] = parts_of(stem, slides_of(stem), out, saved)
    found["theory_closed"] = [s["anchor"] for s in closed_sections(stem, runs, found)]      # sections of the note that wait for an answer of this student
    return found


EXERCISES = ("by-hand", "discuss", "derive", "quiz")


def work_items(slide: dict, live: dict, saved: dict) -> list[tuple[int, bool]]:
    """The work of one page, each piece with its place in the page's text and whether it is done: every command run
    (its question dealt with first; with the card's own seed, or for one value of a value to choose), every row of a grid filled in,
    every prediction written or knowingly skipped, every exercise answered."""
    grids = [b for b in slide["blocks"] if b["kind"] == "grid"]
    in_grid = {c for b in grids for c in b.get("cards", [])}
    place = {c["id"]: c["place"] for c in slide["commands"]}
    items = [(place[c["id"]], bool(c["mine"]) and not c["waiting"] and (c["template"] or c["other_seed"] is None))      # a command with a value to choose: run for one value at least
             for c in live["cards"] if c["id"] not in in_grid]
    for b in grids:
        rows = (live["blocks"].get(b["id"], {}).get("saved") or {}).get("rows") or {}
        filled = sum(1 for r in rows.values() if isinstance(r, dict) and r.get("outcome"))
        items += [(b["start"], k < filled) for k in range(len(b["rows"]))]
    asked_at = {}
    for c in slide["commands"]:
        if c["predict"]:
            asked_at.setdefault(c["predict"], c["place"])
    items += [(asked_at.get(p["id"], 0), settled(saved, p["id"])) for p in slide["predictions"]]
    items += [(b["start"], bool(live["blocks"].get(b["id"], {}).get("saved"))) for b in slide["blocks"] if b["kind"] in EXERCISES]
    return items


def part_kind(title: str) -> str:
    """core: a part every pair does; extra: an optional part of the lab (Extra, a coding challenge); module: an optional module; none: a page with nothing to do."""
    if title.startswith(("Optional modules", "Module ")):
        return "module"
    if title.startswith(("Names you will meet", "Reading", "What to hand in")):
        return "none"
    if title.startswith("Extra") or "(optional" in title:
        return "extra"
    return "core"


def parts_of(stem: str, slides: list[dict], live: list[dict], saved: dict) -> list[dict]:
    """The lab's parts with work in them, in order, each with how much of it is done. A part is the pages under one
    "## " heading; the optional modules listed on one page are told apart by where each starts."""
    parts, titles = [], {m["id"]: m["title"] for m in course.modules_of((HANDOUTS / f"{stem}.md").read_text())}
    for slide, state_of in zip(slides, live):
        kind, title = part_kind(slide["title"]), re.sub(r"\s*\((?:[^()]*min[^()]*)\)$", "", slide["title"])
        heading = slide["title"]
        if kind == "core" and (slide.get("page") or "").startswith("Extra"):      # an "### Extra:" page inside a core part is optional, like an Extra part
            kind, title, heading = "extra", f"{title.split('. ')[0]} · {slide['page']}", f"{slide['title']} / {slide['page']}"
        if kind == "none":
            continue
        items = work_items(slide, state_of, saved)
        if kind == "module":
            own = re.match(r"Module (M\d+)\.", slide["title"])
            groups = {}
            for place, done in items:
                module = own.group(1) if own else next((m for start, m in reversed(slide["marks"]) if start <= place), None)
                if module:
                    groups.setdefault(module, []).append(done)
            for module, dones in groups.items():
                found = next((p for p in parts if p.get("module") == module), None)
                if found is None:
                    found = {"title": f"{module}. {titles.get(module, '')}".rstrip(". "), "kind": "module", "module": module, "slide": slide["index"], "done": 0, "total": 0}
                    parts.append(found)
                found["done"] += sum(dones)
                found["total"] += len(dones)
            continue
        found = next((p for p in reversed(parts) if p.get("heading") == heading), None)      # the pages of one part, even with an Extra page between them
        if found is None:
            found = {"title": title, "heading": heading, "kind": kind, "module": None, "slide": slide["index"], "done": 0, "total": 0}
            parts.append(found)
        for _, done in items:
            if not done and found["done"] == found["total"]:
                found["first_open"] = slide["index"]          # the page where its first missing piece is
            found["done"] += done
            found["total"] += 1
    return [p for p in parts if p["total"]]


def revealed_rows(slide: dict, reference: dict, variants_of: dict, saved: dict, states: dict) -> None:
    """D7, in a follow-on lab: a row of a class-sweep grid that the pair has not run shows the reference's result, once the pair has saved its prediction for the row.

    Only rows whose command comes from a Class sweep bullet, in a grid whose rows each run their own command. The
    prediction is the row's, and the question of the row's Predict bullet if it has one; a skipped question is not a
    prediction. Rows still waiting are listed, so that the page can say how to see them."""
    commands = {c["id"]: c for c in slide["commands"]}
    for block in slide["blocks"]:
        if block["kind"] != "grid" or not block.get("each") or not block.get("inline") or block["id"] not in states:
            continue
        rows = saved["answers"].get(block["id"], {}).get("rows", {})
        for i, cid in enumerate(block["cards"][:len(block["rows"])]):
            command = commands.get(cid)
            if not command or not command["class_sweep"]:
                continue
            variants = variants_of.get(cid, [])
            entry = reference.get(cid) or (variants[0][1] if len(variants) == 1 else None)      # a value to choose: only a seed, so one reference run
            row = rows.get(str(i), {})
            if entry is None or row.get("run"):
                continue
            if row.get("prediction") and (command["predict"] is None or predicted(saved, command["predict"])):
                states[block["id"]].setdefault("references", {})[str(i)] = {"outcome": outcome_of(entry["metrics"], block.get("key")), "seed": entry.get("seed", 0)}
            else:
                states[block["id"]].setdefault("reference_waiting", []).append(i)


def load_saved(stem: str, runs: Path) -> dict:
    path = runs / "_guide" / f"{stem}.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    out = {"predictions": saved.get("predictions", {}), "skipped": saved.get("skipped", []), "answers": saved.get("answers", {}), "details": saved.get("details", {})}
    if saved.get("revisions"):          # edits made after the result was shown, under the first prediction they revise
        out["revisions"] = saved["revisions"]
    return out


def settled(saved: dict, pid: str | None) -> bool:
    """Has the question before a command been dealt with: answered, or knowingly skipped (or there is none)?"""
    detail = saved.get("details", {}).get(pid, {})
    return pid is None or bool(saved["predictions"].get(pid, "").strip()) or pid in saved["skipped"] or detail.get("value") is not None or bool(detail.get("choice"))


def write_saved(stem: str, runs: Path, saved: dict) -> None:
    (runs / "_guide").mkdir(parents=True, exist_ok=True)
    (runs / "_guide" / f"{stem}.json").write_text(json.dumps(saved, indent=1) + "\n")


def block_of(stem: str, block_id: str) -> dict | None:
    return next((b for slide in slides_of(stem) for b in slide["blocks"] if b["id"] == block_id), None)


def ensure_file(stem: str, block_id: str) -> dict:
    """Before the page opens a block's file in the editor: create it if it is missing, so that the editor has something to open.
    Only the file a code block of this lab names, and only when it does not exist (a planted flaw is never overwritten).
    The starter is the one of the block's checker when it has one (check_rule, check_combine), otherwise a line saying what the file is for."""
    for slide in slides_of(stem):
        block = next((b for b in slide["blocks"] if b["id"] == block_id), None)
        if block is None:
            continue
        if block["kind"] not in ("editor", "implement", "diagnose") or not block.get("file"):
            return {"error": "this block has no file"}
        path = PROJECT / block["file"]
        if path.exists():
            return {"file": block["file"], "created": False}
        starter = None
        for command in slide["commands"]:
            if command["id"] in block.get("cards", []) or not block.get("cards"):
                try:
                    starter = getattr(importlib.import_module(command["module"]), "STARTER", None)
                except Exception:
                    starter = None
                if starter:
                    break
        title = (HANDOUTS / f"{stem}.md").read_text().split("\n", 1)[0].lstrip("# ").strip()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(starter or f'"""{block["file"]}: your code for the lab "{title}". Write it here, then run the command on the page."""\n')
        return {"file": block["file"], "created": True}
    return {"error": "unknown block"}


def number_typed(value: str) -> float:
    """A number as a student types it: "100,480" and "100 480" are thousands, "0,5" is a decimal comma."""
    value = value.strip().replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", value):
        value = value.replace(",", "")
    return float(value.replace(",", "."))


def submit(stem: str, runs: Path, block_id: str, data: dict) -> dict:
    """Record what a student did in a block, and check it where the block has a known answer. Answers never travel to the page before they are earned or asked for."""
    block, key = block_of(stem, block_id), load_answers(stem).get(block_id, {})
    if block is None:
        return {"error": "unknown block"}
    saved = load_saved(stem, runs)
    mine = saved["answers"].setdefault(block_id, {})
    if block["kind"] == "by-hand" and "values" in data:
        values, right = [str(v).strip() for v in data["values"]], []
        for k, value in enumerate(values):
            try:
                target, tolerance = key["answers"][k], (key.get("tolerance") or [0.01] * len(values))[k]
                right.append(abs(number_typed(value) - target) <= tolerance)
            except (ValueError, IndexError, KeyError):
                right.append(False)
        mine.update(values=values, right=right, tries=mine.get("tries", 0) + 1)
    elif block["kind"] == "quiz" and "item" in data:
        letters = key.get("answers", "")
        item, choice = int(data["item"]), str(data["choice"])
        mine.setdefault("choices", {})[str(item)] = {"choice": choice, "right": item < len(letters) and letters[item] == choice, "tries": mine.get("choices", {}).get(str(item), {}).get("tries", 0) + 1}
    elif block["kind"] == "grid" and "row" in data:
        row = mine.setdefault("rows", {}).setdefault(str(int(data["row"])), {})
        if "prediction" in data:
            row["prediction"] = data["prediction"] if isinstance(data["prediction"], list) else str(data["prediction"])
            row["predicted_at"] = time.time()
            if str(data.get("confidence", "")).isdigit():
                row["confidence"] = int(data["confidence"])
        if "outcome" in data:
            row["outcome"] = str(data["outcome"])
        if "note" in data:                                       # a short note in the pair's words on what the run showed, beside its number ("the picture is two moons, a bit blurred")
            row["note"] = str(data["note"]).strip()
        if data.get("attach"):
            if not row.get("prediction"):
                return {"error": "write this row's prediction first"}
            slide = slides_of(stem)[block["slide"]]
            row_index = int(data["row"])
            if block.get("each") and row_index >= len(block["cards"]):
                return {"error": "this row has no Run card of its own"}
            latest = runs_of_commands(slide, runs, [block["cards"][row_index]] if block.get("each") else (block["cards"] or None))
            if not latest:
                return {"error": "no run yet: run the command on this slide first"}
            run = latest[-1]
            if run["when"] < row.get("predicted_at", 0):
                return {"error": "your latest run is older than this row's prediction: make this row's change, then run"}
            grids = [b for sl in slides_of(stem) for b in sl["blocks"] if b["kind"] == "grid"]
            taken = [(b, k) for b in grids for k, other in saved["answers"].get(b["id"], {}).get("rows", {}).items()
                     if other.get("run") == run["dir"] and not (b["id"] == block_id and (k == str(int(data["row"])) or block.get("shared")))]      # a shared run answers every row of its own table
            if taken:
                where = f"row {int(taken[0][1]) + 1}" + ("" if taken[0][0]["id"] == block_id else " of another table")
                return {"error": f"your latest run is already the result of {where}: make this row's change and run again"}
            found = verdicts(run["metrics"])
            outcome = outcome_of(run["metrics"], block.get("key"))
            row.update(run=run["dir"], outcome=outcome, failed=found["failed"] if found else None)
            if found is not None and block["choices"]:
                chosen = row["prediction"] if isinstance(row["prediction"], list) else [row["prediction"]]
                if {c.lower() for c in block["choices"]} == {"passes", "fails"}:      # a prediction of the verdict as a whole
                    row["mark"] = "right" if (chosen[0].lower() == "fails") == bool(found["failed"]) else "wrong"
                else:
                    row["mark"] = mark_choice(chosen, found["failed"])
    elif block["kind"] == "implement" and "attempt" in data:
        mine.setdefault("notes", {})[str(data["attempt"])] = str(data.get("note", ""))
    elif block["kind"] == "derive" and "item" in data:
        step = mine.setdefault("steps", {}).setdefault(str(int(data["item"])), {})
        if "text" in data:
            step["text"] = str(data["text"])
        if data.get("reveal"):
            step["revealed"] = True
    else:
        if "text" in data:
            mine["text"] = str(data["text"])
        if data.get("reveal"):
            mine["revealed"] = True
        if "guide" in data:                                           # how many steps of the guided solution the student has opened
            mine["guide"] = max(int(mine.get("guide", 0)), int(data["guide"]))
    write_saved(stem, runs, saved)
    return mine


def answered(saved: dict, block_id: str) -> bool:
    """Whether a block has an answer: a saved text, numbers, a quiz choice, a grid row, a derivation step or an attempt's note. What after=<id> waits for."""
    mine = saved["answers"].get(block_id, {})
    return any(mine.get(k) for k in ("text", "values", "choices", "rows", "steps", "notes"))


def closed_sections(stem: str, runs: Path, current: dict | None = None) -> list[dict]:
    """The sections of the lab's note still closed for this student: their block has no answer yet, or for runs:<part> a card of that part has no result past its prediction."""
    waiting = [s for s in theory_sections(stem) if s["after"]]
    if not waiting:
        return []
    saved, out = load_saved(stem, runs), []
    for section in waiting:
        if section["after"].startswith("runs:"):
            part = section["after"][5:].strip()
            current = current or state(stem, runs)
            pages = [k for k, slide in enumerate(slides_of(stem)) if re.match(re.escape(part) + r"\b", slide["title"])]
            locked = bool(pages) and any(not card["mine"] or card["waiting"] for k in pages for card in current["slides"][k]["cards"])
        else:
            locked = not answered(saved, section["after"])
        if locked:
            out.append(section)
    return out


def relevant_sections(stem: str, slide: dict, closed: list = ()) -> list[str]:
    """The note's sections that concern a slide: those its text links to, and those that name its part ("Part 3", "the warm-up", "module M2"). Closed ones are left out."""
    pages = [t for t in slides_of(stem) if t["title"] == slide["title"]] if slide.get("pages", 1) > 1 else [slide]     # a part cut into pages: the sections linked from any of its pages
    text = "\n".join(b["text"] for page in pages for b in page["blocks"])
    linked = set(re.findall(rf"\]\(theory/{re.escape(stem)}\.md#([\w-]+)\)", text))
    label = re.match(r"(Part \d+|Warm-up)|Module (M\d+)", slide["title"])
    name = (label.group(1) or label.group(2)) if label else None
    shut = {s["anchor"] for s in closed}
    return [s["title"] for s in theory_sections(stem) if s["anchor"] not in shut and not s["title"].startswith(("Names you will meet", "Further reading"))
            and (s["anchor"] in linked or (name and re.search(rf"\b{re.escape(name)}\b", s["text"], re.I)))]


def gated(slide: dict, cards: list, saved: dict, states: dict, earlier: list | None = None) -> dict:
    """Mark the blocks with after= that are still folded: after=runs until every card above them has a result past its prediction; after=<id> until that block has an answer.

    On a page with no runs of its own, after=runs waits for the runs of the part's last earlier page that has some (``earlier``)."""
    for block in slide["blocks"]:
        if block.get("reveal") == "runs" and block["id"] in states and any(not card["mine"] or card["waiting"] for card in cards):
            states[block["id"]]["has_answer"] = False                # the worked answer would give the runs away
        if not block.get("after"):
            continue
        if block["after"] == "runs":
            above = [card for card, command in zip(cards, slide["commands"]) if command["place"] < block["start"]] if slide["commands"] or earlier is None else earlier
            locked = any(not card["mine"] or card["waiting"] for card in above)
        else:
            locked = not answered(saved, block["after"])
        states.setdefault(block["id"], {"saved": {}, "shown": {}, "has_answer": False})["locked"] = locked
    return states


def matcher(command: dict):
    """A test of whether a run belongs to this card: the same options, except those whose value the student chooses (`--seed S`, `--n-train N`)."""
    args = command["args"]
    free = {args[k - 1] for k, a in enumerate(args) if k and re.fullmatch(r"[A-Za-z]", a) and args[k - 1].startswith("--")}
    fixed, k = [], 0
    while k < len(args):
        if args[k] in free:
            k += 2
            continue
        fixed.append(args[k])
        k += 1
    wanted = expected_settings(command["module"], fixed)
    if wanted is None:
        return None
    loose = {f.lstrip("-").replace("-", "_") for f in free}
    keep = lambda found: {key: value for key, value in found.items() if key not in loose}
    wanted = keep(wanted)
    return lambda config: keep(settings(config)) == wanted


def seed_of(command: dict):
    """The seed a card's command asks for: its --seed, 0 by default, None when the student chooses it."""
    args = command["args"]
    if "--seed" in args:
        value = args[args.index("--seed") + 1] if args.index("--seed") + 1 < len(args) else ""
        return int(value) if value.isdigit() else None
    return 0


def runs_of_commands(slide: dict, runs: Path, ids: list | None = None) -> list[dict]:
    """Every run of the commands of a slide (or of the cards named), with the same options, oldest first."""
    found, seen = [], set()
    for command in slide["commands"]:
        if ids is not None and command["id"] not in ids:
            continue
        experiment, belongs = experiment_name(command["module"]), matcher(command)
        for r in runs_of(experiment, runs) if experiment and belongs is not None else []:
            if belongs(r["config"]) and r["dir"] not in seen:
                seen.add(r["dir"])
                found.append(r)
    return sorted(found, key=lambda r: r["when"])


def block_states(stem: str, slide: dict, saved: dict, runs: Path | None = None) -> dict:
    """For each block of a slide: what the student has done in it, and the worked answers they have asked to see."""
    key, out = load_answers(stem), {}
    for block in slide["blocks"]:
        if block["kind"] in ("implement", "diagnose") and runs is not None:      # every run of its commands is an attempt, newest first
            notes = saved["answers"].get(block["id"], {}).get("notes", {})
            if block["file"]:                                     # with a file: every run on the slide of a command given that file, wherever its card is
                mine = [r for r in runs_of_commands(slide, runs) if r["config"].get("file") == block["file"]] or runs_of_commands(slide, runs, block["cards"])
            else:
                mine = runs_of_commands(slide, runs, block["cards"])
            attempts = [{"name": Path(r["dir"]).name, "when": r["when"], "summary": (on_what(r["config"]) + summary_of(r["metrics"], 8)), "note": notes.get(Path(r["dir"]).name, "")}
                        for r in reversed(mine)]
            out[block["id"]] = {"saved": saved["answers"].get(block["id"], {}), "shown": {}, "has_answer": False, "attempts": attempts}
            if block["kind"] == "diagnose":
                out[block["id"]]["verdict"] = still_the_same(slide, runs, block["cards"])
            continue
        mine, answer, shown = saved["answers"].get(block["id"], {}), key.get(block["id"], {}), {}
        if block["kind"] == "derive":
            shown = {k: inline(answer["steps"][int(k)]) for k, step in mine.get("steps", {}).items() if step.get("revealed") and int(k) < len(answer.get("steps", []))}
        elif mine.get("revealed") and answer.get("explain"):
            shown = {"explain": inline(answer["explain"])}
        guide = answer.get("guide", [])                               # a guided solution: hints one at a time, then the worked answer
        if guide:
            shown["guide"] = [inline(step) for step in guide[: int(mine.get("guide", 0))]]
        out[block["id"]] = {"saved": mine, "shown": shown, "has_answer": bool(answer.get("explain") or answer.get("steps") or answer.get("answers")), "guide_total": len(guide)}
    return out


def skip_prediction(stem: str, runs: Path, pid: str) -> None:
    saved = load_saved(stem, runs)
    if pid not in saved["skipped"]:
        saved["skipped"].append(pid)
    (runs / "_guide").mkdir(parents=True, exist_ok=True)
    (runs / "_guide" / f"{stem}.json").write_text(json.dumps(saved, indent=1) + "\n")


def save_prediction(stem: str, runs: Path, pid: str, text: str, value=None, choice=None, confidence=None) -> None:
    """A prediction in words, with the number or choice its question asks for and a confidence from 1 to 5, each optional.
    The first prediction written is kept: once there is one (its result has been shown), a change is stored as a revision under it."""
    saved = load_saved(stem, runs)
    first = predicted(saved, pid)
    detail = {}
    try:
        detail["value"] = None if value in (None, "") else float(str(value).replace(",", "."))
    except ValueError:
        detail["value"] = None
    detail["choice"] = [str(c) for c in choice] if isinstance(choice, list) else (str(choice) if choice else None)
    detail["confidence"] = int(confidence) if str(confidence or "").isdigit() and 1 <= int(confidence) <= 5 else None
    detail = {k: v for k, v in detail.items() if v not in (None, [], "")}
    if first:
        revisions = saved.setdefault("revisions", {}).setdefault(pid, [])
        latest = revisions[-1] if revisions else {"text": saved["predictions"].get(pid, ""), "detail": saved["details"].get(pid, {})}
        if (text.strip(), detail) != (latest["text"].strip(), latest["detail"]):
            revisions.append({"text": text, "detail": detail, "when": time.time()})
        if not revisions:
            saved["revisions"].pop(pid)
        write_saved(stem, runs, saved)
        return
    saved["predictions"][pid] = text
    if detail:
        saved["details"][pid] = detail
    else:
        saved["details"].pop(pid, None)
    write_saved(stem, runs, saved)


def metric_at(metrics: dict, key: str):
    """A number of metrics.json by its key, dotted for nested ones: "final.loss" or "accuracy.0"."""
    if key in metrics:                     # a key that has dots of its own, such as "within_0.01"
        return metrics[key]
    value = metrics
    for part in key.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


def verdicts(metrics: dict) -> dict | None:
    """For a run of a checker (values "pass: ..." or "FAIL: ..."): which checks failed. None for an experiment."""
    marked = {k: v for k, v in metrics.items() if isinstance(v, str) and v.startswith(("pass", "FAIL"))}
    return {"failed": [k for k, v in marked.items() if v.startswith("FAIL")], "checks": list(marked)} if marked else None


def finite(value):
    """NaN and infinity as None: a run may write them (an untrained encoder has no loss), and a browser cannot read them in JSON."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return value


def flat(metrics: dict, prefix: str = "") -> dict:
    """Nested numbers as one level: {"energy distance": {"1 step": 0.7}} gives {"energy distance, 1 step": 0.7}."""
    out = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}, "))
        else:
            out[f"{prefix}{k}"] = v
    return out


def summary_of(metrics: dict, count: int = 4) -> str:
    """One line for a run: the checks that failed, or its first numbers."""
    found = verdicts(metrics)
    if found is not None:
        return "fails: " + ", ".join(found["failed"]) if found["failed"] else "passes every check"
    numbers = [(k, v) for k, v in flat(metrics).items() if k != "seconds" and isinstance(v, (int, float)) and not isinstance(v, bool)][:count]
    return ", ".join(f"{words(k)} {v:.3g}" if isinstance(v, float) else f"{words(k)} {v}" for k, v in numbers)


def words(key: str) -> str:
    """A metric's name as the page writes it: "best_psnr" reads "best PSNR", as label() does on the page."""
    return re.sub(r"\bmse\b", "MSE", re.sub(r"\bdb\b", "dB", re.sub(r"\bpsnr\b", "PSNR", key.replace("_", " "), flags=re.I)))


def on_what(config: dict) -> str:
    """For a run of a student's own check: which files it was run on, as a prefix of its summary."""
    targets = config.get("targets") or []
    return f"on {', '.join(targets)}: " if targets else ""


def still_the_same(slide: dict, runs: Path, ids: list) -> dict:
    """For a planted flaw that makes runs that should differ give the same numbers: do the latest runs of the cards differ now?"""
    latest = [found[-1] for found in (runs_of_commands(slide, runs, [i]) for i in ids) if found]
    if len(latest) < 2:
        return {"state": "incomplete", "runs": len(latest)}
    def numbers(r):
        return {k: v for k, v in flat(r["metrics"]).items() if k != "seconds" and isinstance(v, (int, float)) and not isinstance(v, bool)}
    first, rest = numbers(latest[0]), [numbers(r) for r in latest[1:]]
    differ = any(abs(other.get(k, v) - v) > 0.005 * max(1.0, abs(v)) for other in rest for k, v in first.items())
    return {"state": "differ" if differ else "same", "runs": len(latest)}


def mark_choice(chosen: list, failed: list) -> str:
    """A prediction of which checks fail, against the run: right, partly or wrong. "none" stands for no check."""
    said = {c for c in chosen if c != "none"}
    if said == set(failed):
        return "right"
    return "partly" if said & set(failed) else "wrong"


def compared(prediction: dict | None, detail: dict, metrics: dict) -> dict | None:
    """What the page shows next to a result: the student's number or choice, and what the run gave."""
    if not prediction or not prediction.get("form") or not detail:
        return None
    form = prediction["form"]
    if form["type"] == "number" and detail.get("value") is not None:
        run = metric_at(metrics, form["key"]) if form.get("key") else None
        if isinstance(run, (int, float)) and form.get("scale"):          # scale=100: the run writes a fraction, the student thinks in percent
            run = run * float(form["scale"])
        return {"you": detail["value"], "run": run if isinstance(run, (int, float)) else None, "unit": form.get("unit", "")}
    if form["type"] == "choice" and detail.get("choice"):
        found = verdicts(metrics)
        chosen = detail["choice"] if isinstance(detail["choice"], list) else [detail["choice"]]
        out = {"you": chosen}
        if found is not None and form.get("multi"):
            out.update(run=found["failed"] or ["none"], mark=mark_choice(chosen, found["failed"]))
        return out
    return None


LONG = 120            # seconds: an experiment the reference took longer than this for is not offered a Run button; it belongs in a terminal
RUNS: dict[str, dict] = {}
FORBIDDEN = ("--out", "--save", "--save-to")        # where results go is decided here, and nothing is written elsewhere


def check_command(stem: str, module_name: str, text: str):
    """Is this a command the page may start? Only an experiment this handout uses, with options that experiment itself accepts. Returns (arguments, problem)."""
    allowed = {c["module"] for slide in slides_of(stem) for c in slide["commands"]}
    if module_name not in allowed:
        return None, "only the experiments of this lab can be run from here"
    try:
        args = shlex.split(text)
    except ValueError:
        return None, "the options could not be read (an unclosed quote?)"
    if any(a.split("=")[0] in FORBIDDEN for a in args):
        return None, "the options --out and --save cannot be used from here; use a terminal for those"
    placeholder = [a for a in args if re.fullmatch(r"[A-Za-z]", a)]
    if placeholder:
        return None, f"replace {placeholder[0]} by a value"
    if not accepts(importlib.import_module(module_name), args):
        return None, "this experiment does not accept these options; see its --help"
    return args, None


LAB_OPTIONS = re.compile(r"^<!-- lab: (.*?) -->[ \t]*$", re.M)


def lab_options(stem: str) -> list[str]:
    """Options a handout asks for on every run started from the page: "<!-- lab: device=cpu -->" gives --device cpu."""
    found = LAB_OPTIONS.search((HANDOUTS / f"{stem}.md").read_text())
    return [w for pair in (shlex.split(found.group(1)) if found else []) for w in ("--" + pair.split("=", 1)[0], pair.split("=", 1)[1])]


def start_run(stem: str, runs: Path, module_name: str, text: str, card: str) -> dict:
    """Start one experiment as its own process, exactly as a terminal would, and keep what it prints."""
    args, problem = check_command(stem, module_name, text)
    if problem:
        return {"error": problem}
    extra = lab_options(stem)
    if module_name.startswith("dllabs.labs."):                     # the lab's own experiments only, and never against what the student typed
        args = args + [w for k in range(0, len(extra), 2) if extra[k] not in args for w in extra[k:k + 2]]
    if any(not job["done"] for job in RUNS.values()):
        return {"error": "another experiment is still running; wait for it or stop it"}
    env = {**os.environ, "PYTHONPATH": str(PROJECT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1"}
    command = [sys.executable, "-m", module_name] + args + ["--out", str(runs)]
    job = {"card": card, "line": " ".join(["python", "-m", module_name] + [shlex.quote(a) for a in args]), "output": "", "done": False, "code": None, "started": time.time(), "seconds": None}
    job["process"] = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, env=env)
    job_id = secrets.token_hex(6)
    RUNS[job_id] = job

    def follow():
        for line in job["process"].stdout:
            job["output"] = (job["output"] + line)[-20000:]                 # the end of a long log is what matters
        job["code"] = job["process"].wait()
        job["seconds"] = round(time.time() - job["started"], 1)
        job["done"] = True
    threading.Thread(target=follow, daemon=True).start()
    return {"job": job_id, "line": job["line"]}


def run_progress(job_id: str) -> dict:
    job = RUNS.get(job_id)
    if job is None:
        return {"error": "unknown run", "done": True, "output": ""}
    return {"output": job["output"], "done": job["done"], "code": job["code"], "line": job["line"], "card": job["card"], "seconds": job["seconds"] or round(time.time() - job["started"], 1)}


def stop_run(job_id: str) -> None:
    job = RUNS.get(job_id)
    if job and not job["done"]:
        job["process"].terminate()


def defaults_of(module_name: str) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):              # a checker without its file argument: no usage message in the terminal
        return settings(vars(importlib.import_module(module_name).parse_args([])))


def flags_of(module_name: str) -> tuple[dict, set]:
    """How each option of an experiment is written on the command line (dest "representation" is typed `--as`), and the
    options recorded only when given (default=SUPPRESS, such as pinn's `--until`), which the defaults do not list."""
    import argparse
    seen, original = [], argparse.ArgumentParser.parse_args
    def grab(self, *args, **kwargs):
        seen.append(self)
        return original(self, *args, **kwargs)
    argparse.ArgumentParser.parse_args = grab
    import contextlib
    import io
    try:
        with contextlib.redirect_stderr(io.StringIO()):          # a checker without its file argument: no usage message in the terminal
            importlib.import_module(module_name).parse_args([])
    finally:
        argparse.ArgumentParser.parse_args = original
    flags, hidden = {}, set()
    for action in (seen[-1]._actions if seen else []):
        long = [o for o in action.option_strings if o.startswith("--")]
        if long:
            flags[action.dest] = long[0]
            if action.default is argparse.SUPPRESS:
                hidden.add(action.dest)
    return flags, hidden


def safe_comparison(*args):
    """The side-by-side table is a help, never a reason for the page to fail: a run it cannot read leaves it out, and the rest of the page still shows."""
    try:
        return comparison(*args)
    except Exception as error:                                # noqa: BLE001
        print(f"side-by-side table left out: {type(error).__name__}: {error}", file=sys.stderr)
        return None


def comparison(module_name: str, experiment: str, runs: Path, key: str | None = None) -> dict | None:
    """All your runs of one experiment side by side: which options you changed, and the numbers each gave.

    A run repeated with the same settings (seed included) is shown once, the latest: the table compares settings, and
    three rows of one command would say nothing. With fewer than two different settings there is no table."""
    latest = {}
    for r in runs_of(experiment, runs):                      # oldest first: a later run of the same settings replaces an earlier one
        latest.pop(key_of := json.dumps(settings(r["config"]), sort_keys=True), None)
        latest[key_of] = r
    found = sorted(latest.values(), key=lambda r: r["when"])
    if len(found) < 2:
        return None
    try:
        defaults = defaults_of(module_name)
    except SystemExit:                     # a command with a required argument (the checker of "Build it" needs a file) has no defaults to compare with
        return None
    flags, hidden = flags_of(module_name)
    rows = []
    for r in found[-12:]:
        mine = settings(r["config"])
        rows.append({"dir": r["dir"], "changed": {k: v for k, v in mine.items() if (k in defaults and defaults[k] != v) or k in hidden}, "seed": r["config"].get("seed"), "settings": mine,
                     "metrics": {k: v for k, v in flat({k: v for k, v in r["metrics"].items() if not isinstance(v, dict) or len(flat(v)) <= 6}).items()
                                 if k != "seconds" and isinstance(v, (int, float)) and not isinstance(v, bool)}})      # small groups of numbers too, not long series
    varied = {}
    for row in rows:
        for k in defaults:
            value = row["changed"].get(k, defaults[k])
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                varied.setdefault(k, set()).add(value)
    numeric = sorted((k for k, values in varied.items() if len(values) >= 3), key=lambda k: -len(varied[k]))      # an option you gave at least three values: worth a chart
    changed_somewhere = sorted({k for row in rows for k in row["changed"]})
    for row in rows:                                         # every row names the value of every option that varies, defaults included, as the command writes it
        row["options"] = {flags.get(k, "--" + k.replace("_", "-")): row["settings"].get(k, defaults.get(k)) for k in changed_somewhere
                          if row["settings"].get(k, defaults.get(k)) is not None and not (row["settings"].get(k) is False and defaults.get(k) is False)}      # an option that is off (None, or a flag left out) is not written: "--freeze null", "--surface-only false" say nothing
        row["set"] = [flags.get(k, "--" + k.replace("_", "-")) for k in row["changed"]]
        del row["settings"]
    if key and not all(key in row["metrics"] for row in rows):          # a key into a long series (share_left_by_step.5000): read it from the raw numbers
        picked = [metric_at(r["metrics"], key) for r in found[-12:]]
        has = [isinstance(v, (int, float)) and not isinstance(v, bool) for v in picked]
        if sum(has) >= 2:                                           # the runs without it (another number of steps) leave the table
            rows = [dict(row, metrics={key: value, **row["metrics"]}) for row, value, ok in zip(rows, picked, has) if ok]
    common = [k for k in rows[0]["metrics"] if all(k in row["metrics"] for row in rows)]
    def spread(k):
        values = [row["metrics"][k] for row in rows]
        return (max(values) - min(values)) / (abs(sum(values) / len(values)) or 1)
    # Only the numbers every run has and that differ between them, at most six: a column per number of every run would give
    # 20+ unreadable columns, and columns that exist in one run only would be empty elsewhere.
    others = sorted([k for k in common if k != key and spread(k) > 1e-9], key=lambda k: ", " in k)      # flat() joins nested names with ", "
    if key in common:                                        # beside the sweep's number, only a run's own numbers: "by_iteration, 1", the PSNR at the start, is noise
        others = [k for k in others if ", " not in k]
    metrics = ([key] if key in common else []) + others
    metrics = metrics[:3 if key in common else 6]           # with a key, that number and two others: more long names would wrap to one word a line
    if not metrics:                                          # nothing differs between the runs: the cards above say it all
        return None
    for row in rows:
        row["metrics"] = {k: row["metrics"][k] for k in metrics}
    shown = metrics[0]                                       # the chart's number: the sweep's key, or the first number that changes
    chart = None
    if numeric and shown is not None:
        x = numeric[0]
        groups = {}
        for row in rows:                                      # one line per combination of the other options changed, not one zigzag through all runs
            label = ", ".join(f"{flags.get(k, k).lstrip('-')} {v}" for k, v in sorted(row["changed"].items()) if k != x) or "defaults"
            value = row["changed"].get(x, defaults[x])
            if isinstance(value, (int, float)) and not isinstance(value, bool):          # a run without this option (the ladder has no --only-size) is not a point of the chart
                groups.setdefault(label, []).append((value, row["metrics"][shown]))
        values = [p[0] for points in groups.values() for p in points]
        chart = None if not values else {"x_name": x, "y_name": shown, "series": [{"label": label, "x": [p[0] for p in sorted(points)], "y": [p[1] for p in sorted(points)]} for label, points in groups.items()],
                 "log": min(values) > 0 and max(values) / min(values) >= 30}
    return {"experiment": experiment, "name": module_name.split(".")[-1], "rows": rows, "metrics": metrics, "chart": chart}


def reset_plan(stem: str, runs: Path) -> dict:
    """What starting the lab again would delete: every run of this lab's experiments, the written predictions, the last question."""
    def used_by(lab):
        return {e for slide in slides_of(lab) for c in slide["commands"] if (e := experiment_name(c["module"]))} | {entry["experiment"] for entry in load_reference(lab).values()}
    shared = set().union(*(used_by(lab) for lab in PACKAGES if lab != stem))
    experiments = sorted(used_by(stem) - shared)                  # an experiment another lab also uses keeps its runs: they may belong to that lab
    folders = [runs / e for e in experiments if (runs / e).is_dir()]
    files = [f for f in (runs / "_guide" / f"{stem}.json", runs / "_guide" / "request.md") if f.exists()]
    return {"folders": [str(f) for f in folders], "files": [str(f) for f in files], "runs": sum(len([d for d in f.iterdir() if d.is_dir()]) for f in folders),
            "predictions": sum(1 for text in load_saved(stem, runs)["predictions"].values() if text.strip()),
            "answers": sum(1 for block in load_saved(stem, runs)["answers"] if answered(load_saved(stem, runs), block))}


def reset(stem: str, runs: Path) -> dict:
    """Delete what ``reset_plan`` lists. Only folders directly under the results folder are touched; the handouts, the reference and the code are not."""
    plan = reset_plan(stem, runs)
    for folder in plan["folders"]:
        if Path(folder).resolve().parent == runs.resolve():
            shutil.rmtree(folder)
    for file in plan["files"]:
        Path(file).unlink()
    course.forget_lab(runs, stem)
    return plan


def work_all(runs: Path) -> str:
    """The work of every lab with something in it, one after the other: ``work`` of each."""
    found = [text for stem in course.LABS if stem in PACKAGES and "\n## " in (text := work(stem, runs))]
    return "\n\n".join(found) if found else "# My work\n\nNothing written or run yet.\n"


GUIDE_FILES = ("request.md", "question_for_chat.md", "progress.json")


def reset_all_plan(runs: Path) -> dict:
    """What "Delete everything" removes: the runs of every lab's experiments, every lab's answers and predictions, the progress and the record.
    The assistant settings and the record of what the assistant used stay."""
    experiments = {e for lab in PACKAGES for slide in slides_of(lab) for c in slide["commands"] if (e := experiment_name(c["module"]))} | {entry["experiment"] for lab in PACKAGES for entry in load_reference(lab).values()}
    folders = [runs / e for e in sorted(experiments) if (runs / e).is_dir()]
    files = [runs / "_guide" / f"{lab}.json" for lab in PACKAGES] + [runs / "_guide" / name for name in GUIDE_FILES]
    files = [f for f in files if f.exists()]
    return {"folders": [str(f) for f in folders], "files": [str(f) for f in files], "runs": sum(len([d for d in f.iterdir() if d.is_dir()]) for f in folders),
            "predictions": sum(1 for lab in PACKAGES for text in load_saved(lab, runs)["predictions"].values() if text.strip()),
            "labs": sum(1 for lab in PACKAGES if (runs / "_guide" / f"{lab}.json").exists())}


def reset_all(runs: Path) -> dict:
    plan = reset_all_plan(runs)
    for folder in plan["folders"]:
        if Path(folder).resolve().parent == runs.resolve():          # only folders directly under the results folder
            shutil.rmtree(folder)
    for file in plan["files"]:
        Path(file).unlink()
    return plan


# ---------------------------------------------------------------- questions for an assistant

QUESTIONS = {
    "explain": "Explain what this result shows and why it comes out this way. Point me to the lines of the code that produce it.",
    "differs": "My numbers differ from the reference. Work out whether the difference matters (another seed, another machine, another setting) or whether I ran something else. Check my run's config.json against the reference settings before you answer.",
    "next": "Suggest two variations of this experiment that would test whether I have understood it. For each, give the exact command and ask me to predict the outcome before I run it. Do not run them for me.",
    "prediction": "Compare my prediction with what happened. If I was wrong, do not just correct me: ask me one question that leads me to see why.",
    "quiz": "Ask me three short questions about this part of the lab, one at a time, and wait for each answer. Do not give the answers first.",
    "feedback": "Give me feedback on my answer below. Say what is right in it, then point at the weakest step with one question. Do not write the model answer for me.",
}


# the same questions for a chat window (ChatGPT, Gemini, Claude.ai...), which cannot open the project's files
CHAT_QUESTIONS = {**QUESTIONS,
    "explain": "Explain what this result shows and why it comes out this way. The code of the experiment is below: point me to the lines that produce it.",
    "differs": "My numbers differ from the reference. Using the settings of both runs below, work out whether the difference matters (another seed, another machine, another setting) or whether I ran something else.",
    "next": "Suggest two variations of this experiment that would test whether I have understood it. For each, give the exact command (the options are in the code below) and ask me to predict the outcome before I run it."}
CHAT_RULES = ("Help me understand; do not do the lab for me. If I have not written my prediction for an experiment, do not tell me what it gives. "
              "Do not answer the lab's questions for me unless I ask about that one. When I was wrong, prefer one question that leads me to the reason over a full explanation. "
              "Use the names and symbols of the course notes below. Answer in a few short paragraphs.")


def chat_text(markdown: str) -> str:
    """Handout or note text for a chat window: no markers, figures named by their caption, links to the notes or the slides reduced to their words."""
    text = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", lambda m: f"[figure: {m.group(1)}]" if m.group(1) else "", text)
    text = re.sub(r"\[([^\]]+)\]\((?!https?:)[^)]*\)", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def experiment_code(module: str) -> str | None:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    return Path(spec.origin).read_text() if spec and spec.origin and spec.origin.endswith(".py") else None


def detail_text(detail: dict) -> str:
    """The structured part of a prediction, in words: "; number: 0.9; confidence 4 of 5"."""
    out = ""
    if detail.get("value") is not None:
        out += f"; number: {detail['value']:g}"
    if detail.get("choice"):
        out += "; chose: " + (", ".join(detail["choice"]) if isinstance(detail["choice"], list) else detail["choice"])
    if detail.get("confidence"):
        out += f"; confidence {detail['confidence']} of 5"
    return out


def work(stem: str, runs: Path) -> str:
    """Everything the student entered in a lab, as one Markdown file to hand in."""
    current, saved = state(stem, runs), load_saved(stem, runs)
    lines = [f"# {slides_of(stem)[0]['title']}: my work", "", f"Written by the guided page on {time.strftime('%Y-%m-%d %H:%M')}.", ""]
    for slide, shown in zip(slides_of(stem), current["slides"]):
        part = []
        for q in slide["predictions"]:
            text = saved["predictions"].get(q["id"], "").strip()
            if text or saved["details"].get(q["id"]) or q["id"] in saved["skipped"]:
                detail = saved["details"].get(q["id"], {})
                said = (text + detail_text(detail)).lstrip("; ") if (text or detail) else "(skipped)"
                if (text or detail) and q["id"] in saved["skipped"]:
                    said = "(written after the result) " + said
                part += [f"**Prediction.** {q['question']}", "", f"> {said}", ""]
                if saved.get("revisions", {}).get(q["id"]):
                    last = saved["revisions"][q["id"]][-1]
                    part += [f"> revised after the result: {(last['text'].strip() + detail_text(last['detail'])).lstrip('; ')}", ""]
        for card in shown["cards"]:
            if card["mine"] and not card["waiting"]:
                numbers = {k: v for k, v in card["mine"]["metrics"].items() if k != "seconds"}
                part += [f"**Run** `{card['line']}`, seed {card['mine']['seed']} (`{card['mine']['dir']}`):", ""] + [f"- {k.replace('_', ' ')}: {v}" for k, v in numbers.items()] + [""]
        for block in slide["blocks"]:
            mine, st = saved["answers"].get(block["id"], {}), shown["blocks"].get(block["id"], {})
            if block["kind"] in ("by-hand", "discuss") and (mine.get("text") or mine.get("values")):
                part += [f"**{BLOCK_KINDS[block['kind']]}** ({block['id']})", "", f"> {mine.get('text') or ', '.join(mine.get('values', []))}", ""]
            elif block["kind"] == "derive" and mine.get("steps"):
                part += [f"**Derivation** ({block['id']})", ""] + [f"{int(k) + 1}. {v.get('text', '').strip()}" for k, v in sorted(mine["steps"].items(), key=lambda kv: int(kv[0]))] + [""]
            elif block["kind"] == "quiz" and mine.get("choices"):
                part += [f"**Quiz** ({block['id']}): " + ", ".join(f"{int(k) + 1} ({v['choice']}{'' if v['right'] else ', wrong'})" for k, v in sorted(mine["choices"].items(), key=lambda kv: int(kv[0]))), ""]
            elif block["kind"] == "grid" and mine.get("rows"):
                head = block["header"][:3] if len(block["header"]) >= 3 else ["Row", "Prediction", "What happened"]
                part += [f"| {head[0]} | {head[1]} | {head[2]} |", "|---|---|---|"]
                for k, name in enumerate(block["rows"]):
                    row = mine["rows"].get(str(k), {})
                    said = ", ".join(row["prediction"]) if isinstance(row.get("prediction"), list) else row.get("prediction", "")
                    part.append(f"| {re.sub(r'<[^>]+>', '', name)} | {said} | {row.get('outcome', '')}{' (' + row['mark'] + ')' if row.get('mark') else ''}{'. ' + row['note'].replace('|', '/') if row.get('note') else ''} |")
                part.append("")
            elif block["kind"] == "implement" and st.get("attempts"):
                part += [f"**Attempts on `{block['file']}`**, oldest first:", ""] + [f"- {time.strftime('%H:%M', time.localtime(a['when']))}: {a['summary']}. {a['note']}".rstrip() for a in reversed(st["attempts"])] + [""]
        if part:
            lines += [f"## {slide['title']}", ""] + part
    return "\n".join(lines).rstrip() + "\n"


def request_body(stem: str, runs: Path, slide: dict, shown: dict, current: dict, card_id: str | None, kind: str, block_id: str | None, chat: bool) -> list[str]:
    """The question and the student's own material: the answer asked about, the predictions, the tables, the runs and the reference."""
    lines, slide_index = ["", f"**My question:** {(CHAT_QUESTIONS if chat else QUESTIONS)[kind]}", ""], slide["index"]
    asked = block_of(stem, block_id) if block_id else None
    if asked:
        mine = load_saved(stem, runs)["answers"].get(block_id, {})
        lines += ["**What I was asked:**", asked["text"].strip(), "", f"**My answer:** {mine.get('text', '').strip() or '(nothing written yet)'}", ""]
    if slide["predictions"]:
        lines.append("**What I predicted before running:**")
        lines += [f"- {p['question']}\n  My prediction: {current['predictions'].get(p['id'], '').strip() or ('(I skipped this one)' if p['id'] in current['skipped'] else '(nothing written yet)')}{detail_text(current['details'].get(p['id'], {}))}" for p in slide["predictions"]] + [""]
    for block in (b for b in slide["blocks"] if b["kind"] == "grid"):      # the rows of this part's tables: prediction, result, and the pair's note on what the run showed
        rows = current["slides"][slide_index]["blocks"].get(block["id"], {}).get("saved", {}).get("rows", {})
        filled = [(k, name, rows[str(k)]) for k, name in enumerate(block["rows"]) if rows.get(str(k))]
        if filled:
            lines.append(f"**My table** ({block['id']}), row by row:")
            lines += [f"- {re.sub(r'<[^>]+>', '', name)}: predicted {', '.join(r['prediction']) if isinstance(r.get('prediction'), list) else r.get('prediction') or '(nothing)'}; result {r.get('outcome') or '(not yet)'}{' (' + r['mark'] + ')' if r.get('mark') else ''}{'; our note: ' + r['note'] if r.get('note') else ''}" for k, name, r in filled] + [""]
    for card in shown["cards"]:
        if card_id and card["id"] != card_id:
            continue
        lines.append(f"**Command:** `{card['line']}`")
        if card["mine"] and card["waiting"]:
            lines.append("I have run it, but its result is still covered because I have neither written nor skipped my prediction. Do not tell me what it gives; ask me for my prediction instead." if chat
                         else "I have run it, but its result is still covered because I have neither written nor skipped my prediction. Do not tell me what it gave, and do not open its results folder; ask me for my prediction instead.")
        elif card["mine"]:
            lines += ([f"My run (seed {card['mine']['seed']}; settings {json.dumps(card['mine'].get('settings'))}). Its numbers:"] if chat else [f"My run is in `{card['mine']['dir']}` (seed {card['mine']['seed']}). Its numbers:"]) + ["```json", json.dumps(card["mine"]["metrics"], indent=1), "```"]
        else:
            lines.append("I have not run it yet." if not card["template"] else "This one has a value I choose myself.")
        if card["reference"]:
            lines += ([f"The reference run of the course (seed {card['reference']['seed']}; settings {json.dumps(card['reference'].get('settings'))}) gave:"] if chat else [f"The reference run (pictures in `{card['reference']['dir']}`) gave:"]) + ["```json", json.dumps(card["reference"]["metrics"], indent=1), "```"]
            different = [r for r in card["rows"] if r["verdict"] == "differs"]
            if different:
                lines.append("Numbers that differ by more than 10%: " + ", ".join(f"{r['key']} (mine {r['mine']}, reference {r['reference']})" for r in different))
        elif card["has_reference"]:
            lines.append("The reference result is still hidden from me, because I have not yet written my prediction or not yet run this command. Do not tell me what it is" + ("." if chat else ", and do not run the command for me."))
        code = chat and kind in ("explain", "differs", "next") and card_id and experiment_code(card["module"])
        if code:
            lines += [f"The code of the experiment (`{card['module']}`):", "```python", code.strip(), "```"]
        lines.append("")
    for group in shown["compare"]:
        lines.append(f"**All my runs of `{group['name']}`** (options I changed from the defaults, then the numbers):")
        lines += [f"- {row['changed'] or 'defaults'}, seed {row['seed']}: {json.dumps(row['metrics'])}" + ("" if chat else f"  (`{row['dir']}`)") for row in group["rows"]] + [""]
    return lines


def chat_request(stem: str, runs: Path, slide: dict, shown: dict, current: dict, card_id: str | None, kind: str, block_id: str | None) -> str:
    """The question, self-contained, for a chat window: see ``request``."""
    lab = slides_of(stem)[0]["title"]
    lines = [f'I am a student in a university course on deep learning, working through the lab "{lab}", part "{slide["title"]}"' + (f', page "{slide["page"]}"' if slide.get("page") else "") + '. '
             "The lab runs small experiments on my computer; you cannot see its files, so everything you need is below.", CHAT_RULES, "",
             "## This part of the lab, as I see it", ""]
    lines.append("\n\n".join(chat_text(b["text"]) for b in slide["blocks"] if not shown["blocks"].get(b["id"], {}).get("locked") and chat_text(b["text"])))       # what is still folded for me stays out
    if theory_text(stem) is not None:
        closed = closed_sections(stem, runs, current)
        wanted = set(relevant_sections(stem, slide, closed))
        notes = [sec for sec in theory_sections(stem) if sec["title"] in wanted]
        if notes:
            lines += ["", "## From the course notes for this lab", ""]
            for sec in notes:
                lines += [f"### {sec['title']}", chat_text(sec["text"]), ""]
        if closed:
            lines.append("Topics of this lab I have not reached yet (do not explain them unless I ask): " + ", ".join(sec["title"] for sec in closed) + ".")
    lines += request_body(stem, runs, slide, shown, current, card_id, kind, block_id, chat=True)
    text = "\n".join(lines).strip() + "\n"
    (runs / "_guide").mkdir(parents=True, exist_ok=True)
    (runs / "_guide" / "question_for_chat.md").write_text(text)          # in case the browser may not copy
    return text


def request(stem: str, runs: Path, slide_index: int, card_id: str | None, kind: str, block_id: str | None = None, chat: bool = False) -> str:
    """The text handed to an assistant: the question, where we are in the lab, and the numbers on both sides.
    For an assistant working in this project it names the files to read, and is also written to runs/_guide/request.md.
    With ``chat``, it is self-contained, to paste into a chat window that cannot see the project: the part's text as the
    student sees it, the open sections of the theory note that concern it, and the code of the experiment, with no paths."""
    slides, current = slides_of(stem), state(stem, runs)
    slide, shown = slides[slide_index], current["slides"][slide_index]
    if chat:
        return chat_request(stem, runs, slide, shown, current, card_id, kind, block_id)
    lines = [f"I am a student working through {stem.replace('_', ' ')} of the dl-labs project, part \"{slide['title']}\".",
             "Follow the rules for assistants in AGENTS.md at the top of the project. The lab has questions to work out by hand and questions to discuss: do not answer them for me, even if my numbers make it easy, unless I ask about that question."]
    if theory_text(stem) is not None:
        lines.append(f"The background of this lab, with the standard names, definitions and notation the course uses, is in `handouts/theory/{stem}.md`. Read the sections you need before explaining, use the same names and symbols, and point me to the section when it helps. The note never gives the lab's results; do not add them.")
        closed = closed_sections(stem, runs, current)
        relevant = relevant_sections(stem, slide, closed)
        if relevant:
            lines.append("Most relevant sections for this part: " + "; ".join(relevant) + ".")
        if closed:
            lines.append("Sections still closed for me: " + ", ".join(s["title"] for s in closed) + "; do not explain their content unless I ask about it.")
    if glossary_text() is not None:
        lines.append("The course-wide vocabulary, one line per term with links to the notes, is in `handouts/theory/glossary.md`.")
    lines += request_body(stem, runs, slide, shown, current, card_id, kind, block_id, chat=False)
    text = "\n".join(lines).strip() + "\n"
    (runs / "_guide").mkdir(parents=True, exist_ok=True)
    (runs / "_guide" / "request.md").write_text(text)
    return text


# ---------------------------------------------------------------- the page

PAGE = r"""<!doctype html><html lang="en" data-bs-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="__ASSETS__/bootstrap.min.css"><link rel="stylesheet" href="__ASSETS__/bootstrap-icons.min.css"><link rel="stylesheet" href="__ASSETS__/katex.min.css"><link rel="stylesheet" id="hljs-theme" href="__ASSETS__/hljs-light.min.css">
<style>
body{font-size:1.02rem}.module-flash{background:var(--bs-warning-bg-subtle);transition:background .4s;border-radius:.3rem}.route{margin:1rem 0 1.2rem}.route-row{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;margin-bottom:.55rem}.route-label{min-width:15.5rem;font-size:.9rem;font-weight:600;color:var(--bs-secondary-color)}.route-label .bi{margin-right:.25rem}.route-chip{display:inline-block;padding:.2rem .65rem;border-radius:1rem;font-size:.88rem;text-decoration:none;border:1px solid var(--bs-primary-border-subtle)}.route-chip.today{background:var(--bs-primary-bg-subtle);color:var(--bs-primary-text-emphasis)}.route-chip.later{border-color:var(--bs-border-color);color:var(--bs-secondary-color)}.route-chip:hover{filter:brightness(.95)}.route-note{font-size:.88rem;color:var(--bs-secondary-color)}.route-ahead{flex-wrap:nowrap;align-items:baseline;margin-top:.4rem}.route-ahead .route-label{flex:0 0 15.5rem}.route-text{font-size:.9rem}.sidebar .when-home,.sidebar .when-extra{opacity:.7}.sidebar{position:sticky;top:57px;height:calc(100vh - 57px);overflow:auto}.sidebar .list-group-item{border:0;border-radius:.5rem;padding:.45rem .7rem;font-size:.93rem}
.content{max-width:900px}.content h1{font-size:1.9rem;font-weight:650}.content p{line-height:1.65}.content ul{padding-left:1.2rem}.content li{margin:.3rem 0}
.blk p>strong:first-child{font-size:1.08rem}li.step.said{display:block;margin-left:-1.2rem}li.step.said>div:first-child{margin-bottom:.5rem}li.step.said .cell-slot{margin-left:0}
li.step{list-style:none;display:flex;gap:.7rem;align-items:flex-start;margin:.7rem 0 .7rem -1.2rem}li.step>.badge{min-width:5.6rem;margin-top:.2rem;font-weight:600}
li.predict{background:var(--bs-primary-bg-subtle);border-radius:.6rem;padding:.7rem .8rem}.tex{white-space:nowrap}code{font-size:.86em}
.cmd{font-family:var(--bs-font-monospace);font-size:.86rem;overflow-wrap:anywhere}.pair img{width:auto;max-width:100%;max-height:36rem;display:block;border:1px solid var(--bs-border-color);border-radius:.4rem;background:#fff;cursor:zoom-in}div.pair:not(.row) img{max-height:28rem}
.pair figcaption{font-size:.78rem}.numbers td,.numbers th{padding:.2rem .6rem}.answer .md>:last-child{margin-bottom:0}.answer .md{line-height:1.6}.answer .turn{font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}
.blk{margin:0 0 1.4rem}.blk-tag{font-size:.72rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--bs-secondary-color);margin-bottom:.3rem}
.blk-grid{border-left:4px solid var(--bs-primary)}.blk-implement{border-left:4px solid var(--bs-success)}.grid-tbl td{vertical-align:top}.grid-tbl .btn{padding:.05rem .4rem;font-size:.78rem}.pick .btn{margin:0 .2rem .2rem 0}
.blk-by-hand,.blk-discuss,.blk-derive,.blk-quiz,.blk-explore,.blk-editor,.blk-sweep,.blk-grid,.blk-implement,.blk-diagnose{border-left:4px solid var(--bs-border-color);padding:.1rem 0 .1rem 1rem}
.gstep{display:flex;gap:.8rem;padding:.8rem 0;border-top:1px solid var(--bs-border-color)}.gstep:first-child{border-top:0;padding-top:.2rem}.gnum{flex:0 0 1.8rem;height:1.8rem;border-radius:50%;background:var(--bs-tertiary-bg);display:grid;place-items:center;font-weight:600;font-size:.85rem}.gnum.done{background:var(--bs-success-bg-subtle);color:var(--bs-success)}
.gbody{flex:1;min-width:0;display:flex;flex-direction:column;gap:.5rem}.gresult{background:var(--bs-tertiary-bg);border-radius:.5rem;padding:.4rem .7rem}.gshared{border-top:1px solid var(--bs-border-color);padding-top:.7rem}
.blk-grid{border-left-color:var(--bs-primary)}.blk-implement{border-left-color:var(--bs-success)}.blk-next{border-left:4px solid var(--bs-success);padding:.1rem 0 .1rem 1rem;margin-top:2rem}
.blk-by-hand{border-left:4px solid var(--bs-info)}.blk-discuss{border-left:4px solid var(--bs-warning)}.blk-derive{border-left:4px solid var(--bs-secondary)}.blk-quiz{border-left:4px solid var(--bs-success)}.blk-explore{border-left:4px solid var(--bs-primary)}.blk-editor{border-left:4px solid var(--bs-dark)}
.blk.gated>:not(.gate){display:none!important}.blk:not(.gated)>.gate{display:none}.gate{padding:.1rem 0}.blk.gated{border-left-color:transparent!important}.blk.gated-more{display:none!important}.blk.unknown{display:none!important}
.block-ui{margin-top:.8rem}.guided{margin-top:.6rem}.gstep{display:flex;gap:.6rem;align-items:flex-start;margin:.35rem 0}.gnum{flex:0 0 1.5rem;height:1.5rem;border-radius:50%;background:var(--bs-primary-bg-subtle);color:var(--bs-primary-text-emphasis);font-size:.8rem;display:flex;align-items:center;justify-content:center;margin-top:.1rem}
ol.stepper>li{margin-bottom:.4rem}ol.stepper>li.latest{animation:stepin .35s ease}@keyframes stepin{from{opacity:0;transform:translateY(4px)}to{opacity:1}}.stepper-bar{margin:-.2rem 0 1rem 0}
.pagesteps{display:flex;flex-wrap:wrap;gap:.35rem .9rem;margin:-.4rem 0 1.2rem 0;font-size:.9rem}.pagesteps:empty{display:none}.pstep{display:flex;align-items:center;gap:.4rem;text-decoration:none;color:var(--bs-secondary-color)}.pstep .pnum{width:1.5rem;height:1.5rem;border-radius:50%;border:1px solid var(--bs-border-color);display:flex;align-items:center;justify-content:center;font-size:.8rem}.pstep.past .pnum{background:var(--bs-secondary-bg)}.pstep.on{color:var(--bs-body-color);font-weight:600}.pstep.on .pnum{background:var(--bs-primary);border-color:var(--bs-primary);color:#fff}
.pagenext{margin:2rem 0 1rem 0;display:flex;justify-content:flex-end}.list-group-item.subpage{padding-left:2.2rem;font-size:.9rem}.list-group-item.part-open{font-weight:600}.worked{background:var(--bs-tertiary-bg);border-radius:.5rem;padding:.6rem .8rem;margin-top:.5rem}.quiz-q{margin-bottom:1rem}.quiz-q .btn{text-align:left}
.waitbox{background:var(--bs-primary-bg-subtle);border-radius:.6rem;padding:.8rem .9rem;margin-bottom:1rem}.mine-said{border-left:3px solid var(--bs-primary);padding:.2rem 0 .2rem .8rem}.cell-slot{margin:.8rem 0 1.2rem}.cell-slot .card{margin-bottom:.8rem!important}li.step .cell-slot{margin-left:-6.3rem}@media (max-width:700px){li.step .cell-slot{margin-left:0}}.waitbox .tex{white-space:nowrap}
.console{background:#16181d;color:#d8dee9;border-radius:.4rem;padding:.6rem .8rem;font-size:.8rem;max-height:260px;overflow:auto;white-space:pre-wrap;margin:0}.runline .input-group-text{font-size:.78rem}.runline input{font-size:.84rem}
.theory{--bs-offcanvas-width:min(720px,100vw)}@media (min-width:1200px){:root{--tw:min(720px,45vw)}.theory{--bs-offcanvas-width:var(--tw)}body.theory-side .sidebar{display:none!important}body.theory-side main{width:100%!important;padding-right:calc(var(--tw) + .75rem)}body.theory-side .navbar>.container-fluid{padding-right:calc(var(--tw) + .75rem)}}      /* wide screens: the panel sits beside the slide, which narrows (the parts list hides); narrower ones keep the overlay */.theory h1{font-size:1.5rem}.theory h2{font-size:1.25rem;margin-top:1.8rem;scroll-margin-top:.5rem}.theory h3{font-size:1.08rem;margin-top:1.2rem}.theory .katex-display{overflow-x:auto;overflow-y:hidden}.theory .flash{background:var(--bs-warning-bg-subtle);border-radius:.3rem}
.theory img.tfig{display:block;max-width:100%;height:auto;margin:.8rem auto;background:#fff;padding:.6rem;border-radius:.5rem;border:1px solid var(--bs-border-color);cursor:zoom-in}
.tsec.closed>.tbody{display:none}.tsec:not(.closed)>.tgate{display:none}.tgate{border:1px dashed var(--bs-border-color);border-radius:.6rem;padding:.6rem .8rem;margin:.4rem 0 1rem}#theorytabs .nav-link{padding:.2rem .7rem;font-size:.9rem}
.assist-off .askzone{display:none!important}.hfig{margin:.6rem 0 1rem}.hfig img{display:block;max-width:100%;height:auto;background:#fff;padding:.5rem;border-radius:.5rem;border:1px solid var(--bs-border-color);cursor:zoom-in}.chart-box{position:relative;height:210px}audio{width:100%}#bigimg{max-width:100%;background:#fff;padding:.5rem;border-radius:.4rem}
</style></head><body>
<nav class="navbar sticky-top bg-body border-bottom py-1"><div class="container-fluid gap-2 flex-nowrap">
 <button class="btn btn-outline-secondary d-lg-none" data-bs-toggle="offcanvas" data-bs-target="#menu" aria-label="Parts"><i class="bi bi-list"></i></button>
 <a class="btn btn-outline-secondary" id="home" href="/" title="All the labs"><i class="bi bi-grid-3x3-gap"></i><span class="d-none d-md-inline ms-1">All labs</span></a>
 <span class="navbar-brand fw-semibold text-truncate me-auto" id="brand"></span>
 <button class="btn btn-outline-secondary" id="theorybtn" title="Background, definitions and standard names for this lab"><i class="bi bi-book"></i><span class="d-none d-md-inline ms-1">Theory</span></button>
 <a class="btn btn-outline-secondary text-nowrap position-relative" id="whobox" href="/settings" title="Settings: the assistant, your work, starting again"><i class="bi bi-gear"></i><span class="d-none d-md-inline ms-1">Settings</span><span class="position-absolute top-0 start-100 translate-middle p-1 bg-warning border border-light rounded-circle d-none" id="whodot"></span></a>
 <div class="btn-group btn-group-sm"><button class="btn btn-outline-secondary" id="prev" aria-label="Previous"><i class="bi bi-chevron-left"></i></button><button class="btn btn-outline-secondary" id="next" aria-label="Next"><i class="bi bi-chevron-right"></i></button></div>
</div></nav>
<div class="offcanvas offcanvas-start" tabindex="-1" id="menu"><div class="offcanvas-header"><h5 class="offcanvas-title">Parts</h5><button class="btn-close" data-bs-dismiss="offcanvas"></button></div><div class="offcanvas-body"><div class="list-group" id="parts2"></div><hr><div class="labacts small"><a class="d-block py-1 text-body-secondary text-decoration-none" data-work href="#"><i class="bi bi-download me-1"></i> Save my work</a><a class="d-block py-1 text-body-secondary text-decoration-none" href="#" data-reset><i class="bi bi-arrow-counterclockwise me-1"></i> Start this lab again</a></div></div></div>
<div class="offcanvas offcanvas-end theory" tabindex="-1" id="theory" data-bs-scroll="true" data-bs-backdrop="false"><div class="offcanvas-header border-bottom py-2"><h5 class="offcanvas-title"><i class="bi bi-book me-1"></i> Theory</h5><ul class="nav nav-pills ms-3 me-auto d-none" id="theorytabs"><li class="nav-item"><button class="nav-link active" data-tab="lab">This lab</button></li><li class="nav-item"><button class="nav-link" data-tab="glossary">Glossary</button></li></ul><button class="btn-close" data-bs-dismiss="offcanvas" aria-label="Close"></button></div><div class="offcanvas-body content" id="theorybody"><div id="theorytext"></div><div id="glossarytext" class="d-none"></div></div></div>
<div class="container-fluid"><div class="row">
 <aside class="col-lg-3 col-xl-2 d-none d-lg-block border-end sidebar py-3"><div class="list-group" id="parts"></div><hr><div class="labacts small"><a class="d-block py-1 text-body-secondary text-decoration-none" data-work href="#"><i class="bi bi-download me-1"></i> Save my work</a><a class="d-block py-1 text-body-secondary text-decoration-none" href="#" data-reset><i class="bi bi-arrow-counterclockwise me-1"></i> Start this lab again</a></div></aside>
 <main class="col-lg-9 col-xl-10 py-4"><div class="content mx-auto px-1"><div class="progress mb-3" style="height:4px"><div class="progress-bar" id="bar"></div></div><h1 id="title"></h1><div id="pagesteps" class="pagesteps"></div><div id="text"></div><div id="cards" class="mt-4"></div></div></main>
</div></div>
<div class="modal fade" id="zoom" tabindex="-1"><div class="modal-dialog modal-xl modal-dialog-centered"><div class="modal-content"><div class="modal-header py-2"><span class="small" id="zoomcap"></span><button class="btn-close" data-bs-dismiss="modal"></button></div><div class="modal-body text-center"><img id="bigimg" alt=""></div></div></div></div>
<div class="modal fade" id="asksetup" tabindex="-1"><div class="modal-dialog modal-dialog-centered"><div class="modal-content"><div class="modal-header"><h5 class="modal-title"><i class="bi bi-robot me-1"></i> Choose your assistant first</h5><button class="btn-close" data-bs-dismiss="modal"></button></div>
<div class="modal-body"><p>This button asks an AI assistant installed on this computer to read your work and answer. It runs under <strong>your own account</strong>: every answer uses your tokens or credits, more with a stronger model or more reasoning.</p><p class="mb-0">Choose once, on the settings page, which assistant and which model it may use. You can also copy the question and paste it into any chat yourself, or turn the assistant off: the lab works without it.</p></div>
<div class="modal-footer"><button class="btn btn-outline-secondary me-auto" data-setup="off">Turn it off</button><button class="btn btn-outline-primary" data-setup="copy">Copy the question</button><a class="btn btn-primary" data-setup="open" href="/settings">Open the settings</a></div></div></div></div>
<div class="modal fade" id="resetbox" tabindex="-1"><div class="modal-dialog modal-dialog-centered"><div class="modal-content"><div class="modal-header"><h5 class="modal-title">Start this lab again?</h5><button class="btn-close" data-bs-dismiss="modal"></button></div><div class="modal-body" id="resettext"></div><div class="modal-footer"><button class="btn btn-secondary" data-bs-dismiss="modal">Keep everything</button><button class="btn btn-danger" id="resetgo">Delete and start again</button></div></div></div></div>
<div class="toast-container position-fixed bottom-0 start-50 translate-middle-x p-3"><div class="toast text-bg-dark" id="toast"><div class="toast-body" id="toastbody"></div></div></div>
<script src="__ASSETS__/bootstrap.bundle.min.js"></script><script src="__ASSETS__/katex.min.js"></script><script src="__ASSETS__/markdown-it.min.js"></script><script src="__ASSETS__/highlight.min.js"></script><script src="__ASSETS__/chart.umd.js"></script>
<script>
const SLIDES = __SLIDES__, THEORY = __THEORY__, GATES = __GATES__, GLOSSARY = __GLOSSARY__, FIGURES = "__FIGURES__", STEM = "__STEM__", LIVE = __LIVE__, ASSETS = "__ASSETS__", TOKEN = "__TOKEN__", BASE = "__BASE__", AHEAD = __AHEAD__, NEXT = __NEXT__, WIDGET_DATA = __WIDGET_DATA__, PRESENT = __PRESENT__;
const cmdWords = line => esc(line).split(' ').map(w => `<span class="text-nowrap">${w}</span>`).join(' ');   // a long command wraps between its words, never inside one ("--runs")
const post = async (url, body) => { const r = await fetch(url, {method: 'POST', headers: {'X-Guide-Token': TOKEN}, body: JSON.stringify(body)}); if (r.status === 403){ stalePage(); throw new Error('this page is out of date'); } return r; };
function backTo(from){                  /* after a jump to a module: one button back to where the student was */
  document.getElementById('backpill')?.remove(); const s = SLIDES[from], d = document.createElement('button'); d.id = 'backpill'; d.className = 'btn btn-primary shadow position-fixed bottom-0 start-50 translate-middle-x mb-3'; d.style.zIndex = 1500;
  d.innerHTML = '<i class="bi bi-arrow-left"></i> Back to ' + esc(s.page || s.title); d.onclick = () => { d.remove(); go(from); }; document.body.appendChild(d); }
function openModule(name){              /* "module M9": its own slide ("Module M9. ..."), or its item in the list of optional modules */
  const own = SLIDES.findIndex(s => s.title.startsWith('Module ' + name + '.') || s.title.startsWith(name + '.'));
  const list = SLIDES.findIndex(s => /^Optional modules/.test(s.title));
  const k = own >= 0 ? own : list; if (k < 0) return; const from = at; if (from !== k) backTo(from); go(k); if (own >= 0) return;
  setTimeout(() => { const item = [...$('text').querySelectorAll('li')].find(li => (li.querySelector('strong') || li).textContent.trim().startsWith(name + '.')); if (!item) return;
    item.scrollIntoView({behavior: 'smooth', block: 'center'}); item.classList.add('module-flash'); setTimeout(() => item.classList.remove('module-flash'), 2500); }, 80); }
function stalePage(){ if (document.getElementById('stalebox')) return; const d = document.createElement('div'); d.id = 'stalebox'; d.className = 'alert alert-warning shadow d-flex flex-wrap gap-2 align-items-center position-fixed bottom-0 start-50 translate-middle-x mb-3'; d.style.zIndex = 2000; d.style.maxWidth = '40rem';      /* the server refused a change: this page was opened before the guide was restarted in another way */
  d.innerHTML = '<i class="bi bi-exclamation-triangle"></i><div class="flex-grow-1">This page is out of date, so that change was <strong>not saved</strong>. Copy anything you typed and have not saved, then reload the page.</div><button class="btn btn-sm btn-warning" onclick="location.reload()">Reload</button>'; document.body.appendChild(d); }
const reopened = {};               // cells whose answer is being changed
const wforms = {};               // the number, choice and confidence of a prediction being written, by its id
const edits = {}, logs = {}, waits = {};      // what you typed into a command line, what each card's last run printed, and answers being written while a run goes on
let running = null;               // {job, place} while an experiment started from this page is running
const queued = [];                 // runs asked for while another runs: {place, module, args}, started in turn
let at = Number(location.hash.slice(1)) || 0, state = null, drawn = '';
const answers = {};      // per place on a slide: {assistant, label, text, done, error, session, turns}
const charts = [];
const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const md = window.markdownit({html: false, linkify: false, breaks: false});
const dark = window.matchMedia('(prefers-color-scheme: dark)');
function theme(){ document.documentElement.dataset.bsTheme = dark.matches ? 'dark' : 'light'; $('hljs-theme').href = ASSETS + (dark.matches ? '/hljs-dark.min.css' : '/hljs-light.min.css'); }
theme(); dark.addEventListener('change', () => { theme(); drawn = ''; show(); });
function toast(t){ $('toastbody').textContent = t; bootstrap.Toast.getOrCreateInstance($('toast'), {delay: 2600}).show(); }
async function copy(text, what, file){ try { await navigator.clipboard.writeText(text); toast(what + ' copied' + (file ? ': paste it into any chat' : '')); } catch { toast(file ? 'Could not copy; the text is in ' + file : 'Could not copy'); } }
function fmt(v){ if (Array.isArray(v) && !v.length) return 'none'; if (Array.isArray(v) && v.every(x => typeof x === 'number')) return v.length <= 6 ? v.map(fmt).join(', ') : `${fmt(v[0])}, ${fmt(v[1])}, &hellip;, ${fmt(v[v.length - 1])} <span class="text-body-secondary">(${v.length} values)</span>`;
  return typeof v === 'number' ? short(v) : esc(typeof v === 'string' ? v : JSON.stringify(v)); }
function short(v){        // at most three significant digits; very small or very large numbers as 5.02e-6
  if (!Number.isFinite(v)) return String(v);
  if (Number.isInteger(v) && Math.abs(v) < 1e9) return v.toLocaleString('en');      // an exact count stays whole
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2).replace(/\.?0+e/, 'e').replace('e+', 'e');
  const r = Number(v.toPrecision(3));
  return Math.abs(r) >= 1000 ? r.toLocaleString('en') : String(r); }
const LOWER_BETTER = /loss|error|distance|energy|off[ _]the[ _]data|off[ _]data|steps[ _]to[ _]solve|until[ _]solved|perplexity|bits/i, HIGHER_BETTER = /accuracy|psnr|(^|[ _])db$|_db|r2|valid|reache|recognisable|whole[ _]strings|single[ _]tokens|quality|on[ _]the[ _]data[ _]and[ _]new/i, NO_DIRECTION = /group[ _]distance|between[ _]groups|of[ _]data$|distance[ _]to/i;      // "distance to the smallest solution" describes where a run ended, not how good it is
function ranks(name, values){        // per row: 1 for the best value of a column, 2 for the second; nothing when the column has no known direction, or most rows tie
  const lower = LOWER_BETTER.test(name) && !NO_DIRECTION.test(name), higher = HIGHER_BETTER.test(name) && !NO_DIRECTION.test(name);
  const xs = values.map(v => typeof v === 'number' && Number.isFinite(v) ? Number(v.toPrecision(3)) : null), have = xs.filter(x => x !== null);
  if ((!lower && !higher) || lower === higher || have.length < 3) return values.map(() => 0);
  const distinct = [...new Set(have)].sort((a, b) => lower ? a - b : b - a), tiny = x => lower && Math.abs(x) < 1e-6;
  if (have.filter(x => x === distinct[0] || (tiny(x) && tiny(distinct[0]))).length > have.length / 2) return values.map(() => 0);
  return xs.map(x => x === null ? 0 : x === distinct[0] ? 1 : x === distinct[1] ? 2 : 0); }
function cell(v, rank){ return `<td class="text-end${rank === 1 ? ' fw-bold' : rank === 2 ? ' text-decoration-underline' : ''}"${rank ? ` title="${rank === 1 ? 'best' : 'second best'} in this column"` : ''}>${fmt(v)}</td>`; }
function compareTable(rows, cols){        // rows: [[name, {col: value}]]; best value of each column in bold, second underlined
  const marks = Object.fromEntries(cols.map(c => [c, ranks(c, rows.map(r => r[1][c]))]));
  return `<div class="table-responsive"><table class="table table-sm numbers w-auto mb-2"><thead><tr><th></th>${cols.map(c => `<th class="text-end">${label(c)}</th>`).join('')}</tr></thead><tbody>` + rows.map((r, i) => `<tr><td>${label(r[0])}</td>${cols.map(c => cell(r[1][c], marks[c][i])).join('')}</tr>`).join('') + '</tbody></table></div>'; }
function label(k){ const s = String(k).replace(/_/g, ' ').replace(/\bpsnr\b/gi, 'PSNR').replace(/\bdb\b/g, 'dB').replace(/\bmse\b/g, 'MSE'); return esc(s.charAt(0).toUpperCase() + s.slice(1)); }      // PSNR, dB and MSE as they are written, not "Psnr", "Fit db"
function metricName(k){ return label(String(k).replace(/([A-Za-z_])\.(?=\S)/g, '$1, ')); }      // by_iteration.200: "By iteration, 200"; two_throws.0.01 keeps its number
function file(dir, name){ return BASE + '/file?path=' + encodeURIComponent(dir + '/' + name); }
function typeset(root){ for (const e of root.querySelectorAll('.tex')){ try { katex.render(e.dataset.tex, e, {throwOnError: true}); } catch { e.outerHTML = '<code>' + esc(e.textContent) + '</code>'; } }
  for (const e of root.querySelectorAll('pre code')) hljs.highlightElement(e); }
function rich(text){                                        // an assistant's answer: Markdown, formulas between dollar signs, and a folded list of what it looked at
  const looked = []; text = text.replace(/^\[([a-z]+): ([^\]\n]*)\]$/gm, (m, tool, what) => { looked.push(what); return ''; }).replace(/\n{3,}/g, '\n\n');
  const maths = []; text = text.replace(/\$\$([^$]+)\$\$|\$([^$\n]+)\$/g, (m, block, inl) => { maths.push([block || inl, !!block]); return 'MATHPLACE' + (maths.length - 1) + 'X'; });
  let h = md.render(text).replace(/MATHPLACE(\d+)X/g, (m, k) => { try { return katex.renderToString(maths[k][0], {displayMode: maths[k][1], throwOnError: true}); } catch { return '<code>' + esc(maths[k][0]) + '</code>'; } });
  if (looked.length) h = `<details class="small text-body-secondary mb-2"><summary>Looked at ${looked.length} file${looked.length > 1 ? 's' : ''}</summary>${looked.map(esc).join('<br>')}</details>` + h;
  return h; }
function media(dir, name, caption){ const u = file(dir, name);
  if (name.endsWith('.wav')) return `<figure class="mb-2"><audio controls src="${u}"></audio><figcaption class="text-body-secondary">${caption} &middot; ${esc(name)}</figcaption></figure>`;
  return `<figure class="mb-2"><img src="${u}" data-zoom="${esc(caption + ' · ' + name)}" alt="${esc(name)}"><figcaption class="text-body-secondary">${caption} &middot; ${esc(name)}</figcaption></figure>`; }
function numbers(m){                 // a run's numbers: plain ones in a list, a group of numbers as rows, groups with the same keys as one table
  const plain = [], groups = [];
  for (const [k, v] of Object.entries(m)) if (k !== 'seconds') (v && typeof v === 'object' && !Array.isArray(v) ? groups : plain).push([k, v]);
  let h = plain.length ? '<table class="table table-sm numbers w-auto mb-2"><tbody>' + plain.map(e => `<tr><td>${label(e[0])}</td><td class="text-end fw-semibold">${e[1] === null ? (/at[ _]step$/.test(e[0]) ? 'never' : '&ndash;') : fmt(e[1])}</td></tr>`).join('') + '</tbody></table>' : '';
  const flatGroup = v => Object.values(v).every(x => x === null || typeof x !== 'object'), keys0 = groups.length ? JSON.stringify(Object.keys(groups[0][1])) : '';
  if (groups.length > 1 && groups.every(([, v]) => flatGroup(v) && JSON.stringify(Object.keys(v)) === keys0)){      // several runs or models with the same numbers: one row each, so they can be compared
    return h + compareTable(groups, Object.keys(groups[0][1])); }
  for (const [k, v] of groups){ const rows = Object.entries(v), inner = rows.every(r => r[1] && typeof r[1] === 'object' && !Array.isArray(r[1])), cols = inner && rows.length ? Object.keys(rows[0][1]) : [];
    if (inner && rows.every(r => JSON.stringify(Object.keys(r[1])) === JSON.stringify(cols)))
      h += `<div class="small fw-semibold mt-1">${label(k)}</div>` + compareTable(rows, cols);
    else h += `<div class="small fw-semibold mt-1">${label(k)}</div><table class="table table-sm numbers w-auto mb-2"><tbody>` + rows.map(r => r[1] && typeof r[1] === 'object' && !Array.isArray(r[1])      // one level deeper, e.g. two throws at four sizes: its own indented rows, not raw JSON
        ? `<tr><td colspan="2">${label(r[0])}</td></tr>` + Object.entries(r[1]).map(([kk, vv]) => `<tr><td class="ps-4">${esc(kk)}</td><td class="text-end">${fmt(vv)}</td></tr>`).join('')
        : `<tr><td>${label(r[0])}</td><td class="text-end">${fmt(r[1])}</td></tr>`).join('') + '</tbody></table>'; }
  return h; }
function verdict(v){ return {same: '<span class="badge text-bg-success">same</span>', close: '<span class="badge text-bg-secondary">close</span>', differs: '<span class="badge text-bg-warning">differs</span>'}[v]; }
function answer(place){ const a = answers[place]; if (!a) return '';
  let h = `<div class="card-body border-top answer" data-place="${place}">` + a.turns.map(t => `<div class="turn text-body-secondary mb-1">${esc(t.who)}</div><div class="md mb-3">${t.who === 'you' ? esc(t.text) : rich(t.text)}</div>`).join('');
  h += `<div class="turn text-body-secondary mb-1"><i class="bi bi-robot"></i> ${esc(a.label)} ${a.done ? '' : '<span class="spinner-border spinner-border-sm ms-1"></span>'}</div><div class="md live">${rich(a.text)}</div>`;
  if (a.error) h += `<div class="alert alert-warning mt-2 mb-0 py-2 small">${esc(a.error)}</div>`;
  if (a.done && a.usage) h += `<div class="small text-body-secondary mt-2" title="As the assistant reported it; the totals are on the settings page">This answer used ${(a.usage.input + a.usage.cache_write + a.usage.cache_read).toLocaleString()} tokens in and ${a.usage.output.toLocaleString()} out${a.usage.cost_usd ? `, about $${a.usage.cost_usd.toFixed(3)}` : ''}.</div>`;
  if (a.done && !a.error) h += `<form class="input-group input-group-sm mt-3" data-follow="${place}"><input class="form-control" placeholder="Ask a follow-up question" value="${esc(a.draft || '')}"><button class="btn btn-primary">Ask</button></form>`;
  return h + '</div>'; }
function askbar(c){ const on = c.mine && !c.waiting, diff = c.rows.some(r => r.verdict === 'differs');       // only once there is a result to ask about
  if (!on) return '';
  return `<div class="card-footer d-flex flex-wrap gap-2 align-items-center askzone"><span class="small text-body-secondary me-1"><i class="bi bi-chat-dots"></i> Ask your assistant</span>
   <button class="btn btn-sm btn-outline-primary" data-ask="explain" data-card="${c.id}">Explain my result</button>
   ${diff ? `<button class="btn btn-sm btn-outline-primary" data-ask="differs" data-card="${c.id}">Why does mine differ?</button>` : ''}
   <button class="btn btn-sm btn-outline-primary" data-ask="next" data-card="${c.id}">What should I try next?</button></div>`; }
function confidence(pid, now){ return `<div class="d-flex flex-wrap align-items-center gap-1 mt-2 small"><span class="text-body-secondary me-1">How sure? (optional)</span>` + [1, 2, 3, 4, 5].map(n => `<button class="btn btn-sm py-0 ${now === n ? 'btn-primary' : 'btn-outline-secondary'}" data-wconf="${pid}" data-n="${n}" title="${['a guess', 'unsure', 'fairly sure', 'sure', 'certain'][n - 1]}">${n}</button>`).join('') + '<span class="text-body-secondary ms-1">1 a guess, 5 certain</span></div>'; }
function structured(q, pid){ const f = q && q.form, w = wforms[pid] || {}; if (!f) return '';
  if (f.type === 'number') return `<div class="input-group input-group-sm mt-2" style="max-width:20rem"><span class="input-group-text">Your number</span><input class="form-control" inputmode="decimal" data-wvalue="${pid}" value="${esc(w.value ?? '')}">${f.unit ? `<span class="input-group-text">${esc(f.unit)}</span>` : ''}</div>`;
  const chosen = [].concat(w.choice || []);
  return `<div class="pick mt-2"><span class="small text-body-secondary me-1">${f.multi ? 'Choose all that apply:' : 'Choose one:'}</span>` + (f.options || []).map(o => `<button class="btn btn-sm ${chosen.includes(o) ? 'btn-primary' : 'btn-outline-secondary'}" data-wchoice="${pid}" data-opt="${esc(o)}">${esc(o)}</button>`).join('') + '</div>'; }
function saidline(d){ if (!d) return ''; const bits = [];
  if (d.value !== undefined) bits.push(`number: <strong>${fmt(d.value)}</strong>`); if (d.choice) bits.push('chose: <strong>' + esc([].concat(d.choice).join(', ')) + '</strong>'); if (d.confidence) bits.push(`sure: ${d.confidence} of 5`);
  return bits.length ? `<div class="small text-body-secondary mt-1">${bits.join(' &middot; ')}</div>` : ''; }
function against(c){ const m = c.compared; if (!m) return '';
  if (m.run === undefined || m.run === null) return '';
  const mark = m.mark ? ` <span class="badge text-bg-${{right: 'success', partly: 'warning', wrong: 'danger'}[m.mark]}">${m.mark}</span>` : '';
  return `<div class="small mt-2"><span class="badge text-bg-light border me-1">you</span>${esc([].concat(m.you).join(', '))}${m.unit ? ' ' + esc(m.unit) : ''} <span class="badge text-bg-light border mx-1">the run</span>${typeof m.run === 'number' ? fmt(m.run) : esc([].concat(m.run).join(', '))}${m.unit ? ' ' + esc(m.unit) : ''}${mark}</div>`; }
function card(c, k){
  let status = '', warn = '';        // status: a few words at the end of the command line; warn: only what needs doing
  if (LIVE){ status = c.mine ? `<span class="small text-success text-nowrap"><i class="bi bi-check2"></i> ran at ${new Date(c.mine.when * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}</span>` : (c.template ? '' : '<span class="small text-body-secondary text-nowrap">not run yet</span>');
    if (c.mine && c.other_seed !== null && c.other_seed !== undefined) warn += `<span class="badge text-bg-warning" title="This result is from another run with the same options">this card runs seed ${c.other_seed}: run it to compare like with like</span>`;
    if (c.rows.length){ const d = c.rows.filter(r => r.verdict === 'differs').length; if (d) warn += ` <span class="badge text-bg-warning">${d} number${d > 1 ? 's' : ''} differ from the reference</span>`; } }
  let h = '<div class="card mb-4 shadow-sm">';
  if (!LIVE || c.long){ h += `<div class="card-header"><div class="d-flex gap-2 align-items-center"><div class="cmd flex-grow-1">${cmdWords(c.line)}</div>${status}<button class="btn btn-sm btn-outline-secondary" data-copy="${esc(c.line)}" title="Copy the command"><i class="bi bi-clipboard"></i></button></div>${warn ? `<div class="mt-2">${warn}</div>` : ''}</div>`;
    if (!LIVE) return h + '</div>'; }
  else { const place = at + ':' + c.id, args = place in edits ? edits[place] : c.args, busy = running !== null, mine = running && running.place === place, open = /(^|\s)[A-Za-z](\s|$)/.test(args);
    const what = c.template ? `<div class="input-group input-group-sm runline flex-nowrap flex-grow-1"><span class="input-group-text font-monospace" title="python -m ${esc(c.module)}">${esc(c.module.split('.').pop())}</span><input class="form-control font-monospace" data-args="${place}" data-module="${esc(c.module)}" value="${esc(args)}" spellcheck="false" aria-label="Options of the experiment"></div>`
      : `<div class="cmd flex-grow-1" title="${esc(c.line)}">${cmdWords(c.line.replace(/^python -m \S*\./, ''))}</div>`;            // a fixed command is shown, not edited: the copy button is there for variations in a terminal
    const go = mine ? `<button class="btn btn-sm btn-danger" data-stop="${running.job}"><i class="bi bi-stop-fill"></i> Stop</button>` : (queued.some(q => q.place === place) ? `<button class="btn btn-sm btn-outline-secondary" data-unqueue="${place}" title="Take it out of the queue"><i class="bi bi-hourglass-split"></i> Queued</button>`
      : `<button class="btn btn-sm btn-success text-nowrap" data-run="${place}" ${c.template ? '' : `data-rmodule="${esc(c.module)}" data-rargs="${esc(c.args)}"`} ${open ? 'disabled' : ''} title="${open ? 'Choose a value first' : (busy ? 'Another run is going: this one starts when it ends' : 'Run it here')}"><i class="bi bi-play-fill"></i> ${busy ? 'Queue' : 'Run'}${c.expected_seconds ? ` <span class="opacity-75">&middot; about ${Math.max(1, Math.round(c.expected_seconds))} s</span>` : ''}</button>`);
    const copy = c.template ? `<button class="btn btn-sm btn-outline-secondary" data-copy-args="${place}" title="Copy the command, to run it in a terminal"><i class="bi bi-clipboard"></i></button>` : `<button class="btn btn-sm btn-outline-secondary" data-copy="${esc(c.line)}" title="Copy the command, to run it in a terminal"><i class="bi bi-clipboard"></i></button>`;
    const values = c.template ? `${open && !c.suggested.length ? '<span class="small fw-semibold text-primary me-2">replace each single capital letter by a value, then Run</span>' : ''}${c.suggested.length ? `<span class="small ${open ? 'fw-semibold text-primary' : 'text-body-secondary'} me-1">${open ? 'choose a value to run:' : 'try'}</span>` + c.suggested.map(v => `<button class="btn btn-sm btn-outline-secondary py-0" data-suggest="${esc(v)}" data-for="${place}">${esc(v)}</button>`).join('') + '<span class="me-2"></span>' : ''}` : '';
    h += `<div class="card-header"><div class="d-flex gap-2 align-items-center">${what}${status}${go}${copy}</div>${values || warn ? `<div class="d-flex flex-wrap gap-1 align-items-center mt-2">${values}${warn}</div>` : ''}</div>`; }
  h += '<div class="card-body">';
  const here = at + ':' + c.id, mylog = logs[here];
  const q = c.predict ? SLIDES[at].predictions.find(p => p.id === c.predict) : null, written = state && c.predict ? (state.predictions[c.predict] || '') : '', revised = state && c.predict && state.revisions && state.revisions[c.predict] ? state.revisions[c.predict].slice(-1)[0] : null, skipped = state && c.predict && state.skipped.includes(c.predict);
  const asking = c.waiting && (c.mine || mylog || (c.template && c.has_runs)), editing = c.predict && reopened[here];
  if (asking || editing){                    // the question of this cell: asked when it is run, and again whenever you choose to change your answer
    const busy = mylog && !mylog.done;
    const status = busy ? `<span class="badge text-bg-warning" data-clock="${here}"><span class="spinner-border spinner-border-sm"></span> still running${c.expected_seconds ? ` &middot; ${Math.round(mylog.seconds)} s of about ${Math.max(1, Math.round(c.expected_seconds))} s` : ''}</span>` : (asking ? `<span class="badge text-bg-success" data-clock="${here}"><i class="bi bi-check2-circle"></i> finished: the result is waiting for you</span>` : '');
    h += `<div class="waitbox"><div class="d-flex flex-wrap align-items-center gap-2 mb-2"><span class="badge text-bg-primary">Your prediction</span>${status}</div>
      <p class="mb-2">${q ? q.html : ''}</p><textarea class="form-control" rows="2" data-wait="${c.predict}" data-place="${here}" placeholder="${busy ? 'It is running. Use the time: what do you expect, and why?' : 'What do you expect, and why?'}">${esc(c.predict in waits ? waits[c.predict] : (revised ? revised.text : written))}</textarea>${structured(q, c.predict)}${confidence(c.predict, (wforms[c.predict] || {}).confidence)}
      <div class="d-flex gap-2 mt-2"><button class="btn btn-primary btn-sm" data-answer="${c.predict}" data-place="${here}">${asking ? 'Save and show the result' : 'Save'}</button>${asking ? `<button class="btn btn-link btn-sm text-body-secondary" data-skip="${c.predict}" data-place="${here}">Skip</button>` : `<button class="btn btn-link btn-sm text-body-secondary" data-cancel="${here}">Cancel</button>`}</div></div>`;
    if (asking) return h + '</div>' + askbar(c) + '</div>'; }
  else if (c.predict && (written || skipped || (state.details && state.details[c.predict])) && (c.mine || mylog || (c.template && c.has_runs)))       // answered earlier: keep it in view next to the result it was about
    h += `<div class="mine-said mb-3"><div class="small text-body-secondary mb-1"><span class="badge text-bg-primary me-1">Your prediction</span>${q ? q.html : ''}</div><div class="d-flex gap-2 align-items-start"><div class="flex-grow-1">${written && skipped ? '<span class="badge text-bg-warning me-1" title="You skipped the question, saw the result, then wrote this">written after the result</span>' : ''}${revised ? '<span class="small text-body-secondary">first prediction:</span> ' : ''}${written ? esc(written) : (state.details && state.details[c.predict] ? '' : '<span class="text-body-secondary fst-italic">You skipped this one.</span>')}${saidline(state.details && state.details[c.predict])}${revised ? `<div class="mt-1"><span class="small text-body-secondary">revised after the result:</span> ${esc(revised.text)}${saidline(revised.detail)}</div>` : ''}${against(c)}</div><button class="btn btn-sm btn-link py-0" data-reopen="${here}">${written ? 'Edit' : 'Write one now'}</button></div></div>`;
  if (c.long) h += `<p class="text-body-secondary mb-2"><i class="bi bi-terminal"></i> A long run (about ${Math.round(c.expected_seconds / 60)} min): start it in your editor's terminal and come back; the result appears here.</p>`;
  const log = mylog;
  if (log) h += `<details class="mb-3" ${log.done && log.code === 0 ? '' : 'open'}><summary class="small text-body-secondary">${log.done ? (log.code === 0 ? `Output of your last run from here (${log.seconds} s)` : `The run stopped with an error (code ${log.code})`) : 'Running <span class="spinner-border spinner-border-sm ms-1"></span>'}</summary><pre class="console mt-2" data-log="${at + ':' + c.id}">${esc(log.output)}</pre></details>`;
  const curve = c.mine && c.mine.curve && !c.mine.files.some(f => /\.(png|svg)$/.test(f));      // a run that draws its own picture needs no second chart of its log
  h += '<div class="row g-3">';
  if (c.mine) h += `<div class="${curve ? 'col-md-6' : 'col-12'}">${numbers(c.mine.metrics)}</div>`;
  if (curve) h += `<div class="col-md-6"><div class="chart-box"><canvas data-chart="${k}"></canvas></div></div>`;
  h += '</div>';
  if (c.mine && c.mine.files.length) h += c.mine.files.length >= 3 ? `<div class="row g-3 pair mt-1">${c.mine.files.map(n => `<div class="col-md-6">${media(c.mine.dir, n, 'yours')}</div>`).join('')}</div>`      // two per row: four pictures one under the other would fill two screens
    : c.mine.files.map(n => `<div class="pair mt-3">${media(c.mine.dir, n, 'yours')}</div>`).join('');
  if (c.reference){ const d = c.rows.filter(r => r.verdict === 'differs').length;      // you ran given code: agreeing with the reference only says the settings were the same
    h += `<details class="mt-3 small" ${d ? 'open' : ''}><summary class="text-body-secondary">Sanity check against the reference run${c.template && c.mine && c.reference.seed !== c.mine.seed ? ` (seed ${fmt(c.reference.seed)}; yours ${fmt(c.mine.seed)})` : ''}: ${d ? `<span class="text-warning fw-semibold">${d} number${d > 1 ? 's' : ''} differ</span> (another seed, option or machine?)` : 'same settings, same numbers'}</summary>
      <table class="table table-sm numbers w-auto mt-2"><thead><tr><th>number</th><th class="text-end">yours</th><th class="text-end">reference</th><th></th></tr></thead><tbody>` + c.rows.map(r => `<tr><td>${metricName(r.key)}</td><td class="text-end">${fmt(r.mine)}</td><td class="text-end">${fmt(r.reference)}</td><td>${verdict(r.verdict)}</td></tr>`).join('') + `</tbody></table>
      <div class="row g-3 pair">${c.reference.files.map(n => `<div class="col-md-6">${media(c.reference.dir, n, 'reference')}</div>`).join('')}</div></details>`; }
  return h.replace('<div class="card-body"><div class="row g-3"></div>', '<div class="card-body d-none"><div class="row g-3"></div>') + '</div>' + askbar(c) + answer(at + ':' + c.id) + '</div>'; }      // nothing run yet: the card is its command line
const drafts = {};                 // what is being typed into a block, kept across redraws
const gpick = {};
const ungated = {};
const grefused = {};               // why "Use my latest run" refused a run, by grid row, kept in view                // gates the student opened with "Show it now"                  // the choices clicked in a grid row and not saved yet
const draft = (key, saved) => esc(key in drafts ? drafts[key] : (saved || ''));
const gnote = (id, i, r) => { const key = id + ':w' + i, changed = key in drafts && drafts[key] !== (r.note || '');      // a row with a run's number also takes a short note on what happened (what the picture showed), saved beside the number
  return `<div class="d-flex flex-wrap gap-2 align-items-center gnote"><input class="form-control form-control-sm w-auto flex-grow-1" data-draft="${key}" value="${draft(key, r.note)}" placeholder="what happened, in a few words (optional)" aria-label="What happened, in a few words"><button class="btn btn-sm ${r.note && !changed ? 'btn-outline-secondary' : 'btn-primary'}" data-gnote="${id}" data-row="${i}">${r.note && !changed ? 'Saved' : 'Save'}</button></div>`; };
const attached = {}, launched = {};      // launched: the row whose step started the run of a command, for a table whose rows all run it               // runs already sent to a grid row, so that a refused one is not sent again at every redraw
function gridSteps(b, rows){       // a grid whose rows run their own commands: one step per row, a prediction and one button that saves it and runs; the run fills the row by itself
  const id = b.id, head = b.header.length >= 3 ? b.header : ['', 'Your prediction', 'What happened'], cards = state ? state.slides[at].cards : [];
  const runline = (c, place, ran, extra) => {       // the buttons that run a row's command, or the table's one command
    const mine = running && running.place === place && (!b.repeat || launched[place] === extra.row);
    if (running && running.place === place && !mine) return '';      // the same command is running for another step
    if (mine) return `<button class="btn btn-sm btn-danger" data-stop="${running.job}"><i class="bi bi-stop-fill"></i> Stop</button><span class="badge text-bg-warning" data-clock="${place}"><span class="spinner-border spinner-border-sm"></span> still running</span>`;
    if (queued.some(q => q.place === place)) return `<button class="btn btn-sm btn-outline-secondary" data-unqueue="${place}"><i class="bi bi-hourglass-split"></i> Queued</button>`;
    if (c.long) return `<span class="small text-body-secondary"><i class="bi bi-terminal"></i> a long run (about ${Math.round(c.expected_seconds / 60)} min): start it in your terminal, the result comes here</span>`;
    const toks = c.args.split(' '), value = c.template ? `<span class="d-inline-flex flex-wrap align-items-center gap-1 font-monospace small">${toks.map((t, k) => /^[A-Za-z]$/.test(t) ? `<input class="form-control form-control-sm font-monospace" style="width:4.5rem" data-draft="${place}:v${k}" value="${draft(place + ':v' + k, '')}" placeholder="${t}" aria-label="the value of ${esc(toks[k - 1] || t)}">` : esc(t)).join(' ')}</span>` : '';      // the command, with a box where the student puts a value
    const about = c.expected_seconds ? ` <span class="opacity-75">&middot; about ${Math.max(1, Math.round(c.expected_seconds))} s</span>` : '';
    const first = toks.findIndex(t => /^[A-Za-z]$/.test(t)), sug = c.template && c.suggested.length && first >= 0 ? c.suggested.map(v => `<button class="btn btn-sm btn-outline-secondary py-0" data-gsug="${place}:v${first}" data-v="${esc(v)}">${esc(v)}</button>`).join('') : '';
    return value + sug + `<button class="btn btn-sm ${ran ? 'btn-outline-secondary' : 'btn-success'}" data-gsaverun="${id}" data-row="${extra.row}" data-place="${place}" data-rmodule="${esc(c.module)}" data-rargs="${esc(c.args)}" ${extra.disabled ? 'disabled title="Choose a prediction first"' : ''}><i class="bi ${ran ? 'bi-arrow-repeat' : 'bi-play-fill'}"></i> ${ran ? 'Run again' : (extra.verb ? extra.verb + (running ? 'queue' : 'run') : (running ? 'Queue' : 'Run'))}${ran ? '' : about}</button>`; };
  const output = (c, place, ran, row) => { const log = (!b.repeat || launched[place] === row) ? logs[place] : null, mine = running && running.place === place, own = c && c.mine && ran && (row < 0 || (rows[row] || {}).run === c.mine.dir);
    if (!log && !own) return '';
    let more = log ? `<pre class="console mt-2" data-log="${place}">${esc(log.output)}</pre>` : '';
    if (own && !mine) more += c.mine.files.map(n => `<div class="pair mt-2">${media(c.mine.dir, n, 'yours')}</div>`).join('');
    return `<details ${mine || (log && log.done && log.code !== 0) ? 'open' : ''}><summary class="small text-body-secondary">${log && log.done && log.code !== 0 ? `The run stopped with an error (code ${log.code})` : (b.shared ? 'Output and pictures' : 'Output, numbers and pictures')}</summary>${b.shared || !(own && !mine) ? '' : `<div class="mt-2">${numbers(c.mine.metrics)}</div>`}${more}</details>`; };
  const shared = b.shared ? cards.find(x => x.id === b.cards[0]) : null, splace = shared ? at + ':' + shared.id : '';
  let h = `<p class="small text-body-secondary mb-2"><span class="fw-semibold">${esc(head[1])}</span> &middot; ${b.shared ? 'predict every row, then save and run once: the run answers them all.' : (b.repeat ? "one row at a time: make that row's change in the file, then save and run from its step; the result fills the step." : 'choose, then save and run: the result fills the step.')}</p><div class="gsteps">`;
  let pending = false;
  b.rows.forEach((label, i) => { const r = rows[i] || {}, key = id + ':p' + i, said = r.prediction, picked = key in gpick ? gpick[key] : [].concat(said || []);
    const c = b.shared ? shared : cards.find(x => x.id === b.cards[b.repeat ? 0 : i]), place = at + ':' + (c ? c.id : ''), mine = running && running.place === place && (!b.repeat || launched[place] === i), ran = !!r.run, locked = ran || mine;
    const changed = b.choices.length ? JSON.stringify(picked) !== JSON.stringify([].concat(said || [])) : (key in drafts && drafts[key] !== (said || ''));
    if (!said || changed) pending = true;
    let line = b.choices.length ? `<div class="d-flex flex-wrap gap-1" role="group">` + b.choices.map(o => `<button class="btn btn-sm ${picked.includes(o) ? 'btn-primary' : 'btn-outline-secondary'}" data-gpick="${key}" data-opt="${esc(o)}" data-multi="${b.multi ? 1 : ''}" ${locked ? 'disabled' : ''}>${esc(o)}</button>`).join('') + '</div>'
      : `<input class="form-control form-control-sm w-auto flex-grow-1" data-draft="${key}" value="${draft(key, said)}" placeholder="your prediction" ${locked ? 'disabled' : ''}>`;
    const none = b.choices.length && !picked.length;
    if (!c) line += `<button class="btn btn-sm btn-primary" data-gsave="${id}" data-row="${i}" ${none || (said && !changed) ? 'disabled' : ''}>${said && !changed ? 'Saved' : 'Save'}</button>`;
    else if (!b.shared && !(ran && r.outcome)) line += runline(c, place, false, {row: i, disabled: none, verb: !said || changed ? 'Save and ' : ''});
    const bst = state ? state.slides[at].blocks[id] || {} : {}, rv = AHEAD && c && c.class_sweep && !r.outcome ? (bst.references || {})[i] : null, rwait = AHEAD && c && c.class_sweep && !r.outcome && (bst.reference_waiting || []).includes(i);      // D7: ahead of the class, a row you do not run
    if (rwait && !mine && (!said || changed || c.waiting)) line += `<button class="btn btn-sm btn-outline-primary" data-gsaverun="${id}" data-row="${i}" data-place="${place}" data-rmodule="${esc(c.module)}" data-rargs="${esc(c.args)}" data-norun="1" ${none ? 'disabled' : ''} title="Save the prediction without running: the reference result of this row appears">Save, do not run</button>`;
    let out = '', ask = '';
    const q = c && c.predict && !b.shared ? SLIDES[at].predictions.find(x => x.id === c.predict) : null;
    if (q && c.waiting && !locked) ask = `<div><div class="small">${q.html}</div>${structured(q, c.predict)}</div>`;
    else if (q && state.details && state.details[c.predict]) ask = `<div><div class="small text-body-secondary">${q.html}</div>${saidline(state.details[c.predict])}</div>`;
    if (r.outcome && !b.shared){ const mark = r.mark ? `<span class="badge text-bg-${{right: 'success', partly: 'warning', wrong: 'danger'}[r.mark]}">${{right: 'as you said', partly: 'partly as you said', wrong: 'not what you said'}[r.mark]}</span>` : '';
      out += `<div class="gresult d-flex flex-wrap gap-3 align-items-center"><span class="fw-semibold">${esc(r.outcome)}</span>${mark}${c && c.compared && (r.run === (c.mine || {}).dir) ? `<span class="small">${against(c)}</span>` : ''}<span class="ms-auto d-flex flex-wrap gap-2 align-items-center">${c ? runline(c, place, true, {row: i}) : ''}</span></div>`;
      if (r.run) out += gnote(id, i, r); }
    else if (r.mark && b.shared) out += `<span class="badge text-bg-${{right: 'success', partly: 'warning', wrong: 'danger'}[r.mark]}">${{right: 'as you said', partly: 'partly as you said', wrong: 'not what you said'}[r.mark]}</span>`;
    else if (!b.shared && c && c.mine && said && !changed && c.mine.when < (r.predicted_at || 0) && !mine) out += '<div class="small text-body-secondary">Your run of this command is older than your prediction: run it again.</div>';
    if (b.repeat && c && c.mine && said && !ran && !mine && c.mine.when > (r.predicted_at || 0) && !Object.values(rows).some(x => x.run === c.mine.dir)) out += `<div><button class="btn btn-sm btn-link p-0" data-gattach="${id}" data-row="${i}"><i class="bi bi-terminal"></i> Use my terminal run</button></div>`;
    if (grefused[id + ':' + i] && !b.shared) out += `<div class="small text-warning-emphasis">${esc(grefused[id + ':' + i])}</div>`;
    if (rv && !mine) out += `<div class="gresult d-flex flex-wrap gap-2 align-items-baseline"><span class="fw-semibold">${esc(rv.outcome)}</span><span class="small text-body-secondary">reference, not your run (seed ${fmt(rv.seed)})</span></div>`;
    else if (rwait && !mine) out += '<div class="small text-body-secondary"><i class="bi bi-people"></i> Not running this row? Save your prediction without running, and the reference result appears here.</div>';
    if (!b.shared) out += output(c, place, ran, i);
    const opts = c && !b.shared && !c.template ? (c.args.match(/--\S+(\s+[^-\s]\S*)?/g) || []) : [], plain = label.replace(/<[^>]*>/g, '');
    const said_cmd = opts.length && !opts.every(o => new RegExp('(^|[^\\w-])' + (o.split(/\s+/)[1] || o).replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^\\w-])', 'i').test(plain)) ? `<code class="small text-body-secondary">${esc(c.line.replace(/^python -m \S*\./, ''))}</code>` : '';      // the row's label does not say what runs: the command does
    const copy = c && !b.shared ? `<button class="btn btn-sm btn-link p-0 text-body-secondary" data-copy="${esc(c.line)}" title="Copy the command, to run it in a terminal: ${esc(c.line)}"><i class="bi bi-clipboard"></i></button>` : '';
    const done = b.shared ? ran : !!r.outcome;
    h += `<div class="gstep"><div class="gnum ${done ? 'done' : ''}">${done ? '<i class="bi bi-check-lg"></i>' : i + 1}</div><div class="gbody"><div class="d-flex gap-2 align-items-baseline"><div class="fw-semibold">${label}</div>${copy}</div>${said_cmd ? `<div style="margin-top:-.35rem">${said_cmd}</div>` : ''}
      ${ask}<div class="d-flex flex-wrap gap-2 align-items-center">${line}</div>${out}</div></div>`; });
  h += '</div>';
  if (shared){ const ran = Object.values(rows).some(r => r.run), any = b.rows.some((_, i) => (rows[i] || {}).prediction || (gpick[id + ':p' + i] || []).length);
    h += `<div class="gshared mt-2"><div class="d-flex flex-wrap gap-2 align-items-center"><span class="cmd">${esc(shared.line.replace(/^python -m \S*\./, ''))}</span><button class="btn btn-sm btn-link p-0 text-body-secondary" data-copy="${esc(shared.line)}" title="Copy the command, to run it in a terminal"><i class="bi bi-clipboard"></i></button>${runline(shared, splace, ran, {row: -1, disabled: !any && !ran, verb: pending ? 'Save and ' : ''})}</div>`;
    if (ran && shared.mine && !(running && running.place === splace)) h += `<div class="mt-2">${numbers(shared.mine.metrics)}</div>`;
    h += output(shared, splace, ran, -1) + '</div>'; }
  return h; }
let attaching = false;
async function attachRuns(s){      // a run of a row's command made after the row's prediction becomes that row's result, from the page or from a terminal
  if (!state || attaching) return;
  const todo = [];
  for (const b of s.blocks){ if (b.kind !== 'grid' || !b.inline) continue;
    const rows = ((state.slides[at].blocks[b.id] || {}).saved || {}).rows || {};
    b.rows.forEach((_, i) => { const cid = b.shared || b.repeat ? b.cards[0] : b.cards[i], c = state.slides[at].cards.find(x => x.id === cid), r = rows[i] || {}, key = b.id + ':' + i + ':' + (c && c.mine ? c.mine.dir : '');
      if (b.repeat && launched[at + ':' + cid] !== i) return;
      if (!c || !c.mine || !r.prediction || c.mine.dir === r.run || c.mine.when < (r.predicted_at || 0) || attached[key] || (running && running.place === at + ':' + cid)) return;
      attached[key] = true; todo.push([b.id, i]); }); }
  if (!todo.length) return;
  attaching = true;                 // one at a time: each answer rewrites the saved file
  try { for (const [block, row] of todo){ const res = await (await post(BASE + '/api/block', {block, row, attach: true})).json(); grefused[block + ':' + row] = res.error || ''; } }
  finally { attaching = false; }
  drawn = ''; await refresh(); }
function guided(b, st, me){ const id = b.id, total = st.guide_total || 0, steps = (st.shown && st.shown.guide) || [], tried = me.tries || me.text || (me.values && me.values.length);
  if (!total && !st.has_answer) return '';
  let h = '<div class="guided">';
  if (steps.length) h += '<div class="blk-tag">Step by step</div>' + steps.map((g, i) => `<div class="gstep"><span class="gnum">${i + 1}</span><div>${g}</div></div>`).join('');
  if (st.shown.explain) h += `<div class="worked"><div class="blk-tag">Worked answer</div>${st.shown.explain}</div>`;
  else { const more = steps.length < total, open = tried || (total && !more);
    h += '<div class="d-flex flex-wrap gap-2 align-items-center mt-2">';
    if (more) h += `<button class="btn btn-sm btn-outline-secondary" data-guide="${id}" data-n="${steps.length + 1}"><i class="bi bi-signpost-split"></i> ${steps.length ? 'Next hint' : 'Stuck? Guide me step by step'}</button>${steps.length ? `<span class="small text-body-secondary">${steps.length} of ${total}</span>` : ''}`;
    if (st.has_answer) h += `<button class="btn btn-sm btn-link text-body-secondary" data-reveal="${id}" ${open ? '' : 'disabled title="Try it first, or follow the hints to the end"'}>Show the worked answer</button>`;
    h += '</div>'; }
  return h + '</div>'; }
function blockui(b){ const st = (state && state.slides[at].blocks[b.id]) || {saved: {}, shown: {}}, me = st.saved, id = b.id;
  if (!LIVE && b.kind === 'grid'){ const head = b.header.length >= 3 ? b.header : ['', 'Your prediction', 'What happened'], line = cid => { const c = SLIDES[at].commands.find(x => x.id === cid); return c ? `<code class="small text-body-secondary">${esc(c.line.replace(/^python -m \S*\./, ''))}</code>` : ''; };      // the slides as a file: the table to fill in on paper, each row with the command it runs
    return `<div class="table-responsive"><table class="table table-sm table-bordered grid-tbl"><thead><tr><th>${esc(head[0])}</th><th>${esc(head[1])}</th><th>${esc(head[2])}</th></tr></thead><tbody>` + b.rows.map((label, i) => `<tr><td>${label}${b.inline && !b.shared && !b.repeat ? '<br>' + line(b.cards[i]) : ''}</td><td>${b.choices.length ? `<span class="small text-body-secondary">${b.choices.map(esc).join(' / ')}</span>` : ''}</td><td></td></tr>`).join('') + `</tbody></table></div>${b.shared || b.repeat ? line(b.cards[0]) : ''}`; }
  if (!LIVE) return b.kind === 'quiz' && b.questions ? b.questions.map((q, i) => `<div class="quiz-q"><div>${i + 1}. ${q.html}</div><ol type="a" class="mb-0">${q.options.map(o => `<li>${o}</li>`).join('')}</ol></div>`).join('') : '';
  if (b.kind === 'by-hand'){ let h = '';
    if (b.fields.length){
      // "closest solution, x; closest solution, y; first point, x; ...": fields that share the words before the last comma
      // form one row under that name, so the boxes of one answer sit together and a new answer starts a new row
      const groups = [], fieldLabel = t => esc(t).replace(/\b([A-Za-z])_([A-Za-z0-9])\b/g, '$1<sub>$2</sub>');   // "v_x" reads as v with x below
      b.fields.forEach((f, i) => { const cut = f.lastIndexOf(', '), name = cut > 0 ? f.slice(0, cut) : '', part = cut > 0 ? f.slice(cut + 2) : f;
        const last = groups[groups.length - 1];
        if (name && last && last.name === name) last.items.push({i, part}); else groups.push({name, items: [{i, part}]}); });
      const box = (i, label) => { const done = me.right && i < me.right.length, ok = done && me.right[i];
        return `<div class="col-sm-3">${label ? `<label class="form-label small mb-1">${fieldLabel(label)}</label>` : ''}<div class="input-group input-group-sm"><input class="form-control ${done ? (ok ? 'is-valid' : 'is-invalid') : ''}" inputmode="decimal" data-draft="${id}:${i}" data-field="${id}" value="${draft(id + ':' + i, me.values && me.values[i])}"></div></div>`; };
      h += groups.map(g => g.name && g.items.length > 1
          ? `<div class="row g-2 align-items-end mb-2"><div class="col-sm-3 small fw-semibold pb-1">${fieldLabel(g.name)}</div>${g.items.map(x => box(x.i, x.part)).join('')}</div>`
          : `<div class="row g-2 align-items-end mb-2"><div class="col-sm-3 small fw-semibold pb-1">${fieldLabel(g.items[0].part === b.fields[g.items[0].i] ? b.fields[g.items[0].i] : g.name + ', ' + g.items[0].part)}</div>${box(g.items[0].i, '')}</div>`).join('');
      h += `<button class="btn btn-sm btn-primary" data-check="${id}">Check</button>`;
      if (me.right) h += `<div class="small mt-2 ${me.right.every(x => x) ? 'text-success' : 'text-warning'}">${me.right.every(x => x) ? '<i class="bi bi-check2-circle"></i> All correct.' : `${me.right.filter(x => x).length} of ${me.right.length} correct. Try again, or look at the worked answer.`}</div>`; }
    else h += `<textarea class="form-control" rows="2" data-draft="${id}" placeholder="Your answer, in a line or two">${draft(id, me.text)}</textarea><button class="btn btn-sm btn-primary mt-2" data-savetext="${id}">Save</button>${me.text ? ' <span class="small text-success ms-1"><i class="bi bi-check2"></i> saved</span>' : ''}`;
    return h + guided(b, st, me); }
  if (b.kind === 'discuss'){ const place = at + ':blk:' + id;
    return `<textarea class="form-control" rows="3" data-draft="${id}" placeholder="Write what you think, in your own words">${draft(id, me.text)}</textarea><div class="d-flex flex-wrap gap-2 align-items-center mt-2"><button class="btn btn-sm btn-primary" data-savetext="${id}">Save</button>${me.text ? '<span class="small text-success"><i class="bi bi-check2"></i> saved</span>' : ''}<button class="btn btn-sm btn-outline-primary ms-auto askzone ${me.text ? '' : 'd-none'}" data-feedback="${id}"><i class="bi bi-chat-dots"></i> Ask my assistant for feedback</button></div>` + (answers[place] ? `<div class="card mt-2">${answer(place)}</div>` : '') + guided(b, st, me); }
  if (b.kind === 'derive'){ let h = ''; for (let i = 0; i < b.steps; i++){ const step = (me.steps || {})[i] || {};
      h += `<div class="mb-3"><label class="form-label small mb-1">Step ${i + 1}</label><textarea class="form-control" rows="2" data-draft="${id}:${i}" placeholder="Your working">${draft(id + ':' + i, step.text)}</textarea><div class="mt-1"><button class="btn btn-sm btn-outline-secondary" data-derive="${id}" data-item="${i}">Save</button>${step.text ? ' <span class="small text-success"><i class="bi bi-check2"></i> saved</span>' : ''} <button class="btn btn-sm btn-link text-body-secondary" data-derive="${id}" data-item="${i}" data-show="1">Show the worked answer</button></div>${st.shown[i] ? `<div class="worked">${st.shown[i]}</div>` : ''}</div>`; }
    return h; }
  if (b.kind === 'quiz' && b.questions){ const done = Object.values(me.choices || {}), right = done.filter(c => c.right).length;
    return b.questions.map((q, i) => { const mine = (me.choices || {})[i];
      return `<div class="quiz-q"><div class="mb-2">${i + 1}. ${q.html}</div><div class="d-grid gap-1">` + q.options.map((o, k) => { const letter = 'abcd'[k], chosen = mine && mine.choice === letter;
        return `<button class="btn btn-sm ${chosen ? (mine.right ? 'btn-success' : 'btn-danger') : 'btn-outline-secondary'}" data-quiz="${id}" data-item="${i}" data-choice="${letter}">(${letter}) ${o}${chosen ? (mine.right ? ' <i class="bi bi-check2"></i>' : ' <i class="bi bi-x"></i> not this one: try again') : ''}</button>`; }).join('') + '</div></div>'; }).join('')
      + (done.length ? `<div class="small text-body-secondary">${right} of ${b.questions.length} right so far.</div>` : ''); }
  if (b.kind === 'grid' && b.inline) return gridSteps(b, me.rows || {});
  if (b.kind === 'grid'){ const rows = me.rows || {}, head = b.header.length >= 3 ? b.header : ['', 'Your prediction', 'What happened'];
    let h =`<div class="table-responsive"><table class="table table-sm table-bordered grid-tbl mb-1"><thead><tr><th>${esc(head[0])}</th><th style="min-width:14rem">${esc(head[1])}</th><th style="min-width:12rem">${esc(head[2])}</th></tr></thead><tbody>`;
    b.rows.forEach((label, i) => { const r = rows[i] || {}, key = id + ':p' + i, said = r.prediction, picked = key in gpick ? gpick[key] : [].concat(said || []);
      let pred;
      if (b.choices.length) pred = `<div class="pick">` + b.choices.map(o => `<button class="btn ${picked.includes(o) ? 'btn-primary' : 'btn-outline-secondary'}" data-gpick="${key}" data-opt="${esc(o)}" data-multi="${b.multi ? 1 : ''}">${esc(o)}</button>`).join('') + '</div>';
      else pred = `<input class="form-control form-control-sm" data-draft="${key}" value="${draft(key, said)}">`;
      const changed = b.choices.length ? JSON.stringify(picked) !== JSON.stringify([].concat(said || [])) : (key in drafts && drafts[key] !== (said || ''));
      pred += `<div class="mt-1"><button class="btn ${said && !changed ? 'btn-outline-secondary' : 'btn-primary'}" data-gsave="${id}" data-row="${i}">${said ? (changed ? 'Save the change' : 'Saved') : 'Save'}</button></div>`;
      const okey = id + ':o' + i, mark = r.mark ? ` <span class="badge text-bg-${{right: 'success', partly: 'warning', wrong: 'danger'}[r.mark]}">${r.mark}</span>` : '';
      let out = r.outcome ? `<div>${esc(r.outcome)}${mark}</div>` + (r.run ? `<div class="mt-1">${gnote(id, i, r)}</div>` : '') : '';
      if (grefused[id + ':' + i]) out += `<div class="small text-warning-emphasis">${esc(grefused[id + ':' + i])}</div>`;
      out += `<div class="d-flex flex-wrap gap-1 mt-1"><button class="btn btn-outline-primary" data-gattach="${id}" data-row="${i}" ${said ? '' : 'disabled title="Save your prediction for this row first"'}><i class="bi bi-arrow-down-circle"></i> Use my latest run</button>`;
      out += `<input class="form-control form-control-sm mt-1" data-draft="${okey}" placeholder="or write what happened" value="${draft(okey, '')}"><button class="btn btn-outline-secondary mt-1" data-gout="${id}" data-row="${i}">Save what happened</button></div>`;
      h += `<tr><td>${label}</td><td>${pred}</td><td>${out}</td></tr>`; });
    return h + '</tbody></table></div><p class="small text-body-secondary mb-0">Save a row\'s prediction, make that row\'s change, run, then "Use my latest run" for that row.</p>'; }
  if (b.kind === 'implement' || b.kind === 'diagnose'){ const tries = st.attempts || [], v = st.verdict;
    let h = '';
    if (v) h += v.state === 'differ' ? '<div class="alert alert-success py-2 small"><i class="bi bi-check2-circle"></i> Your latest runs now give different numbers: whatever you changed, it acts. Is it the fix you meant?</div>' : (v.state === 'same' ? '<div class="alert alert-warning py-2 small"><i class="bi bi-bug"></i> Your latest runs still give the same numbers: the flaw is still there.</div>' : '');
    h += `<div class="d-flex flex-wrap gap-2 align-items-center mb-2"><code class="flex-grow-1">${esc(b.file)}</code><a class="btn btn-sm btn-dark" data-ensure="${id}" href="vscode://file/${encodeURI(b.file_abs)}"><i class="bi bi-box-arrow-up-right"></i> Open in VS Code</a></div>`;
    if (!tries.length) return h + '<p class="small text-body-secondary mb-0"><i class="bi bi-journal-text"></i> Every run of the command above on this file, from here or from your terminal, appears here as an attempt, with a line for your notes: what you changed, what you guessed.</p>';
    h += `<div class="small fw-semibold mb-1">Your attempts (${tries.length}), newest first</div><div class="table-responsive"><table class="table table-sm grid-tbl mb-0"><tbody>`;
    for (const a of tries){ const key = id + ':n' + a.name;
      h += `<tr><td class="text-nowrap text-body-secondary">${new Date(a.when * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}</td><td>${esc(a.summary)}</td><td style="min-width:16rem"><div class="input-group input-group-sm"><input class="form-control" data-draft="${key}" placeholder="what you changed, what you guessed" value="${draft(key, a.note)}"><button class="btn btn-outline-secondary" data-inote="${id}" data-attempt="${esc(a.name)}">${a.note ? 'Saved' : 'Save'}</button></div></td></tr>`; }
    return h + '</tbody></table></div>'; }
  if (b.kind === 'editor') return `<div class="d-flex flex-wrap gap-2 align-items-center"><code class="flex-grow-1">${esc(b.file)}</code><a class="btn btn-sm btn-dark" data-ensure="${id}" href="vscode://file/${encodeURI(b.file_abs)}"><i class="bi bi-box-arrow-up-right"></i> Open in VS Code</a><button class="btn btn-sm btn-outline-secondary" data-copy="${esc(b.file)}"><i class="bi bi-clipboard"></i></button></div>`;
  if (b.kind === 'sweep'){ const mine = state ? state.slides[at].compare.map((g, k) => [g, k]).filter(e => b.modules.some(m => m.endsWith('.' + e[0].name))) : [];
    return (mine.length ? mine.map(e => compare(e[0], e[1])).join('') : '<p class="small text-body-secondary mb-0"><i class="bi bi-bar-chart-line"></i> Run it with at least two values: your runs are lined up here, and with three a chart appears.</p>') + sweepReference(b); }
  return ''; }
function fitCanvas(canvas, aspect){        // a canvas drawn at the screen's resolution; returns [context, width, height] in CSS pixels
  const ratio = window.devicePixelRatio || 1, W = canvas.clientWidth || 360, H = Math.round(W * aspect);
  canvas.width = W * ratio; canvas.height = H * ratio; canvas.style.height = H + 'px';
  const ctx = canvas.getContext('2d'); ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, W, H); return [ctx, W, H]; }
function diverging(v){        // v in [0, 1]: 0 vermillion, 0.5 white, 1 blue (the course's colours)
  const a = Math.max(0, Math.min(1, v)), lo = [213, 94, 0], hi = [0, 114, 178], t = Math.abs(a - 0.5) * 2, c = a < 0.5 ? lo : hi;
  return `rgb(${c.map(x => Math.round(255 + (x - 255) * t * 0.75)).join(',')})`; }
function greyOrSign(v){        // a pixel value: grey between 0 and 1, blue above 1, vermillion below 0
  if (v > 1) return `rgb(${Math.round(255 - 255 * Math.min(1, v - 1))},${Math.round(255 - 141 * Math.min(1, v - 1))},255)`;
  if (v < 0) return `rgb(255,${Math.round(255 + 161 * Math.max(-1, v))},${Math.round(255 + 255 * Math.max(-1, v))})`;
  const g = Math.round(255 * (1 - v)); return `rgb(${g},${g},${g})`; }
function chartColours(){ const s = getComputedStyle(document.body); return [s.getPropertyValue('--bs-secondary-color'), s.getPropertyValue('--bs-border-color'), s.getPropertyValue('--bs-body-color')]; }
function texOf(s, d){ try { return katex.renderToString(s, {displayMode: !!d, throwOnError: true}); } catch { return '<code>' + esc(s) + '</code>'; } }
function fgsmSquare(el){        // gradients warm-up: logistic regression w = (2, -1), x = (1, 1), label 1; the square of half-width eps and its corners
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-6"><canvas style="width:100%;max-width:400px;display:block"></canvas></div>
    <div class="col-md-6"><label class="form-label small mb-0">budget ε = <strong data-o="eps"></strong> (each input moves by at most ε)</label><input type="range" class="form-range" min="0" max="1" step="0.05" value="0.5" data-i="eps">
    <div class="form-check small mb-2"><input class="form-check-input" type="checkbox" data-i="grad" id="fg-grad"><label class="form-check-label" for="fg-grad">draw the gradient of the loss with respect to the input</label></div>
    <table class="table table-sm numbers small w-auto mb-2"><thead><tr><th>corner</th><th class="text-end">w · x</th><th class="text-end">p</th><th class="text-end">loss −log p</th></tr></thead><tbody data-o="rows"></tbody></table>
    <div class="small" data-o="say"></div><div class="small text-body-secondary mt-1">Colours: p, the probability of label 1 (blue high, vermillion low). Dashed square: every input within ε of x.</div></div></div>`;
  const canvas = el.querySelector('canvas'), LO = -0.2, HI = 2.2, sig = z => 1 / (1 + Math.exp(-z));
  const draw = () => { const eps = +el.querySelector('[data-i=eps]').value, showGrad = el.querySelector('[data-i=grad]').checked, [ctx, W] = fitCanvas(canvas, 1), [ink, faint, body] = chartColours();
    const pad = 30, S = (W - 2 * pad) / (HI - LO), px = (a, b) => [pad + (a - LO) * S, pad + (HI - b) * S], n = 60, c = (W - 2 * pad) / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++){ const a = LO + (i + 0.5) * (HI - LO) / n, b = HI - (j + 0.5) * (HI - LO) / n; ctx.fillStyle = diverging(sig(2 * a - b)); ctx.fillRect(pad + i * c, pad + j * c, c + 0.6, c + 0.6); }
    ctx.strokeStyle = body; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(...px(-0.1, -0.2)); ctx.lineTo(...px(1.1, 2.2)); ctx.stroke();
    ctx.fillStyle = body; ctx.font = '12px system-ui'; ctx.fillText('p = 0.5', ...px(0.05, 1.95));
    ctx.strokeStyle = faint; ctx.strokeRect(pad, pad, W - 2 * pad, W - 2 * pad);
    ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.fillText('input 1', W / 2, W - 8); ctx.save(); ctx.translate(12, W / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('input 2', 0, 0); ctx.restore();
    const p0 = sig(1), g = [(p0 - 1) * 2, (p0 - 1) * -1], corners = [[-1, -1], [-1, 1], [1, -1], [1, 1]].map(([s1, s2]) => [1 + s1 * eps, 1 + s2 * eps, s1, s2]);
    const chosen = [1 + Math.sign(g[0]) * eps, 1 + Math.sign(g[1]) * eps];
    ctx.setLineDash([5, 4]); ctx.strokeStyle = '#E69F00'; ctx.lineWidth = 2; const [ax, ay] = px(1 - eps, 1 + eps); ctx.strokeRect(ax, ay, 2 * eps * S, 2 * eps * S); ctx.setLineDash([]);
    for (const [a, b] of corners){ ctx.beginPath(); ctx.arc(...px(a, b), 5, 0, 2 * Math.PI); ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = '#E69F00'; ctx.stroke(); }
    ctx.beginPath(); ctx.arc(...px(1, 1), 5, 0, 2 * Math.PI); ctx.fillStyle = body; ctx.fill();
    if (showGrad){ const [x0, y0] = px(1, 1), [x1, y1] = px(1 + g[0], 1 + g[1]); ctx.strokeStyle = body; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      const ang = Math.atan2(y1 - y0, x1 - x0); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - 9 * Math.cos(ang - 0.4), y1 - 9 * Math.sin(ang - 0.4)); ctx.lineTo(x1 - 9 * Math.cos(ang + 0.4), y1 - 9 * Math.sin(ang + 0.4)); ctx.closePath(); ctx.fill();
      ctx.textAlign = 'right'; ctx.fillText('∇ₓL', x1 - 6, y1 - 6);
      if (eps > 0){ ctx.beginPath(); ctx.arc(...px(...chosen), 9, 0, 2 * Math.PI); ctx.strokeStyle = '#D55E00'; ctx.lineWidth = 2.5; ctx.stroke(); } }
    const rows = corners.map(([a, b]) => { const z = 2 * a - b, p = sig(z); return [a, b, z, p, -Math.log(p)]; }), worst = Math.max(...rows.map(r => r[4]));
    el.querySelector('[data-o=eps]').textContent = eps.toFixed(2);
    el.querySelector('[data-o=rows]').innerHTML = `<tr class="text-body-secondary"><td>x = (1, 1), unchanged</td><td class="text-end">1</td><td class="text-end">${short(p0)}</td><td class="text-end">${short(-Math.log(p0))}</td></tr>` +
      rows.map(([a, b, z, p, l]) => `<tr${l === worst && eps > 0 ? ' class="fw-bold"' : ''}><td>(${a.toFixed(2)}, ${b.toFixed(2)})</td><td class="text-end">${short(z)}</td><td class="text-end">${short(p)}</td><td class="text-end">${short(l)}</td></tr>`).join('');
    el.querySelector('[data-o=say]').innerHTML = showGrad ? `∇ₓL = (p − 1) w = (${short(g[0])}, ${short(g[1])}); its signs point to the ringed corner, (${chosen.map(v => v.toFixed(2)).join(', ')}).` : 'The corner with the highest loss is in bold.'; };
  el.addEventListener('input', draw); new ResizeObserver(draw).observe(canvas); draw(); }
function oneOrTen(el){        // gradients Part 1: a toy loss of two pixels with curvature; one step of size eps against ten steps of eps / 4, kept in the square
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-6"><canvas style="width:100%;max-width:400px;display:block"></canvas></div>
    <div class="col-md-6"><div class="small mb-2" data-o="f"></div><label class="form-label small mb-0">budget ε = <strong data-o="eps"></strong></label><input type="range" class="form-range" min="0.05" max="0.5" step="0.05" value="0.05" data-i="eps">
    <table class="table table-sm numbers small w-auto mb-2"><thead><tr><th>change δ</th><th class="text-end">δ₁</th><th class="text-end">δ₂</th><th class="text-end">loss</th></tr></thead><tbody data-o="rows"></tbody></table>
    <div class="small text-body-secondary">Colours: the loss, blue high, vermillion low. Dashed square: every change allowed by the budget.</div></div></div>`;
  el.querySelector('[data-o=f]').innerHTML = 'A toy loss of a change δ of two pixels, with curvature: ' + texOf(String.raw`L(\delta) = \delta_1 + 0.3\,\delta_2 - 2\,\delta_1\delta_2`) + '. At δ = 0 its gradient is (1, 0.3).';
  const canvas = el.querySelector('canvas'), R = 0.6, L = ([a, b]) => a + 0.3 * b - 2 * a * b, G = ([a, b]) => [1 - 2 * b, 0.3 - 2 * a], clip = (v, e) => Math.max(-e, Math.min(e, v));
  const draw = () => { const eps = +el.querySelector('[data-i=eps]').value, [ctx, W] = fitCanvas(canvas, 1), [ink, faint, body] = chartColours(), pad = 30, S = (W - 2 * pad) / (2 * R);
    const px = ([a, b]) => [pad + (a + R) * S, pad + (R - b) * S], n = 60, c = (W - 2 * pad) / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++){ const a = -R + (i + 0.5) * 2 * R / n, b = R - (j + 0.5) * 2 * R / n; ctx.fillStyle = diverging(0.5 + L([a, b]) / 2.2); ctx.fillRect(pad + i * c, pad + j * c, c + 0.6, c + 0.6); }
    ctx.strokeStyle = faint; ctx.strokeRect(pad, pad, W - 2 * pad, W - 2 * pad);
    ctx.fillStyle = ink; ctx.font = '12px system-ui'; ctx.textAlign = 'center'; ctx.fillText('δ₁, change of pixel 1', W / 2, W - 8); ctx.save(); ctx.translate(12, W / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('δ₂, change of pixel 2', 0, 0); ctx.restore();
    const [ax, ay] = px([-eps, eps]); ctx.setLineDash([5, 4]); ctx.strokeStyle = body; ctx.lineWidth = 1.5; ctx.strokeRect(ax, ay, 2 * eps * S, 2 * eps * S); ctx.setLineDash([]);
    const one = G([0, 0]).map(g => eps * Math.sign(g)), path = [[0, 0]];
    for (let k = 0; k < 10; k++){ const d = path[path.length - 1], g = G(d); path.push(d.map((v, i) => clip(v + eps / 4 * Math.sign(g[i]), eps))); }
    let best = [0, 0]; for (let i = 0; i <= 80; i++) for (let j = 0; j <= 80; j++){ const d = [-eps + 2 * eps * i / 80, -eps + 2 * eps * j / 80]; if (L(d) > L(best)) best = d; }
    ctx.strokeStyle = '#009E73'; ctx.fillStyle = '#009E73'; ctx.lineWidth = 2; ctx.beginPath(); path.forEach((p, i) => i ? ctx.lineTo(...px(p)) : ctx.moveTo(...px(p))); ctx.stroke();
    path.forEach(p => { ctx.beginPath(); ctx.arc(...px(p), 3, 0, 2 * Math.PI); ctx.fill(); });
    ctx.strokeStyle = '#D55E00'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(...px([0, 0])); ctx.lineTo(...px(one)); ctx.stroke(); ctx.beginPath(); ctx.arc(...px(one), 6, 0, 2 * Math.PI); ctx.stroke();
    ctx.strokeStyle = body; ctx.lineWidth = 1.5; const [bx, by] = px(best); ctx.beginPath(); ctx.moveTo(bx - 7, by - 7); ctx.lineTo(bx + 7, by + 7); ctx.moveTo(bx + 7, by - 7); ctx.lineTo(bx - 7, by + 7); ctx.stroke();
    ctx.beginPath(); ctx.arc(...px([0, 0]), 4, 0, 2 * Math.PI); ctx.fillStyle = body; ctx.fill();
    const end = path[path.length - 1], row = (name, colour, d) => `<tr><td><span style="color:${colour}">●</span> ${name}</td><td class="text-end">${short(d[0])}</td><td class="text-end">${short(d[1])}</td><td class="text-end">${short(L(d))}</td></tr>`;
    el.querySelector('[data-o=eps]').textContent = eps.toFixed(2);
    el.querySelector('[data-o=rows]').innerHTML = row('the image, unchanged', body, [0, 0]) + row('one step of ε along the sign', '#D55E00', one) + row('ten steps of ε / 4, kept in the square', '#009E73', end) + row('the highest loss in the square (×)', body, best); };
  el.addEventListener('input', draw); new ResizeObserver(draw).observe(canvas); draw(); }
function softmaxGap(el){        // gradients Part 2: ten logits, one of them larger than the nine others by a gap; the probabilities
  el.innerHTML = `<div class="row g-3 align-items-center"><div class="col-md-5"><label class="form-label small mb-0">the largest logit is above the nine others by <strong data-o="gap"></strong></label><input type="range" class="form-range" min="0" max="10" step="0.5" value="0" data-i="gap">
    <div class="small" data-o="say"></div></div><div class="col-md-7"><div class="chart-box" style="height:200px"><canvas></canvas></div></div></div>`;
  const [ink, grid] = chartColours();
  const chart = new Chart(el.querySelector('canvas'), {type: 'bar', data: {labels: [...Array(10).keys()].map(String), datasets: [{label: 'probability', data: [], backgroundColor: '#0072B2'}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {display: false}, tooltip: {enabled: false}}, scales: {x: {title: {display: true, text: 'class', color: ink}, ticks: {color: ink}, grid: {display: false}}, y: {min: 0, max: 1, title: {display: true, text: 'probability', color: ink}, ticks: {color: ink}, grid: {color: grid}}}}});
  const draw = () => { const gap = +el.querySelector('[data-i=gap]').value, top = Math.exp(gap) / (Math.exp(gap) + 9), rest = 1 / (Math.exp(gap) + 9);
    chart.data.datasets[0].data = [...Array(10).keys()].map(k => k === 3 ? top : rest); chart.update();
    el.querySelector('[data-o=gap]').textContent = gap.toFixed(1);
    el.querySelector('[data-o=say]').innerHTML = texOf(String.raw`\frac{e^{${gap}}}{e^{${gap}} + 9} = ${top.toFixed(3)}`, true); };
  el.addEventListener('input', draw); draw(); }
function mixedGradient(el){        // gradients Part 3: a linear layer on two examples; the weight-gradient row divided by the bias gradient, as in the batch of one
  const one = ['0001000', '0011000', '0001000', '0001000', '0001000', '0001000', '0011100'], seven = ['1111111', '0000011', '0000110', '0001100', '0011000', '0011000', '0011000'];
  const A = one.join('').split('').map(Number), B = seven.join('').split('').map(Number);
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-5">
    <label class="form-label small mb-0">δ of example A (the 1) = <strong data-o="da"></strong></label><input type="range" class="form-range" min="-1" max="1" step="0.05" value="0.6" data-i="da">
    <label class="form-label small mb-0">δ of example B (the 7) = <strong data-o="db"></strong></label><input type="range" class="form-range" min="-1" max="1" step="0.05" value="0" data-i="db">
    <div class="d-flex gap-2 mb-2"><button class="btn btn-sm btn-outline-primary" data-a="one">a batch of one: δ of B = 0</button><button class="btn btn-sm btn-outline-primary" data-a="two">a batch of two</button></div>
    <div class="small" data-o="say"></div></div>
    <div class="col-md-7"><div class="d-flex flex-wrap gap-3 text-center small">${['image A', 'image B', 'row of the weight gradient ÷ bias gradient'].map((t, i) => `<div><canvas data-c="${i}" width="140" height="140" style="width:140px;height:140px;image-rendering:pixelated;border:1px solid var(--bs-border-color)"></canvas><div style="max-width:150px">${t}</div></div>`).join('')}</div>
    <div class="small text-body-secondary mt-2">Grey: 0 (white) to 1 (black). Blue: above 1. Vermillion: below 0.</div></div></div>`;
  const paint = (k, v) => { const ctx = el.querySelector(`[data-c="${k}"]`).getContext('2d'), c = 20; v.forEach((x, i) => { ctx.fillStyle = greyOrSign(x); ctx.fillRect((i % 7) * c, Math.floor(i / 7) * c, c, c); }); };
  const draw = () => { const da = +el.querySelector('[data-i=da]').value, db = +el.querySelector('[data-i=db]').value, bias = da + db;
    const row = A.map((a, i) => da * a + db * B[i]), read = Math.abs(bias) < 1e-9 ? row.map(() => NaN) : row.map(r => r / bias);
    paint(0, A); paint(1, B); paint(2, read.map(x => isNaN(x) ? 0.5 : x));
    el.querySelector('[data-o=da]').textContent = da.toFixed(2); el.querySelector('[data-o=db]').textContent = db.toFixed(2);
    el.querySelector('[data-o=say]').innerHTML = `weight-gradient row = δ<sub>A</sub> · A + δ<sub>B</sub> · B<br>bias gradient = δ<sub>A</sub> + δ<sub>B</sub> = <strong>${short(bias)}</strong><br>` +
      (Math.abs(bias) < 1e-9 ? 'The bias gradient is 0: nothing can be divided by it.' : `row ÷ bias = <strong>${short(da / bias)}</strong> · A + <strong>${short(db / bias)}</strong> · B`); };
  el.addEventListener('input', draw);
  el.addEventListener('click', e => { const a = e.target.closest('[data-a]'); if (!a) return; el.querySelector('[data-i=db]').value = a.dataset.a === 'one' ? 0 : 0.3; draw(); });
  draw(); }
function suspectBounds(el){        // gradients Part 5: the loss -log p_y and the size of p - onehot(y), as the probability of the given label changes
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-5"><label class="form-label small mb-0">probability of the given label p<sub>y</sub> = <strong data-o="py"></strong></label><input type="range" class="form-range" min="0.01" max="0.99" step="0.01" value="0.3" data-i="py">
    <div class="small mb-1">the rest of the probability, 1 − p<sub>y</sub>, goes</div><div class="btn-group btn-group-sm mb-2"><button class="btn btn-primary" data-s="one">all to one other class</button><button class="btn btn-outline-primary" data-s="nine">evenly to the nine others</button></div>
    <table class="table table-sm numbers small w-auto mb-0"><tbody data-o="rows"></tbody></table></div>
    <div class="col-md-7"><div class="chart-box" style="height:280px"><canvas></canvas></div></div></div>`;
  const [ink, grid] = chartColours(); let spread = 'one';
  const size = (py, s) => s === 'one' ? Math.SQRT2 * (1 - py) : Math.sqrt((1 - py) ** 2 + 9 * ((1 - py) / 9) ** 2);
  const xs = []; for (let p = 0.01; p <= 0.9901; p += 0.01) xs.push(p);
  const line = (f, colour, label, dash, axis) => ({label, data: xs.map(p => ({x: p, y: f(p)})), showLine: true, borderColor: colour, backgroundColor: colour, pointRadius: 0, borderWidth: 2, borderDash: dash || [], yAxisID: axis || 'y'});
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      line(p => size(p, 'one'), '#0072B2', '|p − onehot(y)|, rest on one class'), line(p => size(p, 'nine'), '#56B4E9', '|p − onehot(y)|, rest on nine', [6, 4]),
      line(p => -Math.log(p), '#D55E00', 'loss −log pᵧ (right axis)', [], 'y2'), {label: 'now', data: [], pointRadius: 5, backgroundColor: '#222', order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {min: 0, max: 1, title: {display: true, text: 'pᵧ, probability of the given label', color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {min: 0, max: 1.45, title: {display: true, text: '|p − onehot(y)|', color: ink}, ticks: {color: ink}, grid: {color: grid}},
        y2: {position: 'right', min: 0, max: 4.7, title: {display: true, text: 'loss', color: ink}, ticks: {color: ink}, grid: {display: false}}}}});
  const draw = () => { const py = +el.querySelector('[data-i=py]').value, s = size(py, spread);
    chart.data.datasets[3].data = [{x: py, y: s}]; chart.update();
    el.querySelector('[data-o=py]').textContent = py.toFixed(2);
    el.querySelector('[data-o=rows]').innerHTML = [['loss −log p<sub>y</sub>', -Math.log(py)], ['|p − onehot(y)|', s], ['√2 (1 − p<sub>y</sub>), rest on one class', Math.SQRT2 * (1 - py)], ['√(10/9) (1 − p<sub>y</sub>), rest on nine', Math.sqrt(10 / 9) * (1 - py)]].map(([k, v]) => `<tr><td>${k}</td><td class="text-end">${short(v)}</td></tr>`).join(''); };
  el.addEventListener('input', draw);
  el.addEventListener('click', e => { const b = e.target.closest('[data-s]'); if (!b) return; spread = b.dataset.s; el.querySelectorAll('[data-s]').forEach(x => x.className = 'btn ' + (x.dataset.s === spread ? 'btn-primary' : 'btn-outline-primary')); draw(); });
  draw(); }
function throwSim(vx, vy, bounce){        // differentiable Part 1: simulate() of inverse/physics.py in the page (drag 0.05, 200 steps of 0.01 s); the end point
  let px = 0, py = 0; const dt = 0.01, g = 9.81, c = 0.05;
  for (let k = 0; k < 200; k++){ const sp = Math.hypot(vx, vy); vx += dt * (-c * vx * sp); vy += dt * (-g - c * vy * sp); px += dt * vx; py += dt * vy;
    if (bounce != null && py < 0){ py = -py; vy = -bounce * vy; } }
  return [px, py]; }
function bounceTeeth(el){        // differentiable Part 1: the miss distance against vy (vx = 4.2) with the bounce at the end of a step, at three zooms, and the gradient's tangent
  const WINDOWS = [['1 to 16, every 0.05 (as landscape.png)', 1, 16, 0.05], ['6.5 to 7.5, every 0.002', 6.5, 7.5, 0.002], ['6.95 to 7.05, every 0.0002', 6.95, 7.05, 0.0002]];
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-8"><div class="chart-box" style="height:300px"><canvas></canvas></div></div>
    <div class="col-md-4"><div class="small mb-1">vertical launch speeds drawn</div><div class="btn-group-vertical btn-group-sm mb-2 w-100" data-o="wins"></div>
    <label class="form-label small mb-0">tangent at vy = <strong data-o="at"></strong></label><input type="range" class="form-range" min="6.9" max="7.1" step="0.001" value="7" data-i="at">
    <table class="table table-sm numbers small mb-0"><tbody data-o="rows"></tbody></table></div></div>`;
  const [ink, grid] = chartColours(), miss = vy => { const [x, y] = throwSim(4.2, vy, 0.7); return Math.hypot(x - 6, y - 2); };
  let win = 0;
  el.querySelector('[data-o=wins]').innerHTML = WINDOWS.map((w, i) => `<button class="btn ${i === win ? 'btn-primary' : 'btn-outline-primary'} text-start" data-w="${i}">${w[0]}</button>`).join('');
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'miss distance, bounce at the end of the step', data: [], showLine: true, borderColor: '#0072B2', backgroundColor: '#0072B2', pointRadius: 0, borderWidth: 1.5},
      {label: "the gradient's tangent", data: [], showLine: true, borderColor: '#D55E00', backgroundColor: '#D55E00', pointRadius: 0, borderWidth: 2.5, order: -1},
      {label: 'vy ± 0.2 (finite difference)', data: [], showLine: true, borderDash: [5, 4], borderColor: '#009E73', backgroundColor: '#009E73', pointRadius: 4, borderWidth: 1.5, order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {position: 'bottom', labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {type: 'linear', title: {display: true, text: 'vertical launch speed vy (horizontal 4.2)', color: ink}, ticks: {color: ink, includeBounds: false}, grid: {color: grid}}, y: {title: {display: true, text: 'distance from the target', color: ink}, ticks: {color: ink, includeBounds: false}, grid: {color: grid}}}}});
  const draw = () => { const [, lo, hi, step] = WINDOWS[win], at = +el.querySelector('[data-i=at]').value, pts = [];
    for (let v = lo; v <= hi + 1e-9; v += step) pts.push({x: v, y: miss(v)});
    const h = 1e-7, slope = (miss(at + h) - miss(at - h)) / (2 * h), m0 = miss(at), half = (hi - lo) / 10, fd = (miss(at + 0.2) - miss(at - 0.2)) / 0.4;
    chart.data.datasets[0].data = pts; chart.data.datasets[1].data = [{x: at - half, y: m0 - slope * half}, {x: at + half, y: m0 + slope * half}];
    chart.data.datasets[2].data = [{x: at - 0.2, y: miss(at - 0.2)}, {x: at + 0.2, y: miss(at + 0.2)}];
    const ys = pts.map(p => p.y), top = Math.max(...ys), bottom = Math.min(...ys), margin = 0.08 * (top - bottom || 1);          // the axis fits the curve; the tangent is clipped to it
    chart.options.scales.x.min = lo; chart.options.scales.x.max = hi; chart.options.scales.y.min = bottom - margin; chart.options.scales.y.max = top + margin; chart.update();
    el.querySelector('[data-o=at]').textContent = at.toFixed(3);
    el.querySelector('[data-o=rows]').innerHTML = [['slope from the gradient', slope], ['finite difference, vy ± 0.2', fd], ['miss distance', m0]].map(([k, v]) => `<tr><td>${k}</td><td class="text-end">${short(v)}</td></tr>`).join(''); };
  el.addEventListener('input', draw);
  el.addEventListener('click', e => { const b = e.target.closest('[data-w]'); if (!b) return; win = +b.dataset.w; el.querySelectorAll('[data-w]').forEach(x => x.className = 'btn text-start ' + (+x.dataset.w === win ? 'btn-primary' : 'btn-outline-primary')); draw(); });
  draw(); }
function gaussianBlob(el){        // differentiable Part 2: one 2D Gaussian of Blobs (inverse/render.py), its six numbers on sliders, rendered on 64 x 64 pixels
  const S = [['centre, x', -1, 1, 0.01, 0], ['centre, y', -1, 1, 0.01, 0], ['width along its axis', 0.03, 0.8, 0.01, 0.3], ['width across', 0.03, 0.8, 0.01, 0.1], ['angle (degrees)', 0, 180, 1, 30], ['brightness', -1, 1, 0.05, 1]];
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-auto"><canvas width="256" height="256" style="width:256px;height:256px;image-rendering:pixelated;border:1px solid var(--bs-border-color)"></canvas></div>
    <div class="col-md">${S.map(([t, lo, hi, st, v], i) => `<label class="form-label small mb-0">${t} = <strong data-o="${i}"></strong></label><input type="range" class="form-range" min="${lo}" max="${hi}" step="${st}" value="${v}" data-i="${i}">`).join('')}
    <div class="small text-body-secondary">64 × 64 pixels on the square from −1 to 1. Blue: positive brightness, vermillion: negative.</div></div></div>`;
  const draw = () => { const v = S.map((_, i) => +el.querySelector(`[data-i="${i}"]`).value), [cx, cy, w1, w2, deg, b] = v, a = deg * Math.PI / 180, ctx = el.querySelector('canvas').getContext('2d'), n = 64, c = 4;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++){ const x = -1 + (i + 0.5) * 2 / n - cx, y = 1 - (j + 0.5) * 2 / n - cy, along = x * Math.cos(a) + y * Math.sin(a), across = -x * Math.sin(a) + y * Math.cos(a);
      ctx.fillStyle = diverging(0.5 + 0.5 * b * Math.exp(-0.5 * ((along / w1) ** 2 + (across / w2) ** 2))); ctx.fillRect(i * c, j * c, c, c); }
    v.forEach((x, i) => el.querySelector(`[data-o="${i}"]`).textContent = i === 4 ? x.toFixed(0) : x.toFixed(2)); };
  el.addEventListener('input', draw); draw(); }
function twoViews(el){        // differentiable Part 3: a 6 x 6 scene, its sums seen from above and from the side, and a third view along the diagonals
  const N = 6, hidden = Array.from({length: N * N}, (_, k) => { const r = Math.floor(k / N), c = k % N; return (r < 2 && c < 2) || (r >= 4 && c >= 4) ? 1 : 0; });
  let mine = Array(N * N).fill(0);
  el.innerHTML = `<div class="small mb-2">Click squares of <em>your scene</em> to fill or empty them. Can you make a scene that is <strong>not</strong> the hidden one but has the same two projections?</div>
    <div class="d-flex flex-wrap gap-4 align-items-start"><div data-o="hidden"></div><div data-o="mine"></div>
    <div class="small"><div class="form-check mb-2"><input class="form-check-input" type="checkbox" data-i="diag" id="tv-diag"><label class="form-check-label" for="tv-diag">add a third view, along the diagonals</label></div>
    <div class="d-flex gap-2 mb-2"><button class="btn btn-sm btn-outline-secondary" data-a="clear">Empty my scene</button><button class="btn btn-sm btn-outline-secondary" data-a="copy">Copy the hidden scene</button></div>
    <table class="table table-sm small w-auto mb-0"><tbody data-o="check"></tbody></table></div></div>`;
  const sums = s => ({above: [...Array(N).keys()].map(c => [...Array(N).keys()].reduce((t, r) => t + s[r * N + c], 0)), side: [...Array(N).keys()].map(r => [...Array(N).keys()].reduce((t, c) => t + s[r * N + c], 0)),
    diag: [...Array(2 * N - 1).keys()].map(d => s.reduce((t, v, k) => t + (Math.floor(k / N) + k % N === d ? v : 0), 0))});
  const scene = (s, title, clickable, diag) => { const p = sums(s), cell = 28, bar = v => `<div style="height:${v * 9}px;background:#56B4E9;margin-top:auto"></div>`;
    return `<div class="small fw-semibold mb-1">${title}</div><table style="border-collapse:collapse"><tr><td></td>${p.above.map(v => `<td style="width:${cell}px;height:58px;vertical-align:bottom;padding:0 2px"><div class="d-flex flex-column" style="height:58px">${bar(v)}</div><div class="text-center small">${v}</div></td>`).join('')}<td class="small text-body-secondary ps-1" style="vertical-align:bottom">from above</td></tr>` +
      [...Array(N).keys()].map(r => `<tr><td></td>${[...Array(N).keys()].map(c => `<td ${clickable ? `data-k="${r * N + c}" ` : ''}style="width:${cell}px;height:${cell}px;border:1px solid var(--bs-border-color);background:${s[r * N + c] ? '#222' : 'transparent'};${clickable ? 'cursor:pointer' : ''}"></td>`).join('')}<td class="ps-1"><div class="d-flex align-items-center gap-1"><div style="width:${p.side[r] * 9}px;height:14px;background:#E69F00"></div><span class="small">${p.side[r]}</span></div></td></tr>`).join('') +
      `<tr><td></td><td colspan="${N}" class="small text-body-secondary text-end">from the side →</td></tr></table>` + (diag ? `<div class="small mt-1">diagonals: <span class="font-monospace">${p.diag.join(' ')}</span></div>` : ''); };
  const draw = () => { const diag = el.querySelector('[data-i=diag]').checked, a = sums(hidden), b = sums(mine), same = (x, y) => x.every((v, i) => v === y[i]);
    el.querySelector('[data-o=hidden]').innerHTML = scene(hidden, 'the hidden scene', false, diag); el.querySelector('[data-o=mine]').innerHTML = scene(mine, 'your scene', true, diag);
    const ok = v => v ? '<span class="text-success">✓ the same</span>' : '<span class="text-body-secondary">✗ differ</span>';
    el.querySelector('[data-o=check]').innerHTML = `<tr><td>seen from above</td><td>${ok(same(a.above, b.above))}</td></tr><tr><td>seen from the side</td><td>${ok(same(a.side, b.side))}</td></tr>` +
      (diag ? `<tr><td>along the diagonals</td><td>${ok(same(a.diag, b.diag))}</td></tr>` : '') + `<tr class="fw-semibold"><td>the scenes themselves</td><td>${ok(same(hidden, mine))}</td></tr>`; };
  el.addEventListener('click', e => { const k = e.target.closest('[data-k]'), a = e.target.closest('[data-a]');
    if (k){ mine[+k.dataset.k] ^= 1; draw(); } else if (a){ mine = a.dataset.a === 'copy' ? hidden.slice() : Array(N * N).fill(0); draw(); } });
  el.addEventListener('change', draw); draw(); }
function pinnCandidates(el){        // differentiable Part 4: candidate motions for six swings and the two terms of pinn.py's loss (the law divided by w^4, the start)
  const w = 2 * Math.PI * 6, n = 2000, h = 1 / n, ts = [...Array(n + 1).keys()].map(k => k * h);
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-7"><div class="chart-box" style="height:260px"><canvas></canvas></div></div>
    <div class="col-md-5"><div class="d-flex flex-wrap gap-2 mb-2"><button class="btn btn-sm btn-outline-primary" data-p="true">the true motion</button><button class="btn btn-sm btn-outline-primary" data-p="zero">zero everywhere</button><button class="btn btn-sm btn-outline-primary" data-p="fade">right at first, then fading</button></div>
    <div class="small mb-1">a candidate: the true motion multiplied by an envelope that is 1 until time t₀, then falls smoothly to 0 over a width s</div>
    <label class="form-label small mb-0">t₀ = <strong data-o="t0"></strong></label><input type="range" class="form-range" min="0" max="1" step="0.01" value="0.15" data-i="t0">
    <label class="form-label small mb-0">s = <strong data-o="s"></strong></label><input type="range" class="form-range" min="0.02" max="0.8" step="0.01" value="0.3" data-i="s">
    <table class="table table-sm numbers small w-auto mb-0"><tbody data-o="rows"></tbody></table></div></div>`;
  const [ink, grid] = chartColours(); let zero = false;
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'true motion cos(w t)', data: ts.filter((_, k) => k % 4 === 0).map(t => ({x: t, y: Math.cos(w * t)})), showLine: true, borderColor: '#7f7f7f', pointRadius: 0, borderWidth: 1.2},
      {label: 'candidate', data: [], showLine: true, borderColor: '#0072B2', pointRadius: 0, borderWidth: 2}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {position: 'bottom', labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {min: 0, max: 1, title: {display: true, text: 'time t', color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {min: -1.2, max: 1.2, title: {display: true, text: 'position u', color: ink}, ticks: {color: ink}, grid: {color: grid}}}}});
  const draw = () => { const t0 = +el.querySelector('[data-i=t0]').value, s = +el.querySelector('[data-i=s]').value;
    const env = t => t <= t0 ? 1 : t >= t0 + s ? 0 : 0.5 * (1 + Math.cos(Math.PI * (t - t0) / s)), u = ts.map(t => zero ? 0 : Math.cos(w * t) * env(t));
    let law = 0; for (let k = 1; k < n; k++){ const r = (u[k + 1] - 2 * u[k] + u[k - 1]) / (h * h) + w * w * u[k]; law += r * r; } law /= (n - 1) * w ** 4;
    const start = (u[0] - 1) ** 2 + ((-3 * u[0] + 4 * u[1] - u[2]) / (2 * h)) ** 2, err = Math.sqrt(u.reduce((t, v, k) => t + (v - Math.cos(w * ts[k])) ** 2, 0) / u.length);
    chart.data.datasets[1].data = u.filter((_, k) => k % 4 === 0).map((v, k) => ({x: ts[4 * k], y: v})); chart.update();
    el.querySelector('[data-o=t0]').textContent = t0.toFixed(2); el.querySelector('[data-o=s]').textContent = s.toFixed(2);
    el.querySelector('[data-o=rows]').innerHTML = [['the law term', law], ['the start term', start], ['loss', law + start], ['error against the true motion', err]].map(([k, v], i) => `<tr${i === 2 ? ' class="fw-semibold"' : ''}><td>${k}</td><td class="text-end">${short(v)}</td></tr>`).join(''); };
  el.addEventListener('input', () => { zero = false; draw(); });
  el.addEventListener('click', e => { const b = e.target.closest('[data-p]'); if (!b) return; zero = b.dataset.p === 'zero';
    if (b.dataset.p === 'true') el.querySelector('[data-i=t0]').value = 1; if (b.dataset.p === 'fade'){ el.querySelector('[data-i=t0]').value = 0.15; el.querySelector('[data-i=s]').value = 0.3; } draw(); });
  draw(); }
function rootDescent(el){        // differentiable module M4: gradient descent on (f^2 - x)^2 for one x, from a starting f the student chooses
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-7"><div class="chart-box" style="height:260px"><canvas></canvas></div></div>
    <div class="col-md-5"><label class="form-label small mb-0">x = <strong data-o="x"></strong></label><input type="range" class="form-range" min="0.05" max="1" step="0.05" value="0.5" data-i="x">
    <label class="form-label small mb-0">starting f = <strong data-o="f0"></strong></label><input type="range" class="form-range" min="-1" max="1" step="0.01" value="0.1" data-i="f0">
    <div class="small" data-o="say"></div></div></div>`;
  const [ink, grid] = chartColours(), fs = []; for (let f = -1.2; f <= 1.2001; f += 0.02) fs.push(f);
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'loss (f² − x)²', data: [], showLine: true, borderColor: '#7f7f7f', pointRadius: 0, borderWidth: 2},
      {label: 'gradient descent, η = 0.05', data: [], showLine: true, borderColor: '#0072B2', backgroundColor: '#0072B2', pointRadius: 3, borderWidth: 1, order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {position: 'bottom', labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {min: -1.2, max: 1.2, title: {display: true, text: 'f', color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {min: 0, title: {display: true, text: 'loss', color: ink}, ticks: {color: ink}, grid: {color: grid}}}}});
  const draw = () => { const x = +el.querySelector('[data-i=x]').value, f0 = +el.querySelector('[data-i=f0]').value, L = f => (f * f - x) ** 2, path = [f0];
    for (let k = 0; k < 200; k++){ const f = path[path.length - 1]; path.push(f - 0.05 * 4 * f * (f * f - x)); }
    chart.data.datasets[0].data = fs.map(f => ({x: f, y: L(f)})); chart.data.datasets[1].data = path.slice(0, 40).map(f => ({x: f, y: L(f)})); chart.options.scales.y.max = Math.max(1.2, L(1.2)); chart.update();
    const end = path[path.length - 1], r = Math.sqrt(x);
    el.querySelector('[data-o=x]').textContent = x.toFixed(2); el.querySelector('[data-o=f0]').textContent = f0.toFixed(2);
    el.querySelector('[data-o=say]').innerHTML = `the roots: ±${short(r)}<br>after 200 steps: f = <strong>${short(end)}</strong>` + (Math.abs(f0) < 1e-12 ? ' (the gradient at f = 0 is zero: descent never moves)' : ''); };
  el.addEventListener('input', draw); draw(); }
const WIDGETS = {
  throw(el){ el.innerHTML = `<div class="row g-3 align-items-center"><div class="col-md-4"><label class="form-label small mb-0">horizontal speed <span data-o="vx"></span></label><input type="range" class="form-range" min="0" max="8" step="0.1" value="2" data-i="vx"><label class="form-label small mb-0">vertical speed <span data-o="vy"></span></label><input type="range" class="form-range" min="0" max="16" step="0.1" value="8" data-i="vy"><div class="small">after 2 s the ball is at <strong data-o="end"></strong></div></div><div class="col-md-8"><div class="chart-box" style="height:240px"><canvas></canvas></div></div></div>`;
    const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
    const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [{label: 'flight (no air, no floor)', data: [], showLine: true, borderColor: '#0d6efd', backgroundColor: '#0d6efd', pointRadius: 0, borderWidth: 2}, {label: 'target', data: [{x: 6, y: 2}], pointStyle: 'crossRot', pointRadius: 9, borderColor: '#dc3545', borderWidth: 3}, {label: 'where it is after 2 s', data: [], pointRadius: 6, backgroundColor: '#0d6efd'}]},
      options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 14, font: {size: 11}}}}, scales: {x: {min: 0, max: 16, title: {display: true, text: 'x', color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {min: -10, max: 15, title: {display: true, text: 'y', color: ink}, ticks: {color: ink}, grid: {color: grid}}}}});
    const draw = () => { const vx = +el.querySelector('[data-i=vx]').value, vy = +el.querySelector('[data-i=vy]').value, path = [];
      for (let t = 0; t <= 2.0001; t += 0.05) path.push({x: vx * t, y: vy * t - 9.81 * t * t / 2});
      chart.data.datasets[0].data = path; chart.data.datasets[2].data = [path[path.length - 1]]; chart.update();
      el.querySelector('[data-o=vx]').textContent = vx.toFixed(1); el.querySelector('[data-o=vy]').textContent = vy.toFixed(1); el.querySelector('[data-o=end]').textContent = `(${(2 * vx).toFixed(2)}, ${(2 * vy - 19.62).toFixed(2)})`; };
    el.addEventListener('input', draw); draw(); },
  descent_line(el){ descentLine(el, false); },
  descent_line_start(el){ descentLine(el, true); },
  step_size_parabola(el){ stepSizeParabola(el); },
  adam_first_step(el){ adamFirstStep(el); },
  weighted_sum(el){ weightedSum(el); },
  which_solution_split(el){ whichSolutionSplit(el); },
  few_equations(el){ fewEquations(el); }, valley_paths(el){ valleyPaths(el); }, fourier_phase(el){ fourierPhase(el); },
  fgsm_square(el){ fgsmSquare(el); }, one_or_ten(el){ oneOrTen(el); }, softmax_gap(el){ softmaxGap(el); }, mixed_gradient(el){ mixedGradient(el); }, suspect_bounds(el){ suspectBounds(el); },
  bounce_teeth(el){ bounceTeeth(el); }, gaussian_blob(el){ gaussianBlob(el); }, two_views(el){ twoViews(el); }, pinn_candidates(el){ pinnCandidates(el); }, root_descent(el){ rootDescent(el); } };
function fourierPhase(el){        // parameterisation, Part 1: one Fourier feature sin(b x) on [0, 1] over the 16-period wave, and what it does between two points 1/32 apart
  el.innerHTML = `<div class="chart-box" style="height:260px"><canvas></canvas></div>
    <label class="form-label small mb-0">frequency b = <strong data-o="b"></strong></label><input type="range" class="form-range" min="0" max="120" step="0.5" value="4" data-i="b" style="max-width:420px">
    <div class="small">between the two points, 1/32 apart, the raw input x changes by 0.031; the phase b x turns by <strong data-o="turn"></strong> rad, <strong data-o="periods"></strong> of a period, and the feature moves from <strong data-o="v0"></strong> to <strong data-o="v1"></strong>.</div>`;
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
  const xs = []; for (let i = 0; i <= 600; i++) xs.push(i / 600);
  const x0 = 33 / 64, x1 = 35 / 64;          // the top and the bottom of the 16-period wave, 1/32 apart
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'the 16-period wave', data: xs.map(x => ({x, y: Math.sin(32 * Math.PI * x)})), showLine: true, borderColor: '#adb5bd', borderDash: [3, 3], pointRadius: 0, borderWidth: 1.5},
      {label: 'the feature sin(b x)', data: [], showLine: true, borderColor: '#0d6efd', pointRadius: 0, borderWidth: 2},
      {label: 'two points 1/32 apart', data: [], pointRadius: 6, backgroundColor: '#d63384', order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {min: 0, max: 1, title: {display: true, text: 'x', color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {min: -1.2, max: 1.2, ticks: {color: ink}, grid: {color: grid}}}}});
  const draw = () => { const b = +el.querySelector('[data-i=b]').value, f = x => Math.sin(b * x);
    chart.data.datasets[1].data = xs.map(x => ({x, y: f(x)})); chart.data.datasets[2].data = [{x: x0, y: f(x0)}, {x: x1, y: f(x1)}]; chart.update();
    el.querySelector('[data-o=b]').textContent = b.toFixed(1); el.querySelector('[data-o=turn]').textContent = (b / 32).toFixed(2);
    el.querySelector('[data-o=periods]').textContent = (b / 32 / (2 * Math.PI)).toFixed(2); el.querySelector('[data-o=v0]').textContent = f(x0).toFixed(2); el.querySelector('[data-o=v1]').textContent = f(x1).toFixed(2); };
  el.addEventListener('input', draw); draw(); }
function fewEquations(el){        // Part 1's set-up in miniature: 2 equations, 3 weights; the student chooses w3, and w1, w2 are solved so that both equations hold
  const tex = (s, d) => { try { return katex.renderToString(s, {displayMode: !!d, throwOnError: true}); } catch { return '<code>' + s + '</code>'; } };
  el.innerHTML = `<div class="d-flex flex-wrap align-items-center gap-3"><label class="mb-0 text-nowrap">choose ${tex('w_3')} =&nbsp;<strong data-o="w3"></strong></label>
      <input type="range" class="form-range" style="max-width:320px" min="-2" max="2" step="0.05" value="0.5" data-i="w3"></div>
    <div data-o="eqs"></div><div class="small" data-o="say"></div>`;
  const f = v => (v < 0 ? `(${v.toFixed(2)})` : v.toFixed(2));
  const draw = () => { const w3 = +el.querySelector('[data-i=w3]').value, w1 = (4 - w3) / 3, w2 = (1 + 5 * w3) / 3, e1 = 2 * w1 + w2 - w3, e2 = w1 - w2 + 2 * w3, ok = String.raw`\;\color{#198754}{\checkmark}`;
    el.querySelector('[data-o=w3]').textContent = w3.toFixed(2);
    el.querySelector('[data-o=eqs]').innerHTML =
      tex(String.raw`\text{then}\quad w_1 = \tfrac{4 - w_3}{3} = ${w1.toFixed(2)}, \qquad w_2 = \tfrac{1 + 5 w_3}{3} = ${w2.toFixed(2)}`, true) +
      tex(String.raw`\begin{aligned} 2 w_1 + w_2 - w_3 &= 2 \cdot ${f(w1)} + ${f(w2)} - ${f(w3)} = ${e1.toFixed(2)} &&\text{(must be 3)}${ok} \\ w_1 - w_2 + 2 w_3 &= ${f(w1)} - ${f(w2)} + 2 \cdot ${f(w3)} = ${e2.toFixed(2)} &&\text{(must be 1)}${ok} \end{aligned}`, true);
    el.querySelector('[data-o=say]').innerHTML = `Both equations hold, whatever ${tex('w_3')} you choose: every position of the slider is a different solution, so there are infinitely many.`; };
  el.addEventListener('input', draw); draw(); }
function valleyPaths(el){        // Part 2 in the page: the valley (25 x^2 + y^2) / 2 from (1, 1), step by step, with the learning rates of the runs; the same rules as trajectories.py
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-7"><canvas style="width:100%;max-width:520px;aspect-ratio:1;display:block"></canvas>
    <div class="d-flex gap-2 align-items-center mt-2" style="max-width:520px"><button class="btn btn-sm btn-primary text-nowrap" data-a="play"><i class="bi bi-play-fill"></i> Play</button><button class="btn btn-sm btn-outline-secondary text-nowrap" data-a="reset">Start again</button>
    <input type="range" class="form-range flex-grow-1" min="0" max="60" step="1" value="0" data-i="t"><span class="small text-nowrap">step <strong data-o="step">0</strong></span></div></div>
    <div class="col-md-5"><div class="small mb-1">learning rate η of gradient descent</div><div class="btn-group btn-group-sm mb-2" data-o="lrs"></div>
    <div class="form-check small mb-2"><input class="form-check-input" type="checkbox" data-i="others" id="vp-others"><label class="form-check-label" for="vp-others">also momentum (step η / 10) and Adam (step 0.05)</label></div>
    <div class="small mb-2" data-o="factors"></div>
    <table class="table table-sm numbers small mb-0"><thead><tr><th>run</th><th class="text-end">x (steep)</th><th class="text-end">y (flat)</th><th class="text-end">loss</th></tr></thead><tbody data-o="rows"></tbody></table></div></div>`;
  const canvas = el.querySelector('canvas'), slider = el.querySelector('[data-i=t]'), others = el.querySelector('[data-i=others]'), EDGE = 1.3, SHOWN = 60;
  const loss = ([x, y]) => (25 * x * x + y * y) / 2, grad = ([x, y]) => [25 * x, y];
  const run = rule => { let w = [1, 1]; const st = {}, out = [w]; for (let k = 1; k <= SHOWN; k++){ w = rule(w, grad(w), st, k); out.push(w); } return out; };
  const descent = lr => (w, g) => [w[0] - lr * g[0], w[1] - lr * g[1]];
  const momentum = lr => (w, g, st) => { st.v = (st.v || [0, 0]).map((v, i) => 0.9 * v + g[i]); return [w[0] - lr * st.v[0], w[1] - lr * st.v[1]]; };
  const adam = lr => (w, g, st, k) => { st.m = (st.m || [0, 0]).map((m, i) => 0.9 * m + 0.1 * g[i]); st.v = (st.v || [0, 0]).map((v, i) => 0.999 * v + 0.001 * g[i] * g[i]);
    return w.map((x, i) => x - lr * (st.m[i] / (1 - 0.9 ** k)) / (Math.sqrt(st.v[i] / (1 - 0.999 ** k)) + 1e-8)); };
  const LRS = [0.076, 0.081]; let lr = LRS[0];
  el.querySelector('[data-o=lrs]').innerHTML = LRS.map(v => `<button class="btn ${v === lr ? 'btn-primary' : 'btn-outline-primary'}" data-lr="${v}">η = ${v}</button>`).join('');
  let runs = [];
  const build = () => { runs = [['gradient descent, η = ' + lr, '#0072B2', run(descent(lr))], ['momentum, step ' + +(lr / 10).toFixed(4), '#E69F00', run(momentum(lr / 10))], ['Adam, step 0.05', '#009E73', run(adam(0.05))]];
    const fx = 1 - 25 * lr, fy = 1 - lr;
    el.querySelector('[data-o=factors]').innerHTML = `each step of gradient descent multiplies<br>x by 1 − 25·η = <strong style="color:${Math.abs(fx) > 1 ? '#D55E00' : 'inherit'}">${fx.toFixed(3)}</strong>, y by 1 − η = <strong>${fy.toFixed(3)}</strong>`; };
  const draw = () => { const k = +slider.value, ctx = canvas.getContext('2d'), ratio = window.devicePixelRatio || 1, W = canvas.clientWidth;
    canvas.width = W * ratio; canvas.height = W * ratio; ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const style = getComputedStyle(document.body), ink = style.getPropertyValue('--bs-body-color'), faint = style.getPropertyValue('--bs-border-color'), pad = 28, S = (W - 2 * pad) / (2 * EDGE);
    const px = ([x, y]) => [pad + (x + EDGE) * S, pad + (EDGE - y) * S], inside = ([x, y]) => Math.abs(x) <= EDGE && Math.abs(y) <= EDGE;
    ctx.clearRect(0, 0, W, W); ctx.strokeStyle = faint; ctx.lineWidth = 1; ctx.strokeRect(pad, pad, W - 2 * pad, W - 2 * pad);
    ctx.save(); ctx.beginPath(); ctx.rect(pad, pad, W - 2 * pad, W - 2 * pad); ctx.clip();
    for (const L of [0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5, 5.5, 8, 11, 15, 20]){ ctx.beginPath(); ctx.ellipse(...px([0, 0]), Math.sqrt(2 * L / 25) * S, Math.sqrt(2 * L) * S, 0, 0, 2 * Math.PI); ctx.stroke(); }
    ctx.restore();
    ctx.fillStyle = ink; ctx.font = '12px system-ui'; ctx.textAlign = 'center'; ctx.fillText('x: steep (curvature 25)', W / 2, W - 8);
    ctx.save(); ctx.translate(12, W / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('y: flat (curvature 1)', 0, 0); ctx.restore();
    const [bx, by] = px([0, 0]); ctx.lineWidth = 2; ctx.strokeStyle = ink; ctx.beginPath(); ctx.moveTo(bx - 7, by); ctx.lineTo(bx + 7, by); ctx.moveTo(bx, by - 7); ctx.lineTo(bx, by + 7); ctx.stroke();
    const [sx, sy] = px([1, 1]); ctx.fillStyle = ink; ctx.beginPath(); ctx.arc(sx, sy, 5, 0, 2 * Math.PI); ctx.fill(); ctx.textAlign = 'right'; ctx.fillText('start', sx - 8, sy - 6);
    const shown = others.checked ? runs : runs.slice(0, 1);
    for (const [, colour, path] of shown){ const upto = path.slice(0, k + 1), out = upto.findIndex(p => !inside(p)), seen = out < 0 ? upto : upto.slice(0, out);
      ctx.strokeStyle = colour; ctx.fillStyle = colour; ctx.lineWidth = 1.5; ctx.beginPath(); seen.forEach((p, i) => i ? ctx.lineTo(...px(p)) : ctx.moveTo(...px(p))); ctx.stroke();
      seen.forEach((p, i) => { ctx.beginPath(); ctx.arc(...px(p), i === seen.length - 1 && out < 0 ? 6 : 2.5, 0, 2 * Math.PI); ctx.fill(); });
      if (out >= 0){ ctx.fillStyle = '#D55E00'; ctx.textAlign = 'center'; ctx.font = 'bold 13px system-ui'; ctx.fillText(`left the picture at step ${out}: it diverges`, W / 2, pad + 18); ctx.font = '12px system-ui'; } }
    el.querySelector('[data-o=step]').textContent = k;
    el.querySelector('[data-o=rows]').innerHTML = shown.map(([name, c, path]) => { const p = path[k], big = v => Math.abs(v) > 1e4 ? v.toExponential(1) : short(v);
      return `<tr><td><span style="color:${c}">●</span> ${name}</td><td class="text-end">${big(p[0])}</td><td class="text-end">${big(p[1])}</td><td class="text-end">${big(loss(p))}</td></tr>`; }).join(''); };
  let timer = null; const stop = () => { clearInterval(timer); timer = null; };
  el.querySelector('[data-a=play]').addEventListener('click', () => { if (timer) return stop(); if (+slider.value >= +slider.max) slider.value = 0;
    timer = setInterval(() => { slider.value = Math.min(+slider.max, +slider.value + 1); draw(); if (+slider.value >= +slider.max) stop(); }, 120); });
  el.querySelector('[data-a=reset]').addEventListener('click', () => { stop(); slider.value = 0; draw(); });
  el.addEventListener('click', e => { const b = e.target.closest('[data-lr]'); if (!b) return; lr = +b.dataset.lr;
    el.querySelectorAll('[data-lr]').forEach(x => x.className = 'btn ' + (+x.dataset.lr === lr ? 'btn-primary' : 'btn-outline-primary')); stop(); slider.value = 0; build(); draw(); });
  slider.addEventListener('input', () => { stop(); draw(); }); others.addEventListener('change', draw);
  new ResizeObserver(draw).observe(canvas); build(); draw(); }
function whichSolutionSplit(el){        // Part 1 in the page: 20 equations, 100 unknowns; each w split into its part along the 20 rows and the rest, for three runs
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-lg-7"><div class="chart-box" style="height:360px"><canvas></canvas></div>
    <div class="d-flex gap-2 align-items-center mt-2"><button class="btn btn-sm btn-primary text-nowrap" data-a="play"><i class="bi bi-play-fill"></i> Play</button><button class="btn btn-sm btn-outline-secondary text-nowrap" data-a="reset">Start again</button>
    <input type="range" class="form-range flex-grow-1" min="0" max="200" step="1" value="0" data-i="t"><span class="small text-nowrap">step <strong data-o="step">0</strong></span></div></div>
    <div class="col-lg-5"><table class="table table-sm numbers small mb-1"><thead><tr><th>run</th><th class="text-end">along the rows</th><th class="text-end">the other part</th><th class="text-end">training loss</th><th class="text-end">test error</th></tr></thead><tbody data-o="rows"></tbody></table>
    <div class="small text-body-secondary">The problem of your run with the default seed, replayed step by step: at the last step the numbers are those of your table.</div></div></div>`;
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
  const D = WIDGET_DATA.which_solution_split, colours = {'gradient descent from zero': '#0d6efd', 'gradient descent from a large random start': '#fd7e14', 'Adam from zero': '#d63384'};
  if (!D){ el.innerHTML = '<div class="text-body-secondary small">This figure needs handouts/widget_data/optimiser/which_solution_split.json (python handouts/widget_data/make_widget_data.py).</div>'; return; }
  const kept = D.steps, xs = D.smallest;      // the three runs of which_solution with the default seed, computed by the lab's own code: the last step is the run's table
  const runs = Object.entries(D.runs).map(([name, path]) => [name, colours[name] || '#6c757d', path.map(([x, y, loss, test]) => ({x, y, loss, test}))]);
  const ymax = Math.max(...runs.flatMap(r => r[2].map(p => p.y))) * 1.08, xmax = Math.max(...runs.flatMap(r => r[2].map(p => p.x))) * 1.08;
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'every exact solution', data: [{x: xs, y: 0}, {x: xs, y: ymax}], showLine: true, borderColor: '#198754', borderDash: [6, 4], pointRadius: 0, borderWidth: 2},
      {label: 'the smallest solution', data: [{x: xs, y: 0}], pointRadius: 7, pointStyle: 'rectRot', backgroundColor: '#198754', order: -3},
      ...runs.flatMap(([name, c]) => [{label: name, data: [], showLine: true, borderColor: c, pointRadius: 0, borderWidth: 2},
                                      {label: '', data: [], pointRadius: 6, backgroundColor: c, order: -2}])]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 12, font: {size: 11}, filter: i => i.text !== ''}}, tooltip: {enabled: false}},
      scales: {x: {min: 0, max: xmax, title: {display: true, text: 'size of the part along the 20 rows (where a descent step can move)', color: ink}, ticks: {color: ink}, grid: {color: grid}},
        y: {min: 0, max: ymax, title: {display: true, text: 'size of the other part (80 directions)', color: ink}, ticks: {color: ink}, grid: {color: grid}}}}});
  const slider = el.querySelector('[data-i=t]'); slider.max = runs[0][2].length - 1;
  const draw = () => { const k = +slider.value;
    runs.forEach(([, , path], i) => { chart.data.datasets[2 + 2 * i].data = path.slice(0, k + 1).map(p => ({x: p.x, y: p.y})); chart.data.datasets[3 + 2 * i].data = [path[k]]; });
    chart.update(); el.querySelector('[data-o=step]').textContent = kept[k].toLocaleString('en');
    el.querySelector('[data-o=rows]').innerHTML = runs.map(([name, c, path]) => { const p = path[k];
      return `<tr><td><span style="color:${c}">●</span> ${name}</td><td class="text-end">${short(p.x)}</td><td class="text-end">${p.y < 1e-9 ? 0 : short(p.y)}</td><td class="text-end">${short(p.loss)}</td><td class="text-end">${short(p.test)}</td></tr>`; }).join(''); };
  let timer = null; const stop = () => { clearInterval(timer); timer = null; };
  el.querySelector('[data-a=play]').addEventListener('click', () => { if (timer) return stop(); if (+slider.value >= +slider.max) slider.value = 0;
    timer = setInterval(() => { const k = +slider.value; slider.value = Math.min(+slider.max, k + 1); draw(); if (+slider.value >= +slider.max) stop(); }, 40); });
  el.querySelector('[data-a=reset]').addEventListener('click', () => { stop(); slider.value = 0; draw(); });
  slider.addEventListener('input', () => { stop(); draw(); }); draw(); }
function weightedSum(el){        // two objectives f1 = x^2, f2 = (x - 2)^2 and the minimum of a f1 + (1 - a) f2, in x and in the plane of the two losses
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-6"><div class="chart-box" style="height:280px"><canvas data-c="x"></canvas></div></div>
    <div class="col-md-6"><div class="chart-box" style="height:280px"><canvas data-c="front"></canvas></div></div>
    <div class="col-12"><label class="form-label small mb-0">weight on f1 = <strong data-o="a"></strong>, on f2 = <strong data-o="b"></strong></label><input type="range" class="form-range" min="0" max="1" step="0.05" value="0.5" data-i="a" style="max-width:420px">
    <div class="small">minimum of the weighted sum at <span class="font-monospace">x = <strong data-o="x"></strong></span>: f1 = <strong data-o="f1"></strong>, f2 = <strong data-o="f2"></strong></div></div></div>`;
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
  const xs = []; for (let x = -1; x <= 3.0001; x += 0.05) xs.push(x);
  const scale = (t, extra) => Object.assign({title: {display: true, text: t, color: ink}, ticks: {color: ink}, grid: {color: grid}}, extra);
  const opts = (xt, yt, xr, yr) => ({animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}}, scales: {x: scale(xt, xr), y: scale(yt, yr)}});
  const line = (label, data, color, dash) => ({label, data, showLine: true, borderColor: color, borderDash: dash || [], pointRadius: 0, borderWidth: 2});
  const left = new Chart(el.querySelector('[data-c=x]'), {type: 'scatter', data: {datasets: [
      line('f1 = x²', xs.map(x => ({x, y: x * x})), '#6c757d', [5, 4]), line('f2 = (x − 2)²', xs.map(x => ({x, y: (x - 2) ** 2})), '#adb5bd', [2, 3]),
      line('weighted sum', [], '#0d6efd'), {label: 'its minimum', data: [], pointRadius: 6, backgroundColor: '#d63384', order: -1}]},
    options: opts('x', 'loss', {min: -1, max: 3}, {min: 0, max: 6})});
  const front = []; for (let x = 0; x <= 2.0001; x += 0.05) front.push({x: x * x, y: (x - 2) ** 2});
  const right = new Chart(el.querySelector('[data-c=front]'), {type: 'scatter', data: {datasets: [
      line('every x from 0 to 2', front, '#6c757d'), {label: 'the minimum of the weighted sum', data: [], pointRadius: 6, backgroundColor: '#d63384', order: -1}]},
    options: opts('f1', 'f2', {min: 0, max: 4.2}, {min: 0, max: 4.2})});
  const draw = () => { const a = +el.querySelector('[data-i=a]').value, x0 = 2 * (1 - a), f1 = x0 * x0, f2 = (x0 - 2) ** 2;
    left.data.datasets[2].data = xs.map(x => ({x, y: a * x * x + (1 - a) * (x - 2) ** 2})); left.data.datasets[3].data = [{x: x0, y: a * f1 + (1 - a) * f2}]; left.update();
    right.data.datasets[1].data = [{x: f1, y: f2}]; right.update();
    el.querySelector('[data-o=a]').textContent = a.toFixed(2); el.querySelector('[data-o=b]').textContent = (1 - a).toFixed(2);
    el.querySelector('[data-o=x]').textContent = short(x0); el.querySelector('[data-o=f1]').textContent = short(f1); el.querySelector('[data-o=f2]').textContent = short(f2); };
  el.addEventListener('input', draw); draw(); }
function stepSizeParabola(el){        // gradient descent on f(w) = 25 w^2 from w = 1: each step multiplies w by 1 - 50 lr
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-7"><div class="chart-box" style="height:300px"><canvas></canvas></div></div>
    <div class="col-md-5"><label class="form-label small mb-0">learning rate η = <strong data-o="lr"></strong></label><input type="range" class="form-range" min="0.002" max="0.05" step="0.001" value="0.01" data-i="lr">
    <div class="small mb-2">one step: <span class="font-monospace">w ← w − η · 50 w = <strong data-o="factor"></strong> · w</span></div>
    <table class="table table-sm numbers small w-auto mb-0"><thead><tr><th>step</th><th class="text-end">w</th></tr></thead><tbody data-o="rows"></tbody></table></div></div>`;
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
  const curve = []; for (let w = -2.2; w <= 2.2001; w += 0.05) curve.push({x: w, y: 25 * w * w});
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'loss f(w) = 25 w²', data: curve, showLine: true, borderColor: '#6c757d', pointRadius: 0, borderWidth: 2},
      {label: 'gradient descent from w = 1', data: [], showLine: true, borderColor: '#0d6efd', backgroundColor: '#0d6efd', pointRadius: 4, borderWidth: 1.5, order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {min: -2.2, max: 2.2, title: {display: true, text: 'w', color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {min: 0, max: 125, title: {display: true, text: 'loss', color: ink}, ticks: {color: ink}, grid: {color: grid}}}}});
  const draw = () => { const lr = +el.querySelector('[data-i=lr]').value, factor = 1 - 50 * lr, ws = [1];
    for (let k = 0; k < 12; k++) ws.push(ws[ws.length - 1] * factor);
    chart.data.datasets[1].data = ws.filter(w => Math.abs(w) <= 2.2).map(w => ({x: w, y: 25 * w * w})); chart.update();
    el.querySelector('[data-o=lr]').textContent = lr.toFixed(3); el.querySelector('[data-o=factor]').textContent = factor.toFixed(2);
    el.querySelector('[data-o=rows]').innerHTML = ws.slice(0, 7).map((w, k) => `<tr><td>${k}</td><td class="text-end">${short(w)}</td></tr>`).join('') + `<tr><td>12</td><td class="text-end">${short(ws[12])}</td></tr>`; };
  el.addEventListener('input', draw); draw(); }
function adamFirstStep(el){        // the first step of plain descent and of Adam on one weight, line by line as in adam() of optim/updates.py
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-6"><label class="form-label small mb-0">gradient g = <strong data-o="g"></strong></label><input type="range" class="form-range" min="-3" max="3" step="0.1" value="0" data-i="lg">
    <div class="small text-body-secondary mb-2">the slider moves g from 0.001 to 1,000; both use learning rate η = 0.01</div>
    <table class="table table-sm numbers small w-auto mb-0"><tbody data-o="rows"></tbody></table></div>
    <div class="col-md-6"><div class="chart-box" style="height:260px"><canvas></canvas></div></div></div>`;
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color'), lr = 0.01;
  const gs = []; for (let e = -3; e <= 3.0001; e += 0.1) gs.push(10 ** e);
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'plain descent: η · g', data: gs.map(g => ({x: g, y: lr * g})), showLine: true, borderColor: '#6c757d', pointRadius: 0, borderWidth: 2},
      {label: "Adam's first step", data: gs.map(g => ({x: g, y: lr * g / (g + 1e-8)})), showLine: true, borderColor: '#0d6efd', pointRadius: 0, borderWidth: 2},
      {label: 'your g', data: [], pointRadius: 5, backgroundColor: '#d63384', order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {type: 'logarithmic', title: {display: true, text: 'size of the gradient g', color: ink}, ticks: {color: ink, autoSkip: false, maxRotation: 0, callback: v => Number.isInteger(Math.log10(v)) ? short(v) : ''}, grid: {color: grid}},
        y: {type: 'logarithmic', title: {display: true, text: 'size of the first step', color: ink}, ticks: {color: ink, autoSkip: false, callback: v => Number.isInteger(Math.log10(v)) ? short(v) : ''}, grid: {color: grid}}}}});
  const draw = () => { const g = 10 ** +el.querySelector('[data-i=lg]').value, m = 0.1 * g, v = 0.001 * g * g, mh = m / (1 - 0.9), vh = v / (1 - 0.999), step = lr * mh / (Math.sqrt(vh) + 1e-8);
    el.querySelector('[data-o=g]').textContent = short(g);
    el.querySelector('[data-o=rows]').innerHTML = [['plain descent: step = η · g', lr * g],
      ['Adam: m = 0.9 · 0 + 0.1 · g', m], ['Adam: v = 0.999 · 0 + 0.001 · g²', v], ['Adam: m̂ = m / (1 − 0.9)', mh], ['Adam: v̂ = v / (1 − 0.999)', vh], ['Adam: step = η · m̂ / √v̂', step]]
      .map(([k, x]) => `<tr><td>${k}</td><td class="text-end">${short(x)}</td></tr>`).join('');
    chart.data.datasets[2].data = [{x: g, y: lr * g}, {x: g, y: step}]; chart.update(); };
  el.addEventListener('input', draw); draw(); }
function descentLine(el, movable){        // gradient descent on (x + 2y - 4)^2: the solutions are a line; from (0, 0), or from a start the student clicks
  el.innerHTML = `<div class="row g-3 align-items-start"><div class="col-md-auto"><div class="chart-box" style="width:360px;height:420px"><canvas></canvas></div></div>
    <div class="col-md"><div class="d-flex flex-wrap gap-2 mb-2"><button class="btn btn-sm btn-primary" data-a="1">One step</button><button class="btn btn-sm btn-outline-primary" data-a="10">Ten steps</button><button class="btn btn-sm btn-outline-secondary" data-a="0">Start again</button></div>
    <div class="form-check small mb-2"><input class="form-check-input" type="checkbox" id="closest-${movable ? 1 : 0}" data-closest><label class="form-check-label" for="closest-${movable ? 1 : 0}">show the solution closest to the origin</label></div>
    ${movable ? '<div class="small text-body-secondary mb-2">Click in the figure to start somewhere else.</div>' : ''}
    <div class="small">learning rate 0.05</div><table class="table table-sm numbers small w-auto mt-1 mb-0"><thead><tr><th>step</th><th>point</th><th>x + 2y − 4</th><th>gradient</th></tr></thead><tbody data-o="rows"></tbody></table></div></div>`;
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
  const lr = 0.05, lo = -1, hi = 5, start0 = movable ? [3, 4] : [0, 0];
  let path = [start0];
  const chart = new Chart(el.querySelector('canvas'), {type: 'scatter', data: {datasets: [
      {label: 'solutions of x + 2y = 4', data: [{x: lo, y: (4 - lo) / 2}, {x: hi, y: (4 - hi) / 2}], showLine: true, borderColor: '#6c757d', backgroundColor: '#6c757d', pointRadius: 0, borderWidth: 2},
      {label: 'gradient descent', data: [], showLine: true, borderColor: '#0d6efd', backgroundColor: '#0d6efd', pointRadius: 4, borderWidth: 2},
      {label: 'start', data: [], pointStyle: 'rect', pointRadius: 6, backgroundColor: '#fd7e14', order: -2},
      {label: 'closest to the origin', data: [], showLine: true, borderDash: [5, 4], borderColor: '#d63384', backgroundColor: '#d63384', pointRadius: [0, 6], borderWidth: 1.5, order: -1}]},
    options: {animation: false, maintainAspectRatio: false, plugins: {legend: {position: 'bottom', labels: {color: ink, boxWidth: 12, font: {size: 11}}}, tooltip: {enabled: false}},
      scales: {x: {min: lo, max: hi, title: {display: true, text: 'x', color: ink}, ticks: {color: ink, stepSize: 1}, grid: {color: grid}}, y: {min: lo, max: hi, title: {display: true, text: 'y', color: ink}, ticks: {color: ink, stepSize: 1}, grid: {color: grid}}},
      onClick: movable ? (e, _, c) => { const x = c.scales.x.getValueForPixel(e.x), y = c.scales.y.getValueForPixel(e.y);
        if (x >= lo && x <= hi && y >= lo && y <= hi){ path = [[Math.round(x * 10) / 10, Math.round(y * 10) / 10]]; draw(); } } : undefined}});
  const r = v => v.toFixed(2).replace(/^-(0\.00)$/, '$1');
  const draw = () => { chart.data.datasets[1].data = path.map(([x, y]) => ({x, y})); chart.data.datasets[2].data = [{x: path[0][0], y: path[0][1]}];
    chart.data.datasets[3].data = el.querySelector('[data-closest]').checked ? [{x: 0, y: 0}, {x: 0.8, y: 1.6}] : []; chart.update();
    const shown = path.length > 12 ? [...path.slice(0, 6).map((p, k) => [k, p]), null, ...path.slice(-4).map((p, k) => [path.length - 4 + k, p])] : path.map((p, k) => [k, p]);
    el.querySelector('[data-o=rows]').innerHTML = shown.map(s => { if (!s) return '<tr><td colspan="4">…</td></tr>'; const [k, [x, y]] = s, res = x + 2 * y - 4;
      return `<tr><td>${k}</td><td>(${r(x)}, ${r(y)})</td><td>${r(res)}</td><td>(${r(2 * res)}, ${r(4 * res)})</td></tr>`; }).join(''); };
  const step = n => { for (let k = 0; k < n; k++){ const [x, y] = path[path.length - 1], res = x + 2 * y - 4; path.push([x - lr * 2 * res, y - lr * 4 * res]); } draw(); };
  el.addEventListener('click', e => { const a = e.target.closest('[data-a]'); if (!a) return; if (a.dataset.a === '0') path = [path[0]]; else step(Number(a.dataset.a)); draw(); });
  el.querySelector('[data-closest]').addEventListener('change', draw); draw(); }
async function send(block, body){ await post(BASE + '/api/block', {block, ...body}); drawn = ''; await refresh(); }
function sweepReference(b){        // D7, in a follow-on lab: the values of a class sweep you did not run, from the reference, once you have predicted
  if (!AHEAD || !state) return '';
  const cards = state.slides[at].cards.filter(c => (b.cards || []).includes(c.id) && c.class_sweep), many = cards.filter(c => c.others.length).length > 1;
  let h = '', waiting = 0;
  for (const c of cards){ waiting += c.others_waiting;
    if (!c.others.length) continue;
    h += `<div class="small fw-semibold mt-3 mb-1">The values you did not run${many ? `: <code>${esc(c.line.replace(/^python -m \S*\./, ''))}</code>` : ''}</div><div class="table-responsive"><table class="table table-sm numbers w-auto mb-0"><tbody>`
      + c.others.map(o => `<tr><td>${Object.entries(o.values).map(e => `<span class="badge text-bg-light border me-1">${esc(e[0])} ${esc(e[1])}</span>`).join('')}</td><td>${esc(o.outcome)}</td><td class="text-body-secondary text-nowrap">reference, not your run (seed ${fmt(o.seed)})</td></tr>`).join('') + '</tbody></table></div>'; }
  if (waiting) h += `<p class="small text-body-secondary mt-2 mb-0"><i class="bi bi-people"></i> Ahead of the class: write your prediction above, and the reference results of the ${waiting} value${waiting > 1 ? 's' : ''} you do not run appear here.</p>`;
  return h; }
function nextLine(){             // the end of a lab: what comes next in its session
  if (!NEXT) return '';
  const body = NEXT.next ? `Next in this session: <strong>${esc(NEXT.next.title)}</strong>${LIVE ? ` <a class="btn btn-sm btn-primary ms-2" href="/lab/${NEXT.next.stem}/#0">Open it <i class="bi bi-arrow-right"></i></a>` : ''}`
    : `Last lab of this session.${LIVE ? ' <a class="btn btn-sm btn-outline-secondary ms-2" href="/">All labs <i class="bi bi-grid-3x3-gap"></i></a>' : ''}`;
  return `<section class="blk blk-next"><div class="blk-tag">${esc(NEXT.date)} &middot; ${esc(NEXT.theme)}</div><p class="d-flex flex-wrap align-items-center gap-1 mb-0">${body}</p></section>`; }
function compare(g, k){
  const beside = g.chart && g.metrics.length <= 3;      // with more columns the table needs the full width, and the chart goes below it
  let h = `<div class="card mb-4"><div class="card-header"><i class="bi bi-bar-chart-line"></i> Your runs of <code>${esc(g.name)}</code>, side by side</div><div class="card-body"><div class="row g-3"><div class="${beside ? 'col-md-7' : 'col-12'}"><div class="table-responsive"><table class="table table-sm numbers mb-0"><thead><tr><th>options</th><th>seed</th>${g.metrics.map(m => `<th class="text-end">${metricName(m)}</th>`).join('')}</tr></thead><tbody>`;
  h += g.rows.map(r => `<tr><td>${Object.keys(r.options || {}).length ? Object.entries(r.options).map(e => `<span class="badge ${(r.set || []).includes(e[0]) ? 'text-bg-light border' : 'text-body-secondary border border-light-subtle'} me-1" title="${(r.set || []).includes(e[0]) ? 'you set it' : 'the default'}">${esc(e[0])} ${fmt(e[1])}</span>`).join('') : '<span class="text-body-secondary">defaults</span>'}</td><td>${fmt(r.seed)}</td>${g.metrics.map(m => `<td class="text-end">${m in r.metrics ? fmt(r.metrics[m]) : '<span class="text-body-secondary" title="this run does not have this number">&ndash;</span>'}</td>`).join('')}</tr>`).join('');
  h += '</tbody></table></div></div>';
  if (g.chart) h += `<div class="${beside ? 'col-md-5' : 'col-md-7'}"><div class="chart-box"><canvas data-compare="${k}"></canvas></div></div>`;
  else h += '';
  return h + `</div>${g.chart ? '' : '<p class="small text-body-secondary mt-2 mb-0">Give one option three or more different values and a chart of the result against it appears here.</p>'}</div></div>`; }
function plots(cards){ while (charts.length) charts.pop().destroy();
  const ink = getComputedStyle(document.body).getPropertyValue('--bs-secondary-color'), grid = getComputedStyle(document.body).getPropertyValue('--bs-border-color');
  for (const canvas of document.querySelectorAll('canvas[data-chart]')){ const c = cards[Number(canvas.dataset.chart)], mine = c.mine.curve, ref = c.reference && c.reference.curve;
    const sets = [{label: 'yours', data: mine.x.map((x, i) => ({x, y: mine.y[i]})), borderColor: '#0d6efd', backgroundColor: '#0d6efd', borderWidth: 2, pointRadius: 0}];
    if (ref) sets.push({label: 'reference', data: ref.x.map((x, i) => ({x, y: ref.y[i]})), borderColor: '#adb5bd', backgroundColor: '#adb5bd', borderWidth: 2, borderDash: [6, 4], pointRadius: 0});
    charts.push(new Chart(canvas, {type: 'line', data: {datasets: sets}, options: {animation: false, maintainAspectRatio: false, plugins: {legend: {labels: {color: ink, boxWidth: 18, font: {size: 11}}}},
      scales: {x: {type: 'linear', title: {display: true, text: mine.x_name, color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {title: {display: true, text: metricName(mine.y_name), color: ink}, ticks: {color: ink}, grid: {color: grid}}}}})); }
  const colours = ['#198754', '#0d6efd', '#dc3545', '#fd7e14', '#6f42c1', '#20c997'];
  for (const canvas of document.querySelectorAll('canvas[data-compare]')){ const g = state.slides[at].compare[Number(canvas.dataset.compare)].chart;
    const sets = g.series.map((s, k) => ({label: s.label, data: s.x.map((x, i) => ({x, y: s.y[i]})), borderColor: colours[k % colours.length], backgroundColor: colours[k % colours.length], borderWidth: 2, pointRadius: 4}));
    charts.push(new Chart(canvas, {type: 'line', data: {datasets: sets}, options: {animation: false, maintainAspectRatio: false, plugins: {legend: {display: g.series.length > 1, labels: {color: ink, boxWidth: 14, font: {size: 11}}}},
      scales: {x: {type: g.log ? 'logarithmic' : 'linear', title: {display: true, text: g.x_name.replace(/_/g, ' '), color: ink}, ticks: {color: ink}, grid: {color: grid}}, y: {title: {display: true, text: metricName(g.y_name), color: ink}, ticks: {color: ink}, grid: {color: grid}}}}})); } }
function stat(i){ const x = SLIDES[i], w = state && state.slides[i] && state.slides[i].work; let icon = 'bi-circle', note = '', ran = 0, total = 0;      /* ran, total: the pieces of work of the page done, and all of them (work_items on the server) */
    if (w){ ran = w.done; total = w.total; }
    if (total){ note = ran ? `${ran}/${total}` : ''; icon = ran === total ? 'bi-check-circle-fill text-success' : ran ? 'bi-circle-half text-primary' : 'bi-circle'; }
    else if (!x.commands.length && !x.predictions.length) icon = 'bi-file-text';
    return {icon, note, ran, total}; }
function partName(x){ return x.title.replace(/\s*\(.*min.*\)$/, ''); }
function menu(){ const here = SLIDES[at]; let items = '';
  const item = (i, label, st, extra, sub) => { const x = SLIDES[i], on = i === at;
    return `<a href="#${i}" class="list-group-item list-group-item-action d-flex align-items-center gap-2 ${sub ? 'subpage' : ''} ${on ? 'active' : ''} ${x.when && !on ? 'when-' + x.when : ''}" data-go="${i}" ${x.when === 'home' ? 'title="At home, or if you finish early"' : ''}><i class="bi ${on ? st.icon.split(' ')[0] : st.icon}"></i><span class="flex-grow-1 text-truncate">${esc(label)}</span>${extra}<span class="small opacity-75">${st.note}</span></a>`; };
  SLIDES.forEach((x, i) => { const home = x.when === 'home' && !(x.pages > 1 && x.page_no > 1) ? '<i class="bi bi-house small" title="At home, or if you finish early"></i>' : '';
    if (!(x.pages > 1)){ items += item(i, partName(x), stat(i), home); return; }
    if (x.page_no === 1){ const mine = SLIDES.map((y, k) => k).filter(k => SLIDES[k].title === x.title), sts = mine.map(stat), core = sts.filter((t, n) => !(SLIDES[mine[n]].page || '').startsWith('Extra')), ran = core.reduce((n, t) => n + t.ran, 0), total = core.reduce((n, t) => n + t.total, 0)      /* the part's icon: its Extra pages are optional */, open = here.title === x.title;
      const st = {icon: total ? (ran === total ? 'bi-check-circle-fill text-success' : ran ? 'bi-circle-half text-primary' : 'bi-circle') : 'bi-file-text', note: ran ? `${ran}/${total}` : ''};
      items += `<a href="#${i}" class="list-group-item list-group-item-action d-flex align-items-center gap-2 ${open ? 'part-open' : ''} ${x.when && !open ? 'when-' + x.when : ''}" data-go="${i}"><i class="bi ${st.icon}"></i><span class="flex-grow-1 text-truncate">${esc(partName(x))}</span>${home}<span class="small opacity-75">${open ? '' : st.note}</span></a>`;
      if (open) mine.forEach((k, n) => { items += item(k, SLIDES[k].page || 'Introduction', sts[n], '', true); }); } });
  if ($('parts').dataset.items !== items){ $('parts').innerHTML = items; $('parts2').innerHTML = items; $('parts').dataset.items = items; } }      /* redrawn only when it changed: a click must not land on a list being replaced */
function pagesteps(){ const s = SLIDES[at], box = $('pagesteps');
  if (!(s.pages > 1)){ box.innerHTML = ''; return; }
  const mine = SLIDES.map((y, k) => k).filter(k => SLIDES[k].title === s.title);
  box.innerHTML = mine.map((k, n) => `<a href="#${k}" data-go="${k}" class="pstep ${k === at ? 'on' : k < at ? 'past' : ''}"><span class="pnum">${n + 1}</span><span class="plabel">${esc(SLIDES[k].page || 'Introduction')}</span></a>`).join(''); }
function nextPage(){ if (at >= SLIDES.length - 1) return '';
  const n = SLIDES[at + 1], same = n.title === SLIDES[at].title, label = same ? (n.page || partName(n)) : partName(n);
  return `<div class="pagenext"><a class="btn btn-outline-primary" href="#${at + 1}" data-go="${at + 1}">Next${same ? '' : ' part'}: ${esc(label)} <i class="bi bi-arrow-right"></i></a></div>`; }
function steppers(root){ root.querySelectorAll('ol.stepper').forEach((ol, n) => { const items = [...ol.children], key = 'steps:' + location.pathname + ':' + at + ':' + n;
    let k = Math.min(items.length, Math.max(1, Number(localStorage.getItem(key)) || 1));
    const bar = document.createElement('div'); bar.className = 'stepper-bar';
    const draw = (fresh) => { items.forEach((li, i) => { li.classList.toggle('d-none', i >= k); li.classList.toggle('latest', !!fresh && i === k - 1); });
      bar.innerHTML = k < items.length ? `<button class="btn btn-sm btn-outline-primary" data-stepnext>Next step</button> <span class="small text-body-secondary ms-1">${k} of ${items.length}</span> <button class="btn btn-sm btn-link text-body-secondary" data-stepall>Show all</button>` : ''; };
    bar.addEventListener('click', e => { if (e.target.closest('[data-stepnext]')) k++; else if (e.target.closest('[data-stepall]')) k = items.length; else return; localStorage.setItem(key, k); draw(true); });
    ol.after(bar); draw(false); }); }
function show(){
  const s = SLIDES[at]; history.replaceState(null, '', '#' + at); if (LIVE && visited !== at){ visited = at; post(BASE + '/api/visit', {slide: at}).catch(() => { visited = null; }); } $('brand').textContent = SLIDES[0].title; $('title').textContent = partName(s); document.title = s.page ? s.page + ' · ' + partName(s) : s.title; pagesteps();
  $('prev').disabled = at === 0; $('next').disabled = at === SLIDES.length - 1; $('bar').style.width = (100 * (at + 1) / SLIDES.length) + '%'; menu();
  if ($('text').dataset.at !== String(at)){ $('text').innerHTML = s.html + (at === SLIDES.length - 1 ? nextLine() : nextPage()); $('text').dataset.at = at; typeset($('text')); steppers($('text')); drawn = '';
    for (const b of s.blocks) if (b.kind === 'explore' && WIDGETS[b.widget]){ const el = $('text').querySelector(`[data-ui="${b.id}"]`); el.dataset.widget = '1'; WIDGETS[b.widget](el); } }
  const cards = state ? state.slides[at].cards : (LIVE ? [] : s.commands.map(c => ({id: c.id, line: c.line})));
  const typing = document.activeElement && document.activeElement.closest && document.activeElement.closest('form[data-follow]');
  if (typing){ answers[typing.dataset.follow].draft = typing.querySelector('input').value; return; }       // do not redraw while a follow-up is being typed
  if (document.activeElement && document.activeElement.dataset && (document.activeElement.dataset.args || document.activeElement.dataset.wait || document.activeElement.dataset.draft || document.activeElement.dataset.wvalue)) return;      // nor while a command line or an answer is being typed
  const groups = state ? state.slides[at].compare : [];
  const now = at + JSON.stringify(cards) + JSON.stringify(answers) + JSON.stringify(groups) + JSON.stringify(running) + JSON.stringify(queued) + JSON.stringify(Object.entries(logs).map(e => [e[0], e[1].job, e[1].done])) + JSON.stringify(edits) + JSON.stringify(state ? [state.skipped, state.predictions, state.revisions] : []) + JSON.stringify(reopened) + JSON.stringify(state ? state.slides[at].blocks : 0) + JSON.stringify(wforms) + JSON.stringify(gpick) + JSON.stringify(ungated) + JSON.stringify(grefused) + JSON.stringify(state ? state.details : 0);
  if (now === drawn) return;                               // nothing changed: leave charts, pictures and sound players alone
  drawn = now;
  for (const place of $('text').querySelectorAll('.cell-slot')){ const ids = place.dataset.cards.split(','); place.innerHTML = cards.map((c, k) => ids.includes(c.id) ? card(c, k) : '').join(''); }
  for (const b of s.blocks){ const el = $('text').querySelector(`[data-ui="${b.id}"]`); if (el && !el.dataset.widget){ el.innerHTML = blockui(b); typeset(el); } }
  for (const b of s.blocks) if (b.after){ const sec = $('text').querySelector(`[data-block="${b.id}"]`), st = state && state.slides[at].blocks[b.id]; if (sec){ sec.classList.toggle('gated', !!(LIVE && st && st.locked && !ungated[b.id])); sec.classList.toggle('unknown', !!(LIVE && !state)); } }      /* before the first answer from the server, whether a step is folded is not known: it is not drawn at all, so that it does not flash open */
  let prev = null;                 // folded blocks one after the other, waiting for the same answer: one quiet line for all of them
  for (const b of s.blocks){ const sec = $('text').querySelector(`[data-block="${b.id}"]`); if (!sec) continue; const folded = sec.classList.contains('gated');
    const more = folded && prev && prev.after === b.after; sec.classList.toggle('gated-more', !!more);
    if (folded && !more){ const line = sec.querySelector('.gtext'), next = s.blocks.slice(s.blocks.indexOf(b) + 1).find(x => x.after === b.after);
      if (line && !line.dataset.one) line.dataset.one = line.textContent;
      if (line) line.textContent = next && b.after !== 'runs' ? 'The rest of this step opens once you have answered the question above.' : line.dataset.one; }
    prev = folded ? b : null; }
  const swept = s.blocks.filter(b => b.kind === 'sweep').flatMap(b => b.modules);
  let h = groups.map((g, k) => swept.some(m => m.endsWith('.' + g.name)) ? '' : compare(g, k)).join('');
  if (LIVE && (s.predictions.length || cards.length)) h += `<div class="mb-4 pt-3 border-top askzone"><div class="d-flex flex-wrap gap-2 align-items-center"><span class="small text-body-secondary me-1"><i class="bi bi-chat-dots"></i> About this part</span>${s.predictions.length ? '<button class="btn btn-sm btn-outline-primary" data-ask="prediction">Check my prediction</button>' : ''}<button class="btn btn-sm btn-outline-primary" data-ask="quiz">Quiz me</button></div>${answer(at + ':')}</div>`;
  $('cards').innerHTML = h; typeset($('cards')); for (const place of $('text').querySelectorAll('.cell-slot')) typeset(place); if (LIVE){ plots(cards); attachRuns(s); }
}
async function follow(place, job){ const a = answers[place];
  while (true){ const r = await (await fetch(BASE + '/api/answer?job=' + job)).json(); a.text = r.text; a.error = r.error; a.session = r.session || a.session; a.usage = r.usage;
    if (r.done){ a.done = true; show(); return; }
    const box = document.querySelector(`.answer[data-place="${place}"] .live`); if (box){ box.innerHTML = rich(a.text); drawn = ''; } else show();
    await new Promise(f => setTimeout(f, 700)); } }
async function put(place, body){ const r = await post(BASE + '/api/assistant', body); if (!r.ok){ toast(r.status === 409 ? 'Choose an assistant on the settings page first' : 'The assistant could not be started'); return; }
  const got = await r.json(), old = answers[place], turns = body.followup && old ? [...old.turns, {who: old.label, text: old.text}, {who: 'you', text: body.followup}] : [];
  answers[place] = {label: got.label || SET.label, text: '', done: false, error: null, session: old && old.session, turns}; show(); follow(place, got.job); }
let SET = {configured: false, assistant: null, label: ''}, pending = null;      // the assistant chosen on the settings page; the question waiting while the dialog is open
async function askq(place, body, url){ if (!SET.configured){ pending = {url}; bootstrap.Modal.getOrCreateInstance($('asksetup')).show(); return; }      // nothing is asked before the student has chosen
  if (SET.assistant === 'off') return;
  if (SET.assistant === 'clipboard'){ const r = await fetch(url + '&for=chat'); copy(await r.text(), 'Question for a chat', 'runs/_guide/question_for_chat.md'); return; }
  put(place, body); }
async function launch(place, given){ const box = document.querySelector(`input[data-args="${place}"]`), what = given || (box && {module: box.dataset.module, args: box.value}); if (!what) return;
  if (running){ if (!queued.some(q => q.place === place) && running.place !== place){ queued.push({place, ...what}); toast('Queued: it starts when the current run ends'); drawn = ''; show(); } return; }
  const r = await (await post(BASE + '/api/run', {module: what.module, args: what.args, card: place})).json();
  if (r.error){ toast(r.error); if (queued.length){ const next = queued.shift(); launch(next.place, next); } return; }
  running = {job: r.job, place}; logs[place] = {job: r.job, output: '', done: false, code: null, line: r.line, seconds: 0}; show();
  while (true){ const p = await (await fetch(BASE + '/api/run?job=' + r.job)).json(); Object.assign(logs[place], {output: p.output, done: p.done, code: p.code, seconds: p.seconds});
    const pre = document.querySelector(`pre[data-log="${place}"]`); if (pre){ pre.textContent = p.output; pre.scrollTop = pre.scrollHeight; }
    const clock = document.querySelector(`[data-clock="${place}"]`); if (clock && !p.done){ const about = clock.textContent.match(/of about (\d+) s/); clock.innerHTML = `<span class="spinner-border spinner-border-sm"></span> still running &middot; ${Math.round(p.seconds)} s` + (about ? ` of about ${about[1]} s` : ''); }
    if (p.done){ if (clock){ clock.className = 'badge text-bg-success'; clock.innerHTML = p.code === 0 ? '<i class="bi bi-check2-circle"></i> finished: the result is waiting for you' : '<i class="bi bi-x-circle"></i> stopped with an error'; } break; }
    await new Promise(f => setTimeout(f, 600)); }
  running = null; await refresh(); show();
  if (queued.length){ const next = queued.shift(); launch(next.place, next); } }
document.addEventListener('input', e => { if (e.target.dataset && e.target.dataset.args){ edits[e.target.dataset.args] = e.target.value; const b = document.querySelector(`[data-run="${e.target.dataset.args}"]`); if (b) b.disabled = /(^|\s)[A-Za-z](\s|$)/.test(e.target.value); }
  if (e.target.dataset && e.target.dataset.draft) drafts[e.target.dataset.draft] = e.target.value;
  if (e.target.dataset && e.target.dataset.wait) waits[e.target.dataset.wait] = e.target.value;
  if (e.target.dataset && e.target.dataset.wvalue) (wforms[e.target.dataset.wvalue] = wforms[e.target.dataset.wvalue] || {}).value = e.target.value; });
document.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.dataset && e.target.dataset.args){ e.target.blur(); const b = document.querySelector(`[data-run="${e.target.dataset.args}"]`); if (b) b.click(); } });
document.addEventListener('focusout', e => { if (e.target.dataset && (e.target.dataset.args || e.target.dataset.wait || e.target.dataset.draft || e.target.dataset.wvalue)) setTimeout(show, 0); });
let seen = null;                   // the version of the lab's text and of the guide's code this page was built from
let visited = null;                // the part last reported as open, kept so that the list of all labs can bring you back to it
async function refresh(){ if (!LIVE) return; try { state = await (await fetch(BASE + '/api/state')).json(); if (seen === null) seen = state.version; else if (state.version !== seen){ location.reload(); return; } show(); tgates(); } catch {} }
function go(i){ at = Math.max(0, Math.min(SLIDES.length - 1, i)); show(); window.scrollTo(0, 0); const open = bootstrap.Offcanvas.getInstance($('menu')); if (open) open.hide(); }
document.addEventListener('click', async e => { const a = e.target.closest('[data-ensure]'); if (!a || !LIVE) return;     // the student's file may not exist yet: the server creates it (with a starter) before the editor opens it
  e.preventDefault(); try { await post(BASE + '/api/ensure-file', {block: a.dataset.ensure}); } catch {} location.href = a.href; });
document.addEventListener('click', async e => { const z = e.target.closest('[data-zoom]'); if (z){ $('bigimg').src = z.src; $('zoomcap').textContent = z.dataset.zoom; bootstrap.Modal.getOrCreateInstance($('zoom')).show(); return; }
  if (e.target.closest('[data-reset]')){ e.preventDefault(); if (!LIVE) return; const p = await (await fetch(BASE + '/api/reset')).json();
    $('resettext').innerHTML = (p.folders.length || p.files.length) ? `<p>This deletes <strong>${p.runs} run${p.runs === 1 ? '' : 's'}</strong> of this lab's experiments, <strong>${p.predictions} written prediction${p.predictions === 1 ? '' : 's'}</strong> and <strong>${p.answers || 0} answer${p.answers === 1 ? '' : 's'}</strong>. It cannot be undone.</p><p class="small text-body-secondary mb-0">${[...p.folders, ...p.files].map(esc).join('<br>')}</p>` : '<p class="mb-0">There is nothing to delete: no runs and no predictions yet.</p>';
    $('resetgo').disabled = !(p.folders.length || p.files.length); bootstrap.Modal.getOrCreateInstance($('resetbox')).show(); return; }
  if (e.target.id === 'resetgo'){ await post(BASE + '/api/reset', {confirm: true}); for (const k of Object.keys(answers)) delete answers[k];
    for (const box of [drafts, ungated, reopened, wforms, gpick, grefused]) for (const k of Object.keys(box)) delete box[k];      /* what the page itself kept of this lab goes too */
    try { for (const k of Object.keys(localStorage)) if (k.startsWith('steps:' + location.pathname + ':') || k === 'theory-open:' + STEM) localStorage.removeItem(k); } catch {} topened = {};
    bootstrap.Modal.getInstance($('resetbox')).hide(); $('text').dataset.at = ''; drawn = ''; at = 0; await refresh(); toast('The lab is as new'); return; }
  const sug = e.target.closest('[data-suggest]'); if (sug){ const box = document.querySelector(`input[data-args="${sug.dataset.for}"]`); const words = box.value.split(' ');
    const card = state && state.slides[at].cards.find(c => at + ':' + c.id === sug.dataset.for), template = card ? card.args.split(' ') : words;
    let k = template.findIndex(w => /^[A-Za-z]$/.test(w));              /* the place of the value in the card's own command, so that a second choice replaces the first */
    if (k < 0 || k >= words.length) k = words.findIndex(w => /^[A-Za-z]$/.test(w));
    if (k >= 0){ words[k] = sug.dataset.suggest; edits[sug.dataset.for] = words.join(' '); } show(); return; }
  const ca = e.target.closest('[data-copy-args]'); if (ca){ const box = document.querySelector(`input[data-args="${ca.dataset.copyArgs}"]`); copy(`python -m ${box.dataset.module} ${box.value}`.trim(), 'Command'); return; }
  const uq = e.target.closest('[data-unqueue]'); if (uq){ const k = queued.findIndex(q => q.place === uq.dataset.unqueue); if (k >= 0) queued.splice(k, 1); drawn = ''; show(); return; }
  const stop = e.target.closest('[data-stop]'); if (stop){ post(BASE + '/api/stop', {job: stop.dataset.stop}); return; }
  const run = e.target.closest('[data-run]'); if (run){ const place = run.dataset.run;
    launch(place, run.dataset.rmodule ? {module: run.dataset.rmodule, args: run.dataset.rargs} : undefined); return; }
  const ug = e.target.closest('[data-ungate]'); if (ug){ const first = SLIDES[at].blocks.find(x => x.id === ug.dataset.ungate); for (const x of SLIDES[at].blocks) if (x.id === ug.dataset.ungate || (first && first.after !== 'runs' && x.after === first.after)) ungated[x.id] = true; drawn = ''; show(); return; }
  const wk = e.target.closest('[data-work]'); if (wk){ e.preventDefault(); if (LIVE) location.href = BASE + '/api/work'; return; }
  const wc = e.target.closest('[data-wconf],[data-wchoice]'); if (wc){ const d = wc.dataset, pid = d.wconf || d.wchoice, w = wforms[pid] = wforms[pid] || {};
    if (d.wconf) w.confidence = w.confidence === Number(d.n) ? undefined : Number(d.n);
    else { const q = SLIDES[at].predictions.find(p => p.id === pid), multi = q && q.form && q.form.multi, now = [].concat(w.choice || []);
      w.choice = multi ? (now.includes(d.opt) ? now.filter(o => o !== d.opt) : [...now.filter(o => d.opt === 'none' ? false : o !== 'none'), d.opt]) : d.opt; }
    drawn = ''; show(); return; }
  const gp = e.target.closest('[data-gpick]'); if (gp){ const key = gp.dataset.gpick, [bid, row] = [key.split(':p')[0], key.split(':p')[1]], st = state.slides[at].blocks[bid], said = ((st.saved.rows || {})[row] || {}).prediction;
    const now = key in gpick ? gpick[key] : [].concat(said || []), o = gp.dataset.opt;
    gpick[key] = gp.dataset.multi ? (now.includes(o) ? now.filter(x => x !== o) : [...now.filter(x => o === 'none' ? false : x !== 'none'), o]) : [o]; drawn = ''; show(); return; }
  const sr = e.target.closest('[data-gsaverun]'); if (sr){ const d = sr.dataset, b = SLIDES[at].blocks.find(x => x.id === d.gsaverun), saved = ((state.slides[at].blocks[d.gsaverun] || {}).saved || {}).rows || {};
    const toks = d.rargs.split(' ').map((t, k) => /^[A-Za-z]$/.test(t) ? (drafts[d.place + ':v' + k] || '').trim() : t), args = toks.join(' '), norun = d.norun === '1';      // norun: ahead of the class, a row saved without its run
    if (toks.some(t => !t) && !norun){ toast('Fill in the value first'); const box = document.querySelector(`input[data-draft^="${d.place}:v"]`); if (box) box.focus(); return; }
    const which = Number(d.row) >= 0 ? [Number(d.row)] : b.rows.map((_, i) => i), c = state.slides[at].cards.find(x => at + ':' + x.id === d.place);
    if (c && c.predict && c.waiting && Number(d.row) >= 0){ const w = wforms[c.predict] || {};
      if (!((w.value !== undefined && String(w.value).trim() !== '') || [].concat(w.choice || []).length)){ toast('Answer the question of this step too'); return; } }
    for (const row of which){ const key = d.gsaverun + ':p' + row, said = (saved[row] || {}).prediction;
      const value = b.choices.length ? (key in gpick ? (b.multi ? gpick[key] : gpick[key][0]) : undefined) : (key in drafts ? drafts[key] : undefined);
      if (value !== undefined && JSON.stringify(value) !== JSON.stringify(said) && !(Array.isArray(value) && !value.length) && value !== ''){ delete gpick[key]; delete drafts[key]; await send(d.gsaverun, {row, prediction: value}); }
      else if (!said && which.length === 1){ toast('Choose or write a prediction first'); return; } }
    if (c && c.predict && c.waiting && Number(d.row) >= 0){ const w = wforms[c.predict]; await post(BASE + '/api/prediction', {id: c.predict, text: '', value: w.value, choice: w.choice, confidence: w.confidence}); delete wforms[c.predict]; }
    if (norun){ drawn = ''; await refresh(); return; }
    if (b.repeat) launched[d.place] = Number(d.row);
    launch(d.place, {module: d.rmodule, args}); return; }
  const gs = e.target.closest('[data-gsug]'); if (gs){ drafts[gs.dataset.gsug] = gs.dataset.v; drawn = ''; show(); return; }
  const gr = e.target.closest('[data-gsave],[data-gattach],[data-gout],[data-gnote],[data-inote]'); if (gr){ const d = gr.dataset;
    if (d.gsave){ const key = d.gsave + ':p' + d.row, b = SLIDES[at].blocks.find(x => x.id === d.gsave);
      const value = b.choices.length ? (b.multi ? (gpick[key] || []) : (gpick[key] || [])[0]) : (document.querySelector(`[data-draft="${key}"]`) || {}).value;
      if (!value || (Array.isArray(value) && !value.length)){ toast('Choose or write a prediction first'); return; }
      delete gpick[key]; delete drafts[key]; await send(d.gsave, {row: Number(d.row), prediction: value}); }
    else if (d.gattach){ const r = await (await post(BASE + '/api/block', {block: d.gattach, row: Number(d.row), attach: true})).json(); grefused[d.gattach + ':' + d.row] = r.error || ''; if (r.error) toast(r.error); drawn = ''; await refresh(); }
    else if (d.gout){ const key = d.gout + ':o' + d.row, el = document.querySelector(`[data-draft="${key}"]`), v = el ? el.value.trim() : ''; if (!v) return; delete drafts[key]; await send(d.gout, {row: Number(d.row), outcome: v}); }
    else if (d.gnote){ const key = d.gnote + ':w' + d.row, el = document.querySelector(`[data-draft="${key}"]`); delete drafts[key]; await send(d.gnote, {row: Number(d.row), note: el ? el.value.trim() : ''}); }
    else if (d.inote){ const key = d.inote + ':n' + d.attempt, el = document.querySelector(`[data-draft="${key}"]`); delete drafts[key]; await send(d.inote, {attempt: d.attempt, note: el ? el.value : ''}); }
    return; }
  const gd = e.target.closest('[data-guide]'); if (gd){ await send(gd.dataset.guide, {guide: Number(gd.dataset.n)}); return; }
  const bl = e.target.closest('[data-check],[data-savetext],[data-reveal],[data-quiz],[data-derive],[data-feedback]'); if (bl){ const d = bl.dataset;
    const take = key => { const el = document.querySelector(`[data-draft="${key}"]`), v = el ? el.value : ''; delete drafts[key]; if (el) el.blur(); return v; };
    if (d.check){ const boxes = [...document.querySelectorAll(`[data-field="${d.check}"]`)], values = boxes.map(b => b.value); boxes.forEach(b => { delete drafts[b.dataset.draft]; b.blur(); }); await send(d.check, {values}); }
    else if (d.savetext){ const text = take(d.savetext); if (!text.trim()){ toast('Write something first'); return; } await send(d.savetext, {text}); }
    else if (d.reveal) await send(d.reveal, {reveal: true});
    else if (d.quiz) await send(d.quiz, {item: Number(d.item), choice: d.choice});
    else if (d.derive) await send(d.derive, d.show ? {item: Number(d.item), text: take(d.derive + ':' + d.item), reveal: true} : {item: Number(d.item), text: take(d.derive + ':' + d.item)});
    else if (d.feedback) askq(at + ':blk:' + d.feedback, {kind: 'feedback', slide: at, card: '', block: d.feedback}, BASE + `/api/ask?kind=feedback&slide=${at}&block=${d.feedback}`);
    return; }
  const re = e.target.closest('[data-reopen],[data-cancel]'); if (re){ if (re.dataset.reopen){ reopened[re.dataset.reopen] = true; const c = state.slides[at].cards.find(x => at + ':' + x.id === re.dataset.reopen), r = c && state.revisions && state.revisions[c.predict], d = c && (r && r.length ? r[r.length - 1].detail : state.details[c.predict]); if (d) wforms[c.predict] = {...d}; } else delete reopened[re.dataset.cancel]; drawn = ''; show(); return; }
  const ans = e.target.closest('[data-answer],[data-skip]'); if (ans){ const pid = ans.dataset.answer || ans.dataset.skip, box = document.querySelector(`textarea[data-wait="${pid}"][data-place="${ans.dataset.place}"]`), text = box ? box.value.trim() : '', w = wforms[pid] || {};
    const given = (w.value !== undefined && String(w.value).trim() !== '') || (w.choice && [].concat(w.choice).length);
    if (ans.dataset.answer && !text && !given){ toast('Write a line first' + (ans.textContent.includes('show') ? ', or press Skip' : '')); if (box) box.focus(); return; }
    await post(BASE + '/api/prediction', ans.dataset.answer ? {id: pid, text, value: w.value, choice: w.choice, confidence: w.confidence} : {id: pid, skip: true}); delete waits[pid]; delete wforms[pid]; delete reopened[ans.dataset.place]; if (box) box.blur();
    drawn = ''; await refresh(); return; }
  const md = e.target.closest('[data-module]'); if (md){ e.preventDefault(); openModule(md.dataset.module); return; }
  const pt = e.target.closest('[data-part]'); if (pt){ e.preventDefault();             // a link to another slide of this lab, and maybe to a figure on it
    const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-'), name = pt.dataset.widgetName, k = SLIDES.findIndex(s => slug(s.title).startsWith(pt.dataset.part) && (!name || (s.blocks || []).some(x => x.widget === name))); if (k < 0) return; go(k);
    const b = name && (SLIDES[k].blocks || []).find(x => x.widget === name), el = b && $('text').querySelector(`[data-ui="${b.id}"]`);
    if (el) setTimeout(() => el.scrollIntoView({behavior: 'smooth', block: 'center'}), 50); return; }
  const b = e.target.closest('[data-copy],[data-ask],[data-go]'); if (!b) return;
  if (b.dataset.go !== undefined){ e.preventDefault(); go(Number(b.dataset.go)); }
  else if (b.dataset.copy) copy(b.dataset.copy, 'Command');
  else askq(at + ':' + (b.dataset.card || ''), {kind: b.dataset.ask, slide: at, card: b.dataset.card || ''}, BASE + `/api/ask?kind=${b.dataset.ask}&slide=${at}&card=${b.dataset.card || ''}`); });
document.addEventListener('submit', e => { const f = e.target.closest('form[data-follow]'); if (!f) return; e.preventDefault(); const place = f.dataset.follow, a = answers[place], text = f.querySelector('input').value.trim(); if (!text) return;
  f.querySelector('input').blur(); a.draft = ''; toast('Sent to your assistant'); put(place, {followup: text, session: a.session}); });
async function assistants(){ if (!LIVE){ $('whobox').classList.add('d-none'); $('home').classList.add('d-none'); for (const b of document.querySelectorAll('[data-reset],[data-work]')) b.classList.add('d-none'); return; }
  try { SET = await (await fetch('/api/settings')).json(); } catch {}
  const back = '/settings?back=' + encodeURIComponent(BASE + '/'); $('whobox').href = back; document.querySelector('[data-setup="open"]').href = back;
  $('whobox').title = 'Settings: the assistant (' + (SET.configured ? SET.label : 'not chosen yet') + '), your work, starting again'; $('whodot').classList.toggle('d-none', !!SET.configured);
  document.body.classList.toggle('assist-off', SET.assistant === 'off'); }
window.addEventListener('pageshow', e => { if (e.persisted) assistants(); });       // back from the settings page
document.addEventListener('click', async e => { const t = e.target.closest('[data-setup]'); if (!t || t.dataset.setup === 'open') return;
  bootstrap.Modal.getOrCreateInstance($('asksetup')).hide();
  if (t.dataset.setup === 'copy' && pending){ const r = await fetch(pending.url + '&for=chat'); copy(await r.text(), 'Question for a chat', 'runs/_guide/question_for_chat.md'); }
  else if (t.dataset.setup === 'off'){ await post('/api/settings', {assistant: 'off'}); await assistants(); toast('Assistant off: you can turn it on again in the settings'); } });
function slug(t){ return t.trim().toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').replace(/\s/g, '-'); }      // GitHub's anchor for a heading, so links work in the page and on GitHub alike
let topened = {}; try { topened = JSON.parse(localStorage.getItem('theory-open:' + STEM) || '{}'); } catch {}      // closed sections the student opened with "Show it now"
function drawNote(box, text, prefix){                           // a note or the glossary, drawn once: headings get GitHub's anchors, figures their served address
  box.innerHTML = rich(text.replace(/^<!--[\s\S]*?-->[ \t]*$/gm, '')); for (const h of box.querySelectorAll('h1,h2,h3,h4')) h.id = prefix + slug(h.textContent); for (const t of box.querySelectorAll('table')) t.classList.add('table', 'table-sm');
  for (const a of box.querySelectorAll('a[href^="http"]')){ a.target = '_blank'; a.rel = 'noopener'; }
  for (const img of box.querySelectorAll('img')){ const f = (img.getAttribute('src') || '').match(/^(?:\.\/)?figures\/([\w.-]+)$/); if (f) img.src = FIGURES + '/' + f[1]; img.classList.add('tfig'); img.dataset.zoom = img.alt || 'Figure'; }
  box.dataset.drawn = '1'; }
function tgates(){ const closed = (state && state.theory_closed) || [];       // a gated section shows its heading and a soft gate until its block has an answer; without a live state nothing is closed
  for (const sec of document.querySelectorAll('#theorytext .tsec')) sec.classList.toggle('closed', closed.includes(sec.dataset.tsec) && !topened[sec.dataset.tsec]); }
function tab(which){ $('theorytext').classList.toggle('d-none', which !== 'lab'); $('glossarytext').classList.toggle('d-none', which !== 'glossary');
  for (const b of document.querySelectorAll('#theorytabs [data-tab]')) b.classList.toggle('active', b.dataset.tab === which); }
function showAt(anchor){ bootstrap.Offcanvas.getOrCreateInstance($('theory')).show();
  const target = anchor && document.getElementById(anchor); if (target){ target.scrollIntoView({block: 'start'}); target.classList.add('flash'); setTimeout(() => target.classList.remove('flash'), 1600); } else $('theorybody').scrollTop = 0; }
function theory(anchor){ const box = $('theorytext');
  if (!box.dataset.drawn){ drawNote(box, THEORY, '');
    for (const h of box.querySelectorAll('h2')){ const g = GATES[h.id]; if (!g) continue;       // everything up to the next heading of the same level goes behind the gate
      const sec = document.createElement('div'), body = document.createElement('div'); sec.className = 'tsec'; sec.dataset.tsec = h.id; body.className = 'tbody';
      while (h.nextSibling && !/^H[12]$/.test(h.nextSibling.tagName || '')) body.appendChild(h.nextSibling);
      sec.innerHTML = `<div class="tgate small text-body-secondary"><i class="bi bi-lock"></i> Read this after you have ${g.runs ? 'run the experiments of' : 'done'} <a href="#${g.slide}" data-go="${g.slide}">${esc(g.part)}</a>: it answers a question there. <button class="btn btn-sm btn-link p-0 align-baseline" data-topen="${h.id}">Show it now</button></div>`; sec.appendChild(body); h.after(sec); } }
  tgates(); tab('lab'); showAt(anchor); }
function glossary(anchor){ const box = $('glossarytext'); if (!box.dataset.drawn) drawNote(box, GLOSSARY, 'g-'); tab('glossary'); showAt(anchor ? 'g-' + anchor : ''); }
$('theory').addEventListener('show.bs.offcanvas', () => document.body.classList.add('theory-side')); $('theory').addEventListener('hide.bs.offcanvas', () => document.body.classList.remove('theory-side'));      // however the panel opens (button, a link in the handout, a note or an answer), the slide makes room for it; closing it gives the room back
if (GLOSSARY !== null){ $('theorytabs').classList.remove('d-none'); if (THEORY === null) $('theorytabs').querySelector('[data-tab="lab"]').parentElement.classList.add('d-none'); }
if (THEORY === null && GLOSSARY === null) $('theorybtn').classList.add('d-none'); else $('theorybtn').onclick = () => THEORY !== null ? theory('') : glossary('');
document.addEventListener('click', e => { const a = e.target.closest('[data-theory], [data-glossary], [data-tab], [data-topen], a[href]'); if (!a) return;      // a link into a theory note or the glossary: from the handout, from a note, or in an assistant's answer
  if (a.dataset.tab){ a.dataset.tab === 'lab' ? theory('') : glossary(''); return; }
  if (a.dataset.topen){ topened[a.dataset.topen] = true; try { localStorage.setItem('theory-open:' + STEM, JSON.stringify(topened)); } catch {} tgates(); return; }
  if (a.dataset.theory !== undefined){ e.preventDefault(); if (THEORY !== null) theory(a.dataset.theory); return; }
  if (a.dataset.glossary !== undefined){ e.preventDefault(); if (GLOSSARY !== null) glossary(a.dataset.glossary); return; }
  if (a.dataset.go !== undefined) return;
  const href = a.getAttribute('href'), own = href.match(/^#([\w-]+)$/), note = href.match(/^(?:\.?\/?(?:handouts\/)?theory\/)?([\w-]+)\.md(?:#([\w-]+))?$/);
  if (own && a.closest('#glossarytext')){ e.preventDefault(); glossary(own[1]); }
  else if (own && a.closest('#theorytext')){ e.preventDefault(); theory(own[1]); }
  else if (note){ e.preventDefault(); if (note[1] === 'glossary' && GLOSSARY !== null) glossary(note[2] || ''); else if (note[1] === STEM && THEORY !== null) theory(note[2] || ''); else toast(`That is in the theory note of another lab: handouts/theory/${note[1]}.md`); } });
$('prev').onclick = () => go(at - 1); $('next').onclick = () => go(at + 1);
document.addEventListener('keydown', e => { if (['TEXTAREA', 'INPUT', 'SELECT'].includes(e.target.tagName)) return; if (e.key === 'ArrowRight') go(at + 1); if (e.key === 'ArrowLeft') go(at - 1); });
__LIVEJS__
assistants(); show(); refresh(); if (LIVE) setInterval(() => { if (!['TEXTAREA', 'INPUT'].includes(document.activeElement.tagName)) refresh(); }, 3000);
</script></body></html>"""


ASSETS = Path(__file__).resolve().parent / "guide_assets"      # Bootstrap, KaTeX, markdown-it, highlight.js, Chart.js: shipped, so the slides work offline


def page(stem: str, live: bool, assets: str = "/assets", token: str = "", base: str = "", figures: str = "/theory/figures", present: bool = False) -> str:
    slides = slides_of(stem)
    public = [{"title": s["title"], "page": s.get("page"), "pages": s.get("pages", 1), "page_no": s.get("page_no", 1), "html": s["html"].replace(FIGURE_URL, figures), "when": s.get("when"), "predictions": [{"id": q["id"], "question": q["question"], "html": inline(q["question"]), "form": q.get("form")} for q in s["predictions"]],
               "commands": [{"id": c["id"], "line": c["line"]} for c in s["commands"]],
               "blocks": [{k: v for k, v in b.items() if k != "text"} for b in s["blocks"]]} for s in slides]
    gates = {}                                                     # the note's closed sections: what each waits for, and the part it belongs to
    for section in theory_sections(stem):
        k = gate_slide(stem, section["after"], slides) if section["after"] else None
        if k is not None:
            gates[section["anchor"]] = {"slide": k, "part": re.sub(r"\s*\(.*min.*\)$", "", slides[k]["title"]), "runs": section["after"].startswith("runs:")}
    data = lambda value: json.dumps(value).replace("</", "<\\/")
    fill = {"TITLE": html.escape(slides[0]["title"]), "SLIDES": data(public), "LIVE": "true" if live else "false", "ASSETS": assets, "TOKEN": token, "BASE": base,
            "THEORY": data(theory_text(stem)), "GATES": data(gates), "GLOSSARY": data(glossary_text()), "FIGURES": figures, "STEM": stem,
            "AHEAD": "true" if course.is_follow_on(stem) else "false", "NEXT": data(next_of(stem)), "WIDGET_DATA": data(widget_data(stem)),
            "PRESENT": "true" if present else "false", "LIVEJS": live_mode.PAGE_JS if live else ""}
    return re.sub(r"__(" + "|".join(fill) + r")__", lambda m: fill[m.group(1)], PAGE)      # in one pass, so that a note's text is never filled in again


def widget_data(stem: str) -> dict:
    """Numbers a widget of this lab shows, computed beforehand with the lab's own code (handouts/widget_data/make_widget_data.py), by file name."""
    folder = HANDOUTS / "widget_data" / stem
    return {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))} if folder.is_dir() else {}


def next_of(stem: str) -> dict | None:
    """What the end of a lab points to: its session, and the next lab in it (None after the last)."""
    session = course.session_of(stem)
    if session is None:
        return None
    after = course.next_in_session(stem)
    title = lambda lab: (HANDOUTS / f"{lab}.md").read_text().split("\n", 1)[0].lstrip("# ").strip()
    return {"date": session["date"], "theme": session["theme"], "next": {"stem": after, "title": title(after)} if after else None}


def figures_of(stem: str) -> list[Path]:
    """The figure files the lab's note and the glossary show, for an export."""
    names = {n for text in (theory_text(stem), glossary_text()) if text for n in FIGURE.findall(text)}
    return [f for f in (figure_file(n) for n in sorted(names)) if f]


def watched(stem: str | None) -> tuple[list[Path], list[Path]]:
    """Files whose change should show at once: the lab's text (the page reloads) and this tool's own code (the server restarts first)."""
    stems = [stem] if stem else list(PACKAGES)
    text = [f for s in stems for f in (HANDOUTS / f"{s}.md", ANSWERS / f"{s}.json", REFERENCE / f"{s}.json", THEORY / f"{s}.md")] + [THEORY / "glossary.md"]
    code = sorted(Path(__file__).resolve().parent.glob("*.py"))
    return [f for f in text if f.exists()], code


def version(stem: str | None) -> str:
    text, code = watched(stem)
    return str(max(f.stat().st_mtime for f in text + code))


def restart_when_code_changes() -> None:
    """While the guide is open, saving one of its Python files restarts it in place; the page then reloads itself."""
    _, code = watched(None)
    before = {f: f.stat().st_mtime for f in code}

    def watch():
        while True:
            time.sleep(1)
            if any(f.exists() and f.stat().st_mtime != before[f] for f in code):
                print("the guide's code changed: restarting", flush=True)
                for job in RUNS.values():
                    if not job["done"]:
                        job["process"].terminate()
                os.environ["DLLABS_GUIDE_RESTARTED"] = "1"
                os.execv(sys.executable, [sys.executable, "-m", "dllabs.tools.guide"] + sys.argv[1:])
    threading.Thread(target=watch, daemon=True).start()


def assistant_label(chosen: dict) -> str:
    """How the page names the chosen assistant: "Claude Code, Haiku, low effort"."""
    who = chosen.get("assistant")
    if who not in agents.ADAPTERS:
        return {"clipboard": "Copy for a chat", "off": "Assistant off"}.get(who, "Assistant not set up")
    adapter = agents.ADAPTERS[who]
    models = {m["id"]: m["label"] for m in agents.CLAUDE_MODELS} if who == "claude" else {}
    bits = [adapter["label"], models.get(chosen.get("model"), chosen.get("model") or "")]
    if chosen.get("effort"):
        bits.append(f"{chosen['effort']} effort")
    return ", ".join(b for b in bits if b)


def assistant_settings(runs: Path, models: bool = False) -> dict:
    """The student's choice of assistant, how it is named on the page, what the answers have used, and (for the settings page) what can be chosen."""
    chosen = agents.load_settings(runs)
    found = {**chosen, "configured": chosen["assistant"] is not None, "label": assistant_label(chosen), "usage": agents.usage(runs)}
    if models:
        found["assistants"] = agents.assistants(models=True)
    return found


LAB_PATH = re.compile(r"^/lab/([a-z_]+)(/.*)?$")
LIVE_SESSION = None                                   # with --live: the session the instructor leads (live.Live)


def guide_token(runs: Path) -> str:
    """The secret the pages send with every change. Kept in the results folder, so that a page opened before the server was
    restarted can still save (with a new secret at each start, its saves were refused and lost). The file is never served:
    the server hands out only pictures and sounds."""
    path = runs / "_guide" / "token.txt"
    try:
        found = path.read_text().strip()
        if len(found) >= 20:
            return found
    except OSError:
        pass
    token = secrets.token_urlsafe(18)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token + "\n")
        path.chmod(0o600)
    except OSError:
        pass                                          # a read-only folder: the secret lasts until the server stops
    return token


def make_server(runs: Path, port: int) -> ThreadingHTTPServer:
    """One server for every lab: the list of all labs at /, each lab at /lab/<lab>/, with its own /api/... and /file below it."""
    runs = runs.resolve()
    allowed = [runs, REFERENCE.resolve()]
    token = guide_token(runs)                         # known only to the pages this server hands out: another web page open in the same browser cannot start runs or delete anything
    types = {".png": "image/png", ".svg": "image/svg+xml", ".wav": "audio/wav"}
    asset_types = {".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="text/plain; charset=utf-8", code=200):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self) -> bool:
            port_here = self.server.server_address[1]
            return self.headers.get("Host") in {f"127.0.0.1:{port_here}", f"localhost:{port_here}"}

        def where(self):
            """(lab, path inside the lab), or (None, path) for the pages that belong to no lab."""
            url = urlparse(self.path)
            found = LAB_PATH.match(url.path)
            if found and found.group(1) in PACKAGES:
                return found.group(1), found.group(2) or ""
            return None, url.path

        def do_GET(self):
            if not self.local():
                return self.send("not found", code=404)
            query = parse_qs(urlparse(self.path).query)
            stem, path = self.where()
            if stem is None:
                if path == "/":
                    first = json.dumps(overview(runs, counts=False)).replace("</", "<\\/")
                    self.send(HOME.replace("__TOKEN__", token).replace("__FIRST__", first), "text/html; charset=utf-8")
                elif path == "/api/course":
                    self.send(json.dumps(overview(runs)), "application/json")
                elif path == "/api/live" and LIVE_SESSION is not None:          # the instructor's panel: the whole session, answers included
                    self.send(json.dumps(LIVE_SESSION.presenter()), "application/json")
                elif path == "/settings":
                    back = query.get("back", ["/"])[0]
                    back = back if re.fullmatch(r"/(lab/[a-z_]+/)?", back) else "/"          # only back to a page of this server
                    self.send(SETTINGS.replace("__TOKEN__", token).replace("__BACK__", back), "text/html; charset=utf-8")
                elif path == "/api/settings":
                    self.send(json.dumps(assistant_settings(runs, models=query.get("models", [""])[0] == "1")), "application/json")
                elif path == "/api/reset-all":
                    self.send(json.dumps(reset_all_plan(runs)), "application/json")
                elif path == "/api/work-all":
                    body = work_all(runs).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/markdown; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="all_my_work.md"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path.startswith("/assets/"):
                    target = (ASSETS / path[len("/assets/"):]).resolve()
                    if ASSETS.resolve() in target.parents and target.is_file() and target.suffix in asset_types:
                        body = target.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", asset_types[target.suffix])
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Cache-Control", "max-age=86400")
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send("not found", code=404)
                elif path.startswith("/theory/figures/"):          # a figure of a theory note: a plain file name, a picture, from that folder only
                    target = figure_file(path[len("/theory/figures/"):])
                    if target:
                        self.send(target.read_bytes(), FIGURE_TYPES[target.suffix.lower()])
                    else:
                        self.send("not found", code=404)
                else:
                    self.send("not found", code=404)
            elif path == "":
                self.send_response(301)
                self.send_header("Location", f"/lab/{stem}/")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif path == "/":
                self.send(page(stem, live=True, token=token, base=f"/lab/{stem}", present=LIVE_SESSION is not None), "text/html; charset=utf-8")
            elif path == "/api/run":
                self.send(json.dumps(run_progress(query.get("job", [""])[0])), "application/json")
            elif path == "/api/state":
                self.send(json.dumps(finite({**state(stem, runs), "version": version(stem)})), "application/json")
            elif path == "/api/ask" and query.get("kind", [""])[0] in QUESTIONS:
                self.send(request(stem, runs, int(query["slide"][0]), query.get("card", [""])[0] or None, query["kind"][0], query.get("block", [""])[0] or None, chat=query.get("for", [""])[0] == "chat"))
            elif path == "/api/reset":
                self.send(json.dumps(reset_plan(stem, runs)), "application/json")
            elif path == "/api/work":
                body = work(stem, runs).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{stem}_my_work.md"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/assistants":
                self.send(json.dumps(agents.assistants()), "application/json")
            elif path == "/api/answer":
                found = agents.progress(query.get("job", [""])[0])
                self.send(json.dumps(found or {"error": "unknown job", "done": True, "text": ""}), "application/json")
            elif path == "/file":
                asked = query.get("path", [""])[0]
                target = (PROJECT / asked).resolve() if not Path(asked).is_absolute() else Path(asked).resolve()
                if target.suffix in types and target.is_file() and any(root in target.parents for root in allowed):      # only pictures and sounds, only from results folders
                    self.send(target.read_bytes(), types[target.suffix])
                else:
                    self.send("not found", code=404)
            else:
                self.send("not found", code=404)

        def do_POST(self):
            if not self.local() or not secrets.compare_digest(self.headers.get("X-Guide-Token", ""), token):
                return self.send("not allowed", code=403)
            stem, path = self.where()
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if stem is None:
                if path == "/api/live" and LIVE_SESSION is not None:
                    result = LIVE_SESSION.control(data)
                    return self.send(json.dumps(result), "application/json", code=400 if "error" in result else 200)
                if path == "/api/settings":
                    problem = agents.save_settings(runs, data)
                    return self.send(json.dumps({"error": problem} if problem else assistant_settings(runs)), "application/json", code=400 if problem else 200)
                if path == "/api/reset-all":
                    if data.get("confirm") != "delete everything":
                        return self.send("not confirmed", code=400)
                    return self.send(json.dumps(reset_all(runs)), "application/json")
                return self.send("not found", code=404)
            if path == "/api/run":
                self.send(json.dumps(start_run(stem, runs, str(data.get("module", "")), str(data.get("args", "")), str(data.get("card", "")))), "application/json")
            elif path == "/api/block":
                self.send(json.dumps(submit(stem, runs, str(data.get("block", "")), data)), "application/json")
            elif path == "/api/ensure-file":
                self.send(json.dumps(ensure_file(stem, str(data.get("block", "")))), "application/json")
            elif path == "/api/stop":
                stop_run(str(data.get("job", "")))
                self.send("ok")
            elif path == "/api/prediction":
                if data.get("skip"):
                    skip_prediction(stem, runs, str(data["id"]))
                else:
                    save_prediction(stem, runs, str(data["id"]), str(data.get("text", "")), data.get("value"), data.get("choice"), data.get("confidence"))
                self.send("ok")
            elif path == "/api/visit":
                course.visit(runs, stem, int(data.get("slide", 0)))
                self.send("ok")
            elif path == "/api/reset":
                if data.get("confirm") is not True:
                    return self.send("not confirmed", code=400)
                self.send(json.dumps(reset(stem, runs)), "application/json")
            elif path == "/api/assistant":
                chosen = agents.load_settings(runs)                # the assistant, model and effort the student chose on the settings page; nothing is asked before
                if chosen["assistant"] not in agents.ADAPTERS:
                    return self.send("no assistant chosen on the settings page", code=409)
                if data.get("followup"):                          # a question typed under an earlier answer: same conversation
                    prompt, session = str(data["followup"]), data.get("session")
                else:
                    prompt, session = agents.READ_ONLY + request(stem, runs, int(data["slide"]), data.get("card") or None, data["kind"], data.get("block") or None), None
                job = agents.ask(chosen["assistant"], prompt, session, options=chosen, record=agents.usage_path(runs))
                self.send(json.dumps({"job": job, "label": assistant_label(chosen)}), "application/json")
            else:
                self.send("not found", code=404)

        def log_message(self, *args):
            pass
    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)                 # this computer only


def free_server(runs: Path, port: int, tries: int = 20) -> ThreadingHTTPServer:
    """The server on the first free port from ``port`` on: another program may already use the usual one."""
    for candidate in range(port, port + tries):
        try:
            return make_server(runs, candidate)
        except OSError as error:
            if error.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
            print(f"port {candidate} is taken by another program; trying {candidate + 1}", flush=True)
    raise SystemExit(f"no free port between {port} and {port + tries - 1}; choose another with --port")


def serve(stem: str | None, runs: Path, port: int, browser: bool, live: dict | None = None, follow: str | None = None) -> None:
    global LIVE_SESSION
    server = free_server(runs, port)
    port = server.server_address[1]
    threading.Thread(target=overview, args=(runs,), daemon=True).start()          # load the experiments now, so that the first page does not wait for them
    if follow:                                                    # a student's laptop: open the lab the class is on, and follow it
        follow = follow if re.match(r"https?://", follow) else ("http://" if re.match(r"(\d+\.){3}\d+|localhost", follow) else "https://") + follow      # an address on the room's network has no https
        stem = live_mode.lab_of(follow) or stem
        if stem not in PACKAGES:
            stem = None
            print("the class page did not say which lab it is on (or that lab is not in your copy: git pull first)", flush=True)
    address = f"http://127.0.0.1:{port}/" + (f"lab/{stem}/" if stem else "")
    if follow and stem:
        address += "?follow=" + quote(follow.rstrip("/"), safe="")
    print(f"{'guide for ' + stem if stem else 'all the labs'}: {address}   (reading results from {runs}/; stop with Ctrl+C)", flush=True)
    if live is not None:                                          # the instructor's guide: a page for the class beside it; no restart, which would change the class's address
        if not stem:
            raise SystemExit("name the lab to lead, for example: python -m dllabs.tools.guide build --live")
        LIVE_SESSION = live_mode.start(runs, live["port"], live["tunnel"], sys.modules[__name__])
        LIVE_SESSION.control({"action": "slide", "stem": stem, "slide": LIVE_SESSION.data["slide"] if LIVE_SESSION.data["stem"] == stem else 0})
    else:
        restart_when_code_changes()
    if os.environ.get("DLLABS_GUIDE_RESTARTED"):
        pass                                                      # restarted by itself: the page that is already open reloads
    elif os.environ.get("TERM_PROGRAM") == "vscode":            # in the editor's own terminal: let the student open it beside the code
        print("You are in VS Code: Ctrl+click (Cmd+click on a Mac) the address above to open it in a tab of the editor.", flush=True)
    elif browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


def status_text(stem: str, runs: Path) -> str:
    """Where the student is, in plain text. Meant for an assistant; it never prints a reference that is still hidden."""
    current, lines = state(stem, runs), [f"# {stem}: status of the guided lab", ""]
    if theory_text(stem) is not None:
        lines += [f"Theory note (standard names, definitions, formulas; no results): handouts/theory/{stem}.md"]
        closed = closed_sections(stem, runs, current)
        if closed:
            lines.append("Sections still closed for the student: " + ", ".join(s["title"] for s in closed) + "; do not explain their content unless the student asks about it.")
        lines.append("")
    lines.append("Parts (done when predictions are written or skipped, commands run and questions answered):")
    for part in current["parts"]:
        lines.append(f"- {part['title']}{'' if part['kind'] == 'core' else ' (optional)'}: {part['done']} of {part['total']} done")
    lines.append("")
    for slide in current["slides"]:
        if not slide["cards"]:
            continue
        lines.append(f"## {slide['title']}" + ("" if slide["unlocked"] else "   (prediction not written yet: reference hidden)"))
        for card in slide["cards"]:
            what = "value chosen by the student" if card["template"] else ("NOT RUN" if not card["mine"] else f"run, in {card['mine']['dir']}")
            lines.append(f"- `{card['line']}`: {what}")
            different = [r for r in card["rows"] if r["verdict"] == "differs"]
            if card["rows"]:
                lines.append("  matches the reference" if not different else "  differs from the reference: " + ", ".join(f"{r['key']} (student {r['mine']}, reference {r['reference']})" for r in different))
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- all the labs on one page

def summary(stem: str, runs: Path, progress: dict, counts: bool = True) -> dict:
    """One lab as the list of all labs shows it: what it is, and how far you are, part by part.

    Progress is read from your work, never ticked by hand: a part is done when its predictions are written (or
    skipped), its commands run and its questions answered (``parts_of``); a lab is finished when all its core parts
    are done. Without ``counts`` only the handout's text is read, which is instant: the page is drawn from that at
    once, and the parts, which need the experiments loaded, follow."""
    if stem not in PACKAGES:                                          # a lab of a later session, not released yet: its title and when
        return {"stem": stem, "title": course.TITLE.get(stem, stem), "question": course.QUESTION.get(stem, ""), "minutes": None, "released": False,
                "core": stem in course.CORE, "session": (course.session_of(stem) or {}).get("number"), "follow_on": course.is_follow_on(stem),
                "opened": False, "parts": [], "optional": [], "started": False, "finished": False, "resume": 0, "resume_title": None}
    text = (HANDOUTS / f"{stem}.md").read_text()
    out = {"stem": stem, "released": True, "title": text.split("\n", 1)[0].lstrip("# ").strip(), "question": course.QUESTION.get(stem, ""), "minutes": course.minutes_of(text),
           "core": stem in course.CORE, "session": (course.session_of(stem) or {}).get("number"), "follow_on": course.is_follow_on(stem),
           "opened": bool(progress["labs"].get(stem, {}).get("first_opened")),
           "parts": None, "optional": None, "started": None, "finished": None, "resume": 0, "resume_title": None}
    if counts:
        parts = state(stem, runs)["parts"]
        core = [p for p in parts if p["kind"] == "core"]
        optional = [p for p in parts if p["kind"] != "core"]
        listed = {p["module"] for p in optional}
        optional += [{"title": f"{m['id']}. {m['title']}", "kind": "module", "module": m["id"], "slide": None, "done": 0, "total": 0}       # a module with nothing the page can count
                     for m in course.modules_of(text) if m["id"] not in listed]
        missing = next((p for p in core if p["done"] < p["total"]), None)
        out.update(parts=[{k: p[k] for k in ("title", "slide", "done", "total")} for p in core],
                   optional=[{k: p[k] for k in ("title", "kind", "module", "slide", "done", "total")} for p in optional],
                   started=any(p["done"] for p in parts), finished=bool(core) and missing is None,
                   resume=missing.get("first_open", missing["slide"]) if missing else 0, resume_title=missing["title"] if missing else None)
    return out


def overview(runs: Path, counts: bool = True) -> dict:
    progress = course.load_progress(runs)
    labs = [summary(stem, runs, progress, counts) for stem in course.LABS]
    sessions = [{"number": k + 1, "date": session["date"], "theme": session["theme"], "first": session["first"], "follow_ons": session["follow_ons"]} for k, session in enumerate(course.SESSIONS)]
    return {"labs": labs, "sessions": sessions, "runs": str(runs.resolve()), "counted": counts}


HOME = r"""<!doctype html><html lang="en" data-bs-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deep learning labs</title>
<link rel="stylesheet" href="/assets/bootstrap.min.css"><link rel="stylesheet" href="/assets/bootstrap-icons.min.css">
<style>
body{font-size:1.02rem;background:var(--bs-tertiary-bg)}.wrap{max-width:980px}.lab{border-radius:.8rem}.lab .num{width:2.4rem;height:2.4rem;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;flex:none}
.lab.done .num{background:var(--bs-success);color:#fff}.lab.going .num{background:var(--bs-primary);color:#fff}.lab.later{opacity:.65}.lab.new .num,.lab.counting .num,.lab.later .num{background:var(--bs-secondary-bg);color:var(--bs-body-color)}
.lab h2{font-size:1.15rem;font-weight:650;margin:0}.lab .q{color:var(--bs-secondary-color)}
.steps{display:flex;gap:3px;height:7px}.steps span{flex:1;border-radius:2px;background:var(--bs-secondary-bg)}.steps .half{background:var(--bs-primary-border-subtle)}.steps .full{background:var(--bs-primary)}.lab.done .steps .full{background:var(--bs-success)}
.opt a{color:inherit;text-decoration:none}.opt a:hover{text-decoration:underline}.opt li{padding:.15rem 0}
.session{border-left:4px solid var(--bs-primary);padding:.1rem 0 .1rem 1rem;margin-bottom:2.2rem}.session .when{font-size:.8rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--bs-primary-text-emphasis)}
.session h3{font-size:1.25rem;font-weight:650;margin:.1rem 0 .8rem}.session .then{font-size:.85rem;font-weight:650;color:var(--bs-secondary-color);margin:.4rem 0 .5rem}
.hint{font-size:.85rem}.section-title{font-size:.8rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--bs-secondary-color)}
</style></head><body>
<nav class="navbar bg-body border-bottom"><div class="container wrap"><span class="navbar-brand fw-semibold"><i class="bi bi-grid-3x3-gap me-1"></i> Deep learning labs</span><span class="small text-body-secondary ms-auto me-3" id="tally"></span><a class="btn btn-sm btn-outline-secondary" href="/settings" title="Settings: the assistant, your work, starting again"><i class="bi bi-gear"></i> Settings</a></div></nav>
<div class="container wrap py-4">
 <div id="setup"></div>
 <div class="section-title mb-2">The four sessions</div>
 <p class="text-body-secondary small">In each session every pair does its first lab. A pair that finishes goes on to the next lab of the session, in order. Each lab stands on its own and nothing is locked, so open any lab whenever you like.</p>
 <div id="sessions"></div>
 <p class="small text-body-secondary mt-3" id="where"></p>
</div>
<script src="/assets/bootstrap.bundle.min.js"></script>
<script>
const TOKEN = "__TOKEN__", FIRST = __FIRST__;      // the labs, sent with the page so that it is drawn at once; how far you are in each follows
const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const dark = window.matchMedia('(prefers-color-scheme: dark)');
function theme(){ document.documentElement.dataset.bsTheme = dark.matches ? 'dark' : 'light'; } theme(); dark.addEventListener('change', theme);
let data = null, open = {};
try { open = JSON.parse(localStorage.getItem('open-modules') || '{}'); } catch {}
fetch('/api/settings').then(r => r.json()).then(a => { if (!a.configured) $('setup').innerHTML = '<div class="alert alert-warning d-flex gap-3 align-items-center"><i class="bi bi-robot fs-4"></i><span class="flex-grow-1">Before your first lab: choose whether an AI assistant may answer questions on the pages, and with which model. It uses your own account.</span><a class="btn btn-sm btn-warning" href="/settings">Choose</a></div>'; }).catch(() => {});
function status(l){ return l.parts === null ? 'counting' : l.finished ? 'done' : l.started ? 'going' : 'new'; }
const icon = p => !p.total ? 'bi-dash-circle text-body-tertiary' : p.done === p.total ? 'bi-check-circle-fill text-success' : p.done ? 'bi-circle-half text-primary' : 'bi-circle text-body-tertiary';
function meter(l){
  if (l.parts === null) return `<div class="steps mt-3 placeholder-glow"><span class="placeholder"></span></div><div class="small text-body-secondary mt-1">counting your work&hellip;</div>`;
  if (!l.parts.length) return '';
  const done = l.parts.filter(p => p.done === p.total).length;
  return `<div class="steps mt-3" role="img" aria-label="${done} of ${l.parts.length} parts done">${l.parts.map(p => `<span class="${p.done === p.total ? 'full' : p.done ? 'half' : ''}" title="${esc(p.title)}: ${p.done} of ${p.total}"></span>`).join('')}</div>
    <div class="small text-body-secondary mt-1">${done} of ${l.parts.length} parts done${l.resume_title && l.started ? ` &middot; next: <a href="/lab/${l.stem}/#${l.resume}">${esc(l.resume_title)}</a>` : ''}</div>`; }
function lab(l){
  if (l.released === false) return `<div class="card lab later mb-3"><div class="card-body"><div class="d-flex gap-3 align-items-start">
    <div class="num">${l.core ? l.session : '+'}</div>
    <div class="flex-grow-1 min-w-0"><span class="badge text-bg-light border"><i class="bi bi-hourglass"></i> not released yet</span>
      <h2 class="mt-1">${esc(l.title)}</h2><div class="q mt-1">${esc(l.question)}</div>
      <div class="small text-body-secondary mt-2">It arrives before its session: update this copy then (see the README).</div></div></div></div></div>`;
  const st = status(l);
  const badge = {done: '<span class="badge text-bg-success"><i class="bi bi-check2"></i> finished</span>', going: '<span class="badge text-bg-primary">in progress</span>', new: '<span class="badge text-bg-light border">not started</span>', counting: ''}[st];
  let h = `<div class="card lab ${st} mb-3 shadow-sm"><div class="card-body"><div class="d-flex gap-3 align-items-start">
    <div class="num">${st === 'done' ? '<i class="bi bi-check-lg"></i>' : (l.core ? l.session : '+')}</div>
    <div class="flex-grow-1 min-w-0"><div class="d-flex flex-wrap gap-2 align-items-center">${badge}${l.minutes ? `<span class="small text-body-secondary"><i class="bi bi-clock"></i> about ${Math.round(l.minutes / 60 * 2) / 2} h</span>` : ''}</div>
      <h2 class="mt-1">${esc(l.title)}</h2><div class="q mt-1">${esc(l.question)}</div>
      ${meter(l)}
    </div>
    <a class="btn ${st === 'going' ? 'btn-primary' : st === 'done' ? 'btn-outline-success' : 'btn-outline-primary'} text-nowrap" href="/lab/${l.stem}/#${st === 'going' ? l.resume : 0}">${st === 'going' ? 'Continue' : st === 'done' ? 'Open again' : 'Start'} <i class="bi bi-arrow-right"></i></a></div>`;
  if (l.optional && l.optional.length){ const shown = open[l.stem], counted = l.optional.filter(p => p.total), done = counted.filter(p => p.done === p.total).length;
    h += `<div class="mt-3 border-top pt-2"><button class="btn btn-sm btn-link text-decoration-none p-0" data-toggle="${l.stem}"><i class="bi bi-chevron-${shown ? 'down' : 'right'}"></i> Optional <span class="text-body-secondary">(${l.optional.length}${done ? `, ${done} done` : ''})</span></button>`;
    if (shown) h += '<ul class="list-unstyled opt mt-2 ms-1 mb-0 small">' + l.optional.map(p => `<li class="d-flex gap-2 align-items-center"><i class="bi ${icon(p)}"></i>`
      + `<span class="flex-grow-1">${p.slide !== null ? `<a href="/lab/${l.stem}/#${p.slide}">${esc(p.title)}</a>` : esc(p.title)}</span>`
      + `<span class="text-body-secondary">${p.total ? `${p.done} of ${p.total}` : 'nothing to count'}</span></li>`).join('') + '</ul>';
    h += '</div>'; }
  return h + '</div></div>'; }
function draw(){ const by = Object.fromEntries(data.labs.map(l => [l.stem, l]));
  $('sessions').innerHTML = data.sessions.map(s => `<section class="session" data-session="${s.number}"><div class="when">Session ${s.number} &middot; ${esc(s.date)}</div><h3>${esc(s.theme)}</h3>${lab(by[s.first])}`
    + (s.follow_ons.length ? `<div class="then"><i class="bi bi-arrow-return-right"></i> If you finish, in this order</div>` + s.follow_ons.map(stem => lab(by[stem])).join('') : '') + '</section>').join('');
  const out = data.labs.filter(l => l.released !== false);
  $('tally').textContent = data.counted ? `${out.filter(l => l.finished).length} of ${out.length} labs finished` : '';
  $('where').innerHTML = `<i class="bi bi-hdd"></i> Everything is kept on this computer only: your runs, predictions and answers in <code>${esc(data.runs)}</code>. A part counts as done when its predictions are written (or skipped), its experiments run and its questions answered; a lab is finished when all its parts are.`; }
async function load(){ try { data = await (await fetch('/api/course')).json(); draw(); } catch {} }
data = FIRST; draw();
document.addEventListener('click', e => { const t = e.target.closest('[data-toggle]'); if (t){ open[t.dataset.toggle] = !open[t.dataset.toggle]; try { localStorage.setItem('open-modules', JSON.stringify(open)); } catch {} draw(); } });
load(); window.addEventListener('pageshow', load); document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
</script></body></html>"""


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lab", nargs="?", choices=sorted(PACKAGES), help="which lab, for example differentiable; leave it out to open the list of all the labs")
    p.add_argument("--runs", default=str(PROJECT / "runs"), help="the results folder to follow (default: runs/ at the top of the project)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--export", default=None, metavar="FILE")
    p.add_argument("--build-reference", action="store_true")
    p.add_argument("--work", default=None, metavar="FILE", help="write everything you entered in this lab to one Markdown file, to hand in")
    p.add_argument("--reset", action="store_true", help="delete your runs of this lab and your predictions, after asking")
    p.add_argument("--yes", action="store_true", help="with --reset: do not ask")
    p.add_argument("--follow", default=None, metavar="ADDRESS", help="follow the class: open the lab the instructor is on and turn the pages with them (the address shown in class)")
    p.add_argument("--live", action="store_true", help="(instructors) lead the lab live: a public page where the class follows and answers")
    p.add_argument("--live-port", type=int, default=8770, help="(instructors) the port of the class page")
    p.add_argument("--tunnel", default="auto", choices=("auto", "tailscale", "cloudflared", "ssh", "none"), help="(instructors) how the class page gets a public address: Tailscale Funnel, cloudflared, or localhost.run over ssh (auto: the first that gives an address), or none (the local network only)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    runs = Path(args.runs)
    if args.lab is None and (args.reset or args.build_reference or args.status or args.export or args.work):
        raise SystemExit("name a lab for --reset, --status, --export or --build-reference, for example: python -m dllabs.tools.guide differentiable --status")
    if args.reset:
        plan = reset_plan(args.lab, runs)
        if not plan["folders"] and not plan["files"]:
            print(f"nothing to delete: no runs or predictions of {args.lab} in {runs}/")
            return
        print(f"Starting {args.lab} again deletes {plan['runs']} run(s) and {plan['predictions']} prediction(s):")
        for path in plan["folders"] + plan["files"]:
            print("  " + path)
        if args.yes or input("Delete them? Type yes: ").strip().lower() == "yes":
            reset(args.lab, runs)
            print("deleted")
        else:
            print("nothing deleted")
    elif args.build_reference:
        build_reference(args.lab)
    elif args.status:
        print(status_text(args.lab, runs))
    elif args.work:
        Path(args.work).write_text(work(args.lab, runs))
        print(f"your work on {args.lab} written to {args.work}")
    elif args.export:
        out = Path(args.export)
        folder = out.with_name(out.stem + "_files")                 # the libraries the page needs, next to it
        shutil.copytree(ASSETS, folder, dirs_exist_ok=True)
        for figure in figures_of(args.lab):                         # the pictures of the theory note, next to the libraries
            (folder / "figures").mkdir(exist_ok=True)
            shutil.copy(figure, folder / "figures" / figure.name)
        out.write_text(page(args.lab, live=False, assets=folder.name, figures=folder.name + "/figures"))
        print(f"written to {out} (keep the folder {folder.name}/ next to it)")
    else:
        serve(args.lab, runs, args.port, not args.no_browser, live={"port": args.live_port, "tunnel": args.tunnel} if args.live else None, follow=args.follow)



SETTINGS = r"""<!doctype html><html lang="en" data-bs-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Settings</title>
<link rel="stylesheet" href="/assets/bootstrap.min.css"><link rel="stylesheet" href="/assets/bootstrap-icons.min.css">
<style>
body{font-size:1.02rem;background:var(--bs-tertiary-bg)}.wrap{max-width:820px}.section-title{font-size:.8rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--bs-secondary-color)}
h2{font-size:1.25rem;font-weight:650;margin:2.6rem 0 .8rem;padding-top:1.4rem;border-top:1px solid var(--bs-border-color)}.lab td{vertical-align:middle}.choice{cursor:pointer}.choice .form-check-input{margin-top:.35rem}.note{font-size:.88rem;color:var(--bs-secondary-color)}.numbers td{padding:.25rem .7rem}
</style></head><body>
<nav class="navbar bg-body border-bottom"><div class="container wrap gap-2"><a class="navbar-brand fw-semibold" href="/"><i class="bi bi-grid-3x3-gap me-1"></i> Deep learning labs</a><a class="btn btn-sm btn-outline-secondary" id="back" href="__BACK__"><i class="bi bi-arrow-left"></i> Back</a></div></nav>
<div class="container wrap py-4">
 <h1 class="h3 mb-1"><i class="bi bi-gear me-1"></i> Settings</h1>
 <nav class="small mb-2"><a href="#assistant">The assistant</a> &middot; <a href="#work">Your work</a> &middot; <a href="#scratch">Start from scratch</a></nav>
 <h2 id="assistant" class="mt-3 pt-3"><i class="bi bi-robot me-1"></i> The assistant</h2>
 <p>Some buttons in the labs (<em>Explain my result</em>, <em>Check my prediction</em>, <em>Quiz me</em>, <em>Ask my assistant for feedback</em>) ask an AI assistant installed on this computer to read your work and answer on the page. It runs under <strong>your own account</strong>, so every answer uses your tokens or credits. Choose here, once, how much it may use. Until you do, those buttons ask nothing.</p>
 <div id="state"></div>
 <div id="form"><div class="text-body-secondary"><span class="spinner-border spinner-border-sm me-2"></span>Looking for the assistants on this computer…</div></div>
 <div class="section-title mt-4 mb-2">What the answers have used</div>
 <div class="card"><div class="card-body" id="usage"></div></div>
 <h2 id="work"><i class="bi bi-journal-text me-1"></i> Your work</h2>
 <p>Your predictions, answers and runs stay on this computer, in the results folder. Download them as one Markdown file to hand in or keep. Starting a lab again deletes its runs and answers; the other labs keep theirs.</p>
 <div class="mb-3"><a class="btn btn-outline-primary" href="/api/work-all"><i class="bi bi-download"></i> Download all my work</a></div>
 <div class="card"><div class="card-body" id="labs"><span class="text-body-secondary"><span class="spinner-border spinner-border-sm me-2"></span>Counting your runs…</span></div></div>
 <h2 id="scratch"><i class="bi bi-exclamation-octagon me-1"></i> Start from scratch</h2>
 <p>Deletes the runs, predictions and answers of <strong>every</strong> lab, and the record of what you opened and finished. Your assistant choice and the record of what it used are kept. Download your work first if you want it.</p>
 <button class="btn btn-outline-danger" id="wipe"><i class="bi bi-trash"></i> Delete everything…</button>
</div>
<div class="modal fade" id="sure" tabindex="-1"><div class="modal-dialog modal-dialog-centered"><div class="modal-content"><div class="modal-header"><h5 class="modal-title" id="suretitle"></h5><button class="btn-close" data-bs-dismiss="modal"></button></div>
<div class="modal-body" id="suretext"></div><div class="modal-footer"><button class="btn btn-secondary" data-bs-dismiss="modal">Keep everything</button><button class="btn btn-danger" id="surego">Delete</button></div></div></div></div>
<div class="toast-container position-fixed bottom-0 start-50 translate-middle-x p-3"><div class="toast text-bg-dark" id="toast"><div class="toast-body" id="toastbody"></div></div></div>
<script src="/assets/bootstrap.bundle.min.js"></script>
<script>
const TOKEN = "__TOKEN__", BACK = "__BACK__";
const $ = id => document.getElementById(id), esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const dark = window.matchMedia('(prefers-color-scheme: dark)');
function theme(){ document.documentElement.dataset.bsTheme = dark.matches ? 'dark' : 'light'; } theme(); dark.addEventListener('change', theme);
const post = async (url, body) => { const r = await fetch(url, {method: 'POST', headers: {'X-Guide-Token': TOKEN}, body: JSON.stringify(body)}); if (r.status === 403){ stalePage(); throw new Error('this page is out of date'); } return r; };
function stalePage(){ if (document.getElementById('stalebox')) return; const d = document.createElement('div'); d.id = 'stalebox'; d.className = 'alert alert-warning shadow d-flex flex-wrap gap-2 align-items-center position-fixed bottom-0 start-50 translate-middle-x mb-3'; d.style.zIndex = 2000; d.style.maxWidth = '40rem';      /* the server refused a change: this page was opened before the guide was restarted in another way */
  d.innerHTML = '<i class="bi bi-exclamation-triangle"></i><div class="flex-grow-1">This page is out of date, so that change was <strong>not saved</strong>. Copy anything you typed and have not saved, then reload the page.</div><button class="btn btn-sm btn-warning" onclick="location.reload()">Reload</button>'; document.body.appendChild(d); }
const EFFORT = {low: 'short thinking; enough for most questions in a lab', medium: 'more thinking', high: 'long thinking; slower', xhigh: 'very long thinking', max: 'as long as it needs; the slowest and most tokens'};
let data = null, pick = {};
const radio = (name, value, on, title, note, off) => `<label class="form-check choice d-block py-1 ${off ? 'opacity-50' : ''}"><input class="form-check-input" type="radio" name="${name}" value="${esc(value)}" ${on ? 'checked' : ''} ${off ? 'disabled' : ''}> <span class="fw-semibold">${title}</span>${note ? `<div class="note">${note}</div>` : ''}</label>`;
function adapter(){ return (data.assistants || []).find(a => a.id === pick.assistant); }
function draw(){ const here = (data.assistants || []).filter(a => a.installed), away = (data.assistants || []).filter(a => !a.installed), a = adapter();
  $('state').innerHTML = data.configured ? `<div class="alert alert-success py-2"><i class="bi bi-check2-circle me-1"></i> Now: <strong>${esc(data.label)}</strong>.</div>`
    : '<div class="alert alert-warning py-2"><i class="bi bi-exclamation-triangle me-1"></i> Not chosen yet: the assistant buttons in the labs will send you here.</div>';
  let h = '<div class="section-title mb-2">Who answers</div><div class="card mb-4"><div class="card-body">';
  h += here.map(x => radio('assistant', x.id, pick.assistant === x.id, esc(x.label) + (x.tested ? '' : ' <span class="badge text-bg-secondary">untested</span>'), `the <code>${esc(x.program)}</code> program, under your account`)).join('');
  h += radio('assistant', 'clipboard', pick.assistant === 'clipboard', 'Copy the question, to paste into a chat', 'for ChatGPT, Gemini, Claude.ai or any other chat: the question comes with this part of the lab, the course notes it needs, your answers and your numbers, and the code of the experiment when it helps. The page itself asks nothing and uses nothing');
  h += radio('assistant', 'off', pick.assistant === 'off', 'Off', 'no assistant buttons in the labs; everything else works the same');
  if (away.length) h += `<div class="note mt-2">Not found on this computer: ${away.map(x => esc(x.label)).join(', ')}.</div>`;
  h += '</div></div>';
  if (a){
    h += '<div class="section-title mb-2">Model</div><div class="card mb-4"><div class="card-body">' + (a.models.length > 1 ? '<div class="note mb-2">From the cheapest to the most capable.</div>' : '');
    h += a.models.map(m => radio('model', m.id, pick.model === m.id, esc(m.label), esc(m.note))).join('') + '</div></div>';
    if (a.efforts.length){ h += '<div class="section-title mb-2">Reasoning effort</div><div class="card mb-4"><div class="card-body"><div class="note mb-2">How long the model may think before it answers. More effort gives slower answers and uses more tokens.</div>';
      h += a.efforts.map(e => radio('effort', e, pick.effort === e, e, EFFORT[e] || '')).join('') + '</div></div>'; }
    if (a.budget) h += `<div class="section-title mb-2">Limit per answer (optional)</div><div class="card mb-4"><div class="card-body"><div class="input-group" style="max-width:16rem"><span class="input-group-text">at most $</span><input class="form-control" id="budget" inputmode="decimal" placeholder="no limit" value="${esc(pick.budget ?? '')}"></div>
      <div class="note mt-2">${esc(a.label)} stops an answer once its cost, as it computes it from the tokens, would pass this. On a subscription plan the answers count against the plan's usage limits rather than being billed.</div></div></div>`;
  }
  h += `<div class="d-flex gap-2 align-items-center"><button class="btn btn-primary" id="save"><i class="bi bi-check2"></i> Save</button><a class="btn btn-outline-secondary" href="${esc(BACK)}">Back</a><span class="small text-danger" id="problem"></span></div>`;
  $('form').innerHTML = h; usage(); }
function usage(){ const u = data.usage, n = x => Number(x).toLocaleString();
  if (!u.answers){ $('usage').innerHTML = '<span class="text-body-secondary">No answers asked from these pages yet.</span>'; return; }
  let h = `<p class="mb-2">${u.answers} answer${u.answers === 1 ? '' : 's'} since ${new Date(u.since * 1000).toLocaleDateString([], {day: 'numeric', month: 'short', year: 'numeric'})}.</p>`;
  if (u.reported) h += `<table class="numbers mb-2"><tbody><tr><td>new input tokens</td><td class="text-end">${n(u.input + u.cache_write)}</td></tr><tr><td>input read again from the cache (cheaper)</td><td class="text-end">${n(u.cache_read)}</td></tr><tr><td>output tokens</td><td class="text-end">${n(u.output)}</td></tr><tr><td>cost the assistant reported</td><td class="text-end">$${u.cost_usd.toFixed(u.cost_usd < 1 ? 3 : 2)}</td></tr></tbody></table>`;
  h += `<div class="note">Only the answers asked from these pages, as the assistant reported them${u.reported < u.answers ? `; ${u.answers - u.reported} came from an assistant that does not report its tokens` : ''}. Your assistant's own account page has the full figures.</div>`;
  $('usage').innerHTML = h; }
document.addEventListener('change', e => { const t = e.target; if (t.type !== 'radio') return; pick[t.name] = t.value;
  if (t.name === 'assistant'){ const a = adapter(); if (a){ if (!a.models.some(m => m.id === pick.model)) pick.model = a.models[0] ? a.models[0].id : ''; if (!a.efforts.includes(pick.effort)) pick.effort = a.efforts[0] || ''; } }
  draw(); });
document.addEventListener('input', e => { if (e.target.id === 'budget') pick.budget = e.target.value; });
document.addEventListener('click', async e => { if (e.target.closest('#save')){ if (!pick.assistant){ $('problem').textContent = 'Choose who answers first.'; return; }
  const r = await post('/api/settings', pick), got = await r.json(); if (got.error){ $('problem').textContent = got.error; return; }
  data = {...data, ...got}; draw(); window.scrollTo({top: 0, behavior: 'smooth'}); } });
function toast(text){ $('toastbody').textContent = text; bootstrap.Toast.getOrCreateInstance($('toast')).show(); }
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
let sure = null;                    // what the open dialog deletes: {url, body, done}
async function labs(){ const c = await (await fetch('/api/course')).json(), shown = c.labs.filter(l => l.opened || l.started);
  if (!shown.length){ $('labs').innerHTML = '<span class="text-body-secondary">Nothing yet: no lab opened.</span>'; return; }
  $('labs').innerHTML = '<table class="table table-sm lab mb-0"><tbody>' + shown.map(l => `<tr><td><a href="/lab/${l.stem}/" class="fw-semibold">${esc(l.title)}</a>${l.finished ? ' <span class="badge text-bg-success">finished</span>' : ''}<div class="note">${l.parts ? `${l.parts.filter(p => p.done === p.total).length} of ${l.parts.length} parts done` : ''}</div></td>
    <td class="text-end text-nowrap"><a class="btn btn-sm btn-outline-primary" href="/lab/${l.stem}/api/work" title="Download this lab's work"><i class="bi bi-download"></i> Download</a> <button class="btn btn-sm btn-outline-danger" data-again="${l.stem}" data-title="${esc(l.title)}"><i class="bi bi-arrow-counterclockwise"></i> Start again</button></td></tr>`).join('') + '</tbody></table>'; }
function ask(title, p, what, url, body){ const any = p.folders.length || p.files.length;
  $('suretitle').textContent = title;
  $('suretext').innerHTML = any ? `<p>This deletes <strong>${plural(p.runs, 'run')}</strong> and <strong>${plural(p.predictions, 'written prediction')}</strong>${what}. It cannot be undone.</p>` + (body.confirm === 'delete everything' ? '<label class="form-label small">Type <strong>delete everything</strong> to confirm</label><input class="form-control" id="typed" autocomplete="off">' : '') : '<p class="mb-0">There is nothing to delete.</p>';
  $('surego').disabled = !any || body.confirm === 'delete everything'; sure = {url, body}; bootstrap.Modal.getOrCreateInstance($('sure')).show(); }
document.addEventListener('input', e => { if (e.target.id === 'typed') $('surego').disabled = e.target.value.trim().toLowerCase() !== 'delete everything'; });
document.addEventListener('click', async e => { const a = e.target.closest('[data-again]');
  if (a){ const p = await (await fetch(`/lab/${a.dataset.again}/api/reset`)).json(); ask(`Start "${a.dataset.title}" again?`, p, ' of this lab', `/lab/${a.dataset.again}/api/reset`, {confirm: true}); return; }
  if (e.target.closest('#wipe')){ const p = await (await fetch('/api/reset-all')).json(); ask('Delete everything?', p, `, in ${plural(p.labs, 'lab')}, and your progress`, '/api/reset-all', {confirm: 'delete everything'}); return; }
  if (e.target.closest('#surego') && sure){ const r = await post(sure.url, sure.body); bootstrap.Modal.getInstance($('sure')).hide(); toast(r.ok ? 'Deleted' : 'Nothing was deleted'); sure = null; labs(); } });
labs();
(async () => { data = await (await fetch('/api/settings?models=1')).json();
  pick = {assistant: data.assistant, model: data.model, effort: data.effort, budget: data.budget};
  if (!data.configured){ const first = data.assistants.find(a => a.installed && a.tested); pick = first ? {assistant: first.id, model: first.models[0] ? first.models[0].id : '', effort: first.efforts[0] || '', budget: ''} : {assistant: 'clipboard'}; }      // a suggestion, saved only with Save: the cheapest model, the least effort
  draw(); })();
</script></body></html>"""

if __name__ == "__main__":
    main()
