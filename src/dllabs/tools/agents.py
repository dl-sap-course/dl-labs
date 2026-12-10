"""Ask the coding assistant installed on this computer a question, without its terminal interface.

The guided slides (dllabs.tools.guide) use this so that a button in the browser can put a question
to your own assistant and show the answer on the slide. Every assistant below has a mode in which
it takes one prompt, works in the project folder, prints its answer and stops. Nothing is sent
anywhere by this code itself: it starts the program you already have, under your own account.

    python -m dllabs.tools.agents                       which assistants are installed here
    python -m dllabs.tools.agents claude "What does part 1 of differentiable.md show?"

Each assistant is started so that it can READ the project and cannot change it or run commands
where the assistant offers such a restriction. Which assistant, which model and how much reasoning it
may use are the student's choice, made once on the settings page of the slides and kept in
runs/_guide/assistant.json; until then the slides ask nothing. The tokens of every answer are added to
runs/_guide/assistant_usage.jsonl, where the assistant reports them (Claude Code does). Tested with Claude Code 2.1 and the
Antigravity command line 1.0. Written from their documentation and NOT tested: Codex, Gemini.
"""
import json
import shutil
import time
import subprocess
import sys
import threading
import uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]


def _choices(options):
    options = options or {}
    return options.get("model") or "", options.get("effort") or "", options.get("budget")


def _claude(prompt, session, options=None):
    # --tools limits the built-in tools to reading; nothing can be edited or executed
    model, effort, budget = _choices(options)
    return (["claude", "-p", prompt, "--output-format", "stream-json", "--verbose", "--tools", "Read", "Grep", "Glob"] + (["--resume", session] if session else [])
            + (["--model", model] if model else []) + (["--effort", effort] if effort else []) + (["--max-budget-usd", f"{float(budget):g}"] if budget else []))


def _claude_read(line, job):
    try:
        event = json.loads(line)
    except ValueError:
        return
    if event.get("session_id"):
        job["session"] = event["session_id"]
    if event.get("type") == "assistant":
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "text":
                job["text"] += block["text"]
            elif block.get("type") == "tool_use":
                target = str(block.get("input", {}).get("file_path") or block.get("input", {}).get("pattern") or "").replace(str(PROJECT) + "/", "")
                job["text"] += f"\n[{block.get('name', 'tool').lower()}: {target}]\n"       # shown small on the slide: what the assistant looked at
    elif event.get("type") == "result":
        usage = event.get("usage") or {}
        job["usage"] = {"input": usage.get("input_tokens", 0), "cache_write": usage.get("cache_creation_input_tokens", 0), "cache_read": usage.get("cache_read_input_tokens", 0),
                        "output": usage.get("output_tokens", 0), "cost_usd": event.get("total_cost_usd"), "models": sorted(event.get("modelUsage") or {})}
        if event.get("is_error"):
            job["error"] = ("The answer stopped at the limit per answer set on the settings page." if "budget" in str(event.get("subtype"))
                            else str(event.get("result") or event.get("subtype") or "the assistant reported an error"))


def _plain_read(line, job):
    job["text"] += line


def _codex(prompt, session, options=None):
    model, effort, _ = _choices(options)
    return (["codex", "exec"] + (["resume", session] if session else []) + ["--json", "--sandbox", "read-only"]
            + (["--model", model] if model else []) + (["-c", f"model_reasoning_effort={effort}"] if effort else []) + [prompt])


def _codex_read(line, job):                                  # untested: written from the documentation of `codex exec --json`
    try:
        event = json.loads(line)
    except ValueError:
        return
    job["session"] = event.get("thread_id") or event.get("session_id") or job["session"]
    item = event.get("item") or {}
    if event.get("type") == "item.completed" and item.get("type") in ("agent_message", "assistant_message"):
        job["text"] += item.get("text", "") + "\n"


def _gemini(prompt, session, options=None):
    model, _, _ = _choices(options)
    return ["gemini", "-p", prompt, "--output-format", "stream-json"] + (["--resume", session] if session else []) + (["--model", model] if model else [])


def _gemini_read(line, job):                                 # untested: written from the documentation of Gemini CLI's headless mode
    try:
        event = json.loads(line)
    except ValueError:
        return
    job["session"] = event.get("session_id") or job["session"]
    if event.get("type") == "message" and event.get("role") == "assistant":
        job["text"] += event.get("content", "")


def _antigravity(prompt, session, options=None):
    model, effort, _ = _choices(options)        # no session ids in its output: a follow-up continues the latest conversation
    return ["agy", "--sandbox"] + (["--continue"] if session else []) + (["--model", model] if model else []) + (["--effort", effort] if effort else []) + ["-p", prompt]


def _agy_models():
    """The models Antigravity offers to this account, as `agy models` lists them (asked once)."""
    if "agy" not in _LISTED:
        found = []
        try:
            out = subprocess.run(["agy", "models"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL).stdout
            found = [tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line]
        except (OSError, subprocess.SubprocessError):
            pass
        _LISTED["agy"] = [{"id": m.strip(), "label": label.strip(), "note": ""} for m, label in found]
    return _LISTED["agy"]


_LISTED: dict[str, list] = {}
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
DEFAULT_MODEL = {"id": "", "label": "the program's own default", "note": "whatever the program is set to use; it may be its most expensive model"}
# models from the cheapest to the most capable; Claude Code takes these aliases for the latest model of each family
CLAUDE_MODELS = [{"id": "haiku", "label": "Haiku", "note": "the cheapest and fastest; enough for most questions in a lab"},
                 {"id": "sonnet", "label": "Sonnet", "note": "in between, in cost and in care"},
                 {"id": "opus", "label": "Opus", "note": "the most capable and the most expensive"}]
ADAPTERS = {
    "claude": {"label": "Claude Code", "program": "claude", "command": _claude, "read": _claude_read, "tested": True,
               "models": lambda: CLAUDE_MODELS, "efforts": EFFORTS, "budget": True, "usage": True},
    "antigravity": {"label": "Antigravity", "program": "agy", "tested": True, "read": _plain_read, "command": _antigravity,
                    "models": lambda: _agy_models() + [DEFAULT_MODEL], "efforts": EFFORTS, "budget": False, "usage": False},
    "codex": {"label": "Codex", "program": "codex", "command": _codex, "read": _codex_read, "tested": False,
              "models": lambda: [DEFAULT_MODEL], "efforts": ["low", "medium", "high"], "budget": False, "usage": False},
    "gemini": {"label": "Gemini CLI", "program": "gemini", "command": _gemini, "read": _gemini_read, "tested": False,
               "models": lambda: [DEFAULT_MODEL], "efforts": [], "budget": False, "usage": False},
}
JOBS: dict[str, dict] = {}
READ_ONLY = ("You were started by the guided slides of this project to answer ONE question. You can read files; you cannot run commands or change anything, "
             "so do not try to (no status command, no experiments): everything known about my progress is below. Answer in a few short paragraphs of plain text.\n\n")


def assistants(models: bool = False) -> list[dict]:
    """Every assistant the slides know how to start, and whether its program is on this computer.
    With ``models``, also the models and reasoning efforts it can be started with (this may ask the program)."""
    found = []
    for name, a in ADAPTERS.items():
        here = shutil.which(a["program"]) is not None
        item = {"id": name, "label": a["label"], "tested": a["tested"], "program": a["program"], "installed": here}
        if models:
            item.update(models=a["models"]() if here else [], efforts=a["efforts"], budget=a["budget"], usage=a["usage"])
        found.append(item)
    return found


def installed() -> list[dict]:
    return [a for a in assistants() if a["installed"]]


# ---- the student's choice, made once on the settings page ----

MODES = ("clipboard", "off")          # besides an assistant: copy each question to paste it anywhere, or no assistant at all


def settings_path(runs: Path) -> Path:
    return Path(runs) / "_guide" / "assistant.json"


def usage_path(runs: Path) -> Path:
    return Path(runs) / "_guide" / "assistant_usage.jsonl"


def load_settings(runs: Path) -> dict:
    """{"assistant": id, "clipboard" or "off", "model", "effort", "budget"}; "assistant" is None until the student has chosen."""
    empty = {"assistant": None, "model": "", "effort": "", "budget": None}
    try:
        saved = json.loads(settings_path(runs).read_text())
    except (OSError, ValueError):
        return empty
    return {**empty, **{k: saved[k] for k in empty if k in saved}}


def check_settings(data: dict) -> tuple[dict | None, str]:
    """The settings to save, or None and the reason they cannot be."""
    who = data.get("assistant")
    if who in MODES:
        return {"assistant": who, "model": "", "effort": "", "budget": None}, ""
    if who not in ADAPTERS:
        return None, "choose an assistant, copy to clipboard, or off"
    adapter = ADAPTERS[who]
    if shutil.which(adapter["program"]) is None:
        return None, f"`{adapter['program']}` is not installed on this computer"
    model, effort = str(data.get("model") or ""), str(data.get("effort") or "")
    if model not in [m["id"] for m in adapter["models"]()]:
        return None, "choose one of the models listed"
    if effort and effort not in adapter["efforts"]:
        return None, "choose one of the efforts listed"
    budget = data.get("budget")
    if budget in (None, ""):
        budget = None
    else:
        try:
            budget = float(budget)
        except (TypeError, ValueError):
            return None, "the limit per answer must be a number of dollars"
        if not adapter["budget"] or budget <= 0:
            budget = None
    return {"assistant": who, "model": model, "effort": effort, "budget": budget}, ""


def save_settings(runs: Path, data: dict) -> str:
    """Save the student's choice; returns "" or the reason it was refused."""
    chosen, problem = check_settings(data)
    if chosen is None:
        return problem
    path = settings_path(runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**chosen, "saved": time.time()}, indent=1))
    return ""


def usage(runs: Path) -> dict:
    """What the answers asked from the slides have used so far, as the assistants reported it."""
    total = {"answers": 0, "reported": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0, "cost_usd": 0.0, "since": None, "by_model": {}}
    try:
        lines = usage_path(runs).read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        total["answers"] += 1
        total["since"] = total["since"] or r.get("time")
        if r.get("tokens"):
            total["reported"] += 1
            for k in ("input", "cache_write", "cache_read", "output"):
                total[k] += int(r["tokens"].get(k) or 0)
            total["cost_usd"] += float(r["tokens"].get("cost_usd") or 0)
            key = r.get("model") or "default"
            total["by_model"][key] = total["by_model"].get(key, 0) + 1
    return total


def ask(assistant: str, prompt: str, session: str | None = None, adapters: dict | None = None, options: dict | None = None, record: Path | None = None) -> str:
    """Start the assistant on one question, in the background. Returns a job id; follow it with ``progress``.
    ``options`` holds the model, effort and budget chosen on the settings page; with ``record``, a line on what the answer used is added to that file."""
    adapter = (adapters or ADAPTERS)[assistant]
    job = {"text": "", "session": session, "done": False, "error": None, "assistant": assistant, "usage": None}
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = job

    def work():
        try:
            process = subprocess.Popen(adapter["command"](prompt, session, options), cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
            for line in process.stdout:
                adapter["read"](line, job)
            process.wait(timeout=600)
            errors = process.stderr.read().strip()
            if (process.returncode != 0 or not job["text"].strip()) and not job["error"]:        # some assistants report a refusal on the error stream and still exit normally
                job["error"] = errors[-600:] or f"{adapter['program']} gave no answer (exit code {process.returncode})"
            if adapter["read"] is _plain_read and not job["session"]:
                job["session"] = "latest"
        except FileNotFoundError:
            job["error"] = f"`{adapter['program']}` is not installed on this computer"
        except Exception as problem:                             # the page must always get an answer, even if it is the error
            job["error"] = str(problem)
        if record is not None:
            try:
                record.parent.mkdir(parents=True, exist_ok=True)
                with open(record, "a") as f:
                    f.write(json.dumps({"time": time.time(), "assistant": assistant, "model": (options or {}).get("model") or "", "effort": (options or {}).get("effort") or "",
                                        "followup": session is not None, "tokens": job["usage"], "error": bool(job["error"])}) + "\n")
            except OSError:
                pass
        job["done"] = True
    threading.Thread(target=work, daemon=True).start()
    return job_id


def progress(job_id: str) -> dict | None:
    job = JOBS.get(job_id)
    return None if job is None else {"text": job["text"].strip(), "done": job["done"], "error": job["error"], "session": job["session"], "assistant": job["assistant"], "usage": job.get("usage")}


def main(argv=None) -> None:
    import time
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        found = installed()
        print("assistants found on this computer: " + (", ".join(f"{a['label']} ({a['id']}{'' if a['tested'] else ', untested'})" for a in found) or "none"))
        print('ask one with:  python -m dllabs.tools.agents <id> "your question"')
        return
    job = ask(argv[0], " ".join(argv[1:]))
    while not progress(job)["done"]:
        time.sleep(0.3)
    result = progress(job)
    print(result["text"] or "(no answer)")
    if result["error"]:
        print("problem:", result["error"], file=sys.stderr)


if __name__ == "__main__":
    main()
