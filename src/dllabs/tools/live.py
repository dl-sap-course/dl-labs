"""Live mode: the instructor leads one lab on the projector, and the class follows it and answers its questions,
on a phone or on a laptop.

    python -m dllabs.tools.guide build --live          (instructor) the guide as usual, with a panel that runs the
                                                        session, and a public page for the class
    dllabs --follow https://...                         (student, laptop) the guide opens the lab the class is on and
                                                        turns its pages with the instructor's; the questions appear in a
                                                        panel of the page

On a phone there is nothing to install: the public page (the address and the QR code in the instructor's panel) shows
the page the class is on, the question that is open, and once it is revealed, how the class answered.

The public page is served by a second, small server (``public_server``). It holds the live page, the text and figures of
the released labs, and the votes. It runs nothing and reads no one's results. With a tunnel it listens on this computer
only, so the tunnel is the one way in; ``--tunnel none`` serves the local network instead. The instructor's own guide stays on this
computer only, as always, and runs the session through /api/live (``Live.control``). A free tunnel gives the public page
an https address that phones on any network can reach (``Tunnel``: Tailscale Funnel, cloudflared or localhost.run, the
first that gives an address this computer can open); the address on the local network is shown too, for a room where
devices can reach each other.

The questions of a lab are an instructor's file, ``handouts/instructor/live/<lab>.json`` (never released). Each one names
the page of the lab it belongs to, its words (``text``, and optionally ``context``, a sentence shown above it), its
kind and options, the answer, the explanation shown at the reveal, notes for the
instructor only, and a command to run on the projector. Kinds:

- ``choice``: one of ``options``; ``answer`` is one of them.
- ``multi``: any of ``options``; ``answer`` is the list of the right ones.
- ``number``: ``answer``, within ``tolerance`` (default 5% of the answer), with an optional ``unit``.
- ``poll``: one of ``options`` (``"multi": true``: several), no right answer.
- ``text``: a short free answer, no right answer; the answers are shown, without names, at the reveal.

A question asks what the page asks, in the page's words: ``text`` and ``context`` must be quotes from the page they
belong to (``problems_of`` checks it), so the class reads the same question on the projector and on the phone. The page
marks the question being asked, found by its words; ``mark`` names other words of the page to mark instead, for a
question the page shows only once its command runs (a Predict line). Options
may be added where the page leaves a question open; where the page gives options, use those.

Points reward right answers, never fast ones: 100 for a right answer (half for a number within three tolerances, and up
to half for a partly right ``multi``), 10 for taking part in a poll or a text question. A vote can be changed while the
vote is open. Everything the class sends is kept in ``runs/_live/<date>.json``, so a restarted guide keeps the scores.
"""
import gzip
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT = Path(__file__).resolve().parents[3]
SCRIPTS = PROJECT / "handouts" / "instructor" / "live"
KINDS = ("choice", "multi", "number", "poll", "text")
MAX_PLAYERS, MAX_BODY, MAX_TEXT, MAX_NAME = 150, 4096, 280, 24
MAX_JOINS_PER_SOURCE, JOIN_WINDOW = 40, 600          # new names from one address in ten minutes: a class behind one NAT fits, a script does not
MAX_REQUESTS_AT_ONCE = 64                            # requests served at the same time; more are refused at once, not queued in threads
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
       "font-src 'self' data: https://cdn.jsdelivr.net; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'; "
       "frame-ancestors 'self' http://127.0.0.1:* http://localhost:*")   # a student's own guide shows the page in a frame


def script_path(stem: str) -> Path:
    return SCRIPTS / f"{stem}.json"


def problems_of(questions: list[dict], slides: list[dict]) -> list[str]:
    """What is wrong with a lab's questions: an unknown page or kind, an answer that is not one of the options."""
    found, seen = [], set()
    for q in questions:
        qid = q.get("id")
        if not qid or qid in seen:
            found.append(f"a question without an id, or a repeated id: {qid!r}")
        seen.add(qid)
        if q.get("kind") not in KINDS:
            found.append(f"{qid}: unknown kind {q.get('kind')!r}")
        where = slide_index(q.get("slide", ""), slides)
        if where is None:
            found.append(f"{qid}: no page called {q.get('slide')!r}")
        else:
            shown = slides[where]
            page = words_of(" ".join([shown.get("html", "")] + [b.get("text", "") for b in shown.get("blocks") or []]
                                     + [json.dumps(p) for p in shown.get("predictions") or []]))
            for field in ("context", "text", "mark"):
                if q.get(field) and words_of(q[field]) not in page:
                    found.append(f"{qid}: its {field} is not in the words of its page; quote the page")
        options = q.get("options") or []
        if q.get("kind") in ("choice", "multi", "poll") and len(options) < 2:
            found.append(f"{qid}: fewer than two options")
        if q.get("kind") == "choice" and q.get("answer") not in options:
            found.append(f"{qid}: the answer is not one of the options")
        if q.get("kind") == "multi" and not (isinstance(q.get("answer"), list) and set(q["answer"]) <= set(options)):
            found.append(f"{qid}: the answer is not a list of the options")
        if q.get("kind") == "number" and not isinstance(q.get("answer"), (int, float)):
            found.append(f"{qid}: the answer is not a number")
    return found


def words_of(text: str) -> str:
    """Text reduced to its words, lower case, for comparing a question with its page: no markup, tags or punctuation."""
    import html
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def short_of(text: str, most: int = 90) -> str:
    """A question's label in the instructor's list: its words, cut at a word if they are long."""
    text = " ".join(re.sub(r"[`*]", "", text).split())
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + "…"


def slide_index(name: str, slides: list[dict]) -> int | None:
    """The page a question belongs to, by its heading: a page's own heading first, then its part's."""
    clean = lambda t: re.sub(r"\s*\(.*min.*\)$", "", t or "").strip().lower()
    for key in ("page", "title"):
        for k, s in enumerate(slides):
            if s.get(key) and clean(s[key]) == clean(name):
                return k
    return None


def points_for(q: dict, answer) -> int:
    """The points of one answer: for being right, never for being fast."""
    if answer is None:
        return 0
    kind = q["kind"]
    if kind in ("poll", "text"):
        return int(q.get("points", 10))
    full = int(q.get("points", 100))
    if kind == "choice":
        return full if answer == q["answer"] else 0
    if kind == "multi":
        right, chosen = set(q["answer"]), set(answer)
        if chosen == right:
            return full
        hits, wrong = len(chosen & right), len(chosen - right)
        return round(full / 2 * max(0, hits - wrong) / max(1, len(right)))
    if kind == "number":
        tolerance = float(q.get("tolerance", abs(q["answer"]) * 0.05 or 0.5))
        error = abs(float(answer) - float(q["answer"]))
        return full if error <= tolerance + 1e-9 else full // 2 if error <= 3 * tolerance + 1e-9 else 0
    return 0


def summary_of(q: dict, votes: dict) -> dict:
    """How the class answered, without names: counts per option, the numbers given, or the texts."""
    answers = list(votes.values())
    out = {"total": len(answers)}
    if q["kind"] in ("choice", "multi", "poll"):
        counts = {o: 0 for o in q["options"]}
        for a in answers:
            for o in (a if isinstance(a, list) else [a]):
                if o in counts:
                    counts[o] += 1
        out["counts"] = counts
    elif q["kind"] == "number":
        out["values"] = sorted(float(a) for a in answers)
    else:
        out["texts"] = [str(a) for a in answers]
    return out


def local_addresses() -> list[str]:
    """This computer's addresses on the local networks (no packet is sent: a UDP socket only picks its route)."""
    found = []
    for target in ("10.255.255.255", "192.168.255.255", "172.31.255.255", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 1))
                ip = s.getsockname()[0]
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
        except OSError:
            pass
    return found


def qr_svg(text: str) -> str | None:
    """A QR code of the address, drawn by `qrencode` if it is installed; None otherwise (the address is shown alone)."""
    if not shutil.which("qrencode"):
        return None
    try:
        out = subprocess.run(["qrencode", "-t", "SVG", "-m", "1", "-o", "-", text], capture_output=True, text=True, timeout=5)
        svg = out.stdout
        return svg[svg.find("<svg"):] if out.returncode == 0 and "<svg" in svg else None
    except (OSError, subprocess.SubprocessError):
        return None


def public_addresses(host: str) -> list[str]:
    """The IPv4 addresses public DNS gives for a name, asked over https (Cloudflare's, else Google's resolver); none if both fail."""
    import urllib.request
    for resolver in ("https://cloudflare-dns.com/dns-query", "https://dns.google/resolve"):
        try:
            request = urllib.request.Request(f"{resolver}?name={host}&type=A", headers={"accept": "application/dns-json"})
            with urllib.request.urlopen(request, timeout=5) as answer:
                found = [a["data"] for a in json.load(answer).get("Answer", []) if a.get("type") == 1]
            if found:
                return found
        except Exception:
            pass
    return []


class Tunnel:
    """A public https address for the class page: Tailscale Funnel (the same address every time, for an instructor with a
    tailnet that allows it), cloudflared's quick tunnel, or localhost.run over ssh. Networks block some of them (eduroam
    resets cloudflared's), so auto tries them in that order and keeps the first that gives an address."""
    PATTERNS = {"tailscale": r"https://[-a-z0-9.]+\.ts\.net", "cloudflared": r"https://(?!api\.)[-a-z0-9]+\.trycloudflare\.com", "ssh": r"https://(?!admin\.)[-a-z0-9.]+\.(?:lhr\.life|localhost\.run)"}

    def __init__(self, port: int, how: str):
        self.port, self.how, self.url, self.process, self.log, self.reachable = port, how, None, None, [], None
        self.notes = []                                                           # what start tried, for the instructor
        self.choices = [h for h in ("tailscale", "cloudflared", "ssh") if shutil.which(h)] if how == "auto" else [how]     # auto: the next one when one fails
        if how == "auto":
            self.how = self.choices[0] if self.choices else "none"

    def start(self, wait: float = 25) -> str | None:
        """Open the tunnel and wait for an address that opens from here: an address this network cannot reach, the class on
        the same network cannot reach either. In auto, a tunnel that gives none, or one that does not open, gives way to the
        next; if none opens, the first that gave an address is kept, with ``reachable`` False."""
        fallback = None
        for k, how in enumerate(self.choices):
            if how == "none":
                return None
            self.how = how
            if self._open(wait if k == len(self.choices) - 1 else min(wait, 15)):
                self.reachable = self._opens(self.url, within=40 if how == "tailscale" else 12)     # Funnel's first certificate takes ~15 s
                if self.reachable:
                    return self.url
                fallback = fallback or how
                self.notes.append(f"{how} gave {self.url}, which does not open from this network")
            else:
                self.notes.append(f"{how} gave no address")
            self.stop()
        if fallback:
            self.how = fallback
            self._open(wait)
            self.reachable = False
        return self.url

    def _opens(self, url: str, within: float = 12) -> bool:
        """Whether the class page answers at this address the way a phone reaches it: through the addresses public DNS gives
        (this computer may know a shorter way, as Tailscale does for its own name), from this network."""
        import http.client
        import ssl
        host = urlparse(url).hostname
        addresses = public_addresses(host) or [None]
        deadline = time.time() + within
        while True:
            for ip in addresses:
                try:
                    connection = http.client.HTTPSConnection(host, 443, timeout=8)
                    if ip:
                        connection.sock = ssl.create_default_context().wrap_socket(socket.create_connection((ip, 443), timeout=8), server_hostname=host)
                    connection.request("GET", "/api/state?client=tunnel-check")
                    if connection.getresponse().status == 200:
                        return True
                except Exception:
                    pass
            if time.time() > deadline:
                return False
            time.sleep(1)

    def _open(self, wait: float) -> str | None:
        self.url = None
        if self.how == "tailscale":
            command = ["tailscale", "funnel", str(self.port)]                     # in the foreground: it stops, and unpublishes, with the guide
        elif self.how == "cloudflared":
            command = ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"]
        else:
            command = ["ssh", "-T", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=20", "-o", "ExitOnForwardFailure=yes",
                       "-R", f"80:127.0.0.1:{self.port}", "nokey@localhost.run"]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        except OSError as error:
            self.log.append(str(error))
            return None
        threading.Thread(target=self._read, args=(self.process, self.how), daemon=True).start()
        deadline = time.time() + wait
        while time.time() < deadline and self.url is None and self.process.poll() is None:
            time.sleep(0.2)
        return self.url

    def _read(self, process, how):
        for line in process.stdout:
            self.log = (self.log + [line.rstrip()])[-40:]
            found = process is self.process and re.search(self.PATTERNS[how], line)
            if found and self.url is None:
                self.url = found.group(0)

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.alive():
            self.process.terminate()


class Live:
    """One live session: which lab and page the class is on, the open question, who joined, their answers and points."""

    def __init__(self, runs: Path, slides_of, inline, labs, titles: dict):
        self.lock = threading.RLock()
        self.joins = {}                                                           # source address -> times of its new names
        self.slides_of, self.inline, self.labs, self.titles = slides_of, inline, labs, titles
        self.path = runs / "_live" / f"{date.today().isoformat()}.json"
        self.data = {"stem": None, "slide": 0, "question": None, "phase": "idle", "scores": False, "locked": False, "players": {}, "votes": {}, "points": {}}
        try:
            saved = json.loads(self.path.read_text())
            self.data.update({k: saved[k] for k in self.data if k in saved})
        except (OSError, ValueError):
            pass
        self.cache = {}
        self.job = None
        self.urls = {"public": None, "lan": []}
        self.tunnel = None
        self.qr = {}

    # ------------------------------------------------------------ the lab's pages and questions

    def lab(self, stem: str) -> dict:
        """The pages of a lab as the class sees them, and its questions with their pages, read again when a file changes."""
        files = [p for p in (PROJECT / "handouts" / f"{stem}.md", script_path(stem)) if p.exists()]
        key = tuple(p.stat().st_mtime for p in files)
        if stem in self.cache and self.cache[stem]["key"] == key:
            return self.cache[stem]
        slides = self.slides_of(stem)
        try:
            questions = json.loads(script_path(stem).read_text()).get("questions", [])
            problems = []
        except FileNotFoundError:
            questions, problems = [], [f"no questions for this lab: write handouts/instructor/live/{stem}.json"]
        except ValueError as error:
            questions, problems = [], [f"{script_path(stem).name} is not valid JSON: {error}"]
        problems += problems_of(questions, slides)
        for q in questions:
            q["slide_index"] = slide_index(q.get("slide", ""), slides)
            context = f'<div class="lq-context">{self.inline(q["context"])}</div>' if q.get("context") else ""
            q["html"] = context + self.inline(q.get("text", ""))
            q["words"] = words_of(q.get("mark") or q.get("context") or q.get("text", ""))   # to find, and mark, the question on its page
            q["options_html"] = [self.inline(o) for o in q.get("options") or []]
            q["explain_html"] = self.inline(q.get("explain", ""))
            q["notes_html"] = self.inline(q.get("notes", ""))
        pages = [{"title": re.sub(r"\s*\(.*min.*\)$", "", s["title"]), "page": s.get("page"), "html": s["html"].replace("@@FIGURES@@", "figures")} for s in slides]
        self.cache[stem] = {"key": key, "slides": pages, "questions": {q["id"]: q for q in questions if q.get("id")}, "order": [q.get("id") for q in questions], "problems": problems}
        return self.cache[stem]

    def key(self, qid: str) -> str:
        """Where a question's answers and points are kept: by lab and id, since two labs led on one day may share an id."""
        return f"{self.data['stem']}/{qid}"

    def question(self, qid: str | None) -> dict | None:
        stem = self.data["stem"]
        return self.lab(stem)["questions"].get(qid) if stem and qid else None

    # ------------------------------------------------------------ what the class sees

    def score_of(self, client: str) -> int:
        return sum(per.get(client, 0) for per in self.data["points"].values())

    def board(self) -> list[dict]:
        rows = [{"client": c, "name": p["name"], "score": self.score_of(c)} for c, p in self.data["players"].items()]
        rows.sort(key=lambda r: (-r["score"], r["name"].lower()))
        rank, last = 0, None
        for k, r in enumerate(rows):
            if r["score"] != last:
                rank, last = k + 1, r["score"]
            r["rank"] = rank
        return rows

    def public(self, client: str) -> dict:
        with self.lock:
            d = self.data
            out = {"stem": d["stem"], "title": self.titles.get(d["stem"], ""), "slide": d["slide"], "joined": len(d["players"]), "me": None, "question": None}
            if d["stem"]:
                pages = self.lab(d["stem"])["slides"]
                if 0 <= d["slide"] < len(pages):
                    out["page"] = pages[d["slide"]]["page"] or pages[d["slide"]]["title"]
                    out["part"] = pages[d["slide"]]["title"]
            board = self.board()
            if client in d["players"]:
                mine = next(r for r in board if r["client"] == client)
                out["me"] = {"name": mine["name"], "score": mine["score"], "rank": mine["rank"], "of": len(board)}
            q = self.question(d["question"])
            if q:
                votes = d["votes"].get(self.key(q["id"]), {})
                shown = {"id": q["id"], "kind": q["kind"], "html": q["html"], "options": q.get("options") or [], "options_html": q["options_html"],
                         "multi": q["kind"] == "multi" or (q["kind"] == "poll" and bool(q.get("multi"))), "unit": q.get("unit", ""),
                         "phase": d["phase"], "mine": votes.get(client), "answered": len(votes), "slide": q["slide_index"], "words": q["words"]}
                if d["phase"] in ("closed", "revealed"):
                    shown["results"] = summary_of(q, votes)
                if d["phase"] == "revealed":
                    shown.update({"answer": q.get("answer"), "tolerance": q.get("tolerance"), "explain_html": q["explain_html"],
                                  "points": d["points"].get(self.key(q["id"]), {}).get(client)})
                out["question"] = shown
            if d["scores"]:
                out["scores"] = [{"name": r["name"], "score": r["score"], "rank": r["rank"]} for r in board[:5]]
            return out

    def slides(self, stem: str) -> dict:
        if stem not in self.labs or stem != self.data["stem"]:            # only the lab the class is on: nothing of a later session leaks
            return {"stem": stem, "slides": []}
        return {"stem": stem, "title": self.titles.get(stem, ""), "slides": self.lab(stem)["slides"]}

    def join(self, client: str, name: str, source: str = "") -> dict:
        name = re.sub(r"[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", str(name))     # no invisible or reversing characters
        name = re.sub(r"\s+", " ", name).strip()[:MAX_NAME].strip()
        if not client or not name:
            return {"error": "a name is needed"}
        with self.lock:
            players = self.data["players"]
            if client not in players and self.data["locked"]:
                return {"error": "joining is closed: ask the instructor"}
            if client not in players and len(players) >= MAX_PLAYERS:
                return {"error": "the session is full"}
            if client not in players and source:
                now = time.time()
                recent = [t for t in self.joins.get(source, []) if now - t < JOIN_WINDOW]
                if len(recent) >= MAX_JOINS_PER_SOURCE:
                    return {"error": "too many names from this network: ask the instructor"}
                self.joins[source] = recent + [now]
            taken = {p["name"].lower() for c, p in players.items() if c != client}
            base, n = name, 2
            while name.lower() in taken:
                suffix = f" {n}"
                name, n = base[:MAX_NAME - len(suffix)].strip() + suffix, n + 1
            players[client] = {"name": name, "joined": players.get(client, {}).get("joined", time.time())}
            self.save()
            return {"name": name}

    def vote(self, client: str, qid: str, answer) -> dict:
        with self.lock:
            d = self.data
            q = self.question(qid)
            if client not in d["players"]:
                return {"error": "join first"}
            if not q or d["question"] != qid or d["phase"] != "open":
                return {"error": "this vote is closed"}
            options = q.get("options") or []
            multi = q["kind"] == "multi" or (q["kind"] == "poll" and q.get("multi"))
            if multi:
                if not isinstance(answer, list) or not all(a in options for a in answer):
                    return {"error": "not one of the options"}
                answer = [o for o in options if o in answer]
                if not answer:
                    return {"error": "choose at least one option"}
            elif q["kind"] in ("choice", "poll"):
                if answer not in options:
                    return {"error": "not one of the options"}
            elif q["kind"] == "number":
                try:
                    answer = float(str(answer).replace(",", ".").strip())
                except ValueError:
                    return {"error": "not a number"}
                if not math.isfinite(answer) or abs(answer) > 1e9:
                    return {"error": "not a number"}
            else:
                answer = re.sub(r"\s+", " ", str(answer)).strip()[:MAX_TEXT]
                if not answer:
                    return {"error": "empty"}
            d["votes"].setdefault(self.key(qid), {})[client] = answer
            self.save()
            return {"ok": True}

    # ------------------------------------------------------------ what the instructor sees and does

    def presenter(self) -> dict:
        with self.lock:
            d = self.data
            stem = d["stem"]
            lab = self.lab(stem) if stem else {"questions": {}, "order": [], "problems": []}
            questions = []
            for qid in lab["order"]:
                q = lab["questions"].get(qid)
                if not q:
                    continue
                votes = d["votes"].get(self.key(qid), {})
                questions.append({k: q.get(k) for k in ("id", "kind", "html", "options", "options_html", "answer", "tolerance", "unit", "explain_html", "notes_html", "run", "multi", "words")}
                                 | {"slide": q["slide_index"], "answered": len(votes), "results": summary_of(q, votes),
                                    "revealed": self.key(qid) in d["points"], "short": short_of(q.get("context") or q.get("text", ""))})
            job = None
            if self.job:
                job = {"question": self.job["question"], "command": self.job["command"], "done": self.job["process"].poll() is not None,
                       "code": self.job["process"].poll(), "output": "".join(self.job["output"][-60:])}
            public = self.urls["public"]
            return {"stem": stem, "slide": d["slide"], "question": d["question"], "phase": d["phase"], "scores": d["scores"], "locked": d["locked"],
                    "joined": len(d["players"]), "board": [{"name": r["name"], "score": r["score"], "rank": r["rank"]} for r in self.board()],
                    "questions": questions, "problems": lab["problems"], "job": job,
                    "urls": self.urls, "tunnel": {"how": self.tunnel.how if self.tunnel else "none", "alive": bool(self.tunnel and self.tunnel.alive()), "reachable": self.tunnel.reachable if self.tunnel else None},
                    "qr": self.qr_for(public) if public else None, "qr_lan": self.qr_for(self.urls["lan"][0]) if self.urls["lan"] else None}

    def qr_for(self, url: str) -> str | None:
        if url not in self.qr:
            self.qr[url] = qr_svg(url)
        return self.qr[url]

    def control(self, data: dict) -> dict:
        action = data.get("action")
        if action == "tunnel":                                   # slow (seconds): never while holding the lock the class's requests wait on
            return self.restart_tunnel()
        with self.lock:
            d = self.data
            if action == "slide":
                stem = str(data.get("stem", ""))
                if stem not in self.labs:
                    return {"error": "unknown lab"}
                if stem != d["stem"]:
                    d.update({"stem": stem, "question": None, "phase": "idle"})
                try:
                    d["slide"] = int(data.get("slide", 0))
                except (TypeError, ValueError):
                    return {"error": "not a page number"}
            elif action in ("open", "close", "reveal"):
                qid = str(data.get("id", d["question"] or ""))
                q = self.question(qid)
                if not q:
                    return {"error": "unknown question"}
                d["question"] = qid
                d["phase"] = {"open": "open", "close": "closed", "reveal": "revealed"}[action]
                if action == "reveal":
                    d["points"][self.key(qid)] = {c: points_for(q, a) for c, a in d["votes"].get(self.key(qid), {}).items()}
            elif action == "clear":
                d.update({"question": None, "phase": "idle"})
            elif action == "forget":
                qid = str(data.get("id", ""))
                d["votes"].pop(self.key(qid), None)
                d["points"].pop(self.key(qid), None)
                if d["question"] == qid:
                    d.update({"question": None, "phase": "idle"})
            elif action == "scores":
                d["scores"] = bool(data.get("show"))
            elif action == "run":
                return self.run(str(data.get("id", "")))
            elif action == "stop":
                if self.job and self.job["process"].poll() is None:
                    self.job["process"].terminate()
            elif action == "kick":                                # a name that should not be on the projector, or a fake player
                name = str(data.get("name", ""))
                for client in [c for c, p in d["players"].items() if p["name"] == name]:
                    del d["players"][client]
                    for per in list(d["votes"].values()) + list(d["points"].values()):
                        per.pop(client, None)
            elif action == "lock":
                d["locked"] = bool(data.get("locked"))
            else:
                return {"error": "unknown action"}
            self.save()
            return {"ok": True}

    def run(self, qid: str) -> dict:
        """The question's command, run on this computer for the projector: from the instructor's file only, never from the class."""
        q = self.question(qid)
        if not q or not q.get("run"):
            return {"error": "this question has no command"}
        if self.job and self.job["process"].poll() is None:
            return {"error": "a command is still running"}
        words = shlex.split(q["run"])
        if words and words[0] == "python":
            words[0] = sys.executable
        env = {**os.environ, "PYTHONPATH": str(PROJECT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1"}
        process = subprocess.Popen(words, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        job = {"question": qid, "command": q["run"], "process": process, "output": []}

        def read():
            for line in process.stdout:
                job["output"].append(line)
        threading.Thread(target=read, daemon=True).start()
        self.job = job
        return {"ok": True}

    def restart_tunnel(self) -> dict:
        if not self.tunnel or self.tunnel.how == "none":
            return {"error": "no tunnel was asked for"}
        self.tunnel.stop()
        url = self.tunnel.start()
        self.urls["public"] = url + "/" if url else None
        return {"ok": bool(url), "url": url}

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.data, indent=1))
            temporary.replace(self.path)
        except OSError:
            pass


def public_server(live: Live, port: int, assets: Path, figure_file, figure_types: dict, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """The class's server: the live page, the released labs' pages and figures, the votes. It runs nothing, reads no file
    outside the assets and figures, and listens on this computer only unless asked (``host``): a tunnel reaches it there."""
    asset_types = {".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}

    zipped = {}

    class Handler(BaseHTTPRequestHandler):
        timeout = 15                                              # a client that stops sending does not keep a thread forever

        def send(self, body, kind="application/json", code=200, cache="no-store"):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            if len(body) > 1024 and "gzip" in self.headers.get("Accept-Encoding", "") and not kind.startswith("font/"):     # a slow tunnel: send a fifth of the bytes
                if cache == "no-store":
                    body = gzip.compress(body, 5)
                else:
                    key = hashlib.sha1(body).hexdigest()             # a file: compressed once
                    if key not in zipped:
                        zipped[key] = gzip.compress(body, 9)
                    body = zipped[key]
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("Access-Control-Allow-Origin", "*")       # a student's own guide (another address) follows the class from here
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if kind.startswith("text/html"):
                self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            path = url.path
            if path == "/":
                self.send(STUDENT_PAGE.replace("__RESULTS_JS__", RESULTS_JS), "text/html; charset=utf-8")
            elif path == "/api/state":
                self.send(json.dumps(live.public(query.get("client", [""])[0][:64])))
            elif path == "/api/slides":
                self.send(json.dumps(live.slides(query.get("stem", [""])[0])))
            elif path.startswith("/assets/"):
                target = (assets / path[len("/assets/"):]).resolve()
                if assets.resolve() in target.parents and target.is_file() and target.suffix in asset_types:
                    self.send(target.read_bytes(), asset_types[target.suffix], cache="max-age=86400")
                else:
                    self.send("not found", "text/plain", 404)
            elif path.startswith("/figures/"):
                target = figure_file(path[len("/figures/"):])
                if target:
                    self.send(target.read_bytes(), figure_types[target.suffix.lower()], cache="max-age=3600")
                else:
                    self.send("not found", "text/plain", 404)
            else:
                self.send("not found", "text/plain", 404)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0) or 0)
            except ValueError:
                return self.send(json.dumps({"error": "bad length"}), code=400)
            if length < 0 or length > MAX_BODY:
                return self.send(json.dumps({"error": "too long"}), code=413)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                assert isinstance(data, dict)
            except (ValueError, AssertionError):
                return self.send(json.dumps({"error": "not JSON"}), code=400)
            client = str(data.get("client", ""))[:64]
            path = urlparse(self.path).path
            if path == "/api/join":
                result = live.join(client, data.get("name", ""), self.source())
            elif path == "/api/vote":
                result = live.vote(client, str(data.get("id", "")), data.get("answer"))
            else:
                return self.send("not found", "text/plain", 404)
            self.send(json.dumps(result), code=400 if "error" in result else 200)

        def source(self) -> str:
            """Where a request comes from: through a tunnel, the address the tunnel adds last (a client can add its own, earlier)."""
            peer = self.client_address[0]
            if peer in ("127.0.0.1", "::1"):
                forwarded = [a.strip() for a in self.headers.get("X-Forwarded-For", "").split(",") if a.strip()]
                return forwarded[-1] if forwarded else peer
            return peer

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 128                                  # a class joining at once: the default 5 refuses connections
        busy = threading.BoundedSemaphore(MAX_REQUESTS_AT_ONCE)

        def process_request(self, request, client_address):        # a flood of connections is refused, not given a thread each
            if not self.busy.acquire(blocking=False):
                return self.shutdown_request(request)
            try:
                super().process_request(request, client_address)
            except Exception:
                self.busy.release()
                raise

        def process_request_thread(self, request, client_address):
            try:
                super().process_request_thread(request, client_address)
            finally:
                self.busy.release()

    return Server((host, port), Handler)


def start(runs: Path, port: int, tunnel: str, guide) -> Live:
    """Start the class's server (and the tunnel) beside the instructor's guide; print where the class joins."""
    live = Live(runs, guide.slides_of, guide.inline, set(guide.PACKAGES), guide.course.TITLE)
    host = "0.0.0.0" if tunnel == "none" else "127.0.0.1"                         # with a tunnel, nothing on the local network reaches the page directly
    for candidate in range(port, port + 20):
        try:
            server = public_server(live, candidate, guide.ASSETS, guide.figure_file, guide.FIGURE_TYPES, host)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"no free port for the class page between {port} and {port + 19}")
    if server.server_address[1] != port:
        print(f"live: port {port} is taken; the class page uses {server.server_address[1]} instead", flush=True)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    live.urls["lan"] = [f"http://{ip}:{port}/" for ip in local_addresses()] if host == "0.0.0.0" else []
    live.tunnel = Tunnel(port, tunnel)
    import atexit
    import signal
    atexit.register(live.tunnel.stop)                                             # a stopped guide leaves no tunnel open
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))                     # so that a kill runs it too
    if live.tunnel.how != "none":
        print(f"live: opening a public address with {' or else '.join(live.tunnel.choices)} ...", flush=True)
        url = live.tunnel.start()
        live.urls["public"] = url + "/" if url else None
        for line in live.tunnel.notes:
            print(f"live: {line}", flush=True)
        if url and live.tunnel.reachable is False:
            print("live: WARNING the public address does not open from this computer: devices on this network will not reach it either."
                  " Try your phone's hotspot for this computer, or --tunnel none to serve this network directly.", flush=True)
        if not url:
            print("live: the tunnel gave no address" + (": " + live.tunnel.log[-1] if live.tunnel.log else ""), flush=True)
    print(f"live: the class page is at {live.urls['public'] or '(no public address)'}" + (f"  and on this network {', '.join(live.urls['lan'])}" if live.urls["lan"] else ""), flush=True)
    print(f"live: answers are kept in {live.path}", flush=True)
    return live


def lab_of(url: str) -> str | None:
    """The lab the class is on, asked of the class page (for `dllabs --follow`)."""
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/state?client=follow", timeout=8) as r:
            return json.loads(r.read()).get("stem")
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- the pages

RESULTS_JS = r"""
function liveEsc(s){ return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function liveNum(v){ const a = Math.abs(v); return a !== 0 && (a < 0.01 || a >= 1e5) ? v.toExponential(2) : String(+v.toFixed(a < 1 ? 3 : 2)); }
function liveResults(q, revealed){           /* how the class answered: bars for options, a histogram for numbers, a list of texts */
  const r = q.results; if (!r) return ''; if (!r.total) return '<div class="text-body-secondary small">No answers.</div>';
  const right = o => revealed && (Array.isArray(q.answer) ? q.answer.includes(o) : q.answer === o);
  if (r.counts){ const opts = q.options || Object.keys(r.counts), html = q.options_html || opts.map(liveEsc);
    return '<div class="lr">' + opts.map((o, k) => { const n = r.counts[o] || 0, p = Math.round(100 * n / r.total);
      return `<div class="lr-row${right(o) ? ' lr-right' : ''}"><div class="lr-label">${right(o) ? '<i class="bi bi-check-circle-fill text-success me-1"></i>' : ''}${html[k]}</div><div class="lr-bar"><div style="width:${p}%"></div></div><div class="lr-n">${n}</div></div>`; }).join('') + `<div class="small text-body-secondary mt-1">${r.total} answer${r.total === 1 ? '' : 's'}</div></div>`; }
  if (r.values){ const v = r.values, ans = revealed && typeof q.answer === 'number' ? q.answer : null; const q05 = v[Math.floor(0.05 * (v.length - 1))], q95 = v[Math.ceil(0.95 * (v.length - 1))]; let lo = Math.min(q05, ans ?? Infinity), hi = Math.max(q95, ans ?? -Infinity);
    if (hi === lo){ lo -= 1; hi += 1; } const bins = 12, w = (hi - lo) / bins, counts = Array(bins).fill(0); for (const x of v) counts[Math.max(0, Math.min(bins - 1, Math.floor((x - lo) / w)))]++;
    const top = Math.max(...counts), mid = v[Math.floor(v.length / 2)], tol = q.tolerance ?? (ans !== null ? Math.abs(ans) * 0.05 || 0.5 : 0);
    const near = ans === null ? 0 : v.filter(x => Math.abs(x - ans) <= tol + 1e-9).length;
    let h = '<div class="lh">' + counts.map((n, k) => { const a = lo + k * w, b = a + w, hit = ans !== null && ans >= a && (ans < b || k === bins - 1);
      return `<div class="lh-col${hit ? ' lh-right' : ''}" title="${liveNum(a)} to ${liveNum(b)}: ${n}"><div style="height:${top ? Math.round(100 * n / top) : 0}%"></div></div>`; }).join('') + '</div>';
    h += `<div class="d-flex justify-content-between small text-body-secondary"><span>${liveNum(lo)}</span><span>median ${liveNum(mid)}${q.unit ? ' ' + liveEsc(q.unit) : ''}</span><span>${liveNum(hi)}</span></div>`;
    if (ans !== null) h += `<div class="small mt-1"><i class="bi bi-check-circle-fill text-success"></i> ${liveNum(ans)}${q.unit ? ' ' + liveEsc(q.unit) : ''}: ${near} of ${v.length} within ${liveNum(tol)}</div>`;
    return h; }
  if (r.texts) return '<ul class="lt">' + r.texts.map(t => `<li>${liveEsc(t)}</li>`).join('') + '</ul>';
  return ''; }
"""

RESULTS_CSS = """
.lr-row{display:grid;grid-template-columns:minmax(8rem,1.3fr) 2fr 2.2rem;gap:.6rem;align-items:center;margin:.25rem 0}.lr-label{line-height:1.25}.lr-bar{background:var(--bs-tertiary-bg);border-radius:.3rem;height:1.25rem;overflow:hidden}
.lr-bar>div{background:var(--bs-secondary);height:100%;transition:width .4s}.lr-right .lr-bar>div{background:var(--bs-success)}.lr-right .lr-label{font-weight:600}.lr-n{text-align:right;font-variant-numeric:tabular-nums}
.lh{display:flex;align-items:flex-end;gap:3px;height:6rem;border-bottom:1px solid var(--bs-border-color)}.lh-col{flex:1;height:100%;display:flex;align-items:flex-end}.lh-col>div{width:100%;background:var(--bs-secondary);border-radius:.2rem .2rem 0 0}
.lh-right>div{background:var(--bs-success)}.lh-right{box-shadow:inset 0 -3px 0 var(--bs-success)}.lt{columns:2 18rem;padding-left:1.1rem}.lt li{break-inside:avoid;margin-bottom:.3rem}
.lq-context{font-weight:400;opacity:.8;font-size:.92em;margin-bottom:.35rem}
"""

STUDENT_PAGE = r"""<!doctype html><html lang="en" data-bs-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deep Learning, live</title>
<script>document.documentElement.dataset.bsTheme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";</script>
<script>/* styles from a CDN (a tunnel is slow), else from here: after an error, or after 3 s without an answer (a firewall that drops the request never sends an error) */
function sheet(cdn, local){ const l = document.createElement('link'); let done = false; const here = () => { if (done) return; done = true; const m = document.createElement('link'); m.rel = 'stylesheet'; m.href = local; document.head.appendChild(m); };
  l.rel = 'stylesheet'; l.href = cdn; l.onload = () => { done = true; }; l.onerror = here; setTimeout(here, 3000); document.head.appendChild(l); }
sheet('https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css', 'assets/bootstrap.min.css');
sheet('https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css', 'assets/bootstrap-icons.min.css');
sheet('https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css', 'assets/katex.min.css');</script>
<style>
body{font-size:1.05rem}.wrap{max-width:760px;margin:0 auto;padding:1rem .9rem 4rem}.embed .wrap{padding:.5rem .6rem 1rem}.qtext{font-size:1.15rem;font-weight:600;margin-bottom:.8rem;line-height:1.4}
.opt{display:block;width:100%;text-align:left;margin-bottom:.5rem;padding:.7rem .9rem;font-size:1.02rem}.opt.picked{border-width:2px}.slide img{max-width:100%;height:auto;background:#fff;padding:.4rem;border-radius:.4rem}
.slide h1,.slide h2,.slide h3{font-size:1.2rem}.slide .cell-slot,.slide .block-ui{display:none}.tex{white-space:nowrap}.me{font-variant-numeric:tabular-nums}.board td{padding:.2rem .5rem}.embed .hide-embed{display:none!important}
__RESULTS_CSS__
</style></head><body>
<div class="wrap">
 <div class="d-flex align-items-center gap-2 mb-2 hide-embed"><span class="badge text-bg-danger">LIVE</span><span class="fw-semibold text-truncate" id="lab"></span><span class="ms-auto small text-body-secondary me text-nowrap" id="me"></span></div>
 <div class="small text-body-secondary mb-3 hide-embed" id="where"></div>
 <div class="alert alert-warning py-2 d-none" id="offline">Cannot reach the class page; trying again&hellip;</div>
 <form id="join" class="card card-body d-none mb-3"><label class="form-label fw-semibold" for="name">Your name for this session</label>
  <div class="small text-body-secondary mb-2">A nickname is fine. It appears on the scoreboard; your answers are shown to the class without names.</div>
  <div class="input-group"><input class="form-control form-control-lg" id="name" maxlength="24" autocomplete="nickname" required><button class="btn btn-primary">Join</button></div><div class="text-danger small mt-1" id="joinerr"></div></form>
 <div id="q"></div>
 <div id="scores"></div>
 <details class="mt-4 hide-embed" id="slidebox"><summary class="text-body-secondary">The page on the projector</summary><div class="slide mt-2" id="slide"></div></details>
 <div class="small text-body-secondary mt-4 hide-embed" id="laptop"></div>
</div>
<script>(function(){ const s = document.createElement('script'); s.src = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js'; s.async = true;      /* formulas: from a CDN (a tunnel is slow), else from here; the page does not wait for them */
  s.onload = () => { drawn = ''; shownSlide = null; draw && S && draw(); }; s.onerror = () => { const t = document.createElement('script'); t.src = 'assets/katex.min.js'; t.onload = s.onload; document.head.appendChild(t); }; document.head.appendChild(s);
  setTimeout(() => { if (!window.katex && s.onerror){ const f = s.onerror; s.onerror = null; f(); } }, 4000); })();</script>
<script>
__RESULTS_JS__
const $ = id => document.getElementById(id), esc = liveEsc, EMBED = new URLSearchParams(location.search).has('embed'), mem = {};
if (EMBED) document.body.classList.add('embed');
const store = {get(k){ try { return localStorage.getItem(k); } catch { return mem[k] ?? null; } }, set(k, v){ try { localStorage.setItem(k, v); } catch { mem[k] = v; } }};
let client = store.get('live-client'); if (!client){ client = Array.from({length: 4}, () => Math.random().toString(36).slice(2, 8)).join(''); store.set('live-client', client); }
let S = null, pages = {stem: null, list: []}, pick = {}, drawn = '', shownSlide = null, note = '';
const api = async (path, body) => { const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'text/plain'}, body: JSON.stringify({client, ...body})} : {cache: 'no-store'}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'refused'); return j; };
function typeset(root){ if (!window.katex) return; for (const e of root.querySelectorAll('.tex')){ try { katex.render(e.dataset.tex, e, {throwOnError: true}); } catch { e.outerHTML = '<code>' + esc(e.textContent) + '</code>'; } } }
async function tick(){
  try { S = await api('api/state?client=' + encodeURIComponent(client)); $('offline').classList.add('d-none'); } catch { $('offline').classList.remove('d-none'); return; }
  if (S.stem && S.stem !== pages.stem){ try { const p = await api('api/slides?stem=' + S.stem); pages = {stem: S.stem, list: p.slides}; shownSlide = null; } catch {} }
  draw(); }
function answerText(q, a){ if (a === null || a === undefined) return ''; const html = o => { const k = (q.options || []).indexOf(o); return k >= 0 ? q.options_html[k] : esc(o); }; if (Array.isArray(a)) return a.length ? a.map(html).join(', ') : 'none'; if (q.kind === 'choice' || q.kind === 'poll') return html(a); if (q.kind === 'text') return '&ldquo;' + esc(a) + '&rdquo;'; return esc(typeof a === 'number' ? liveNum(a) : a) + (q.unit && typeof a === 'number' ? ' ' + esc(q.unit) : ''); }
function question(q){
  if (!q) return `<div class="text-body-secondary py-3"><i class="bi bi-easel me-1"></i> No question right now: follow the projector.</div>`;
  const open = q.phase === 'open', revealed = q.phase === 'revealed', mine = q.mine, chosen = q.id in pick ? pick[q.id] : mine;
  let h = `<div class="card mb-3"><div class="card-body"><div class="qtext">${q.html}</div>`;
  if (q.kind === 'choice' || (q.kind === 'poll' && !q.multi)){
    h += q.options.map((o, k) => `<button class="btn opt ${chosen === o ? 'btn-primary picked' : 'btn-outline-secondary'}" data-one="${k}" ${open ? '' : 'disabled'}>${q.options_html[k]}</button>`).join('');
  } else if (q.multi){ const set = Array.isArray(chosen) ? chosen : [];
    h += '<div class="small text-body-secondary mb-2">Choose all that apply, then send.</div>' + q.options.map((o, k) => `<button class="btn opt ${set.includes(o) ? 'btn-primary picked' : 'btn-outline-secondary'}" data-many="${k}" ${open ? '' : 'disabled'}><i class="bi ${set.includes(o) ? 'bi-check-square' : 'bi-square'} me-2"></i>${q.options_html[k]}</button>`).join('');
    if (open) h += `<button class="btn btn-success btn-lg w-100 mt-1" data-send="many">Send</button>`;
  } else if (q.kind === 'number'){
    h += `<div class="input-group input-group-lg"><input class="form-control" id="numin" inputmode="decimal" autocomplete="off" placeholder="a number" value="${esc(note || (mine ?? ''))}" ${open ? '' : 'disabled'}>${q.unit ? `<span class="input-group-text">${esc(q.unit)}</span>` : ''}${open ? '<button class="btn btn-success" data-send="number">Send</button>' : ''}</div>`;
  } else {
    h += `<textarea class="form-control" id="textin" rows="3" maxlength="280" placeholder="your answer, in a sentence or two" ${open ? '' : 'disabled'}>${esc(note || (mine ?? ''))}</textarea>${open ? '<button class="btn btn-success w-100 mt-2" data-send="text">Send</button>' : ''}`; }
  const sent = mine !== null && mine !== undefined;
  if (open) h += `<div class="small mt-2 ${sent ? 'text-success' : 'text-body-secondary'}">${sent ? '<i class="bi bi-check2"></i> Sent: ' + answerText(q, mine) + '. You can change it until the vote closes.' : 'The vote is open.'} <span class="text-body-secondary">${q.answered} answered so far.</span></div>`;
  if (!S.me && open) h += '<div class="small text-danger mt-2">Join first (your name, above) to answer.</div>';
  if (q.phase === 'closed') h += `<div class="small text-body-secondary mt-2"><i class="bi bi-lock"></i> The vote is closed${sent ? '; you said ' + answerText(q, mine) : ''}. Discuss it: the answer comes next.</div>`;
  if (q.phase === 'closed' || revealed) h += '<hr>' + liveResults(q, revealed);
  if (revealed){ if (q.points !== undefined && q.points !== null) h += `<div class="mt-2 fw-semibold pts">${q.points > 0 ? '<i class="bi bi-star-fill text-warning"></i> +' + q.points + ' points' : 'No points this time'}</div>`;
    if (q.explain_html) h += `<div class="mt-2 p-2 rounded bg-body-tertiary">${q.explain_html}</div>`; }
  return h + '</div></div>'; }
function draw(){
  if (['INPUT', 'TEXTAREA'].includes(document.activeElement && document.activeElement.tagName) && S && S.question && S.question.phase === 'open') return;      // never redraw under the student's typing
  const key = JSON.stringify([S, pick]); if (key === drawn) return; drawn = key;
  $('lab').textContent = S.title || 'Waiting for the class to start';
  $('where').textContent = S.part ? S.part + (S.page && S.page !== S.part ? ' · ' + S.page : '') : '';
  $('me').innerHTML = S.me ? `<b>${S.me.score}</b> pts` : '';
  $('join').classList.toggle('d-none', !!S.me);
  const wasRevealed = $('q').dataset.revealed; $('q').innerHTML = question(S.question); typeset($('q'));
  const nowRevealed = S.question && S.question.phase === 'revealed' ? S.question.id : ''; $('q').dataset.revealed = nowRevealed;
  if (nowRevealed && nowRevealed !== wasRevealed) document.querySelector('.pts')?.scrollIntoView({block: 'center', behavior: 'smooth'});      // the points and the explanation, in view
  $('scores').innerHTML = S.scores ? '<h2 class="h5 mt-3"><i class="bi bi-trophy"></i> Scoreboard</h2><table class="board">' + S.scores.map(r => `<tr><td>${r.rank}.</td><td>${esc(r.name)}</td><td class="text-end fw-semibold">${r.score}</td></tr>`).join('') + '</table>' + (S.me ? `<div class="small text-body-secondary mt-1">You: ${S.me.rank} of ${S.me.of}</div>` : '') : '';
  if (!EMBED && shownSlide !== S.slide && pages.list[S.slide]){ shownSlide = S.slide; $('slide').innerHTML = pages.list[S.slide].html; typeset($('slide')); }
  if (!EMBED && S.stem) $('laptop').innerHTML = `On a laptop with the labs, your own guide can follow the class: run <code>dllabs --follow ${esc(location.origin)}</code>.`; }
document.addEventListener('click', async e => { const q = S && S.question; const t = e.target.closest('[data-one],[data-many],[data-send]'); if (!t || !q) return;
  try {
    if (t.dataset.one !== undefined){ const o = q.options[+t.dataset.one]; pick[q.id] = o; draw(); await api('api/vote', {id: q.id, answer: o}); }
    else if (t.dataset.many !== undefined){ const o = q.options[+t.dataset.many], set = new Set(Array.isArray(q.id in pick ? pick[q.id] : q.mine) ? (q.id in pick ? pick[q.id] : q.mine) : []); set.has(o) ? set.delete(o) : set.add(o); pick[q.id] = q.options.filter(x => set.has(x)); draw(); return; }
    else if (t.dataset.send === 'many') await api('api/vote', {id: q.id, answer: pick[q.id] ?? q.mine ?? []});
    else if (t.dataset.send === 'number'){ note = $('numin').value; await api('api/vote', {id: q.id, answer: note}); note = ''; $('numin').blur(); }
    else if (t.dataset.send === 'text'){ note = $('textin').value; await api('api/vote', {id: q.id, answer: note}); note = ''; $('textin').blur(); }
    delete pick[q.id]; drawn = ''; await tick();
  } catch (err) { alert(err.message); } });
document.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.id === 'numin'){ e.preventDefault(); document.querySelector('[data-send="number"]')?.click(); } });
$('join').addEventListener('submit', async e => { e.preventDefault(); try { const r = await api('api/join', {name: $('name').value}); store.set('live-name', r.name); $('joinerr').textContent = ''; drawn = ''; await tick(); } catch (err) { $('joinerr').textContent = err.message; } });
$('name').value = store.get('live-name') || '';
(async function loop(){ await tick(); setTimeout(loop, 1500); })();      // the next request only after the last answer: a slow tunnel does not pile them up
</script></body></html>""".replace("__RESULTS_CSS__", RESULTS_CSS)


# The part of the guide's lab page that runs a session (the instructor's) or follows one (a student's laptop). It is
# inserted into the page's script, so it uses the page's own go, show, post, esc, toast, at, STEM and SLIDES.
PAGE_JS = r"""
(function(){
if (!LIVE) return;
const style = document.createElement('style'); style.textContent = `__RESULTS_CSS__
#livedock{position:fixed;top:0;right:0;bottom:0;width:clamp(300px,27vw,440px);z-index:1040;background:var(--bs-body-bg);border-left:3px solid var(--bs-danger);box-shadow:-4px 0 16px rgba(0,0,0,.1);overflow-y:auto;font-size:1rem}
#livedock.folded{width:3.4rem;overflow:hidden}#livegrip{position:fixed;top:0;bottom:0;width:10px;margin-right:-5px;z-index:1050;cursor:ew-resize}#livegrip:hover,#livegrip.on{background:rgba(220,53,69,.35)}
#livedock .btn{font-size:.95em}#livedock .btn-sm,#livedock .form-select-sm{font-size:.85em}#livedock .small{font-size:.85em!important}
#livestage{position:fixed;left:0;top:0;bottom:0;z-index:1045;background:var(--bs-body-bg);overflow:auto;padding:2rem 3rem 3rem;font-size:1.5rem;line-height:1.45}
#livestage .qbig{font-size:2rem;font-weight:600;line-height:1.3}#livestage .lq-context{font-size:.8em}#livestage .lr-row{grid-template-columns:minmax(12rem,1.3fr) 2fr 3.5rem;gap:1rem;margin:.7rem 0}
#livestage .lr-bar{height:2.2rem}#livestage .lh{height:14rem}#livestage .small{font-size:1.1rem!important}#livestage .stage-answer{font-size:1.7rem;font-weight:600}
#livestage .stage-explain{background:var(--bs-success-bg-subtle);border-left:6px solid var(--bs-success);border-radius:.4rem;padding:1.2rem 1.5rem}#livedock .qbig{font-size:1.2em;font-weight:600;line-height:1.35}.livebtn{white-space:nowrap}#livedock .console{max-height:16rem;font-size:.85em;white-space:pre-wrap;overflow:auto}
#livedock .qchip{text-align:left;white-space:normal;line-height:1.25}#livedock .lr-row{grid-template-columns:minmax(6rem,1.2fr) 1.5fr 2rem}#livefollow{position:fixed;right:1rem;bottom:1rem;width:min(400px,calc(100vw - 2rem));z-index:1040;box-shadow:0 4px 18px rgba(0,0,0,.18)}
#livefollow iframe{width:100%;height:min(480px,60vh);border:0;display:block}#livefollow.folded iframe{display:none}.liveqr svg{width:100%;height:auto;max-width:360px;background:#fff;padding:8px;border-radius:8px}
.live-mark{outline:3px solid var(--bs-warning);outline-offset:2px;border-radius:.3rem;scroll-margin-top:5rem}.live-mark,.live-mark>td,.live-mark>th{background:rgba(255,193,7,.2)!important}`;
document.head.appendChild(style);
// The question being asked, marked on the page: the smallest part of the page (a table row, an item, a paragraph) that holds its words.
let marked = null;
function mark(words, scroll){
  if (marked && marked.isConnected && marked.dataset.liveWords === words) return;
  document.querySelectorAll('.live-mark').forEach(e => e.classList.remove('live-mark'));
  const before = marked; marked = null; if (!words) return;
  const norm = t => ' ' + (t.toLowerCase().match(/[a-z0-9]+/g) || []).join(' ') + ' ';
  let best = null;
  for (const el of (document.querySelector('main') || document.body).querySelectorAll('*')){
    if (el.closest('#livedock, #livefollow') || (best && el.textContent.length >= best.textContent.length)) continue;
    if (norm(el.textContent).includes(' ' + words + ' ')) best = el;
  }
  if (!best) return;
  while (best.parentElement && getComputedStyle(best).display.startsWith('inline')) best = best.parentElement;    // a line, not a word in it
  best = best.closest('tr, li, .gstep, .quiz-q') || best;                                                        // the whole row or item
  best.classList.add('live-mark'); best.dataset.liveWords = words; marked = best;
  if (scroll && (!before || before.dataset.liveWords !== words)) best.scrollIntoView({block: 'start', behavior: 'smooth'});
}
const followUrl = new URLSearchParams(location.search).get('follow');
if (PRESENT) presenter(); else {
  if (followUrl){ try { localStorage.setItem('live-follow', JSON.stringify({url: followUrl, at: Date.now()})); } catch {} history.replaceState(null, '', location.pathname + location.hash); }
  let saved = null; try { saved = JSON.parse(localStorage.getItem('live-follow') || 'null'); } catch {}
  if (saved && Date.now() - saved.at < 5 * 3600e3) follower(saved.url.replace(/\/+$/, ''));
}

function presenter(){
  const dock = document.createElement('div'); dock.id = 'livedock'; document.body.appendChild(dock);
  const grip = document.createElement('div'); grip.id = 'livegrip'; grip.title = 'Drag to make the panel wider or narrower (double-click: back to the usual width)'; document.body.appendChild(grip);
  let width = Number(localStorage.getItem('live-dock-width')) || null;                // the panel's width, dragged by its left edge; its text grows with it
  grip.addEventListener('pointerdown', e => { e.preventDefault(); grip.setPointerCapture(e.pointerId); grip.classList.add('on'); });
  grip.addEventListener('pointermove', e => { if (!grip.classList.contains('on')) return;
    width = Math.round(Math.max(280, Math.min(innerWidth * 0.75, innerWidth - e.clientX))); pad(); });
  grip.addEventListener('pointerup', () => { grip.classList.remove('on'); try { localStorage.setItem('live-dock-width', width); } catch {} });
  grip.addEventListener('dblclick', () => { width = null; try { localStorage.removeItem('live-dock-width'); } catch {} pad(); });
  let L = null, sel = null, notes = false, folded = false, drawnKey = '', sentAt = null, stage = null;
  const _show = show; show = function(){ _show(); if (sentAt !== at){ sentAt = at; sel = null; stage = null; post('/api/live', {action: 'slide', stem: STEM, slide: at}).then(poll, () => { sentAt = null; }); } };
  const act = async body => { const r = await post('/api/live', body); const j = await r.json().catch(() => ({})); if (j.error) toast(j.error); await poll(); };
  async function poll(){ try { L = await (await fetch('/api/live')).json(); if (L.stem !== STEM || L.slide !== at) post('/api/live', {action: 'slide', stem: STEM, slide: at}).catch(() => {}); draw(); } catch {} }
  function current(){ if (!L) return null; const here = L.questions.filter(q => q.slide === at);
    if (sel && L.questions.some(q => q.id === sel)) return L.questions.find(q => q.id === sel);
    const active = L.questions.find(q => q.id === L.question); if (active && (active.slide === at || L.phase !== 'idle')) return active;
    return here.find(q => !q.revealed) || here[0] || null; }
  function draw(){
    const q = current(); mark(q && q.slide === at ? q.words : null, q && (q.id === sel || (q.id === L.question && L.phase !== 'idle')));
    const key = JSON.stringify([L, sel, notes, folded, at, stage]); if (key === drawnKey) return; drawnKey = key;
    const here = L.questions.filter(x => x.slide === at), others = L.questions.filter(x => x.slide !== at);
    const status = x => x.id === L.question ? {open: 'vote open', closed: 'vote closed', revealed: 'revealed', idle: ''}[L.phase] : x.revealed ? 'revealed' : x.answered ? x.answered + ' answers' : '';
    dock.classList.toggle('folded', folded);
    if (folded){ stageDraw(); dock.innerHTML = `<div class="d-flex flex-column align-items-center gap-2 py-2"><button class="btn btn-sm btn-outline-secondary" data-l="fold" title="Open the panel"><i class="bi bi-chevron-left"></i></button><span class="badge text-bg-danger">LIVE</span><span class="fw-semibold small text-center">${L.joined}<br>in</span>${L.phase === 'open' ? '<span class="badge text-bg-success" title="A vote is open">vote</span>' : ''}</div>`; pad(); return; }
    let h = `<div class="px-3 py-2"><div class="d-flex flex-wrap align-items-center gap-2">
      <span class="badge text-bg-danger">LIVE</span><span class="fw-semibold">${L.joined} joined</span><span class="ms-auto"></span>
      <button class="btn btn-sm btn-outline-secondary" data-l="fold" title="Fold the panel"><i class="bi bi-chevron-right"></i></button></div>
      <div class="d-flex flex-wrap align-items-center gap-2 mt-2">
      <button class="btn btn-sm btn-outline-secondary livebtn" data-l="join"><i class="bi bi-qr-code"></i> How to join</button>
      <button class="btn btn-sm ${L.locked ? 'btn-secondary' : 'btn-outline-secondary'} livebtn" data-l="lock" title="Stop new names from joining (those already in stay)"><i class="bi ${L.locked ? 'bi-lock-fill' : 'bi-unlock'}"></i> ${L.locked ? 'Joining closed' : 'Joining open'}</button>
      ${L.tunnel.alive && L.tunnel.reachable === false ? '<span class="badge text-bg-warning text-wrap" title="This computer cannot open the public address, so devices on its network cannot either; phones on mobile data may">Public address does not open from this network</span>' : ''}
      ${L.tunnel.how !== 'none' && !L.tunnel.alive ? '<button class="btn btn-sm btn-warning livebtn" data-l="tunnel"><i class="bi bi-exclamation-triangle"></i> Tunnel down: restart</button>' : ''}
      <button class="btn btn-sm ${L.scores ? 'btn-warning' : 'btn-outline-secondary'} livebtn" data-l="scores"><i class="bi bi-trophy"></i> Scores</button></div>
`;
    const list = `<hr class="my-3"><div class="small text-body-secondary mb-1">${here.length ? 'Questions on this page' : 'No question on this page'}</div><div class="d-grid gap-1">` +
      here.map(x => `<button class="btn btn-sm ${q && q.id === x.id ? 'btn-primary' : 'btn-outline-primary'} qchip" data-sel="${x.id}" title="${esc(x.short)}">${esc(x.short)}${status(x) ? ' · <i>' + status(x) + '</i>' : ''}</button>`).join('') +
      (others.length ? `<select class="form-select form-select-sm" data-other><option value="">${here.length ? 'Other questions' : 'No question on this page; all questions'}…</option>${others.map(x => `<option value="${x.id}">p.${x.slide + 1} · ${esc(x.short)}${x.revealed ? ' ✓' : ''}</option>`).join('')}</select>` : '') + '</div>';
    if (L.problems.length) h += `<div class="alert alert-warning py-1 px-2 my-2 small">${L.problems.map(esc).join('<br>')}</div>`;
    if (!folded && L.scores) h += '<div class="my-2 d-flex flex-wrap gap-2 fs-5">' + L.board.slice(0, 10).map(r => `<span class="px-2 py-1 rounded ${r.rank === 1 ? 'bg-warning-subtle' : 'bg-body-tertiary'}"><span class="text-body-secondary">${r.rank}.</span> ${esc(r.name)} <b>${r.score}</b><button class="btn btn-sm btn-link text-body-secondary p-0 ms-1 align-baseline" data-kick="${esc(r.name)}" title="Remove this name and its answers"><i class="bi bi-x"></i></button></span>`).join('') + '</div><div>' + (L.board.length > 10 ? `<details class="small"><summary>All ${L.board.length} names</summary>${L.board.slice(10).map(r => `<span class="me-2">${esc(r.name)} <button class="btn btn-sm btn-link p-0" data-kick="${esc(r.name)}" title="Remove"><i class="bi bi-x"></i></button></span>`).join('')}</details>` : '') + '</div>';
    if (!folded && q){ const active = q.id === L.question, phase = active ? L.phase : 'idle', revealed = q.revealed && (!active || phase === 'revealed');
      h += `<div class="mt-3"><div class="qbig">${q.html}</div>`;
      if (q.kind !== 'text' && q.kind !== 'number' && phase !== 'closed' && !revealed) h += '<ol class="mt-2 mb-1" type="a">' + q.options_html.map(o => `<li>${o}</li>`).join('') + '</ol>';
      h += `<div class="d-flex flex-wrap gap-2 mt-2">
        ${phase === 'open' ? `<button class="btn btn-secondary livebtn" data-l="close"><i class="bi bi-lock"></i> Close the vote</button>` : `<button class="btn btn-success livebtn" data-l="open"><i class="bi bi-play-fill"></i> ${q.answered ? 'Open the vote again' : 'Open the vote'}</button>`}
        ${phase !== 'revealed' ? `<button class="btn btn-primary livebtn" data-l="reveal"><i class="bi bi-eye"></i> Reveal</button>` : ''}
        ${active && phase !== 'idle' ? `<button class="btn btn-outline-secondary livebtn" data-l="clear" title="Take the question off the class's screens">Done</button>` : ''}
        ${phase === 'closed' || revealed ? `<button class="btn ${stage === q.id ? 'btn-dark' : 'btn-outline-dark'} livebtn" data-l="big" title="The split, and after the reveal the solution, in large type for the projector"><i class="bi bi-arrows-fullscreen"></i> Big view</button>` : ''}
        ${q.run ? `<button class="btn btn-outline-dark livebtn" data-l="run" title="${esc(q.run)}"><i class="bi bi-terminal"></i> Run</button>` : ''}
        <button class="btn btn-outline-secondary livebtn" data-l="notes"><i class="bi bi-journal-text"></i> ${notes ? 'Hide notes' : 'Notes'}</button>
        ${q.answered ? `<button class="btn btn-link btn-sm text-danger" data-l="forget" title="Delete this question's answers and points">Delete answers</button>` : ''}</div>
        <div class="mt-2 small text-body-secondary">${phase === 'open' ? `<b>${q.answered}</b> of ${L.joined} answered. The answers stay hidden until you close the vote.` : phase === 'closed' ? 'Vote closed: the split, without the answer. Discuss, open the vote again, or reveal.' : ''}</div>`;
      if (notes && (q.notes_html || q.answer !== undefined)) h += `<div class="mt-2 p-2 rounded bg-warning-subtle small"><b>Answer:</b> ${esc(Array.isArray(q.answer) ? (q.answer.length ? q.answer.join(', ') : 'none') : q.answer ?? '(none: a poll)')}${q.tolerance ? ' ± ' + q.tolerance : ''}${q.notes_html ? '<br>' + q.notes_html : ''}</div>`;
      h += '<div class="mt-3">';
      if (q.run && L.job && L.job.question === q.id) h += `<div class="mb-2"><div class="small text-body-secondary mb-1"><code>${esc(L.job.command)}</code> ${L.job.done ? '(finished)' : '<span class="spinner-border spinner-border-sm"></span> <button class="btn btn-link btn-sm p-0" data-l="stop">stop</button>'}</div><pre class="console" id="liveconsole">${esc(L.job.output)}</pre></div>`;
      if (phase === 'closed' || revealed || (!active && q.answered)) h += liveResults(q, revealed);
      if (revealed && q.explain_html) h += `<div class="mt-2 p-2 rounded bg-body-tertiary">${q.explain_html}</div>`;
      h += '</div></div>'; }
    dock.innerHTML = h + list + '</div>'; typeset(dock); const c = $('liveconsole'); if (c) c.scrollTop = c.scrollHeight; pad(); stageDraw(); }
  function answerHtml(q){ const one = a => { const k = (q.options || []).indexOf(a); return k >= 0 ? q.options_html[k] : esc(String(a)); };
    if (Array.isArray(q.answer)) return q.answer.length ? q.answer.map(one).join(' · ') : 'none';
    return typeof q.answer === 'number' ? esc(String(q.answer)) + (q.tolerance ? ' ± ' + q.tolerance : '') + (q.unit ? ' ' + esc(q.unit) : '') : one(q.answer); }
  function stageDraw(){                                                             // the split, and after the reveal the solution, large, beside the panel
    let st = $('livestage'); const q = stage && L.questions.find(x => x.id === stage);
    if (!q){ if (st) st.remove(); return; }
    const active = q.id === L.question, phase = active ? L.phase : 'idle', revealed = q.revealed && (!active || phase === 'revealed');
    if (!st){ st = document.createElement('div'); st.id = 'livestage'; document.body.appendChild(st);
      st.addEventListener('click', e => { if (e.target.closest('[data-stage-close]')){ stage = null; drawnKey = ''; draw(); } }); }
    st.style.right = dock.offsetWidth + 'px';
    st.innerHTML = `<button class="btn btn-outline-secondary float-end ms-3" data-stage-close title="Close (Esc)"><i class="bi bi-x-lg"></i></button>
      <div class="text-body-secondary mb-2" style="font-size:1.1rem">${revealed ? 'Solution' : 'How the class answered'} · ${q.answered} answer${q.answered === 1 ? '' : 's'}</div>
      <div class="qbig mb-4">${q.html}</div>
      ${revealed && q.answer !== undefined && q.answer !== null ? `<div class="stage-answer mb-3"><i class="bi bi-check-circle-fill text-success"></i> ${answerHtml(q)}</div>` : ''}
      ${revealed && q.explain_html ? `<div class="stage-explain mb-4">${q.explain_html}</div>` : ''}
      ${liveResults(q, revealed)}
      ${!revealed ? '<div class="text-body-secondary mt-4">Discuss: what would make each answer right? Then vote again, or reveal.</div>' : ''}`;
    typeset(st); }
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && stage){ stage = null; drawnKey = ''; draw(); } });
  function pad(){
    dock.style.width = folded || !width ? '' : width + 'px'; dock.style.fontSize = folded || !width ? '' : Math.max(1, Math.min(1.8, width / 420)) + 'rem';
    grip.style.display = folded ? 'none' : ''; grip.style.right = dock.offsetWidth + 'px';
    document.body.style.paddingRight = dock.offsetWidth + 'px'; const st = $('livestage'); if (st) st.style.right = dock.offsetWidth + 'px'; }                  // the page narrows beside the panel, never under it
  dock.addEventListener('change', e => { if (e.target.dataset.other !== undefined && e.target.value){ const x = L.questions.find(y => y.id === e.target.value); go(x.slide); sel = x.id; drawnKey = ''; draw(); } });
  dock.addEventListener('click', async e => { const k = e.target.closest('[data-kick]'); if (k){ if (confirm('Remove ' + k.dataset.kick + ' and their answers?')) await act({action: 'kick', name: k.dataset.kick}); return; }
    const t = e.target.closest('[data-l],[data-sel]'); if (!t) return; const q = current();
    if (t.dataset.sel){ sel = t.dataset.sel; drawnKey = ''; return draw(); }
    const a = t.dataset.l;
    if (a === 'fold'){ folded = !folded; drawnKey = ''; return draw(); }
    if (a === 'notes'){ notes = !notes; drawnKey = ''; return draw(); }
    if (a === 'big'){ stage = stage === q.id ? null : q.id; drawnKey = ''; return draw(); }
    if (a === 'join') return joinBox();
    if (a === 'scores') return act({action: 'scores', show: !L.scores});
    if (a === 'lock') return act({action: 'lock', locked: !L.locked});
    if (a === 'tunnel'){ toast('Restarting the tunnel…'); return act({action: 'tunnel'}); }
    if (a === 'stop') return act({action: 'stop'});
    if (a === 'forget' && !confirm('Delete every answer to this question, and its points?')) return;
    if (q && (a === 'close' || a === 'reveal')) stage = q.id;                       // the split and the solution open large by themselves
    if (q && a === 'clear') stage = null;
    if (q) await act({action: a, id: q.id}); });
  function joinBox(){ let m = $('livejoin'); if (!m){ m = document.createElement('div'); m.className = 'modal fade'; m.id = 'livejoin'; m.tabIndex = -1; document.body.appendChild(m); }
    const pub = L.urls.public, lan = L.urls.lan[0];
    m.innerHTML = `<div class="modal-dialog modal-xl modal-dialog-centered"><div class="modal-content"><div class="modal-header"><h4 class="modal-title">Join the class: phone or laptop</h4><button class="btn-close" data-bs-dismiss="modal"></button></div><div class="modal-body"><div class="row g-4 align-items-center">
      <div class="col-md-5 text-center liveqr">${L.qr || L.qr_lan || '<div class="text-body-secondary">(install qrencode for a QR code)</div>'}</div>
      <div class="col-md-7"><div class="display-6 text-break mb-3">${esc((pub || lan || 'no address').replace(/^https?:\/\//, '').replace(/\/$/, ''))}</div>
      ${pub && lan ? `<div class="text-body-secondary mb-3">On this room's network only: ${esc(lan)}</div>` : ''}
      <p class="fs-5">Open it in a browser, write a name, and answer when a vote opens.</p>
      <p class="mb-0">With the labs on your laptop, your own guide can turn the pages with mine: <code class="fs-6">dllabs --follow ${esc((pub || lan || '').replace(/\/$/, ''))}</code></p></div></div></div></div></div>`;
    bootstrap.Modal.getOrCreateInstance(m).show(); }
  poll(); setInterval(() => { if (!document.querySelector('#livedock select:focus')) poll(); }, 1000);
}

function follower(url){
  const box = document.createElement('div'); box.id = 'livefollow'; box.className = 'card';
  box.innerHTML = `<div class="card-header d-flex align-items-center gap-2 py-1 px-2"><span class="badge text-bg-danger">LIVE</span><span class="small flex-grow-1" id="livefstatus">Following the class</span>
    <button class="btn btn-sm btn-primary d-none" id="liveback">Back to the class</button><button class="btn btn-sm btn-outline-secondary" id="livefold" title="Fold"><i class="bi bi-chevron-down"></i></button><button class="btn btn-sm btn-outline-secondary" id="livestop" title="Stop following"><i class="bi bi-x-lg"></i></button></div>
    <iframe src="${url}/?embed=1" title="The class's question"></iframe>`;
  document.body.appendChild(box);
  let detached = false, jumping = false, classAt = null, classStem = null, failed = 0;
  const _go = go; go = function(i){ if (!jumping && classAt !== null && i !== classAt) detached = true; _go(i); status(); };
  function status(){ const away = classStem && classStem !== STEM;
    $('livefstatus').textContent = failed > 2 ? 'Cannot reach the class page' : away ? 'The class is on another lab' : detached ? 'You left the class\'s page' : 'Following the class';
    $('liveback').classList.toggle('d-none', !(detached || away)); }
  async function back(){ if (classStem && classStem !== STEM){ location.href = '/lab/' + classStem + '/#' + classAt; return; } detached = false; jumping = true; go(classAt); jumping = false; status(); }
  async function poll(){ try { const s = await (await fetch(url + '/api/state?client=follow', {cache: 'no-store'})).json(); failed = 0;
      if (s.stem && s.stem !== STEM && s.stem !== classStem && !detached){ const r = await fetch('/lab/' + s.stem + '/'); if (r.ok){ location.href = '/lab/' + s.stem + '/#' + s.slide; return; } }
      classStem = s.stem; if (s.stem === STEM && s.slide !== classAt){ classAt = s.slide; if (!detached && at !== classAt){ jumping = true; go(classAt); jumping = false; } }
      const q = s.question; mark(q && s.stem === STEM && q.slide === at ? q.words : null, !detached && q && q.phase === 'open'); }
    catch { failed++; } status(); }
  $('liveback').onclick = back;
  $('livefold').onclick = () => { box.classList.toggle('folded'); $('livefold').innerHTML = `<i class="bi ${box.classList.contains('folded') ? 'bi-chevron-up' : 'bi-chevron-down'}"></i>`; };
  $('livestop').onclick = () => { try { localStorage.removeItem('live-follow'); } catch {} box.remove(); go = _go; clearInterval(timer); };
  poll(); const timer = setInterval(poll, 1500);
}
})();
""".replace("__RESULTS_CSS__", RESULTS_CSS.replace("`", "")) + RESULTS_JS
