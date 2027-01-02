"""The senate as a page that shows who is who: ``python3 -m model_senate.page``, or ``senate.ipynb`` in Google Colab.

The page has a seat for each model, in the colour of its chamber, and a desk with the rulings that the user can still
veto. It asks Python for the state about once a second. Python answers at once, because whatever takes time runs in a
thread. That matters in Colab, where a call that waits would block the whole notebook.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import sys
import tempfile
import threading
import webbrowser
from dataclasses import asdict
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Sequence

from . import prompts
from .chamber import RECUSED_FROM, Chamber, Desk, Session, Sitting, Task
from .cli import DEFAULTS, compared_text, midterms_text, open_chamber, price, roster_json, shared_options
from .config import LEADER_TITLES, LEADERS, SenateError, load_constitution
from .dryrun import IN_TURN
from .hosts import CLASSES
from .ledger import Ledger, Score, stamp
from .providers import die_with_children, one_line
from .replies import LABEL
from .scout import CREDITS, key
from .whip import CREDIT, Roster, host_of, series

LABS = {"ChatGPT": "OpenAI", "Claude": "Anthropic", "Gemini": "Google"}
HTML = Path(__file__).with_name("page.html")
DEMO_PACE = 0.12  # how much of a simulated second a demo takes
PAST_RULINGS = 12

log = logging.getLogger("model_senate")


# -------------------------------------------------------------------- what the page shows


class Directory:
    """Who the models are. OpenRouter calls them "Z.ai: GLM 5.3 (free)". Other hosts leave out the lab, and of a model
    that nobody offers any more, only the id is known."""

    def __init__(self, roster: Roster | None = None, scores: Mapping[str, Score] | None = None):
        self._cards = roster.cards if roster else {}
        self._scores = scores or {}
        self._labs = {card.org: lab for card in self._cards.values() for lab in [self._split(card.name)[0]] if lab}

    @staticmethod
    def _split(name: str) -> tuple[str, str]:
        lab, _, model = re.sub(r"\s*\(free\)$", "", name).rpartition(": ")
        return lab, model

    @staticmethod
    def _title(name: str) -> str:
        return name.replace("-", " ").title()

    def face(self, model_id: str) -> dict[str, Any]:
        if model_id in LABS:  # a leader, whose answer was before the Court
            return {"id": "", "name": model_id, "lab": LABS[model_id], "host": "", "cost": "", "free": False,
                    "rankings": "", "merit": 0}
        card, host = self._cards.get(model_id), CLASSES[host_of(model_id)].title
        org = card.org if card else model_id.partition("/")[0]
        lab, name = self._split(card.name if card else model_id)
        if "/" in name:  # an id instead of a name
            name = self._title(re.sub(r"[@:]\w+$", "", name.rpartition("/")[2]))
        cost = price({"usd_per_1m_tokens": card.price, "on_credit": card.cost == CREDIT,
                      "overloaded": card.overloaded, "host": host}) if card else ""
        return {"id": model_id, "name": name, "lab": lab or self._labs.get(org) or self._title(org), "host": host,
                "cost": cost, "free": bool(card and not card.price), "rankings": str(card.standing) if card else "",
                "merit": self._scores.get(model_id, Score(model_id)).score}

    def spell_out(self, text: str) -> str:
        """The same text with names instead of ids."""
        def name(match: re.Match) -> str:
            if match[0] not in self._cards:
                return match[0]
            face = self.face(match[0])
            return f"{face['name']} at {face['host']}"

        return re.sub(r"[\w.-]+/[\w.-]+(?:[:@]\w+)?", name, text)

    def votes(self, rows: Sequence[Mapping[str, Any]], winner: str | None) -> list[dict[str, Any]]:
        return [{"name": self.face(row["author"])["name"], "points": row["points"], "votes": row["votes"],
                 "first_choices": row["first_choices"], "won": row["author"] == winner, "same": row["same"]}
                for row in rows]

    def recused(self, rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
        return [{"name": row["who"] if row["who"] in LABS else self.face(row["who"])["name"],
                 "from": RECUSED_FROM[row["stage"]], "why": self.spell_out(row["why"])} for row in rows]

    def told(self, texts: Sequence[str], decision: str, plainer: Mapping[str, str]) -> list[str]:
        """What the user was told about a ruling. The decision has a place of its own on the page."""
        return [self.spell_out(plainer.get(text, text)) for text in texts if text != decision]


def midterms_in_words(held: Mapping[str, Any] | None, who: Directory) -> str:
    """The table of the command line needs more room than the page has."""
    if not held or not held["swaps"]:
        return midterms_text(held)
    why = {"merit": "had the least merit", "succession": "gives way to the better model of its own lab"}

    def name(model_id: str) -> str:
        face = who.face(model_id)
        return f"{face['name']} ({face['lab']})"

    return "\n".join([f"Midterms of {held['quarter']}", *(
        f"{name(swap['seated'])} takes the seat of {name(swap['unseated'])}, which {why[swap['why']]}."
        for swap in held["swaps"]), *held.get("warnings", ())])


def scene(session: Session, who: Directory) -> dict[str, Any]:
    """A session as it stands."""
    tally, court = session.tally, session.court
    # By the model, because nobody asks the same one at another host
    aside = {key(recusal.who): f"{RECUSED_FROM[recusal.stage]}: {who.spell_out(recusal.why)}"
             for recusal in [*session.recusals]}
    authors = {bill.label: who.face(bill.author)["name"] for bill in session.bills()}

    def name(label: str | None) -> str:
        return authors.get(label, "")

    def plain(text: str) -> str:
        """The labels made the bills anonymous for the models. The reader wants the names."""
        return LABEL.sub(lambda match: authors.get(match[0], match[0]), text)

    def seat(desk: Desk) -> dict[str, Any]:
        ballot, label = desk.ballot, desk.bill.label if desk.bill else None
        counted = tally is not None and label in tally.points
        # A seat shows whose answer it holds. Another model may have cast its vote, if that one did not answer again.
        voice, senator = desk.bill.author if desk.bill else desk.voice.model_id, desk.senator.model_id
        state, recused = desk.state, aside.get(key(voice), "")
        if state in ("recused", "silent"):
            state = "recused" if recused else "silent"
        return {
            **who.face(senator), "state": state, "recused": aside.get(key(senator), ""),
            # The senate does not search for the one model that has nothing against a question. So nobody can read an
            # answer before it is known whether there will be a ruling.
            "bill": desk.draft and (desk.draft if session.stage != "bills" else
                                    "You can read it when all have answered."),
            "voice": {**who.face(voice), "recused": recused} if voice != senator else None,
            "voter": who.face(ballot.senator)["name"] if ballot and ballot.senator != voice else "",
            "votes": tally.votes[label] if counted else None,
            "points": tally.points[label] if counted else None,
            "first_choices": tally.first_choices[label] if counted else None,
            "won": label is not None and label == session.enacted,
            "ranking": [name(choice) for choice in ballot.ranking] if ballot else [],
            "problem": who.spell_out(ballot.problem) if ballot else "",
            "challenge": plain(ballot.challenge_reason) if ballot else "",
            "note": plain(ballot.dissent_note) if ballot else ""}

    def justice(member: str) -> dict[str, Any]:
        opinion = next((each for each in court.opinions if each.justice == member), None)
        known = {"id": "", "name": member, "lab": LABS[member]} if member in LABS else who.face(member)
        return {**known, "leader": member in LABS, "vote": name(opinion.vote) if opinion else "",
                "opinion": plain(opinion.opinion) if opinion else "", "recused": aside.get(key(member), ""),
                "left": member in session.left,
                "model": opinion.model if opinion and member in LABS else ""}

    return {
        "stage": session.stage, "now": who.spell_out(session.log[-1][1]) if session.log else "",
        "presiding": session.presiding,
        "framed_by": asdict(session.framed_by) if session.framed_by else None,
        "written_by": asdict(session.written_by) if session.written_by else None,
        "absent": {LEADER_TITLES[leader]: why for leader, why in session.absent.items()},
        "recused": {leader: aside[key(leader)] for leader in LABS if key(leader) in aside},
        "alone": {"leader": session.single, "model": session.alone.model if session.alone else "",
                  "answer": session.alone.answer if session.alone else ""} if session.single else None,
        "seats": [*map(seat, session.desks)],
        "court": {"why": series(court.why), "reviewed": [*map(name, court.reviewed)],
                  "recused": [who.face(model_id)["name"] for model_id in court.recused],
                  "justices": [*map(justice, session.sitting)]} if court else None}


# -------------------------------------------------------------------- setting up


class Setup:
    """What each part needs before it can be used, on the user's own computer."""

    PARTS = {
        "OpenRouter": "Free models from many labs. This key alone is enough to start.",
        "NVIDIA": "More free models, meant for testing. NVIDIA may use what you write and forbids personal data.",
        "Vercel": "More models on a free credit of $5 a month. The senate uses no more than that in 31 days. Use an "
                  "account that has never bought credit, because a rest of that looks like the free one. Vercel wants "
                  "a payment card on file, so leave auto-reload off.",
        "ChatGPT": "OpenAI's leader, on your ChatGPT plan.",
        "Claude": "Anthropic's leader, on your Claude plan or an API key.",
        "Gemini": "Google's leader, on your Google AI plan.",
    }
    KEYS = {host.title: (host.KEY, host.KEYS_AT) for host in CLASSES.values()}
    KEEPING = ("A key that you enter here is used until this program ends. To keep it, add a line such as "
               "export OPENROUTER_API_KEY=... to the file ~/.bashrc, or ~/.zshrc on a Mac. Then start this program "
               "from a new terminal.")
    LOG = "The window in which this program runs says more."
    CONNECTS: frozenset[str] = frozenset()  # the parts that a button can set up
    NOTEBOOK = "https://colab.research.google.com/github/nowl9/mc/blob/main/model_senate/senate.ipynb"

    def __init__(self) -> None:
        self.connecting: set[str] = set()
        self.office: Any = None  # the latest one, which hears when something is connected

    def rows(self, states: Mapping[str, str], connecting: Collection[str]) -> list[dict[str, Any]]:
        rows = []
        for name, what in self.PARTS.items():
            if name in states:
                ready, (variable, link) = states[name].startswith("ready"), self.KEYS.get(name, ("", ""))
                rows.append({"name": name, "what": what, "variable": variable, "link": link, "ready": ready,
                             "state": states[name] if ready else self.advice(name, states[name]),
                             "connect": name in self.CONNECTS, "connecting": name in connecting,
                             "output": self.output(name)})
        return rows

    def advice(self, name: str, state: str) -> str:
        """What the user has to do. Without a key, the field for it says enough."""
        variable, _ = self.KEYS.get(name, ("", ""))
        if variable and not os.environ.get(variable):
            return ""
        if variable and state.startswith(f"{variable} is not set"):  # it was, when the session began
            return "The senate uses this key from the next question on"
        return state

    def refresh(self) -> None:
        """Look for keys that have been added since."""

    def wanted(self) -> list[str]:
        """The parts that can be connected now without the user."""
        return []

    def connect(self, name: str) -> None:
        """Do what the button says. This may take as long as it wants."""

    def output(self, name: str) -> str:
        """What the program behind the button has said so far."""
        return ""


# -------------------------------------------------------------------- Python's side


class Office:
    """Answers the page. Its calls get plain JSON values and return a JSON object, always at once."""

    CALLS = frozenset("state ask stop reply again look_up veto prefer follow_up older midterms demo look use_key "
                      "connect".split())
    LOOKING = "Looking up the models, and what is ready to use"
    WAIT = "Wait for the answer, or press Stop first."

    def __init__(self, live: Callable[[], Chamber], demo: Callable[[], Chamber], setup: Setup | None = None,
                 after: Callable[[Ledger], None] = lambda ledger: None, rules: Callable[[], Any] = lambda: None):
        self._open = {False: live, True: demo}
        self._rules = rules  # reads the constitution
        self.setup = setup or Setup()
        self.setup.office = self
        self._after = after  # called with the ledger when it may have changed, but not with a demo's
        self._lock = threading.RLock()
        self.is_demo = False
        self.in_turn = True  # whether a demo goes another way with every question
        self.chamber: Chamber | None = None
        self._opened_by: Any = None  # the rules with which it was opened
        self._stale = False  # whether it has to be opened again as soon as its session has ended
        self.sitting: Sitting | None = None  # the latest session
        self.task: Task | None = None  # the latest thing that the user has asked for and can stop
        self.notes: dict[str, str] | None = None  # what was looked up for the next question, and for which click
        self.lost: dict[str, str] = {}  # the question and the facts of a session that has ended with its program
        # The question and the facts that were sent last, for a tab that is loaded again, and the session they are for
        self._box: tuple[str, str, Sitting | None] = "", "", None
        self._past = PAST_RULINGS  # how many of them the page lists
        self._earlier: Session | None = None  # the chamber's session before the latest question
        self._overtaken: Session | None = None  # the one after which midterms were held
        self.busy = ""  # what a thread is doing now, besides a session
        self._jobs: list[tuple[str, Callable[[], None], bool]] = []  # that one and those that wait for it
        self.problem = ""
        self.message = ""
        self.caution = ""  # what the user should know all the time
        self.status: dict[str, Any] | None = None
        self.scores: dict[str, Score] = {}  # of every model on record, whether it has a seat or not
        self.roster: Roster | None = None
        self.models: dict[str, str] = {}  # leader -> the model that it will probably answer with
        self.rulings: list[dict[str, Any]] = []  # from the ledger, newest first
        self.compared = ""  # how the senate stands against one strong model, in words

    def call(self, name: Any, *args: Any) -> dict[str, Any]:
        """The only way in. Whatever goes wrong is a text for the user."""
        try:
            if not isinstance(name, str) or name not in self.CALLS:
                raise SenateError(f"The page asked for something unknown: {name!r}")
            return getattr(self, name)(*args) or self.state()
        except SenateError as exc:
            self.problem = str(exc)
        except Exception as exc:
            log.exception("a call of the page failed")
            self.problem = f"Unexpected {type(exc).__name__}. {self.setup.LOG}"
        return self.state()

    def file(self) -> bytes:
        """The ledger, to take it along to another computer."""
        with tempfile.TemporaryDirectory(prefix="senate-") as folder:
            copy = Path(folder, "senate.db")
            self._chamber().ledger.copy_to(copy)
            return copy.read_bytes()

    # ---- the calls

    def state(self, version: str = "") -> dict[str, Any]:
        """Everything that the page shows, or only the version if nothing has changed since that one."""
        chamber = self.chamber  # looked up once, because a thread can replace it at any moment
        now = chamber.now() if chamber else None
        view = self.view(chamber, now)
        latest = hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16]
        seconds = (now - self.task.about["began"]).total_seconds() if view["task"] else 0
        return {"version": latest, "seconds": int(seconds), "now": stamp(now) if now else "",
                **({} if latest == version else {"view": view})}

    def look(self) -> None:
        """Look for new keys and logins, and at who sits in the senate."""
        def refresh() -> None:
            self.setup.refresh()
            for name in self.setup.wanted():
                self._connect(name)

        self._work(self.LOOKING, refresh, reopen=True)

    def ask(self, ticket: str, question: str, context: str = "", today: str = "") -> None:
        """``today`` is the date in the browser. In Colab, Python runs somewhere else."""
        with self._lock:
            if not self._free(ticket):
                return
            if self._stale or self._rules() != self._opened_by:  # the user has changed the constitution
                self._reopen()
            chamber = self._chamber()
            if not question.strip():
                raise SenateError("There is no question yet.")
            if missing := chamber.floor.missing():
                raise SenateError(missing)
            self._earlier, self._past, self.notes, self.lost = chamber.session, PAST_RULINGS, None, {}
            self.sitting = Sitting(lambda: chamber, question, context, is_here=True,
                                   today=date.fromisoformat(today) if today else None,
                                   about=self._about(ticket, "session", chamber))
            self._box = question, context, self.sitting
            self._begin(self.sitting, chamber)

    def stop(self, ticket: str) -> None:
        """What the user has asked for with this click, and nothing that has begun since. This does not wait for the
        lock, because ``ask`` holds it while the senate opens."""
        task = self.task
        if task and task.about["ticket"] == ticket:
            task.stop()

    def reply(self, ticket: str, text: str = "") -> None:
        """To what the Speaker wants to know. An empty reply says: go on without."""
        task = self.task
        if task and task.about["ticket"] == ticket and task.asks:
            question, context, sitting = self._box
            if text and not self.is_demo:  # what the demo wants to know is made up
                self._box = question, "\n\n".join(filter(None, (context, f"{task.asks} {text}"))), sitting
            task.about["began"] = self._chamber().now()  # the senate has only waited so far
            task.reply(str(text))

    def again(self, bill_id: int = 0, cut_off: bool = False) -> dict[str, Any]:
        """A question and its facts, to be asked once more: those of a ruling that the user has rejected, with the
        reason, or of a session that was ``cut_off``. Or else the latest one here, as long as it has no ruling, for a
        tab that was loaded again. This is no part of the view, because the facts can be as long as a book."""
        if cut_off:  # as the page has offered it. Another program can have taken the note away since
            return self.lost
        if bill_id:
            old = self._chamber().ledger.session_of(int(bill_id))
            answer = old["record"].get("gist") or one_line(old["ruling"], 300)
            return {"question": old["question"], "context": prompts.rejected(
                old["context"], answer, old["veto_reason"]) if old["veto_reason"] else old["context"]}
        question, context, sitting = self._box
        ruled = sitting and sitting.outcome and sitting.outcome.ruling
        return {"question": "" if ruled else question, "context": "" if ruled else context}

    def look_up(self, ticket: str, question: str, context: str = "", today: str = "") -> None:
        """A leader searches the web for the facts that this question needs. The page puts the notes among the facts."""
        def work(task: Task) -> None:
            found = {"text": "", "failed": ""}
            try:
                found["text"] = chamber.look_up(str(question), str(context), task.report, today=day, warn=task.warn)
            except SenateError as exc:
                found["failed"] = str(exc)
            self.notes = {"ticket": ticket, **found}

        with self._lock:
            if self._free(ticket):
                chamber, day, self.notes = self._chamber(), date.fromisoformat(today) if today else None, None
                self._box = str(question), str(context), None
                self._begin(Task(work, "Searching the web", self._about(ticket, "look-up", chamber)), chamber)

    def follow_up(self, ticket: str, bill_id: int, question: str, today: str = "") -> None:
        """One leader answers a question about this ruling."""
        with self._lock:
            if self._free(ticket):
                chamber = self._chamber()
                day = date.fromisoformat(today) if today else None
                about = self._about(ticket, "follow-up", chamber, int(bill_id))
                self._begin(Task(lambda task: chamber.follow_up(int(bill_id), str(question), task.report, today=day,
                                                                warn=task.warn), "Reading the record", about), chamber)

    def prefer(self, bill_id: int, preferred: str) -> None:
        """Whether the user finds the senate's answer better or that of the leader who was asked alone."""
        chamber = self._chamber()
        chamber.prefer(int(bill_id), str(preferred))
        threading.Thread(target=self._attempt, args=(lambda: self._save(chamber.ledger),), daemon=True).start()

    def older(self) -> None:
        """List more of the past rulings: one can turn out wrong after months."""
        self._past += 50

    def veto(self, bill_id: int, reason: str, late: bool = False) -> None:
        """At once: while it waited for a look at the model lists, the next question could sign the ruling, or Colab
        could end. ``late`` recalls a ruling that is signed."""
        chamber = self._chamber()
        veto = chamber.veto(int(bill_id), str(reason), late=bool(late))
        threading.Thread(target=self._attempt, args=(lambda: self._save(chamber.ledger),), daemon=True).start()
        who = Directory(self.roster)
        moved = [(who.face(change.senator)["name"], change.after - change.before) for change in veto.changes]
        self._work("Counting the merit", lambda: None)
        told = "It is on record that this turned out wrong." if veto.recalled else "Your veto is recorded."
        merit = ", ".join(f"{name} {'+' if points > 0 else '\u2212'}{abs(points)}" for name, points in moved if points)
        self.message = f"{told} Merit: {merit}" if merit else told

    def midterms(self, again: bool = False) -> None:
        def hold() -> None:
            chamber = self._chamber()
            held = chamber.midterms(again=bool(again))
            self.roster = chamber.roster()
            with self._lock:  # from now on the page shows the new senate, but not in the middle of a session
                self._overtaken = None if self._deliberating() else chamber.session
            self.message = midterms_in_words(asdict(held) if held else None, Directory(self.roster))

        self._work("The midterms: reading the rankings and the model lists", hold)

    def demo(self, on: bool) -> None:
        with self._lock:
            self._free()
            self.is_demo, self.sitting, self._stale = bool(on), None, True  # or a question could reach the other one
            self.notes, self._box = None, ("", "", None)
        self._work(self.LOOKING, lambda: None, reopen=True)

    def use_key(self, name: str, value: str) -> None:
        """Use a key until this program ends. It is not written to any file."""
        if name not in {key for key, _ in self.setup.KEYS.values()}:
            raise SenateError(f"The senate uses no key called {name!r}")
        os.environ[name] = str(value).strip()
        self._work(self.LOOKING, lambda: None, reopen=True)
        if self._deliberating():
            self.message = "The senate uses the new key from the next question on."

    def connect(self, name: str) -> None:
        if name not in self.setup.CONNECTS:
            raise SenateError(f"There is no button for {name!r}")
        self.problem = ""
        self._connect(name)

    # ---- behind them

    @property
    def at_work(self) -> bool:
        """Whether there is something to stop."""
        return self.task is not None and not self.task.done.is_set()

    def _free(self, ticket: str = "") -> bool:
        """Whether this click may begin something: one does so once, and there is only one thing at a time."""
        if self.task and self.task.about["ticket"] == ticket:
            return False
        if self.at_work:
            raise SenateError(f"{'The senate is still in session' if self._deliberating() else 'A leader is at work'}. "
                              + self.WAIT)
        return True

    @staticmethod
    def _about(ticket: str, kind: str, chamber: Chamber, bill_id: int = 0) -> dict[str, Any]:
        return {"ticket": ticket, "kind": kind, "bill_id": bill_id, "began": chamber.now()}

    def _begin(self, task: Task, chamber: Chamber) -> None:
        self.task, self.problem, self.message = task, "", ""
        threading.Thread(target=self._conclude, args=(task, chamber), daemon=True).start()

    def _connect(self, name: str) -> None:
        """The user may need minutes for a login. So it does not keep the rest of the page waiting."""
        with self._lock:
            if name in self.setup.connecting:
                return
            self.setup.connecting.add(name)

        def run() -> None:
            try:
                self.setup.connect(name)
            except SenateError as exc:
                self.setup.office.problem = f"{name} is not connected: {exc}"
            except Exception as exc:
                log.exception("connecting failed")
                self.setup.office.problem = (f"{name} is not connected: unexpected {type(exc).__name__}. "
                                             f"{self.setup.LOG}")
            else:
                self.setup.office._work(self.LOOKING, lambda: None, reopen=True, clicked=False)
            finally:
                self.setup.connecting.discard(name)

        threading.Thread(target=run, daemon=True).start()

    def _new_chamber(self) -> Chamber:
        self._opened_by = self._rules()
        return self._open[self.is_demo]()

    def _chamber(self) -> Chamber:
        with self._lock:
            if self.chamber is None:
                self.chamber = self._new_chamber()
            return self.chamber

    def _reopen(self) -> None:
        """Open the senate again, with today's keys and rules, but not before a session that is under way has ended.
        The page never sees a gap between the two, and goes on showing the latest session."""
        with self._lock:
            self._stale = self._deliberating()
            if self._stale:
                return
            session = self.chamber.session if self.chamber and self.sitting else None
            try:
                chamber = self._new_chamber()
            except BaseException:
                self.chamber = None  # or a demo could go on in the real senate
                raise
            chamber.session = session or chamber.session
            self.chamber = chamber

    def _deliberating(self) -> bool:
        return self.sitting is not None and not self.sitting.done.is_set()

    def _session(self, chamber: Chamber | None) -> Session | None:
        """The session on the page. None as long as the latest question has none yet, and none that was stopped, or some
        senators would seem to be writing for ever."""
        done = self.sitting is None or self.sitting.stopped or self.sitting.error  # and then nobody writes any more
        session = chamber.session if chamber and not done else None
        return None if session is self._earlier else session

    def _work(self, doing: str, work: Callable[[], None], *, reopen: bool = False, clicked: bool = True) -> None:
        """Do something in a thread, after what is being done already, and look how the senate stands afterwards. If
        the user has not ``clicked`` anything, what the page tells them stays there."""
        with self._lock:
            if clicked:
                self.problem = self.message = ""
            self._jobs.append((doing, work, reopen))
            if len(self._jobs) == 1:
                self.busy = doing
                threading.Thread(target=self._do_jobs, daemon=True).start()

    def _do_jobs(self) -> None:
        while self._jobs:
            self.busy, work, reopen = self._jobs[0]
            self._attempt(work)
            if reopen:
                self._attempt(self._reopen)
            if len(self._jobs) == 1:
                self._attempt(self._survey)
            with self._lock:
                del self._jobs[0]
                if not self._jobs:
                    self.busy = ""
                    return

    def _attempt(self, work: Callable[[], None]) -> None:
        try:
            work()
        except SenateError as exc:
            self.problem = str(exc)
        except Exception as exc:
            log.exception("the page's work failed")
            self.problem = f"Unexpected {type(exc).__name__}. {self.setup.LOG}"

    def _survey(self) -> None:
        """This takes seconds, in which the user can go to the demo or back. Then the page shows nothing of this one."""
        chamber, models = self._chamber(), {}
        status, scores = chamber.status(ask=True), chamber.ledger.scores()
        for name in LEADERS:
            if status["leaders"][LEADER_TITLES[name]].startswith("ready"):
                with contextlib.suppress(Exception):  # it is only a name
                    models[LEADER_TITLES[name]] = chamber.leaders[name].model()
        try:
            if chamber is self.chamber:  # shown at once, because the model lists can take a while
                self.status, self.scores, self.models = status, scores, models
                if not chamber.ledger.dry_run and not self._deliberating():
                    self.lost = chamber.ledger.cut_off() or self.lost
            roster = chamber.roster()
            status = {**chamber.status(), "hosts": status["hosts"]}
            if chamber is self.chamber:
                self.roster, self.status = roster, status
        finally:
            self._save(chamber.ledger)

    def _save(self, ledger: Ledger) -> None:
        if not ledger.dry_run:
            self._after(ledger)

    def _conclude(self, task: Task, chamber: Chamber) -> None:
        """Bring the page up to date when a session has ended. The ruling is saved first, because a look at everything
        takes seconds, in which the user can go to the demo, or Colab can end. That can also happen before there is a
        ruling, so the question is saved as soon as it is on record, and once more with what the user has replied."""
        ledger, saved = chamber.ledger, None
        while isinstance(task, Sitting) and not task.done.wait(1):
            facts = chamber.session.context if chamber.session else ""
            if facts != saved:
                saved = facts
                self._attempt(lambda: self._save(ledger))
        task.done.wait()
        if task.stopped:
            self._attempt(task.forget)
        if self.problem.endswith(self.WAIT):  # which somebody has read in another tab
            self.problem = ""
        if task.error:
            self.problem = task.error.replace("The server's log says more.", self.setup.LOG)
        if task.warning:
            self.message = task.warning
        self._attempt(lambda: self._save(ledger))
        if not isinstance(task, Sitting):  # the senate stands as before
            return
        if self._stale:
            self._attempt(self._reopen)
        self._attempt(self._survey)

    # ---- the view

    def view(self, chamber: Chamber | None, now: datetime | None) -> dict[str, Any]:
        # Each is looked up once, because a thread can change it, and ``busy`` before the rest: when it is empty, the
        # rest is final. Only the logins come first, because each one ends by making the page busy.
        connecting = frozenset(self.setup.connecting)
        busy, status, scores, roster, sitting = self.busy, self.status, self.scores, self.roster, self.sitting
        session, deliberating = self._session(chamber), sitting is not None and not sitting.done.is_set()
        task = self.task if self.at_work else None
        who = Directory(roster, scores)
        setup = self.setup.rows({**status["hosts"], **status["leaders"]} if status else {}, connecting)
        leaders = [row for row in setup if row["name"] in LABS]
        plainer = {f"{row['name']} is absent: {status['leaders'][row['name']]}":
                   f"{row['name']} is not set up yet. {row['state'][:1].upper()}{row['state'][1:]}"
                   for row in leaders if not row["ready"]}
        last = status["last_midterms"] if status else None
        return {
            "demo": self.is_demo, "in_turn": self.in_turn, "busy": busy, "problem": self.problem,
            "message": self.message,
            "caution": "" if self.is_demo else self.caution,
            "in_session": deliberating, "stage": task.stage if task else "",
            "task": {**{name: task.about[name] for name in ("ticket", "kind", "bill_id")}, "asks": task.asks}
            if task else None,
            "stopped": bool(self.task and self.task.stopped),
            "quarter": status["quarter"] if status else "", "next_quarter": status["next_quarter"] if status else "",
            "midterms_due": bool(status and status["midterms_due"]),
            "midterms_held": last["held_at"] if last and last["quarter"] == status["quarter"] else "",
            "leaders": [{"name": row["name"], "lab": LABS[row["name"]], "model": self.models.get(row["name"], ""),
                         "state": row["state"], "ready": row["ready"], "speaker": row["name"] == status["speaker"]}
                        for row in leaders],
            "searcher": chamber.searcher(status["leaders"]) if chamber and status else "",
            "setup": setup, "keeping": self.setup.KEEPING, "notebook": self.setup.NOTEBOOK,
            "veto_hours": chamber.config.pocket_sign_hours if chamber else 0,
            "rules": {name: getattr(chamber.config, name) for name in (
                "supermajority", "merit_justices", "midterm_seats", "answer_alone")} if chamber else {},
            "question_signs": bool(chamber and chamber.config.pocket_sign_on_next_query),
            "rulings": self._rulings(chamber, who, now, plainer) if chamber else [],
            "older": len(self.rulings) >= self._past, "compared": self.compared, "notes": self.notes,
            "cut_off": "" if self.is_demo else one_line(self.lost.get("question", ""), 200),
            "latest": self._latest(sitting, who, plainer), "senate": self._senate(roster, who),
            "session": scene(session, who) if session else None,
            "overtaken": session is not None and session is self._overtaken}

    def _rulings(self, chamber: Chamber, who: Directory, now: datetime,
                 plainer: Mapping[str, str]) -> list[dict[str, Any]]:
        """What the ledger holds, so that the page also shows what was asked in another app that uses this ledger.
        ``veto_until`` is empty when it is too late for a veto."""
        def ruling(session: dict[str, Any], end: datetime | None) -> dict[str, Any]:
            until = stamp(end) if end and end > now else ""
            votes = who.votes(session.pop("floor_vote"), session["author"])
            wants_more = session["status"] in ("vetoed", "recalled") or session["author"] in LABS
            other = chamber.next_best(session["bill_id"]) if wants_more else None
            return {**session, "votes": votes, "veto_until": until,
                    "next_best": {**who.face(other[0]), "answer": other[1]} if other else None,
                    "author": who.face(session["author"]) if session["author"] else None,
                    "recusals": who.recused(session["recusals"]),
                    "warnings": who.told(session["warnings"], session["decision"], plainer),
                    "status": "signed" if session["status"] == "pending" and not until else session["status"]}

        with contextlib.suppress(SenateError):  # the ledger is busy, so the page keeps what it has
            closing = {bill["id"]: bill["enacted_at"] + chamber.window for bill in chamber.ledger.pending_bills()}
            self.rulings = [ruling(session, closing.get(session["bill_id"]))
                            for session in chamber.ledger.recent_sessions(self._past, pending=True)]
            self.compared = compared_text(chamber.ledger.compared())
        return self.rulings

    @staticmethod
    def _latest(sitting: Sitting | None, who: Directory, plainer: Mapping[str, str]) -> dict[str, Any] | None:
        """The answer to the latest question, with what the ledger does not keep."""
        if sitting is None or sitting.outcome is None:
            return None
        result = sitting.outcome.summary()
        return {**{name: result[name] for name in ("gist", "ruling", "dissent", "decided_by", "decision", "bill_id",
                                                   "docket", "framed_by", "speaker", "written_by", "asked_alone")},
                "question": sitting.asked[0], "author": who.face(result["author"]) if result["author"] else None,
                "votes": who.votes(result["floor_vote"], result["author"]),
                "midterms": midterms_in_words(result["midterms"], who) if result["midterms"] else "",
                "recusals": who.recused(result["recusals"]),
                "warnings": who.told(result["warnings"], result["decision"], plainer)}

    @staticmethod
    def _senate(roster: Roster | None, who: Directory) -> dict[str, Any] | None:
        if roster is None:
            return None
        listing = roster_json(roster)
        return {"seats": [who.face(seat.model_id) for seat in roster.active],
                "bench": [who.face(seat.model_id) for seat in roster.bench],
                "candidates": listing["candidates"], "warnings": listing["warnings"],
                "rankings": [{"name": name, **ranking, "credit": CREDITS[name]}
                             for name, ranking in listing["rankings"].items()]}


def open_office(options: argparse.Namespace, setup: Setup | None = None,
                after: Callable[[Ledger], None] = lambda ledger: None) -> Office:
    """The office of the senate that these options describe. A demo has a ledger of its own."""
    def opened(dry_run: bool) -> Chamber:
        chosen = argparse.Namespace(**vars(options))
        if dry_run != options.dry_run:
            chosen.dry_run, chosen.scenario, chosen.db = dry_run, None, None
        if dry_run:
            chosen.scenario = chosen.scenario or IN_TURN
        return open_chamber(chosen, pace=DEMO_PACE if dry_run else 0)

    office = Office(lambda: opened(False), lambda: opened(True), setup, after,
                    lambda: load_constitution(options.constitution))
    office.is_demo, office.in_turn = options.dry_run, not options.scenario
    return office


# -------------------------------------------------------------------- the page on the user's own computer


def serve(office: Office, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """A web server that only this computer can reach. Another page in the same browser could try to reach it, too, so
    every call has to carry a password that only our page knows."""
    password = secrets.token_urlsafe(24)
    page = HTML.read_text("utf-8").replace("%PASSWORD%", password)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _reply(self, status: int, body: str | bytes, kind: str) -> None:
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(data))),
                                ("Cache-Control", "no-store"), ("X-Frame-Options", "DENY"),
                                ("Referrer-Policy", "no-referrer")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def _known(self) -> bool:
            """Whether the browser means this server by its name. A foreign name can be made to point here."""
            return self.headers.get("Host") in {f"127.0.0.1:{server.server_port}", f"localhost:{server.server_port}"}

        def do_GET(self) -> None:
            if self._known() and self.path == f"/{password}":
                self._reply(200, page, "text/html")
            elif self._known() and self.path == f"/{password}/senate.db":
                try:
                    self._reply(200, office.file(), "application/octet-stream")
                except SenateError as exc:
                    self._reply(503, str(exc), "text/plain")
            else:
                self._reply(404, '<meta name="color-scheme" content="dark">Open the address that the program has '
                                 "printed.", "text/html")

        def do_POST(self) -> None:
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 20_000_000))
            sent = self.headers.get("X-Senate", "")
            if not self._known() or not secrets.compare_digest(sent.encode(), password.encode()):
                self._reply(403, "{}", "application/json")
                return
            try:
                name, *args = json.loads(body)
            except (TypeError, ValueError):
                name, args = "", []
            self._reply(200, json.dumps(office.call(name, *args)), "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_port}/{password}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m model_senate.page", parents=[shared_options(**DEFAULTS)],
                                     description="Open the senate as a page in your browser.")
    parser.add_argument("--port", type=int, default=0, help="the port on 127.0.0.1 (default: a free one)")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    options = parser.parse_args(argv)
    office = open_office(options)
    office.look()
    try:
        server, address = serve(office, options.port)
    except OSError as exc:
        print(f"error: cannot use port {options.port}: {exc}", file=sys.stderr)
        return 1
    print(f"The senate's page: {address}\nIt works as long as this program runs. Stop it with Ctrl-C.", flush=True)
    if not options.no_browser:  # in a thread, because a browser in the terminal would wait for the server
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    die_with_children()
    sys.exit(main())
