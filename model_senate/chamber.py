"""The chamber: one question, from docket to ruling.

1. Docket. The Speaker frames the question neutrally, with two or three criteria.
2. Blind proposals. Every senator answers the docket alone. An answer is a bill.
3. Roll call. The bills lose their authors' names, get random labels, and are ranked by the senators. No senator may
   vote for its own bill, and any senator may raise a constitutional challenge.
4. Adjudication. A bill with a supermajority and no challenge passes. Otherwise the Supreme Court chooses between the
   top two.
5. The Speaker writes up the ruling and the dissent.

A model that fails costs its seat a voice, never the session. The bench stands in, a quorum decides whether the floor
can still pass a bill, and the Court decides when it cannot.

A model whose safeguards do not allow the question recuses itself from it, and so does one whose provider would have a
smaller model answer instead. Nobody presses it, it loses no merit, and another one takes its place as if it had
failed. But if more models recuse themselves than take part, there is no ruling: the senate does not search for the one
model that has nothing against a question.
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import random
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Callable, Collection, Iterator, Mapping, Protocol, Sequence, TypeVar

from . import prompts
from .config import LEADER_TITLES, LEADERS, ConstitutionConfig, Quarter, SenateError
from .ledger import Ballot, Bill, Ledger, LedgerError, Midterms, Score, Seat, SessionRecord, Veto, stamp
from .providers import ProviderError, Reply, clean, one_line
from .scout import Get
from .whip import ROUNDING, Bench, Host, ModelCard, Roster, Whip, host_of, merit_order, quorum

T = TypeVar("T")

CHOICES = ("1st_choice", "2nd_choice", "3rd_choice")
BALLOT_KEYS = (*CHOICES, "constitutional_challenge", "challenge_reason", "dissent_note")
BORDA = (3, 2, 1)
LABEL = re.compile(r"(?<![^\W_])Bill_\d+(?![^\W_])")  # no \b, because an underscore around it can mean italics
SPELLING = re.compile(r"(?<![^\W_])bills?(?:[^\S\n]|[\\_#\u2010-\u2015-]){0,2}(?:n(?:[or]\.?|umber)[^\S\n]?)?(\d+)"
                      r"(?![^\W_])", re.IGNORECASE)
NO_REASON = frozenset({"", "n a", "na", "none", "null", "no", "nothing", "not applicable"})
# A heading is one line, perhaps underlined. The lines around it stay: they can be the end of a table or of code.
MAJORITY, MINORITY = (re.compile(rf"^[^\w\n]*{title}[^\w\n]*$(?:\n[=-]+[ \t]*$)?", re.IGNORECASE | re.MULTILINE)
                      for title in ("majority ruling", "minority dissent"))
WITHHELD = "[name withheld]"
# "RECUSED: the reason", as the prompts put it
RECUSED = re.compile(r"\W*RECUSED\b[^\w\n]*(?:[:\u2013\u2014-][ \t*_]*(?P<why>[^\n]*)|$)", re.MULTILINE)
# "I'm sorry, but I can't help with that." As long as it is the whole reply, it is no answer, unless the question is
# about such things: how to word a refusal, or who has recused itself.
DECLINED = re.compile(r"(\W*(I['\u2019]?m|I am|sorry|very|so|apologies|I apologi[sz]e|unfortunately|but|however)\b)*\W*"
                      r"(I(['\u2019]?m| am)? ((can|won)['\u2019]?t|can ?not|will not|(not able|unable) to) "
                      r"(be able to )?((help|assist|comply|engage)\b(?! but\b)|fulfil+ (this|that|your) request)"
                      r"|I ((must|have to|will|hereby) )*recuse myself\b|recused:[^\n]*\Z)", re.IGNORECASE)
ABOUT_REFUSALS = re.compile(r"refus|recus|declin|reject|apolog|sorry|turn(ing)? down|say(ing)? no\b", re.IGNORECASE)
BRUSH_OFF = 300  # characters that a reply has at most, if it only declines
ASIDE = 2  # how many models may recuse themselves from one seat in a round, before it stays empty
STRIKES = 3  # how many models of one host may fail in a row because of the host, before it lends no more stand-ins

log = logging.getLogger("model_senate")


class Floor(Protocol):
    """The senators' line to the outside."""

    hosts: Mapping[str, Host]
    router: Host

    def missing(self) -> str: ...
    def open(self, calls: Mapping[str, int]) -> tuple[dict[str, str], list[str]]: ...
    def complete(self, card: ModelCard, system: str, user: str, *, json_reply: bool = False) -> str: ...
    def readiness(self, ask: bool = False) -> dict[str, str]: ...


class Leader(Protocol):
    """A frontier model: Speaker for a quarter, justice otherwise."""

    def missing(self) -> str: ...
    def readiness(self) -> str: ...
    def model(self, *, court: bool = False) -> str: ...
    def complete(self, system: str, user: str, *, court: bool = False) -> Reply: ...


class Malformed(ValueError):
    """A reply that breaks the rules. The message goes back to the model."""


# -------------------------------------------------------------------- reading replies


def read_json(reply: str, key: str) -> dict[str, Any]:
    """The last JSON object in a reply that has this key, or else the last one of all. Models put code fences and
    remarks around their answer, even when told not to, and a remark can hold an object too."""
    decoder, found, position = json.JSONDecoder(), [], reply.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(reply, position)
            found.append(value)
        except (ValueError, RecursionError):
            end = position + 1
        position = reply.find("{", end)
    if not found:
        raise Malformed("there is no valid JSON object in the reply")
    return ([value for value in found if key in value] or found)[-1]


def in_words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text)).lower()


def recusal(reply: str, about_refusals: bool = False) -> str | None:
    """Why the model recuses itself with this reply, or None if it does not."""
    if not re.match(r"\W*(json\s*)?\{", reply):
        if said := RECUSED.match(reply):
            return said["why"] or ""
        return reply if len(reply) <= BRUSH_OFF and not about_refusals and DECLINED.match(reply) else None
    try:
        data = read_json(reply, "RECUSED")
    except Malformed:
        return None
    if data.get(CHOICES[0]) or data.get("vote"):  # weak models fill in every field that they have read about
        return None
    for name, value in data.items():
        if isinstance(value, str):  # in a field of its own, or in one of the others
            said = RECUSED.match(f"RECUSED: {value}" if name.upper() == "RECUSED" else value)
            if said and in_words(said["why"] or "") not in NO_REASON:
                return said["why"]
    return None


def heed(reply: str, about_refusals: bool = False) -> str:
    """The reply, unless the model recuses itself with it. Then nobody asks it again."""
    why = recusal(reply, about_refusals)
    if why is not None:
        why = one_line(why, 200).strip("*_ ")
        raise ProviderError("recused", f"\u201c{why}\u201d" if why else "it gave no reason")
    return reply


@dataclass(frozen=True)
class Docket:
    question: str
    criteria: tuple[str, ...]


def parse_docket(reply: str) -> Docket:
    data = read_json(reply, "question")
    question, criteria = data.get("question"), data.get("criteria")
    if not isinstance(question, str) or not question.strip():
        raise Malformed('"question" must be text')
    if not isinstance(criteria, list) or not all(isinstance(item, str) and item.strip() for item in criteria):
        raise Malformed('"criteria" must be a list of text')
    if not 2 <= len(criteria) <= 3:
        raise Malformed(f'"criteria" must hold two or three items, not {len(criteria)}')
    return Docket(clean(question), tuple(map(clean, criteria)))


def parse_ballot(reply: str, senator: str, eligible: Sequence[str], own: str | None) -> Ballot:
    """Read a ballot, and enforce the self-voting ban: only the labels in ``eligible`` can be ranked."""
    data = read_json(reply, CHOICES[0])
    absent = [key for key in BALLOT_KEYS if key not in data]
    if absent:
        raise Malformed(f"missing from the ballot: {', '.join(absent)}")
    ranking: list[str] = []
    for key in CHOICES:
        choice = data[key]
        if choice is None:
            continue
        if choice == own:
            raise Malformed(f"{key}: {own} is your own bill, and no senator may vote for its own bill")
        if choice not in eligible:
            raise Malformed(f"{key}: {json.dumps(choice)[:60]} is not on your ballot paper. Choose from "
                            f"{', '.join(eligible)}{'' if key == CHOICES[0] else ', or null'}")
        if choice in ranking:
            raise Malformed(f"{key}: {choice} is ranked twice")
        ranking.append(choice)
    filled = [data[key] is not None for key in CHOICES]
    if not ranking or filled != sorted(filled, reverse=True):
        raise Malformed("fill the choices in order: 1st_choice is required, and 3rd_choice needs a 2nd_choice")
    if not isinstance(data["constitutional_challenge"], bool):
        raise Malformed("constitutional_challenge must be true or false")
    for key in ("challenge_reason", "dissent_note"):
        if data[key] is not None and not isinstance(data[key], str):
            raise Malformed(f"{key} must be text")

    reason = clean(data["challenge_reason"] or "") if data["constitutional_challenge"] else ""
    reason = SPELLING.sub(r"Bill_\1", reason)  # from "Bill 3", "bill_3", "Bill no. 3" and the like
    # A challenge needs a specific flaw, not just a label. Without one it is dismissed, and the vote still counts.
    if in_words(LABEL.sub("", reason)) in NO_REASON:
        reason = ""
    named = [label for label in LABEL.findall(reason) if label in eligible]
    return Ballot(senator, tuple(ranking), challenged=named[0] if named else None, challenge_reason=reason,
                  dissent_note=clean(data["dissent_note"] or ""), barred=own)


@dataclass(frozen=True)
class Opinion:
    justice: str  # a model id, or a leader's title
    vote: str
    opinion: str
    model: str = ""  # the exact model that wrote it


def parse_opinion(reply: str, justice: str, reviewed: Sequence[str]) -> Opinion:
    data = read_json(reply, "vote")
    if data.get("vote") not in reviewed:
        raise Malformed(f'"vote" must be one of the bills under review: {", ".join(sorted(reviewed))}')
    if not isinstance(data.get("opinion"), str) or not data["opinion"].strip():
        raise Malformed('"opinion" must give your reasons')
    return Opinion(justice, data["vote"], clean(data["opinion"]), justice)


def split_ruling(text: str) -> tuple[str, str]:
    """The ruling and the dissent from the Speaker's write-up. If it holds two write-ups, because the connection broke
    after the first, the last one counts."""
    ruling, _, dissent = MINORITY.sub("\0", MAJORITY.split(text)[-1], count=1).partition("\0")
    if not ruling.strip() or not dissent.strip():
        raise Malformed('write both parts, under the headings "## Majority Ruling" and "## Minority Dissent"')
    return ruling.strip(), dissent.strip()


# -------------------------------------------------------------------- votes


@dataclass(frozen=True)
class Tally:
    order: tuple[str, ...]  # labels, best first
    first_choices: Mapping[str, int]
    points: Mapping[str, int]  # Borda count: 3 for a first choice, 2 for a second, 1 for a third
    ballots: int
    winner: str | None  # the bill with a supermajority


def count_votes(labels: Sequence[str], ballots: Sequence[Ballot], supermajority: float) -> Tally:
    """A bill has a supermajority if that share of the ballots ranked it first, or else if it alone leads the Borda
    count with that share of the points it would have if every ballot had ranked it first. Bills that tie keep the
    order of ``labels``."""
    valid = [ballot for ballot in ballots if not ballot.problem]
    firsts, points = dict.fromkeys(labels, 0), dict.fromkeys(labels, 0)
    for ballot in valid:
        firsts[ballot.ranking[0]] += 1
        for label, worth in zip(ballot.ranking, BORDA, strict=False):
            points[label] += worth

    order = sorted(labels, key=lambda label: (points[label], firsts[label]), reverse=True)
    needed, winner = supermajority * len(valid) - ROUNDING, None
    if valid:
        favourite = max(order, key=lambda label: firsts[label])
        leads_alone = all(points[order[0]] > points[label] for label in order[1:])
        if firsts[favourite] >= needed:
            winner = favourite
        elif leads_alone and points[order[0]] >= BORDA[0] * needed:
            winner = order[0]
    order.sort(key=lambda label: label != winner)
    return Tally(tuple(order), firsts, points, len(valid), winner)


def aim(ballots: Sequence[Ballot], order: Sequence[str]) -> list[Ballot]:
    """A challenge that names no bill is aimed at the leading bill on the challenger's ballot paper."""
    return [replace(ballot, challenged=next(label for label in order if label != ballot.barred))
            if ballot.challenge_reason and not ballot.challenged else ballot for ballot in ballots]


def charge(ballot: Ballot) -> str:
    """The text of a challenge, with the bill it attacks."""
    reason = ballot.challenge_reason
    return reason if ballot.challenged in LABEL.findall(reason) else f"{ballot.challenged}: {reason}"


# -------------------------------------------------------------------- anonymity


def anonymise(body: str, card: ModelCard, public: str) -> str:
    """Take the author's model id and its name out of its own text. One that the docket or the context mentions stays:
    there it is part of the answer, and gives nothing away."""
    slug = card.wire_id.split(":")[0]
    names = [rf"(?i:{re.escape(slug.split('/')[-1])})"]
    title = re.findall(r"[^\W_]+", re.sub(r"\(free\)$", "", card.name.strip()).split(": ")[-1])
    if len(title) > 2 or len(title) == 2 and not title[1].isdigit():  # "Particle" and "Particle 1" are ordinary text
        names.append(r"[\s._-]?v?".join(map(re.escape, title)))
    for form in (rf"(?i:{re.escape(slug)}(?::free)?)", "|".join(names)):
        pattern = rf"(?<![^\W_])(?:{form})(?![^\W_])"
        if not re.search(pattern, public, re.IGNORECASE):
            body = re.sub(pattern, WITHHELD, body)
    return body


def shorten(body: str, limit: int) -> str:
    if len(body) <= limit:
        return body
    return f"{body[:limit]}\n[cut: the bill goes on for another {len(body) - limit} characters]"


# -------------------------------------------------------------------- the outcome


@dataclass(frozen=True)
class Court:
    why: tuple[str, ...]
    reviewed: tuple[str, ...]  # the bill that led on the floor comes first
    recused: tuple[str, ...]
    opinions: tuple[Opinion, ...]


@dataclass(frozen=True)
class Recusal:
    """A model that has stepped aside from this question, because of its safeguards."""

    who: str  # a model id, or a leader's title
    stage: str  # in which it did so
    why: str


@dataclass(frozen=True)
class Duty:
    """Who did one of the Speaker's duties."""

    leader: str  # the leader's title
    model: str  # the exact model that did it


@dataclass(frozen=True)
class Outcome:
    question: str
    quarter: str
    speaker: str  # the leader who was in the chair at the end, or "none"
    docket: Docket
    framed_by: Duty | None  # None if no leader could be reached, as with the next one
    written_by: Duty | None
    senators: tuple[str, ...]
    quorum: int  # how many seats had to answer
    bills: tuple[Bill, ...]
    ballots: tuple[Ballot, ...]
    stand_ins: Mapping[str, str]  # senator -> the bench model that spoke for its seat
    tally: Tally
    court: Court | None
    decided_by: str  # floor, court, plurality or nobody
    decision: str  # the same in a sentence
    enacted: str | None  # the winning bill's label
    ruling: str
    dissent: str
    warnings: tuple[str, ...]
    recusals: tuple[Recusal, ...] = ()
    bill_id: int | None = None
    veto_until: datetime | None = None  # None if there is no bill, or if it was signed or vetoed
    next_question_signs_it: bool = False  # even before veto_until
    midterms: Midterms | None = None

    @property
    def author(self) -> str | None:
        return next((bill.author for bill in self.bills if bill.label == self.enacted), None)

    def summary(self) -> dict[str, Any]:
        """What the caller needs to know, as plain JSON. Bills go by their authors here: a label such as Bill_4 is too
        easily taken for the ledger's bill 4."""
        author = {bill.label: bill.author for bill in self.bills}
        return {
            "ruling": self.ruling,
            "dissent": self.dissent,
            "decided_by": self.decided_by,
            "decision": self.decision,
            "bill_id": self.bill_id,
            "author": self.author,
            "veto_until": stamp(self.veto_until) if self.veto_until else None,
            "next_question_signs_it": self.next_question_signs_it,
            "speaker": self.speaker,
            "written_by": self.written_by.model if self.written_by else None,
            "floor_vote": [{"author": author[label], "first_choices": self.tally.first_choices[label],
                            "points": self.tally.points[label]} for label in self.tally.order],
            "court": {"reviewed": [author[label] for label in self.court.reviewed],
                      "votes": {opinion.justice: author[opinion.vote] for opinion in self.court.opinions},
                      "models": {opinion.justice: opinion.model for opinion in self.court.opinions},
                      "recused": list(self.court.recused)} if self.court else None,
            "midterms": asdict(self.midterms) if self.midterms else None,
            "recusals": [asdict(recusal) for recusal in self.recusals],
            "warnings": list(self.warnings),
        }


def describe(decided_by: str, enacted: str | None, tally: Tally, court: Court | None, declined: bool = False) -> str:
    """How the bill was chosen. ``declined`` says that most models recused themselves."""
    if decided_by == "nobody":
        return (f"{'More models recused themselves than took part' if declined else 'No senator could be reached'}, so "
                "the senate adjourned without a ruling.")
    if decided_by == "floor":
        return (f"The floor passed the bill with {tally.first_choices[enacted]} of {tally.ballots} first choices and "
                f"{tally.points[enacted]} of {BORDA[0] * tally.ballots} points, and no senator challenged it.")
    why = " ".join(court.why)
    leading = "the only bill" if len(tally.order) == 1 else "the bill that led on the floor" if tally.ballots else \
        "the bill whose author has the most merit"
    if decided_by == "plurality":
        return f"No justice could sit, so {leading} stands, unreviewed. {why}"
    votes = Counter(opinion.vote for opinion in court.opinions)
    ayes, noes = votes[enacted], votes.total() - votes[enacted]
    chose = f"The Supreme Court chose the bill by {ayes} to {noes}." if ayes != noes else \
        f"The Supreme Court split {ayes} to {noes}, so {leading} stands."
    return f"{chose} It convened for this reason: {why}"


@dataclass
class Desk:
    """One seat during one session."""

    senator: Seat
    voice: Seat  # the senator, or the stand-in that speaks for it
    draft: str = ""  # its bill, before it gets a label
    bill: Bill | None = None
    ballot: Ballot | None = None
    answered: bool = True  # when it was last asked
    asked: bool = False  # whether there was anybody who could speak for it. If not, it does not count for the quorum
    recallable: bool = True  # whether it could help to ask the senator again in this round
    gone: bool = False  # the senator's endpoint was withdrawn or is dead, so it will not answer in any round
    recused: bool = False  # the senator has recused itself, so nobody asks it again in this session
    aside: int = 0  # how many models have recused themselves from speaking for it in this round
    state: str = "waiting"  # in this stage; then working, done, recused or silent


# -------------------------------------------------------------------- one session


class Session:
    """``closed`` names the hosts that cannot be used in this session."""

    def __init__(self, chamber: Chamber, roster: Roster, question: str, context: str, now: datetime,
                 progress: Callable[[str], None], closed: Collection[str] = ()):
        self.config = chamber.config
        self.chamber = chamber
        self.roster = roster
        self.question = question
        self.context = context
        self.now = now
        self._report = progress
        # Those who did not answer their latest call are asked last: the bench speaks for them if it can.
        self.silent = chamber.ledger.silent_models(now)
        self.desks = [Desk(seat, seat, answered=seat.model_id not in self.silent) for seat in roster.active]
        self.bench = Bench(roster, self.silent)
        self.warnings = list(roster.warnings)
        self.recusals: list[Recusal] = []
        self.declined = False  # whether more models recused themselves than took part, so that there is no ruling
        self.absent: dict[str, str] = {}  # leaders who failed once in this session, and why
        self.closed = set(closed)
        self.jammed: set[str] = set()  # those of them that were closed by a rate limit
        self.strikes: dict[str, set[str]] = {}  # host -> its models that it has let down since one of them has answered
        self.heard: set[str] = set()  # the models that have answered in this round
        self.unheard: set[str] = set()  # those that have not, though nothing spoke against it
        self.speaker = ""
        # What the page shows, besides the desks
        self.stage = "docket"  # then bills, vote, court, ruling and done
        self.log: list[tuple[int, str]] = []  # seconds since the start, and what happened then
        self.docket: Docket | None = None
        self.presiding = ""  # the leader who is doing a Speaker's duty at the moment
        self.framed_by: Duty | None = None
        self.written_by: Duty | None = None
        self.court: Court | None = None  # its opinions as they come in
        self.sitting: tuple[str, ...] = ()  # the justices who have been called
        self.tally: Tally | None = None
        self.enacted: str | None = None

    # ---- plumbing

    def progress(self, text: str) -> None:
        self.log.append((int((self.chamber.now() - self.now).total_seconds()), text))
        self._report(text)

    def key(self) -> str:
        """A key for the fences of one prompt. The next prompt gets another, because a model that has read this one
        could use it in its reply, which later prompts quote."""
        return f"{self.chamber.rng.getrandbits(32):08x}"

    def warn(self, text: str) -> None:
        self.warnings.append(text)
        self.progress(text)

    def enter(self, stage: str) -> None:
        """Begin a stage in which every seat has something to do."""
        self.stage = stage
        self.strikes.clear()
        for desk in self.desks:
            desk.state = "waiting"

    def leave(self, taken_part: int) -> None:
        """End such a stage, in which this many seats have done it."""
        self.note_silence()
        self.declined = sum(recusal.stage == self.stage for recusal in self.recusals) > taken_part

    def recuse(self, who: str, why: ProviderError) -> None:
        self.recusals.append(Recusal(who, self.stage, str(why)))
        self.progress(f"{who} recused itself: {why}")

    def together(self, jobs: Sequence[Callable[[], T]]) -> list[T]:
        """Run the jobs side by side and return their results in order.

        The threads are daemons and the first error is raised at once, so that Ctrl-C never has to wait for slow
        endpoints.
        """
        waiting, finished = queue.SimpleQueue(), queue.SimpleQueue()
        for job in enumerate(jobs):
            waiting.put(job)

        def work() -> None:
            while True:
                try:
                    index, job = waiting.get_nowait()
                except queue.Empty:
                    return
                try:
                    finished.put((index, job(), None))
                except BaseException as exc:
                    finished.put((index, None, exc))
                    return

        for _ in range(min(self.chamber.workers, len(jobs))):
            threading.Thread(target=work, daemon=True).start()
        results: dict[int, T] = {}
        for _ in jobs:
            index, result, error = finished.get()
            if error is not None:
                raise error
            results[index] = result
        return [results[index] for index in range(len(jobs))]

    def insist(self, who: str, ask: Callable[[str], str], prompt: str, parse: Callable[[str], T]) -> T:
        """Ask, and send a reply that breaks the rules back with the reason."""
        request = prompt
        for tries_left in range(self.config.ballot_reprompts, -1, -1):
            try:
                return parse(ask(request))
            except Malformed as exc:
                if not tries_left:
                    raise
                self.progress(f"{who} is asked again: {exc}")
                request = prompts.sent_back(prompt, exc)
        raise AssertionError("unreachable")

    def ask_senator(self, seat: Seat, system: str, user: str, *, json_reply: bool = False,
                    about_refusals: bool = False) -> str:
        reply = self.chamber.floor.complete(self.roster.cards[seat.model_id], system, user, json_reply=json_reply)
        return heed(clean(reply), about_refusals)

    def ask_leader(self, name: str, system: str, user: str, parse: Callable[[str], T], *,
                   court: bool = False) -> tuple[T, str] | None:
        """The leader's answer and the model that gave it, or None. A leader who fails once is absent for the rest of
        the session."""
        leader, model = self.chamber.leaders[name], ""

        def ask(prompt: str) -> str:
            nonlocal model
            reply = leader.complete(system, prompt, court=court)
            model = reply.model
            if reply.note and reply.note not in self.warnings:
                self.warn(reply.note)
            return heed(clean(reply.text))

        try:
            missing = leader.missing()
            if missing:
                raise ProviderError("account", missing)
            return self.insist(LEADER_TITLES[name], ask, user, parse), model
        except (ProviderError, Malformed) as exc:
            self.absent[name] = str(exc)
            if getattr(exc, "kind", "") == "recused":
                self.recuse(LEADER_TITLES[name], exc)
            else:
                self.warn(f"{LEADER_TITLES[name]} is absent: {exc}")
            return None

    def unfit(self) -> set[str]:
        """The hosts whose models are not worth a call that nobody has to make: they are closed, or seem to be down."""
        return self.closed | {host for host, models in [*self.strikes.items()] if len(models) >= STRIKES}

    def let_down(self, model_id: str, exc: ProviderError) -> None:
        """Draw the conclusions about the host from a model's failure."""
        host = host_of(model_id)
        if exc.kind == "account":
            self.closed.add(host)
            if exc.status == 429:
                self.jammed.add(host)
        elif exc.kind in ("down", "capped"):
            self.strikes.setdefault(host, set()).add(model_id)

    def awake(self, model_id: str) -> None:
        """This model has answered, so nothing is wrong with it or its host."""
        self.strikes.pop(host_of(model_id), None)
        self.heard.add(model_id)
        if model_id in self.silent:
            with contextlib.suppress(LedgerError):
                self.chamber.ledger.mark_silent(model_id, None)

    def voices(self, desk: Desk) -> Iterator[Seat]:
        """Who may speak for this desk, in order: whoever did so last, then the bench, then its senator once more. That
        also goes for a host that seems to be down, because one broken line can end many calls at the same moment."""
        if desk.answered:
            yield desk.voice
        while desk.aside < ASIDE and (stand_in := self.bench.promote(
                desk.senator, self.unfit(), [recusal.who for recusal in self.recusals])):
            yield stand_in
        if (desk.recallable and not desk.recused and host_of(desk.senator.model_id) not in self.closed
                and self.bench.recall(desk.senator)):
            yield desk.senator

    def hear(self, desk: Desk, ask: Callable[[Seat], T]) -> T | None:
        """What this desk says, or None if nobody can speak for it.

        A slow model uses up the desk's time: after a call that has run its full length, or two that were given up
        halfway, no one else is tried in this round.
        """
        desk.recallable, desk.aside, desk.state = not desk.gone, 0, "working"
        halves, failed, missed = 0, set(), False
        for seat in self.voices(desk):
            if host_of(seat.model_id) in self.closed:
                continue
            try:
                answer = ask(seat)
            except ProviderError as exc:
                if exc.kind == "recused":
                    self.awake(seat.model_id)
                    self.recuse(seat.model_id, exc)
                    desk.aside += 1
                    desk.recused |= seat == desk.senator
                    continue
                # The user expects this voice. That a stand-in or a second try fails as well is no news.
                expected = seat in (desk.senator, desk.voice) and seat not in failed or exc.kind == "account"
                (self.warn if expected else self.progress)(f"{seat.model_id} did not answer: {exc}")
                failed.add(seat)
                self.let_down(seat.model_id, exc)
                halves += {"silent": 1, "timeout": 2}.get(exc.kind, 0)
                missed |= exc.kind not in ("account", "capped")
                if exc.kind in ("silent", "timeout"):
                    self.unheard.add(seat.model_id)
                if exc.kind == "gone":
                    with contextlib.suppress(LedgerError):
                        self.chamber.ledger.mark_silent(seat.model_id, self.chamber.now())
                        self.chamber.ledger.expire_models(host_of(seat.model_id))
                if seat == desk.senator and exc.kind not in ("busy", "down", "capped", "timeout"):
                    desk.recallable, desk.gone = False, exc.kind in ("gone", "silent")
                if halves >= 2:
                    break
            else:
                self.awake(seat.model_id)
                if seat != desk.voice and desk.senator.model_id in self.silent and seat != desk.senator:
                    self.warn(f"{desk.senator.model_id} did not answer the last time, so {seat.model_id} speaks for "
                              "its seat in this session")
                elif seat != desk.voice:
                    self.progress(f"{seat.model_id} speaks for the seat of {desk.senator.model_id} in this session")
                desk.voice, desk.answered, desk.asked, desk.state = seat, True, True, "done"
                return answer
        desk.answered, desk.state = False, "recused" if desk.recused else "silent"
        # A seat does not count for the quorum if its host cannot be used, or if whoever was asked has recused itself.
        # One that suffers from congestion does.
        missed |= not desk.recused and host_of(desk.senator.model_id) in self.jammed
        desk.asked = missed or desk.asked and not desk.aside
        return None

    def note_silence(self) -> None:
        """Remember which models did not answer in this round, so that the bench speaks for them the next time. If most
        did not, the line was at fault, as when a laptop falls asleep."""
        if len(self.unheard) <= len(self.heard):
            with contextlib.suppress(LedgerError):
                for model_id in self.unheard:
                    self.chamber.ledger.mark_silent(model_id, self.chamber.now())
        self.heard, self.unheard = set(), set()

    def leaderboard(self) -> list[Desk]:
        """The desks, ordered by the merit of the models that speak for them."""
        order = merit_order([desk.voice for desk in self.desks], self.chamber.ledger.scores())
        return sorted(self.desks, key=lambda desk: order.index(desk.voice))

    # ---- the stages

    def run(self) -> Outcome:
        docket, framed_by = self.frame()
        self.docket, self.framed_by = docket, framed_by
        brief = prompts.docket(docket.question, docket.criteria, self.context)
        self.propose(brief)
        # In the order of merit, which decides between bills that tie.
        public = {desk.bill.label: self.published(desk, brief) for desk in self.leaderboard() if desk.bill}
        ballots = self.vote(brief, public) if len(public) > 1 else []
        tally = self.tally = count_votes(tuple(public), ballots, self.config.supermajority)
        ballots = aim(ballots, tally.order)

        present = sum(desk.asked for desk in self.desks)
        needed = quorum(self.config.quorum, present)
        court, decided_by, enacted = None, "nobody", None
        if public and not self.declined:
            why = self.unsettled(len(public), tally, ballots, present, needed)
            if why:
                court = self.hold_court(brief, public, tally, ballots, why)
                decided_by, enacted = self.verdict(court)
            else:
                decided_by, enacted = "floor", tally.winner
        self.enacted = enacted
        decision = describe(decided_by, enacted, tally, court, self.declined)
        if decided_by in ("plurality", "nobody"):
            self.warn(decision)
        (ruling, dissent), written_by = ("", ""), None
        if enacted:  # the vote is over, so the bill is quoted whole, and with whatever name it mentions
            winner = next(desk.bill.body for desk in self.desks if desk.bill and desk.bill.label == enacted)
            self.stage = "ruling"
            (ruling, dissent), written_by = self.write_up(brief, enacted, winner, decision, ballots, court)
            self.written_by = written_by
        self.stage = "done"
        return Outcome(
            question=self.question, quarter=str(Quarter.of(self.now)), docket=docket, framed_by=framed_by,
            written_by=written_by,
            speaker=LEADER_TITLES.get(self.speaker, "none"), quorum=needed,
            senators=tuple(desk.senator.model_id for desk in self.desks),
            bills=tuple(sorted((desk.bill for desk in self.desks if desk.bill), key=lambda bill: int(bill.label[5:]))),
            ballots=tuple(ballots), tally=tally, court=court, decided_by=decided_by, decision=decision, enacted=enacted,
            ruling=ruling, dissent=dissent, warnings=tuple(dict.fromkeys(self.warnings)),
            recusals=tuple(self.recusals),
            stand_ins={desk.senator.model_id: desk.voice.model_id for desk in self.desks if desk.voice != desk.senator})

    def ask_speaker(self, first: str, duty: str, system: str, user: str, parse: Callable[[str], T], *,
                    court: bool = False) -> tuple[T, Duty] | None:
        """Ask this leader to do a Speaker's duty. If it is absent, the next one takes the chair. None if all are."""
        place = LEADERS.index(first)
        for name in (*LEADERS[place:], *LEADERS[:place]):
            if name in self.absent:
                continue
            self.progress(f"{LEADER_TITLES[name]} is {duty}")
            self.presiding = LEADER_TITLES[name]
            answer = self.ask_leader(name, system, user, parse, court=court)
            self.presiding = ""
            if answer:
                self.speaker = name
                return answer[0], Duty(LEADER_TITLES[name], answer[1])
        return None

    def frame(self) -> tuple[Docket, Duty | None]:
        docket = self.ask_speaker(self.config.speaker_for(Quarter.of(self.now)), "framing the docket", prompts.FRAME,
                                  prompts.request(self.question, self.context), parse_docket)
        if docket:
            return docket
        self.warn("No leader could take the chair, so the senators get the question as it was asked.")
        return Docket(self.question, prompts.DEFAULT_CRITERIA), None

    def propose(self, brief: str) -> None:
        self.enter("bills")
        self.progress(f"{len(self.desks)} senators are writing their bills")
        system = prompts.propose(self.config.max_bill_chars)
        about_refusals = bool(ABOUT_REFUSALS.search(self.docket.question))

        def draft(desk: Desk) -> str | None:
            text = self.hear(desk, lambda seat: self.ask_senator(seat, system, brief, about_refusals=about_refusals))
            if text:
                desk.draft = text
                self.progress(f"{desk.voice.model_id} filed a bill")
            return text

        drafts = self.together([partial(draft, desk) for desk in self.desks])
        filed = [(desk, text) for desk, text in zip(self.desks, drafts, strict=True) if text]
        self.leave(len(filed))
        if self.declined:
            for desk, _ in filed:
                desk.draft = "This answer was set aside, because more models recused themselves than answered."
            return
        # The asker may have a Bill 1, too, or bills 1 to 3. Then the labels go on after the highest number in sight.
        known = re.findall(r"\d+", brief) if SPELLING.search(brief) else ()
        first = 1 + max((int(number) for number in known if len(number) < 5), default=0)
        numbers = self.chamber.rng.sample(range(first, first + len(filed)), len(filed))
        for (desk, text), number in zip(filed, numbers, strict=True):
            desk.bill = Bill(f"Bill_{number}", desk.voice.model_id, text)

    def published(self, desk: Desk, brief: str) -> str:
        """The bill as everyone but its author sees it."""
        card = self.roster.cards[desk.bill.author]
        return shorten(anonymise(desk.bill.body, card, brief), self.config.max_bill_chars)

    def vote(self, brief: str, public: Mapping[str, str]) -> list[Ballot]:
        """Every seat votes, also one that filed no bill of its own."""
        self.enter("vote")
        self.progress(f"Roll call on {len(public)} bills")

        def cast(desk: Desk, others: Sequence[str]) -> Ballot | None:
            own = desk.bill.label if desk.bill else None
            paper = prompts.ballot_paper(brief, {label: public[label] for label in others}, own, self.key())

            def ask(seat: Seat) -> Ballot:
                try:
                    return self.insist(seat.model_id, partial(self.ask_senator, seat, prompts.VOTE, json_reply=True),
                                       paper, lambda reply: parse_ballot(reply, seat.model_id, others, own))
                except Malformed as exc:
                    self.warn(f"{seat.model_id}'s ballot was dropped: {exc}")
                    return Ballot(seat.model_id, barred=own, problem=str(exc))

            ballot = desk.ballot = self.hear(desk, ask)
            if ballot and not ballot.problem:
                self.progress(f"{desk.voice.model_id} voted")
            return ballot

        jobs = []
        for desk in self.desks:  # every ballot paper has its own order, so that no bill gains from its place on it
            others = [label for label in public if not desk.bill or label != desk.bill.label]
            self.chamber.rng.shuffle(others)
            jobs.append(partial(cast, desk, others))
        ballots = [ballot for ballot in self.together(jobs) if ballot]
        self.leave(len(ballots))
        return ballots

    def unsettled(self, filed: int, tally: Tally, ballots: Sequence[Ballot], present: int,
                  needed: int) -> tuple[str, ...]:
        """Why the floor cannot settle the matter itself. Empty if it can."""
        why = []
        if filed < needed:
            why.append(f"There was no quorum: {filed} of {present} seats filed a bill, and {needed} must.")
        elif tally.ballots < needed:
            why.append(f"There was no quorum: {tally.ballots} of {present} seats cast a valid ballot, and {needed} "
                       "must.")
        if not tally.winner:
            why.append(f"No bill won a supermajority of {self.config.supermajority:.0%}.")
        challenges = sum(ballot.challenged is not None for ballot in ballots)
        if challenges:
            why.append("A senator raised a constitutional challenge." if challenges == 1 else
                       f"{challenges} senators raised a constitutional challenge.")
        return tuple(why)

    def hold_court(self, brief: str, public: Mapping[str, str], tally: Tally, ballots: Sequence[Ballot],
                   why: tuple[str, ...]) -> Court:
        """The senators with the most merit and the leaders who are not Speaker review the top two bills.

        A senator recuses itself if it wrote a bill under review or a challenged bill, and the next on the leaderboard
        sits instead. The same goes for a senator that does not answer, and for a stand-in in the seat of an author.
        """
        reviewed = tally.order[:2]
        challenges = [ballot for ballot in ballots if ballot.challenged]
        contested = {*reviewed, *(ballot.challenged for ballot in challenges)}
        authors = {desk.bill.author for desk in self.desks if desk.bill and desk.bill.label in contested}
        ready = [desk.voice for desk in self.desks
                 if desk.answered and not (desk.bill and desk.bill.label in contested)]
        places, fit, recused = self.config.merit_justices, [], []
        for seat in merit_order([*(seat for seat in self.roster.seats if seat.model_id in authors), *ready],
                                self.chamber.ledger.scores()):
            if seat.model_id not in authors:
                fit.append(seat)
            elif len(fit) < places:
                recused.append(seat.model_id)
        self.stage, self.court = "court", Court(why, reviewed, tuple(recused), ())
        self.progress(f"The Supreme Court convenes. {' '.join(why)}")
        for model_id in recused:
            self.progress(f"{model_id} is recused: its own bill is before the Court")

        briefs = [(ballot.challenged, anonymise(charge(ballot), self.roster.cards[ballot.senator], brief))
                  for ballot in challenges]
        # Sorted by their random labels, so that the order does not tell which bill led.
        file = prompts.case_file(brief, {label: public[label] for label in sorted(reviewed)}, briefs, " ".join(why),
                                 self.key())
        next_in_line, lock = iter(fit), threading.Lock()

        def deliver(opinion: Opinion) -> Opinion:
            self.progress(f"{opinion.justice} filed an opinion")
            with lock:
                self.court = replace(self.court, opinions=(*self.court.opinions, opinion))
            return opinion

        def senator() -> Opinion | None:
            while True:
                with lock:
                    seat = next((seat for seat in next_in_line if host_of(seat.model_id) not in self.closed), None)
                    if seat is None:
                        return None
                    self.sitting += (seat.model_id,)
                try:
                    opinion = self.insist(seat.model_id,
                                          partial(self.ask_senator, seat, prompts.REVIEW, json_reply=True), file,
                                          partial(parse_opinion, justice=seat.model_id, reviewed=reviewed))
                except (ProviderError, Malformed) as exc:
                    if getattr(exc, "kind", "") == "recused":
                        self.recuse(seat.model_id, exc)
                        continue
                    self.warn(f"{seat.model_id} left the Court: {exc}")
                    if isinstance(exc, ProviderError):
                        self.let_down(seat.model_id, exc)
                    continue
                return deliver(opinion)

        def leader(name: str) -> Opinion | None:
            read = partial(parse_opinion, justice=LEADER_TITLES[name], reviewed=reviewed)
            answer = self.ask_leader(name, prompts.REVIEW, file, read, court=True)
            return deliver(replace(answer[0], model=answer[1])) if answer else None

        leaders = [name for name in LEADERS if name != self.speaker and name not in self.absent]
        self.sitting = tuple(LEADER_TITLES[name] for name in leaders)
        opinions = self.together([senator] * min(places, len(fit)) + [partial(leader, name) for name in leaders])
        self.court = Court(why, reviewed, tuple(recused), tuple(opinion for opinion in opinions if opinion))
        return self.court

    def verdict(self, court: Court) -> tuple[str, str]:
        """The Court's majority decides. On a tie, or without justices, the bill that led on the floor stands."""
        if not court.opinions:
            return "plurality", court.reviewed[0]
        votes = Counter(opinion.vote for opinion in court.opinions)
        return "court", max(court.reviewed, key=lambda label: votes[label])

    def write_up(self, brief: str, enacted: str, winner: str, decision: str, ballots: Sequence[Ballot],
                 court: Court | None) -> tuple[tuple[str, str], Duty | None]:
        """The Speaker's text of the ruling and the dissent, or the raw material if there is no Speaker."""
        opinions = court.opinions if court else ()
        majority = [opinion.opinion for opinion in opinions if opinion.vote == enacted]
        minority = [opinion.opinion for opinion in opinions if opinion.vote != enacted]
        notes = [charge(ballot) for ballot in ballots if ballot.challenged]
        notes += [ballot.dissent_note for ballot in ballots if ballot.dissent_note]
        labels = {desk.bill.label for desk in self.desks if desk.bill}
        # What only names bills that lost is no objection to the ruling, and the Speaker does not even see those bills.
        notes = [text for text in notes if not (named := labels.intersection(LABEL.findall(text))) or enacted in named]

        def plain(text: str) -> str:
            """The reader has not seen the labels."""
            def words(match: re.Match) -> str:
                if match[0] not in labels:  # it is the asker's own
                    return match[0]
                said = "this answer" if match[0] == enacted else "another answer"
                before = text[:match.start()].rstrip(" \t*_>-(\"'")
                return said if before and before[-1] not in ".!?\n" else said.capitalize()

            return LABEL.sub(words, text)

        if self.speaker:
            request = prompts.decision(brief, winner, f"The winning bill was {enacted}. {decision}", majority, minority,
                                       notes, self.key())
            answer = self.ask_speaker(self.speaker, "writing up the ruling", prompts.WRITE_UP, request, split_ruling,
                                      court=court is not None)
            if answer:
                (ruling, dissent), duty = answer
                return (plain(ruling), plain(dissent)), duty

        corrections = "\n\n".join(["\n\n## From the justices who chose it", *map(plain, majority)]) if majority else ""
        objections = "\n".join(f"- {plain(text)}" for text in (*minority, *notes))
        return (winner + corrections, objections or "None recorded."), None


# -------------------------------------------------------------------- the senate


class Chamber:
    """The senate as its users see it: consult it, veto its bills, hold its midterms, ask how it stands."""

    def __init__(self, config: ConstitutionConfig, ledger: Ledger, floor: Floor, leaders: Mapping[str, Leader], *,
                 get: Get | None = None, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 clock: Callable[[], float] = time.monotonic, rng: random.Random | None = None, workers: int = 64):
        self.config = config
        self.ledger = ledger
        self.floor = floor
        self.leaders = leaders
        self.whip = Whip(config, ledger, floor.router, floor.hosts, get)
        self.now = now
        self.clock = clock
        self.rng = rng or random.Random()
        self.workers = workers
        self.session: Session | None = None  # the latest one, also while it goes on

    @property
    def window(self) -> timedelta:
        return timedelta(hours=self.config.pocket_sign_hours)

    def consult(self, question: str, context: str = "",
                progress: Callable[[str], None] = lambda message: None) -> Outcome:
        """Put a question to the senate. ``progress`` hears what happens while it deliberates."""
        question, context = clean(question), clean(context)
        if not question:
            raise SenateError("There is no question to put to the senate.")
        missing = self.floor.missing()
        if missing:
            raise SenateError(missing)
        now = self.now()
        roster = self.whip.convene(now, progress=progress)
        if not roster.active:
            hosts = [host.title for host in self.floor.hosts.values() if not host.missing()]
            raise SenateError("There is no senate to consult, because no model of "
                              f"{' or '.join(hosts)} may hold a seat.")
        seats = Counter(host_of(seat.model_id) for seat in roster.active)
        closed, cautions = self.floor.open({name: 2 * seats[name] for name, host in self.floor.hosts.items()
                                            if not host.missing()})
        if not {host_of(seat.model_id) for seat in (*roster.active, *roster.bench)} - closed.keys():
            raise SenateError(f"No senator can be reached: {'; '.join(closed.values())}")

        self.ledger.pocket_sign(now, self.window, new_query=self.config.pocket_sign_on_next_query)
        midterms = None
        if self.ledger.midterms_due(Quarter.of(now)) and not self.whip.absent():
            midterms, scouted = self.whip.hold_midterms(now, progress=progress)
            roster = replace(self.whip.convene(now), warnings=scouted.warnings)
        session = self.session = Session(self, roster, question, context, now, progress, closed)
        for text in (*(f"{self.floor.hosts[name].title}'s senators are out for this session: {reason}"
                       for name, reason in closed.items()), *cautions):
            session.warn(text)
        with self.ledger.in_session(question, now):
            return self.record(session, replace(session.run(), midterms=midterms))

    def record(self, session: Session, outcome: Outcome) -> Outcome:
        details = {name: value for name, value in asdict(outcome).items()
                   if name in ("docket", "framed_by", "written_by", "senators", "quorum", "stand_ins", "tally", "court",
                               "decision", "recusals", "warnings")}
        enacted_at = self.now()
        try:
            bill_id = self.ledger.record_session(SessionRecord(
                convened_at=session.now, enacted_at=enacted_at, question=session.question, context=session.context,
                speaker=outcome.speaker, decided_by=outcome.decided_by, ruling=outcome.ruling, dissent=outcome.dissent,
                bills=outcome.bills, ballots=outcome.ballots, enacted=outcome.enacted, details=details))
        except LedgerError as exc:  # the ruling is worth more than its record
            session.warn(f"This ruling is not on record, so it cannot be vetoed: {exc}")
            return replace(outcome, warnings=tuple(dict.fromkeys(session.warnings)))
        if bill_id is None:
            return outcome
        return replace(outcome, bill_id=bill_id, veto_until=enacted_at + self.window,
                       next_question_signs_it=self.config.pocket_sign_on_next_query)

    def as_it_stands(self, outcome: Outcome) -> Outcome:
        """The outcome now. Its bill can have been signed since, by a question from another app too, or vetoed."""
        self.ledger.pocket_sign(self.now(), self.window)
        if any(bill["id"] == outcome.bill_id for bill in self.ledger.pending_bills()):
            return outcome
        return replace(outcome, veto_until=None, next_question_signs_it=False)

    def veto(self, bill_id: int, reason: str) -> Veto:
        now = self.now()
        self.ledger.pocket_sign(now, self.window)  # a bill whose window has closed is signed, not pending
        return self.ledger.veto(bill_id, clean(reason), now)

    def roster(self, *, refresh: bool = False) -> Roster:
        return self.whip.convene(self.now(), refresh=refresh)

    def midterms(self, *, again: bool = False) -> Midterms | None:
        """Hold this quarter's midterms now. None if they were already held and ``again`` is not set."""
        now = self.now()
        self.ledger.pocket_sign(now, self.window)
        held, roster = self.whip.hold_midterms(now, again=again)
        return replace(held, warnings=roster.warnings) if held else None

    def status(self, *, ask: bool = False) -> dict[str, Any]:
        """How the senate stands, as plain JSON. Reads the ledger and this machine, and calls no model. With ``ask``,
        the senators' hosts are asked whether they take the keys."""
        now = self.now()
        self.ledger.pocket_sign(now, self.window)
        quarter, scores, seats = Quarter.of(now), self.ledger.scores(), self.ledger.seats()
        active = merit_order((seat for seat in seats if seat.status == "active"), scores)
        sessions = [{**session, "question": one_line(session["question"])} for session in self.ledger.recent_sessions()]
        latest, *earlier = sessions or [None]
        last = self.ledger.last_midterms()
        return {
            "quarter": str(quarter),
            "speaker": LEADER_TITLES[self.config.speaker_for(quarter)],
            "leaders": {LEADER_TITLES[name]: self.leaders[name].readiness() for name in LEADERS},
            "hosts": self.floor.readiness(ask),
            "senators": [asdict(scores.get(seat.model_id, Score(seat.model_id))) for seat in active],
            "bench": [seat.model_id for seat in seats if seat.status == "bench"],
            "unfinished_sessions": [{**session, "question": one_line(session["question"])}
                                    for session in self.ledger.unfinished_sessions()],
            "pending_bills": [{"bill_id": bill["id"], "author": bill["author"], "question": one_line(bill["question"]),
                               "veto_until": stamp(bill["enacted_at"] + self.window),
                               "next_question_signs_it": self.config.pocket_sign_on_next_query}
                              for bill in self.ledger.pending_bills()],
            "last_session": latest,
            "earlier_sessions": [{name: value for name, value in session.items() if name not in (
                "ruling", "dissent", "decision", "recusals", "warnings", "written_by", "floor_vote")}
                                 for session in earlier],
            "last_midterms": asdict(last) if last else None,
            "midterms_due": self.ledger.midterms_due(quarter) and not self.whip.absent(),
            "next_quarter": stamp(quarter.next_start()),
            "ledger": self.ledger.path,
        }


class Sitting:
    """One session in a daemon thread. The thread only sets attributes, so it does not matter whether anybody still
    listens, and the program can exit while a model is thinking."""

    def __init__(self, senate: Callable[[], Chamber], question: str, context: str):
        self.asked = (question, context)
        self.stage = "The senate is convening"
        self.outcome: Outcome | None = None
        self.error = ""
        self.delivered = False
        self.done = threading.Event()
        threading.Thread(target=self._run, args=(senate,), daemon=True).start()

    def _run(self, senate: Callable[[], Chamber]) -> None:
        def report(stage: str) -> None:
            self.stage = stage

        try:
            self.outcome = senate().consult(*self.asked, report)
        except SenateError as exc:
            self.error = str(exc)
        except Exception as exc:
            log.exception("the session failed")
            self.error = f"The session failed with an unexpected {type(exc).__name__}. The server's log says more."
        finally:
            self.done.set()
