"""The chamber: one question, from docket to ruling.

1. Docket. The Speaker frames the question neutrally, with two or three criteria. It may ask the user for one fact.
2. Blind proposals. Every senator answers the docket alone. An answer is a bill. One leader answers it, too, for
   comparison: no senator hears of that, and it is no bill.
3. Roll call. The bills lose their authors' names, get random labels, and are ranked by the senators. No senator may
   vote for its own bill, and any senator may raise a constitutional challenge.
4. Adjudication. Bills that come to the same conclusion share their votes. One with a supermajority and no challenge
   passes. Otherwise the Supreme Court chooses between the leading bill and the best one that says something else.
5. The Speaker writes up the decision, the ruling and the dissent. If the vote has settled the matter, but the leader
   who was asked alone says something else than the winner, the Supreme Court chooses between those two first.

A model that fails costs its seat a voice, never the session. The bench stands in, a quorum decides whether the floor
can still pass a bill, and the Court decides when it cannot.

A model whose safeguards do not allow the question recuses itself from it, and so does one whose provider would have a
smaller model answer instead. Nobody presses it, it loses no merit, and another one takes its place as if it had
failed. But if more models recuse themselves than take part, there is no ruling: the senate does not search for the one
model that has nothing against a question.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import queue
import random
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from functools import partial
from typing import Any, Callable, Collection, Iterator, Mapping, Protocol, Sequence, TypeVar

from . import prompts
from .config import LEADER_TITLES, LEADERS, ConstitutionConfig, Quarter, SenateError
from .ledger import (
    Ballot, Bill, FollowUp, Ledger, LedgerError, Midterms, Score, Seat, SessionRecord, Veto, stamp)
from .providers import ProviderError, Reply, call_off, clean, one_line
from .replies import (
    ALONE, LABEL, Docket, Malformed, Opinion, about_refusals, compared, declines, heed, parse_ballot, parse_docket,
    parse_opinion, relabel, split_ruling)
from .scout import Get, key
from .threads import in_thread, side_by_side
from .whip import (
    ERRAND, SEATED_HOSTS, Bench, CalledOff, Errand, Host, ModelCard, Roster, Whip, host_of, merit_order, quorum, series)

T = TypeVar("T")

BORDA = (3, 2, 1)
WITHHELD = "[name withheld]"
ASIDE = 2  # how many models may recuse themselves from one seat in a round, before it stays empty
UNUSUAL = 501  # the first label if the asker or an answer speaks of bills, because few of them have such a number
# What nobody sees in a text field, or what turns the text around it. The user could not check such notes
UNSEEN = re.compile("[\u00ad\u061c\u200b\u200e\u200f\u2028-\u202e\u2060-\u206f\ufeff\ufff9-\ufffb"
                    "\U000e0000-\U000e0fff]")
UNTOLD = "midterms untold"  # a note in the ledger: the question that they were held for has got no ruling yet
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

    SEARCHES: bool  # if so, ``complete`` also takes ``search``

    def missing(self) -> str: ...
    def readiness(self) -> str: ...
    def on_plan(self) -> Leader | None: ...
    def model(self, *, court: bool = False) -> str: ...
    def complete(self, system: str, user: str, *, court: bool = False) -> Reply: ...


# -------------------------------------------------------------------- votes


@dataclass(frozen=True)
class Tally:
    order: tuple[str, ...]  # labels, best first
    votes: Mapping[str, int]  # the ballots that count for a bill
    voters: Mapping[str, int]  # those that could, which are all but its author's
    first_choices: Mapping[str, int]
    points: Mapping[str, int]  # Borda count: 3 for a first choice, 2 for a second, 1 for a third
    alike: Mapping[str, tuple[str, ...]]  # the other bills that come to the same conclusion
    ballots: int
    needed: int  # how many votes a bill needs
    winner: str | None  # the bill with a supermajority


def find_alike(labels: Sequence[str], ballots: Sequence[Ballot]) -> dict[str, tuple[str, ...]]:
    """Which bills come to the same conclusion. A ballot names its first choice and those that it calls the same answer.
    Of the ballots that name one of two bills, and had both on their paper, most have to name both."""
    named = [({ballot.ranking[0], *ballot.same}, ballot.barred) for ballot in ballots]

    def agreed(one: str, other: str) -> bool:
        found = [len(bills & {one, other}) for bills, own in named if own not in (one, other)]
        return found.count(2) > found.count(1)

    return {label: tuple(other for other in labels if other != label and agreed(label, other)) for label in labels}


def count_votes(labels: Sequence[str], ballots: Sequence[Ballot], supermajority: float, points_from: int) -> Tally:
    """A ballot counts for its first choice, and for each bill that it calls the same answer if most others agree.
    A bill passes with this share of the ballots, and if several do, the one with the most first choices wins. From
    ``points_from`` ballots on, a bill that alone leads the Borda count also passes with this share of the points that
    a bill can have. The bills are ordered by their votes, then by their points, and then as in ``labels``."""
    valid = [ballot for ballot in ballots if not ballot.problem]
    firsts, points = dict.fromkeys(labels, 0), dict.fromkeys(labels, 0)
    for ballot in valid:
        firsts[ballot.ranking[0]] += 1
        for label, worth in zip(ballot.ranking, BORDA, strict=False):
            points[label] += worth
    alike = find_alike(labels, valid)
    votes = {label: firsts[label] + sum(label in ballot.same and label in alike[ballot.ranking[0]] for ballot in valid)
             for label in labels}
    voters = {label: sum(ballot.barred != label for ballot in valid) for label in labels}

    order = sorted(labels, key=lambda label: (votes[label], points[label]), reverse=True)
    needed = quorum(supermajority, len(valid))
    passed = [label for label in order if valid and votes[label] >= needed]
    if not passed and len(valid) >= points_from:
        most, *rest = sorted(points.values(), reverse=True)
        if most >= quorum(supermajority, BORDA[0] * len(valid)) and most not in rest:
            passed = [label for label in order if points[label] == most]
    winner = max(passed, key=lambda label: firsts[label], default=None)
    order.sort(key=lambda label: label != winner)
    return Tally(tuple(order), votes, voters, firsts, points, alike, len(valid), needed, winner)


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
    why: tuple[str, ...]  # clauses that can follow a "because"
    reviewed: tuple[str, ...]  # the bill that led on the floor comes first
    recused: tuple[str, ...]
    opinions: tuple[Opinion, ...]
    rival: str = ""  # the leader whose answer is under review, too, because it differs from the winner


RECUSED_FROM = {"docket": "framing the question", "bills": "answering", "vote": "the vote", "court": "the Court",
                "ruling": "writing the ruling", "alone": "answering alone"}  # in each stage, and beside them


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
class Alone:
    """What one leader has answered without the senate, and how it compares with what the senate has found by itself."""

    leader: str  # the leader's title
    model: str
    answer: str
    agrees: bool | None = None  # None if nobody has compared the two
    difference: str = ""  # its answer in a few words, if that is another one


class QuestionFirst(SenateError):
    """What the Speaker wants to know before the senate begins, where nobody can be asked in the middle of a call."""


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
    gist: str  # the decision in one sentence. "" if it is a text or code, or if nobody has put it into one
    ruling: str
    dissent: str
    warnings: tuple[str, ...]
    recusals: tuple[Recusal, ...] = ()
    alone: Alone | None = None
    declined: bool = False  # whether most models recused themselves, so that there is no ruling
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
            "gist": self.gist,
            "ruling": self.ruling,
            "dissent": self.dissent,
            "decided_by": self.decided_by,
            "decision": self.decision,
            "bill_id": self.bill_id,
            "author": self.author,
            "veto_until": stamp(self.veto_until) if self.veto_until else None,
            "next_question_signs_it": self.next_question_signs_it,
            "docket": {**asdict(self.docket), "criteria": [*self.docket.criteria]},
            "framed_by": asdict(self.framed_by) if self.framed_by else None,
            "speaker": self.speaker,
            "written_by": self.written_by.model if self.written_by else None,
            "floor_vote": [{"author": author[label], "votes": self.tally.votes[label],
                            "first_choices": self.tally.first_choices[label], "points": self.tally.points[label],
                            "same": label in self.tally.alike.get(self.enacted, ())}  # conclusion as the ruling
                           for label in self.tally.order],
            "court": {"reviewed": [author[label] for label in self.court.reviewed],
                      "votes": {opinion.justice: author[opinion.vote] for opinion in self.court.opinions},
                      "models": {opinion.justice: opinion.model for opinion in self.court.opinions},
                      "recused": list(self.court.recused)} if self.court else None,
            # ``judged`` says whether the Court had to choose between this answer and the senate's
            "asked_alone": {**asdict(self.alone), "judged": bool(self.court and self.court.rival)}
            if self.alone else None,
            "midterms": asdict(self.midterms) if self.midterms else None,
            "recusals": [asdict(recusal) for recusal in self.recusals],
            "warnings": list(self.warnings),
        }


def describe(decided_by: str, enacted: str | None, tally: Tally, court: Court | None, present: int,
             declined: bool = False) -> str:
    """How the answer was chosen, for somebody who does not know the procedure. The first sentence says how many were
    for it, and each one can stand alone. ``present`` is the number of seats that could take part, and ``declined``
    says that most models recused themselves."""
    if decided_by == "nobody":
        return (f"{'More models recused themselves than took part' if declined else 'No senator answered'}, so the "
                "senate adjourned without a ruling.")
    if enacted not in tally.votes or court and court.rival:  # the winner of the vote against the answer of one leader
        chosen = Counter(opinion.vote for opinion in court.opinions)
        ayes, noes = chosen[enacted], chosen.total() - chosen[enacted]
        said = (f"The Supreme Court chose {court.rival}'s answer over the senate's by {ayes} to {noes}."
                if enacted not in tally.votes else f"The Supreme Court kept the senate's answer by {ayes} to {noes}."
                if ayes != noes else f"The Supreme Court split {ayes} to {noes}, so the senate's answer stands.")
        return f"{said} The Court sat because {series(court.why)}."
    votes, many, agreeing = tally.votes[enacted], len(tally.order), 1 + len(tally.alike[enacted])
    # "At least", because the voters overlook some of them, but hardly ever name one too many.
    together = "" if agreeing == 1 else (f" {'All' if agreeing == many else f'At least {agreeing} of the'} {many} "
                                         "answers came to this conclusion on their own.")
    if decided_by == "floor":  # "the other senators", because nobody may vote for their own answer
        voters, silent = tally.voters[enacted], present - tally.ballots
        who = f"{votes} of the {voters}" if votes < voters else "Both" if voters == 2 else f"All {voters}"
        what = "conclusion" if votes > tally.first_choices[enacted] else "answer"
        won = "" if votes >= tally.needed else (f". With the second and third choices, it has {tally.points[enacted]} "
                                                f"of {BORDA[0] * tally.ballots} points, more than any other")
        missing = f" {silent} senator{'s' if silent > 1 else ''} did not vote." if silent > 0 else ""
        most = "" if not tally.needed <= votes < max(tally.votes.values()) else (
            " Of those with enough votes, this one has the most first choices.")
        return f"{who} other senators voted for this {what}{won}, and nobody challenged it.{missing}{together}{most}"
    why = series(court.why)
    first, *others = [(tally.votes[label], tally.points[label]) for label in tally.order]
    leading = "the only answer" if many == 1 else "the answer that won the vote" if tally.winner else \
        "the answer that led the vote" if first not in others else \
        "the answer whose author has the most merit" if not tally.ballots else \
        "of the answers that led the vote, the one whose author has the most merit"
    if decided_by == "plurality":
        return (f"No justice could sit, so {leading} stands, unreviewed. The Court had to decide because {why}."
                f"{together}")
    chosen = Counter(opinion.vote for opinion in court.opinions)
    ayes, noes = chosen[enacted], chosen.total() - chosen[enacted]
    if many == 1:
        said = "The Supreme Court could only review this answer, because there was no other."
    elif ayes == noes:
        said = f"The Supreme Court split {ayes} to {noes}, so {leading} stands."
    else:
        said = f"The Supreme Court chose this answer by {ayes} to {noes}."
    return f"{said} The Court sat because {why}.{together}"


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
    aside: int = 0  # how many models have recused themselves from speaking for it in this round
    state: str = "waiting"  # in this stage; then working, replaced while another model tries, done, recused or silent


# -------------------------------------------------------------------- one session


class Session:
    """``closed`` names the hosts that cannot be used in this session. ``today`` is the date where the asker is, and
    ``ask_user`` puts a question to them and returns the reply. It is empty if there is none."""

    def __init__(self, chamber: Chamber, roster: Roster, question: str, context: str, now: datetime, today: date,
                 progress: Callable[[str], None], closed: Collection[str] = (),
                 ask_user: Callable[[str], str] | None = None):
        self.config = chamber.config
        self.chamber = chamber
        self.roster = roster
        self.question = question
        self.context = context
        self.now = now
        self.today = today
        self._report = progress
        self._ask_user = ask_user
        # Those who did not answer their latest call are asked last: the bench speaks for them if it can.
        self.silent = chamber.ledger.silent_models(now)
        self.about = about_refusals(question)  # whether a good answer can look like a recusal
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
        self.left: set[str] = set()  # those of them who failed and will not decide
        self.tally: Tally | None = None
        self.enacted: str | None = None
        self.single = ""  # the leader who is answering alone, or has done so
        self.alone: Alone | None = None  # when the vote is over
        self.rival: Bill | None = None  # that answer, once the Court has to choose between it and the winner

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
        """End such a stage, in which this many seats have done it. If none has, the line can be the reason. Then most
        have declined only if that would be so even with an answer from every silent seat."""
        self.note_silence()
        recused = sum(recusal.stage == self.stage for recusal in self.recusals)
        self.declined = recused > (taken_part or sum(desk.state == "silent" for desk in self.desks))

    def recuse(self, who: str, why: ProviderError, stage: str = "") -> None:
        stage, told = stage or self.stage, self.unmask(str(why))
        self.recusals.append(Recusal(who, stage, told))
        self.progress(f"{who} recused itself from {RECUSED_FROM[stage]}: {told}")

    def has_recused(self, senator: Seat) -> bool:
        """Whether this model has recused itself, here or at another host. Then nobody asks it again in this session."""
        return key(senator.model_id) in {key(recusal.who) for recusal in [*self.recusals]}

    def unmask(self, text: str) -> str:
        """What a model says about "Bill_2", with the author in the place of the label. The user has not seen the
        labels, and could take one for a bill of the ledger."""
        authors = {bill.label: bill.author for bill in self.bills()}
        return LABEL.sub(lambda match: authors.get(match[0], match[0]), relabel(text, authors))

    def together(self, jobs: Sequence[Callable[[], T]]) -> list[T]:
        """Run the jobs side by side and return their results in order."""
        return side_by_side(jobs, self.chamber.workers)

    @contextlib.contextmanager
    def meanwhile(self, job: Callable[[], T | None]) -> Iterator[Callable[[], T | None]]:
        """Do this beside what comes next, which gets a function that waits for the result. What is not done at the end
        is given up. With one worker, as in a dry run, everything happens one after the other."""
        if self.chamber.workers == 1:
            result = job()
            yield lambda: result
            return
        errand, found = Errand(ERRAND.get()), queue.SimpleQueue()

        def work() -> None:
            ERRAND.set(errand)
            result = None  # also if the job fails in a way that nobody expects, or the session would wait for ever
            try:
                result = job()
            except CalledOff:
                pass
            except Exception:
                log.exception("a job beside the session failed")
            finally:
                found.put(result)

        in_thread(work)
        try:
            yield found.get
        finally:
            call_off(errand)

    def insist(self, who: str, ask: Callable[[str], str], prompt: str, parse: Callable[[str], T]) -> T:
        """Ask, and send a reply that breaks the rules back with the reason. One that keeps them counts, whatever the
        model has written around it. Any other one can be a recusal."""
        request = prompt
        for tries_left in range(self.config.ballot_reprompts, -1, -1):
            reply = ask(request)
            try:
                return parse(reply)
            except Malformed as exc:
                heed(reply)
                if not tries_left:
                    raise
                self.progress(f"{who} is asked again: {self.unmask(str(exc))}")
                request = prompts.sent_back(prompt, f"{exc}. {exc.advice}".rstrip(". "))
        raise AssertionError("unreachable")

    def ask_senator(self, seat: Seat, system: str, user: str, *, json_reply: bool = False) -> str:
        return clean(self.chamber.floor.complete(self.roster.cards[seat.model_id], system, user,
                                                 json_reply=json_reply))

    def ask_leader(self, name: str, system: str, user: str, parse: Callable[[str], T], *, court: bool = False,
                   alone: bool = False) -> tuple[T, str] | None:
        """The leader's answer and the model that gave it, or None. A leader who fails once is absent for the rest of
        the session. Not so if it was to answer ``alone``: no ruling needs that, so it costs the leader no other duty,
        and it never costs money."""
        leader, title, model = self.chamber.leaders[name], LEADER_TITLES[name], ""
        if alone:
            leader = leader.on_plan()

        def ask(prompt: str) -> str:
            nonlocal model
            ERRAND.get().check()
            reply = leader.complete(system, prompt, court=court)
            model = reply.model
            if reply.note and reply.note not in self.warnings:
                self.warn(reply.note)
            return clean(reply.text)

        try:
            missing = leader.missing()
            if missing:
                raise ProviderError("account", missing)
            return self.insist(title, ask, user, parse), model
        except (ProviderError, Malformed) as exc:
            recused = getattr(exc, "kind", "") == "recused"
            if recused or not alone:
                self.absent[name] = str(exc)
            if recused:
                self.recuse(title, exc, "alone" if alone else "")
            elif alone:
                self.warn(f"{title} was to answer alone, too, but gave no answer: {exc}")
            else:
                self.left.add(title)
                self.warn(f"{title} is absent: {exc}")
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
        if (desk.recallable and desk.aside < ASIDE and not self.has_recused(desk.senator)
                and host_of(desk.senator.model_id) not in self.closed and self.bench.recall(desk.senator)):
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
            desk.state = "working" if seat == desk.voice else "replaced"
            try:
                answer = ask(seat)
            except ProviderError as exc:
                if exc.kind == "recused":
                    self.awake(seat.model_id)
                    self.recuse(seat.model_id, exc)
                    desk.aside += 1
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
        recused = self.has_recused(desk.senator)
        desk.answered, desk.state = False, "recused" if recused else "silent"
        # A seat does not count for the quorum if its host cannot be used, or if whoever was asked has recused itself.
        # One that suffers from congestion does.
        missed |= not recused and host_of(desk.senator.model_id) in self.jammed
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
        docket = self.inquire(docket)
        self.docket, self.framed_by = docket, framed_by
        self.about |= about_refusals(docket.question, self.context, docket.text)
        brief = prompts.docket(docket.question, docket.criteria, self.context, self.today,
                               self.question if docket.own_words else "")
        with self.meanwhile(partial(self.ask_alone, brief)) as answered_alone:
            self.propose(brief)
            # In the order of merit, which decides between bills that tie.
            public = {desk.bill.label: self.published(desk, brief) for desk in self.leaderboard() if desk.bill}
            ballots = self.vote(brief, public) if len(public) > 1 else []
            tally = self.tally = count_votes(tuple(public), ballots, self.config.supermajority,
                                             self.config.points_from_ballots)
            ballots = aim(ballots, tally.order)

            present = sum(desk.asked for desk in self.desks)
            needed = quorum(self.config.quorum, present)
            court, decided_by, enacted = None, "nobody", None
            if public and not self.declined:
                why = self.unsettled(len(public), tally, ballots, present, needed)
                if why:  # the Court does not see the single answer, so it does not wait for it either
                    court = self.hold_court(brief, public, tally, ballots, why)
                    decided_by, enacted = self.verdict(court)
                else:
                    decided_by, enacted = "floor", tally.winner
            if not self.declined:  # or the user would wait for an answer that nobody gets to see
                self.alone = answered_alone()
        self.enacted = enacted
        decision = told = describe(decided_by, enacted, tally, court, present, self.declined)
        if decided_by in ("plurality", "nobody"):
            self.warn(told)
        written, written_by = ("", "", ""), None
        if enacted:
            written, written_by = self.write_up(brief, enacted, decision, ballots, court)
            if written is None:  # the leader who was asked alone says something else than the winner of the vote
                self.rival = Bill(self.spare_label(brief), self.alone.leader, self.alone.answer)
                court = self.hold_court(brief, public, tally, ballots,
                                        (f"{self.alone.leader}, asked alone, came to a different conclusion",))
                if court.opinions:  # otherwise, the vote stands
                    decided_by, enacted = self.verdict(court)
                    self.enacted, decision = enacted, describe(decided_by, enacted, tally, court, present)
                else:
                    court = None
                    self.warn(f"No justice could sit, so nobody has decided between the senate's answer and "
                              f"{self.alone.leader}'s.")
                written, written_by = self.write_up(brief, enacted, decision, ballots, court)
            self.written_by = written_by
        gist, ruling, dissent = written
        if self.alone and self.alone.agrees:
            decision += f" {self.alone.leader}, asked alone, came to the same conclusion."
        self.stage = "done"
        return Outcome(
            question=self.question, quarter=str(Quarter.of(self.now)), docket=docket, framed_by=framed_by,
            written_by=written_by,
            speaker=LEADER_TITLES.get(self.speaker, "none"), quorum=needed,
            senators=tuple(desk.senator.model_id for desk in self.desks),
            bills=tuple(sorted(self.bills(), key=lambda bill: int(bill.label[5:]))),
            ballots=tuple(ballots), tally=tally, court=court, decided_by=decided_by, decision=decision, enacted=enacted,
            gist=gist, ruling=ruling, dissent=dissent,
            warnings=tuple(dict.fromkeys(decision if text == told else text for text in self.warnings)),
            recusals=tuple(self.recusals), alone=self.alone, declined=self.declined,
            stand_ins={desk.senator.model_id: desk.voice.model_id for desk in self.desks if desk.voice != desk.senator})

    def bills(self) -> list[Bill]:
        return [bill for bill in (*(desk.bill for desk in self.desks), self.rival) if bill]

    def ask_speaker(self, first: str, duty: str, system: str, user: str, parse: Callable[[str], T], *,
                    court: bool = False, but: str = "") -> tuple[T, Duty] | None:
        """Ask this leader to do a Speaker's duty. If it is absent, the next one takes the chair. None if all are.
        ``but`` is a leader who is not to do it."""
        place = LEADERS.index(first)
        for name in (*LEADERS[place:], *LEADERS[:place]):
            if name in self.absent or LEADER_TITLES[name] == but:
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
        docket = self.ask_speaker(self.config.speaker_for(Quarter.of(self.now)), "wording the question", prompts.FRAME,
                                  prompts.request(self.question, self.context),
                                  partial(parse_docket, about=self.about or declines(self.question)))
        if docket:
            framed, duty = docket
            # Neutral words can hide what another leader has recused itself for, such as whom an answer would harm.
            return replace(framed, own_words=any(recusal.stage == "docket" for recusal in self.recusals)), duty
        self.warn("No leader could take the chair, so the senators get the question as it was asked.")
        return Docket(self.question, prompts.DEFAULT_CRITERIA, text=not self.question.endswith("?")), None

    def inquire(self, docket: Docket) -> Docket:
        """Ask the user for the fact that the Speaker misses. Nothing has been spent on the senators yet."""
        if not docket.ask_first or not self.config.ask_first:
            return replace(docket, ask_first="")
        reply, who = "", LEADER_TITLES[self.speaker]
        if self._ask_user:
            self.progress(f"{who} has a question for you")
            asked_at = self.chamber.now()
            reply = clean(self._ask_user(docket.ask_first))  # which can take until tomorrow
            self.today += self.chamber.now().astimezone().date() - asked_at.astimezone().date()
        if reply:
            context = "\n\n".join(filter(None, (self.context, prompts.asked_back(docket.ask_first, reply))))
            with contextlib.suppress(LedgerError):
                self.chamber.ledger.add_facts(context)
            self.context = context  # only now, because the page copies the ledger to Google Drive when it sees this
        else:
            self.warn(f"{who} would have liked to know: \u201c{docket.ask_first}\u201d "
                      "The senate went on without that.")
        return replace(docket, reply=reply)

    def ask_alone(self, brief: str) -> Alone | None:
        """The answer of one strong model without the senate: that of the first leader after the Speaker who can give it
        on its plan. If one fails, another is only asked as long as the senators still write, so that nobody waits for
        more than one. The senators never hear of it."""
        if not self.config.answer_alone or self.docket.text or not self.speaker:  # nothing to compare, or nobody
            return None
        place = LEADERS.index(self.speaker)
        for name in (*LEADERS[place + 1:], *LEADERS[:place]):
            leader = self.chamber.leaders[name].on_plan()
            if name in self.absent or leader is None or leader.readiness() != "ready":
                continue
            self.single = LEADER_TITLES[name]
            self.progress(f"{self.single} is answering alone")
            answer = self.ask_leader(name, prompts.alone(self.config.max_bill_chars), brief,
                                     partial(heed, free=True, about=self.about), court=True, alone=True)
            if answer:
                self.progress(f"{self.single} has answered alone")
                return Alone(self.single, answer[1], answer[0])
            self.single = ""
            if self.stage not in ("docket", "bills"):
                break
        return None

    def spare_label(self, brief: str) -> str:
        """A label for one more bill, with a number that nobody speaks of."""
        texts = (brief, self.alone.answer, *(bill.body for bill in self.bills()))
        spoken = {int(number) for text in texts for number in re.findall(r"\d+", text) if len(number) < 5}
        last = max(int(bill.label[5:]) for bill in self.bills())
        return f"Bill_{next(number for number in itertools.count(last + 1) if number not in spoken)}"

    def propose(self, brief: str) -> None:
        self.enter("bills")
        self.progress(f"{len(self.desks)} senators are writing their answers")
        system = prompts.propose(self.config.max_bill_chars)

        def draft(desk: Desk) -> str | None:
            text = self.hear(desk, lambda seat: heed(self.ask_senator(seat, system, brief), free=True,
                                                     about=self.about))
            if text:
                desk.draft = text
                self.progress(f"{desk.voice.model_id} has answered")
            return text

        drafts = self.together([partial(draft, desk) for desk in self.desks])
        filed = [(desk, text) for desk, text in zip(self.desks, drafts, strict=True) if text]
        self.leave(len(filed))
        if self.declined:
            for desk, _ in filed:
                desk.draft = "This answer was set aside, because more models recused themselves than answered."
            return
        first, texts = 1, (brief, *(text for _, text in filed))
        if any(re.search(r"(?<![^\W_])bills?(?![^\W\d_])", text, re.IGNORECASE) for text in texts):
            # The asker can have a Bill 1, too, and an answer can tell of Senate Bill 8 or of a bill 3 days late. So no
            # label has a number that is there already, or that others may add to such a text.
            seen = {int(number) for text in texts for number in re.findall(r"\d+", text) if len(number) < 5}
            first = next(number for number in itertools.count(UNUSUAL, len(filed))
                         if seen.isdisjoint(range(number, number + len(filed))))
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
        self.progress(f"The senators vote on {len(public)} answers")

        def cast(desk: Desk, others: Sequence[str]) -> Ballot | None:
            own = desk.bill.label if desk.bill else None
            paper = prompts.ballot_paper(brief, {label: public[label] for label in others}, own, self.key(),
                                         compare=len(others) > 1 and not self.docket.text)

            def ask(seat: Seat) -> Ballot:
                try:
                    return self.insist(seat.model_id, partial(self.ask_senator, seat, prompts.VOTE, json_reply=True),
                                       paper, lambda reply: parse_ballot(reply, seat.model_id, others, own))
                except Malformed as exc:
                    problem = self.unmask(str(exc))
                    self.warn(f"{seat.model_id}'s ballot was dropped: {problem}")
                    return Ballot(seat.model_id, barred=own, problem=problem)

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
            why.append(f"only {filed} of {present} senators answered")
        elif tally.ballots < needed:
            why.append(f"only {tally.ballots} of {present} senators cast a valid vote")
        if tally.ballots and not tally.winner:
            why.append(f"no answer won {self.config.supermajority:.0%} of the vote")
        challenges = sum(ballot.challenged is not None for ballot in ballots)
        if challenges:
            why.append("a senator challenged an answer" if challenges == 1 else
                       f"{challenges} senators challenged an answer")
        return tuple(why)

    def hold_court(self, brief: str, public: Mapping[str, str], tally: Tally, ballots: Sequence[Ballot],
                   why: tuple[str, ...]) -> Court:
        """The senators with the most merit and the leaders who are not Speaker review the leading bill and the best one
        that comes to another conclusion. If there is none, it is the second. If a leader who was asked alone disagrees
        with the winner of the vote, its answer takes the other's place. The justices are not told whose it is.

        A senator recuses itself if it wrote a bill under review or a challenged bill, and the next on the leaderboard
        sits instead. The same goes for a senator that does not answer, and for a stand-in in the seat of an author. A
        leader whose answer is under review does not sit either.
        """
        leading, *others = tally.order
        reviewed = (leading, *sorted(others, key=lambda label: label in tally.alike[leading])[:1])
        reason = series(why)
        if self.rival:
            reviewed = (leading, self.rival.label)
            reason = "two answers come to different conclusions"
            names = "|".join(map(re.escape, (self.alone.model, self.rival.author)))
            body = re.sub(rf"(?<![^\W_])(?:{names})(?![^\W_])", WITHHELD, self.rival.body) if (
                self.rival.author not in brief) else self.rival.body
            public = {**public, self.rival.label: shorten(body, self.config.max_bill_chars)}
        challenges = [ballot for ballot in ballots if ballot.challenged]
        contested = {*reviewed, *(ballot.challenged for ballot in challenges)}
        every = [bill.label for bill in self.bills()]  # a challenge can also name bills that it is not aimed at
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
        recused += [self.rival.author] if self.rival else []
        court = self.court = Court(why, reviewed, tuple(recused), (), self.rival.author if self.rival else "")
        self.stage = "court"
        self.progress(f"The Supreme Court convenes, because {series(why)}")
        for who in recused:
            self.progress(f"{who} is recused: its own answer is before the Court")

        briefs = [(ballot.challenged, anonymise(charge(ballot), self.roster.cards[ballot.senator], brief))
                  for ballot in challenges]
        # The lot decides which bill comes first, so that the order does not tell which one led. Models favour what they
        # read first, so every second justice reads the two in the other order.
        order = [*reviewed]
        self.chamber.rng.shuffle(order)
        files = itertools.cycle([prompts.case_file(brief, {label: public[label] for label in labels}, briefs,
                                                   f"The Court sits because {reason}.", self.key(), tally.alike)
                                 for labels in (order, order[::-1])])
        next_in_line, lock = iter(fit), threading.Lock()

        def deliver(opinion: Opinion) -> Opinion:
            self.progress(f"{opinion.justice} has decided")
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
                    file = next(files)
                try:
                    opinion = self.insist(seat.model_id,
                                          partial(self.ask_senator, seat, prompts.REVIEW, json_reply=True), file,
                                          partial(parse_opinion, justice=seat.model_id, reviewed=reviewed,
                                                  labels=every))
                except (ProviderError, Malformed) as exc:
                    if getattr(exc, "kind", "") == "recused":
                        self.recuse(seat.model_id, exc)
                        continue
                    self.left.add(seat.model_id)
                    self.warn(f"{seat.model_id} left the Court: {exc}")
                    if isinstance(exc, ProviderError):
                        self.let_down(seat.model_id, exc)
                    continue
                return deliver(opinion)

        def leader(name: str) -> Opinion | None:
            read = partial(parse_opinion, justice=LEADER_TITLES[name], reviewed=reviewed, labels=every)
            with lock:
                file = next(files)
            answer = self.ask_leader(name, prompts.REVIEW, file, read, court=True)
            return deliver(replace(answer[0], model=answer[1])) if answer else None

        leaders = [name for name in LEADERS if name != self.speaker and name not in self.absent
                   and LEADER_TITLES[name] not in recused]
        self.sitting = tuple(LEADER_TITLES[name] for name in leaders)
        opinions = self.together([senator] * min(places, len(fit)) + [partial(leader, name) for name in leaders])
        self.court = replace(court, opinions=tuple(opinion for opinion in opinions if opinion))
        return self.court

    def verdict(self, court: Court) -> tuple[str, str]:
        """The Court's majority decides. On a tie, or without justices, the bill that led on the floor stands."""
        if not court.opinions:
            return "plurality", court.reviewed[0]
        votes = Counter(opinion.vote for opinion in court.opinions)
        return "court", max(court.reviewed, key=lambda label: votes[label])

    def write_up(self, brief: str, enacted: str, decision: str, ballots: Sequence[Ballot],
                 court: Court | None) -> tuple[tuple[str, str, str] | None, Duty | None]:
        """The Speaker's text: the decision in one sentence, the ruling and the dissent. Or the raw material if there is
        no Speaker. The first time, the Speaker compares the answer that a leader has given alone. There is no text yet
        if that says something else than the winner of the vote, because the Court has to choose between the two."""
        self.stage = "ruling"
        # The vote is over, so the bill is quoted whole, and with whatever name it mentions
        winner = next(bill.body for bill in self.bills() if bill.label == enacted)
        opinions = court.opinions if court else ()
        majority = [opinion.opinion for opinion in opinions if opinion.vote == enacted]
        minority = [opinion.opinion for opinion in opinions if opinion.vote != enacted]
        others = [ballot for ballot in ballots if ballot.barred != enacted]  # its author has only read the other bills
        challenges = [charge(ballot) for ballot in others if ballot.challenged]
        notes = [*challenges, *(ballot.dissent_note for ballot in others if ballot.dissent_note)]
        labels = {bill.label for bill in self.bills()}
        # What only names bills with another conclusion is no objection to the ruling, and the Speaker does not even see
        # those bills. But most who find an error in this conclusion name another bill that comes to it.
        same = sorted(self.tally.alike.get(enacted, ()))
        notes = [text for text in notes if not (named := labels.intersection(LABEL.findall(text)))
                 or named.intersection((enacted, *same))]
        also = f" {series(same)} {'comes' if len(same) == 1 else 'come'} to the same conclusion." if same else ""
        if self.rival and enacted == self.rival.label:  # no senator has read it, and it can speak of bills of its own
            notes, labels = [], {*court.reviewed}

        def plain(text: str) -> str:
            """The reader has not seen the labels."""
            text = ALONE.sub(lambda title: "" if title[1] in labels else title[0], relabel(text, labels))

            def words(match: re.Match) -> str:
                if match[0] not in labels:  # it is the asker's own
                    return match[0]
                said = ("this answer" if match[0] == enacted else
                        "an answer with the same conclusion" if match[0] in same else "another answer")
                before = text[:match.start()].rstrip(" \t*_>-(\"'")
                return said if before and before[-1] not in ".!?\n" else said.capitalize()

            return LABEL.sub(words, text)

        def read(reply: str, other: str) -> tuple[str, str, str] | None:
            """The parts. A refusal under the right heading must not take the place of the senate's answer."""
            if other:
                agrees, difference = compared(reply)
                self.alone = replace(self.alone, agrees=agrees, difference="" if agrees else plain(difference))
                if agrees is False and not court:
                    return None
            gist, ruling, dissent = split_ruling(reply)
            return gist, heed(ruling, free=True, about=self.about or declines(winner)), dissent

        if self.speaker:
            # Nobody compares its own answer. If only its author is left, it writes the ruling without a comparison.
            single = self.alone if self.alone and self.alone.agrees is None else None
            for other, author in ([(single.answer, single.leader)] if single else []) + [("", "")]:
                request = prompts.decision(brief, winner, f"The winning bill was {enacted}.{also} {decision}", majority,
                                           minority, notes, self.key(), other)
                answer = self.ask_speaker(
                    self.speaker, "writing up the ruling", prompts.write_up(self.docket.text, bool(other), not court),
                    request, partial(read, other=other), court=court is not None, but=author)
                if answer:
                    texts, duty = answer
                    return texts and tuple(map(plain, texts)), duty
            self.speaker = ""
            self.warn("No leader could write up the ruling, so this is the winning answer as it was filed.")

        corrections = "\n\n".join(["\n\n## From the justices who chose it", *map(plain, majority)]) if majority else ""
        # The Speaker leaves out the errors of an equal answer that this one does not have. Here, nobody can tell, so
        # only the challenges to such an answer count: the Court sat because of them.
        notes = [text for text in notes if text in challenges or enacted in (
            named := labels.intersection(LABEL.findall(text))) or not named]
        objections = "\n".join(f"- {plain(text)}" for text in (*minority, *notes))
        return ("", winner + corrections, objections or "None recorded."), None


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

    def consult(self, question: str, context: str = "", progress: Callable[[str], None] = lambda message: None, *,
                today: date | None = None, ask_user: Callable[[str], str] | None = None) -> Outcome:
        """Put a question to the senate. ``progress`` hears what happens while it deliberates. ``today`` is the date
        where the asker is, if that is not this machine. ``ask_user`` puts a question of the Speaker to them, and
        returns the reply, or "". The user can stop it up to the ruling. Then only the midterms stay, if it began a
        quarter, and the next ruling tells of them."""
        question, context = clean(question), clean(context)
        if not question:
            raise SenateError("There is no question to put to the senate.")
        missing = self.floor.missing()
        if missing:
            raise SenateError(missing)
        now = self.now()
        errand = ERRAND.get()
        with self.ledger.in_session(question, now, context) as errand.forget:  # from the start, so that nothing is lost
            errand.check()  # with the program
            return self._sit(question, context, now, progress, today, ask_user)

    def _sit(self, question: str, context: str, now: datetime, progress: Callable[[str], None], today: date | None,
             ask_user: Callable[[str], str] | None) -> Outcome:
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

        ERRAND.get().check()
        self.ledger.pocket_sign(now, self.window)
        if self.ledger.midterms_due(Quarter.of(now)) and not self.whip.absent():
            held, scouted = self.whip.hold_midterms(now, signs=self.config.pocket_sign_on_next_query,
                                                    progress=progress)
            if held:  # and not by another program. The user can still stop this, and go on in another one
                self.ledger.take_note(UNTOLD, "yes")
            roster = replace(self.whip.convene(now), warnings=scouted.warnings)
            ERRAND.get().check()  # that took a while, and the page can show the next session by now
        session = self.session = Session(self, roster, question, context, now, today or now.astimezone().date(),
                                         progress, closed, ask_user)
        for text in (*(f"{self.floor.hosts[name].title}'s senators are out for this session: {reason}"
                       for name, reason in closed.items()), *cautions):
            session.warn(text)
        return self.record(session, session.run())

    def record(self, session: Session, outcome: Outcome) -> Outcome:
        """Put the session on record, and sign what this question signs. From here on, nobody can stop it."""
        ERRAND.get().settle()
        with contextlib.suppress(LedgerError):
            if self.ledger.note(UNTOLD):
                outcome = replace(outcome, midterms=self.ledger.last_midterms())
        details = {name: value for name, value in asdict(outcome).items()
                   if name in ("docket", "framed_by", "written_by", "senators", "quorum", "stand_ins", "tally", "court",
                               "decision", "gist", "recusals", "warnings")}
        alone = asdict(outcome.alone) if outcome.alone else None
        enacted_at = self.now()
        with contextlib.suppress(LedgerError):
            self.ledger.take_note(SEATED_HOSTS, " ".join(sorted({host_of(seat.model_id)
                                                                 for seat in session.roster.seats})))
        try:
            bill_id = self.ledger.record_session(SessionRecord(
                convened_at=session.now, enacted_at=enacted_at, question=session.question, context=session.context,
                speaker=outcome.speaker, decided_by=outcome.decided_by, ruling=outcome.ruling, dissent=outcome.dissent,
                bills=outcome.bills, ballots=outcome.ballots, enacted=outcome.enacted, details=details, alone=alone),
                sign=self.config.pocket_sign_on_next_query)
        except LedgerError as exc:  # the ruling is worth more than its record
            session.warn(f"This ruling is not on record, so it cannot be vetoed: {exc}")
            return replace(outcome, warnings=tuple(dict.fromkeys(session.warnings)))
        if outcome.midterms:  # not before that, because the program can still end
            with contextlib.suppress(LedgerError):
                self.ledger.take_note(UNTOLD, "")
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

    def veto(self, bill_id: int, reason: str, *, late: bool = False) -> Veto:
        """``late`` is for a ruling that has turned out wrong. It can be recalled at any time, with the same effect."""
        now = self.now()
        self.ledger.pocket_sign(now, self.window)  # a bill whose window has closed is signed, not pending
        return self.ledger.veto(bill_id, clean(reason), now, late=late)

    def rejected(self, veto: Veto) -> dict[str, Any]:
        """The veto as plain JSON, with the next best answer: nobody is left without one."""
        author, answer = self.next_best(veto.bill_id) or (None, None)
        return {**asdict(veto), "next_best": {"author": author, "answer": answer} if author else None}

    def prefer(self, bill_id: int, preferred: str) -> None:
        """Which answer the user finds better, where the senate and the leader who was asked alone differ: "senate" or
        "alone". It is only counted."""
        self.ledger.prefer(self.ledger.session_of(bill_id)["id"], preferred)

    def follow_up(self, bill_id: int, question: str, progress: Callable[[str], None] = lambda message: None, *,
                  today: date | None = None, warn: Callable[[str], None] = lambda message: None) -> FollowUp:
        """One leader answers a question about a ruling from the record: the one who wrote it up, or else this quarter's
        Speaker, or the next. It is that leader's own view. Nothing is voted on, signed, changed or billed by it, and
        nobody is asked who has recused itself from the matter."""
        question = clean(question)
        if not question:
            raise SenateError("There is no question yet.")
        session, now = self.ledger.session_of(bill_id), self.now()
        day = today or now.astimezone().date()
        writer = (session["record"].get("written_by") or {}).get("leader")
        first = next((name for name in LEADERS if LEADER_TITLES[name] == writer),
                     self.config.speaker_for(Quarter.of(now)))
        answer, duty = self._ask_one(first, "answering your question", prompts.FOLLOW_UP, prompts.follow_up(
            self._told(session, day), question, day, f"{self.rng.getrandbits(32):08x}"),
            progress, warn, {recusal["who"] for recusal in session["record"].get("recusals", ())})
        follow_up = FollowUp(stamp(now), question, duty.leader, duty.model, answer)
        ERRAND.get().settle()
        self.ledger.add_follow_up(session["id"], follow_up)
        return follow_up

    def next_best(self, bill_id: int) -> tuple[str, str] | None:
        """For a user who has rejected this ruling: the author and the text of the best answer to the same question that
        does not come to the same conclusion, as far as the voters have noticed. None if there is none."""
        session = self.ledger.session_of(bill_id)
        bills, tally = {bill["label"]: bill for bill in session["bills"]}, session["record"].get("tally") or {}
        won = next(label for label, bill in bills.items() if bill["won"])
        alone = self.ledger.alone(session["id"])
        if alone and alone["agrees"] is False and alone["leader"] != bills[won]["author"]:
            return alone["leader"], alone["answer"]
        same = {won, *tally.get("alike", {}).get(won, ())}
        label = next((label for label in tally.get("order", ()) if label not in same), None)
        return (bills[label]["author"], bills[label]["body"]) if label else None

    def _told(self, session: Mapping[str, Any], today: date) -> dict[str, str]:
        """What a leader gets to read about a session. Only the answer that won is whole: a dozen of them would be too
        long for some leaders."""
        long, alone = self.config.max_bill_chars, self.ledger.alone(session["id"])
        if alone and alone["leader"] in {bill["author"] for bill in session["bills"]}:
            alone = None  # it was before the Court, so it is among the others
        # The ledger keeps UTC, where it is tomorrow already on every evening in America
        asked_on = min(datetime.fromisoformat(session["convened_at"]).astimezone().date(), today)
        names = {bill["label"]: bill["author"] for bill in session["bills"]}
        return {f"Question of {asked_on.day} {asked_on:%B %Y}": session["question"],
                "Context": shorten(session["context"], long),
                "Result": session["ruling"], "Objections to it": session["dissent"],
                "How it was decided": session["record"].get("decision", ""),
                **{f"Answer of {bill['author']}" + ", which won" * bill["won"]:
                   bill["body"] if bill["won"] else shorten(bill["body"], long // 4) for bill in session["bills"]},
                **({f"What {alone['leader']} has answered alone, without a vote": shorten(alone["answer"], long // 4)}
                   if alone else {}),
                **{f"Opinion of {each['justice']}": LABEL.sub(lambda name: names.get(name[0], name[0]), each["opinion"])
                   for each in (session["record"].get("court") or {}).get("opinions", ())},
                **{f"Further question {number}, answered by {each['leader']}": f"{each['question']}\n\n{each['answer']}"
                   for number, each in enumerate(self.ledger.follow_ups(session["id"]), 1)}}

    def searcher(self, readiness: Mapping[str, str]) -> str:
        """Who would look something up now, if anybody can. ``readiness`` is what ``status`` says about the leaders."""
        place = LEADERS.index(self.config.speaker_for(Quarter.of(self.now())))
        plans = [(LEADER_TITLES[name], self.leaders[name].on_plan()) for name in (*LEADERS[place:], *LEADERS[:place])]
        return next((title for title, plan in plans if plan and plan.SEARCHES and readiness[title] == "ready"), "")

    def look_up(self, question: str, context: str = "", progress: Callable[[str], None] = lambda message: None, *,
                today: date | None = None, warn: Callable[[str], None] = lambda message: None) -> str:
        """Notes from the web about this question, by this quarter's Speaker or the next leader who can search on its
        plan. They are for the user, who checks them before any model gets them."""
        question, now = clean(question), self.now()
        if not question:
            raise SenateError("There is no question yet.")
        day = today or now.astimezone().date()
        notes, duty = self._ask_one(self.config.speaker_for(Quarter.of(now)), "searching the web", prompts.LOOK_UP,
                                    prompts.look_up(question, clean(context), day), progress, warn, (), search=True)
        ERRAND.get().settle()
        return f"Looked up by {duty.leader} on {day.day} {day:%B %Y}:\n{UNSEEN.sub('', notes)}"

    def _ask_one(self, first: str, duty: str, system: str, user: str, progress: Callable[[str], None],
                 warn: Callable[[str], None], recused: Collection[str], *, search: bool = False) -> tuple[str, Duty]:
        """The answer of the first leader who gives one on its plan, beginning with this one. With ``search``, only of
        those who can search the web. ``warn`` hears what the user should know about it, such as that usage credits
        pay."""
        place, reasons = LEADERS.index(first), []
        for name in (*LEADERS[place:], *LEADERS[:place]):
            leader, title = self.leaders[name].on_plan(), LEADER_TITLES[name]
            if search and leader and not leader.SEARCHES:
                continue
            missing = ("it has recused itself from this matter" if title in recused else
                       leader.missing() if leader else "its key would be billed, so that is only used for rulings")
            if missing:
                reasons.append(f"{title}: {missing}")
                continue
            progress(f"{title} is {duty}")
            try:
                reply = leader.complete(system, user, search=True) if search else leader.complete(system, user)
                if reply.note:
                    warn(reply.note)
                # "I can't answer that. The record says nothing about it." is an answer to a question back. So only the
                # line that the prompt asks for counts as a recusal there.
                return heed(clean(reply.text), free=True, about=not search), Duty(title, reply.model)
            except ProviderError as exc:
                reasons.append(f"{title}: {exc}")
        raise SenateError(f"No leader could {'search the web' if search else 'answer'}. {'. '.join(reasons)}")

    def roster(self, *, refresh: bool = False) -> Roster:
        return self.whip.convene(self.now(), refresh=refresh)

    def midterms(self, *, again: bool = False) -> Midterms | None:
        """Hold this quarter's midterms now. None if they were already held and ``again`` is not set."""
        now = self.now()
        self.ledger.pocket_sign(now, self.window)
        held, roster = self.whip.hold_midterms(now, again=again)
        return replace(held, warnings=roster.warnings) if held else None

    def status(self, *, ask: bool = False, past: int = 5) -> dict[str, Any]:
        """How the senate stands, as plain JSON. Reads the ledger and this machine, and calls no model. With ``ask``,
        the senators' hosts are asked whether they take the keys. ``past`` says how many sessions to list."""
        now = self.now()
        self.ledger.pocket_sign(now, self.window)
        quarter, scores, seats = Quarter.of(now), self.ledger.scores(), self.ledger.seats()
        active = merit_order((seat for seat in seats if seat.status == "active"), scores)
        sessions = [{**session, "question": one_line(session["question"])}
                    for session in self.ledger.recent_sessions(past)]
        for session in sessions:  # the ruling has it, and the question again would be long
            del session["docket"], session["framed_by"]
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
                "ruling", "dissent", "decision", "recusals", "warnings", "written_by", "floor_vote", "follow_ups",
                "asked_alone")}
                                 for session in earlier],
            "compared": self.ledger.compared(),
            "last_midterms": asdict(last) if last else None,
            "midterms_due": self.ledger.midterms_due(quarter) and not self.whip.absent(),
            "next_quarter": stamp(quarter.next_start()),
            "ledger": self.ledger.path,
        }


class Task:
    """Something that the user has asked for, in a daemon thread, until it is done or the user stops it. The thread only
    sets attributes, so it does not matter whether anybody still listens, and the program can exit while a model is
    thinking. ``work`` gets the task, and ``about`` is for whoever has begun it."""

    def __init__(self, work: Callable[[Task], Any], stage: str, about: Mapping[str, Any] | None = None):
        self.about = about or {}
        self.stage = stage  # what is happening now
        self.warning = ""  # what the user should know about the result
        self.result: Any = None
        self.error = ""
        self.done = threading.Event()
        self.asks = ""  # what the Speaker wants to know from the user
        self._replies: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._errand = Errand()
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    @property
    def stopped(self) -> bool:
        return self._errand.called_off

    def stop(self) -> None:
        """It is done at once, whatever its thread still waits for. If its result is on record already, that stays."""
        call_off(self._errand)
        if self.stopped:
            self.done.set()
            self.reply("")

    def forget(self) -> None:
        """After Stop. The thread can still wait for a host, for minutes, but nothing stays on record until then."""
        self._errand.forget()

    def ask_user(self, question: str) -> str:
        """Wait for the reply, however long it takes. Whoever has walked away would rather find this question than a
        ruling on a guess, and nothing is spent meanwhile."""
        self.asks = question
        return self._replies.get()

    def reply(self, text: str) -> None:
        self.asks = ""
        self._replies.put(text)

    def report(self, stage: str) -> None:
        self.stage = stage

    def warn(self, text: str) -> None:
        self.warning = text

    def _run(self, work: Callable[[Task], Any]) -> None:
        ERRAND.set(self._errand)
        try:
            self.result = work(self)
        except CalledOff:
            pass
        except QuestionFirst as exc:
            self.asks = str(exc)
        except SenateError as exc:
            self.error = str(exc)
        except Exception as exc:
            log.exception("the session failed")
            self.error = f"This broke off with an unexpected {type(exc).__name__}. The server's log says more."
        finally:
            self.done.set()


def put_first(question: str) -> str:
    """For an app: it can only pass the question on to its user, and call again with the answer."""
    raise QuestionFirst(question)


class Sitting(Task):
    """One session. If the user ``is_here``, it waits for the reply to the Speaker's question. An app gets that question
    as the result, unless it has switched ``ask_first`` off."""

    def __init__(self, senate: Callable[[], Chamber], question: str, context: str, ask_first: bool = True, *,
                 is_here: bool = False, today: date | None = None, about: Mapping[str, Any] | None = None):
        self.asked = (question, context, ask_first)
        self.delivered = False
        ask_user = self.ask_user if is_here else put_first if ask_first else None
        super().__init__(lambda _: senate().consult(question, context, self.report, today=today, ask_user=ask_user),
                         "The senate is convening", about)

    @property
    def outcome(self) -> Outcome | None:
        return self.result
