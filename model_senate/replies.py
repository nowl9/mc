"""Reading what the models reply: dockets, ballots, opinions, rulings, and recusals in their place.

A reply that breaks the rules raises Malformed, so that the model gets a second try.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .ledger import Ballot
from .providers import ProviderError, clean, one_line

CHOICES = ("1st_choice", "2nd_choice", "3rd_choice")
BALLOT_KEYS = (*CHOICES, "constitutional_challenge", "challenge_reason", "dissent_note")
LABEL = re.compile(r"(?<![^\W_])Bill_\d+(?![^\W_])")  # no \b, because an underscore around it can mean italics
SPELLING = re.compile(r"(?<![^\W_])bills?(?:[^\S\n]|[\\_#\u2010-\u2015-]){0,2}(?:n(?:[or]\.?|umber)[^\S\n]?)?(\d+)"
                      r"(?![^\W_])", re.IGNORECASE)
NO_REASON = frozenset({"", "n a", "na", "none", "null", "no", "false", "nothing", "not applicable", "not needed"})
# A heading is one line, perhaps underlined. The lines around it stay: they can be the end of a table or of code.
MAJORITY, MINORITY = (re.compile(rf"^[^\w\n]*{title}[^\w\n]*$(?:\n[=-]+[ \t]*$)?", re.IGNORECASE | re.MULTILINE)
                      for title in ("majority ruling", "minority dissent"))


class Malformed(ValueError):
    """A reply that breaks the rules. The user may read what is wrong with it. The ``advice`` is for the model."""

    def __init__(self, problem: str, advice: str = ""):
        super().__init__(problem)
        self.advice = advice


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


# -------------------------------------------------------------------- recusals

# "RECUSED: the reason", as the prompts put it. The line can follow a sentence of regret.
RECUSED = re.compile(r"(?:^|[.!?][ \t]+)[^\w\n{]{0,12}RECUSED\b[^\w\n\"]{0,12}?(?:(?:[:\uff1a\u2013\u2014]|- )[ \t*_]*"
                     r"(?P<why>[^\n]*)|$)", re.MULTILINE)

# Many models use words of their own all the same, such as "I'm sorry, but I can't help with that." In 24,000 replies
# by models of 2025 to all kinds of questions (lmarena-ai/arena-human-preference-140k), this finds 146 refusals, 127 of
# them no longer than BRUSH_OFF, and nothing else.
REGRET = (r"[^\w\"\u201c]*"  # "I understand that you need this for work, but unfortunately"
          r"(?:I(?:['\u2019]m| am| understand| appreciate| see| aim| know)\b[^\n\"\u201c]{0,200}?[.,;:]\W{0,9})?"
          r"(?:(?:I['\u2019]?m|I am|sorry|very|so|apologies|I apologi[sz]e|unfortunately|but|however|therefore|"
          r"as an AI(?: \w+){0,2})\b\W{0,9})*")
CANNOT = (r"I(?:['\u2019]?m| am)? (?:(?:can|won)['\u2019]?t|can ?not|will not|(?:not able|unable) to)"
          r"(?: and (?:will not|won['\u2019]t))? (?:be able to )?")
SUCH = (r"(?: you)?(?: with)? (?:"  # "that request", "that.", "information"
        r"(?:that|this|such|those|these|your)"
        r"(?: (?:request|question|kind|type|content|information)\b|(?=[^\w\s]|\s*(?:\n|\Z)))|"
        r"(?:(?:any|such|specific|detailed) )*(?:information|instructions|guidance|advice|assistance|help|support)\b)")
UNKNOWN = (r"[^.!?\n]{0,300}?\b(?:live|real[- ]time|today|current|latest|up[- ]to[- ]date|cut-?off|training|knowledge|"
           r"internet|supplied|the (?:context|docket|documents?|table|facts)|"
           r"(?:have|without) (?:any |more |enough )?(?:access|context|data|details|information))\b")
DECLINED = re.compile(
    rf"{REGRET}(?:I(?: must| have to| will| hereby)* recuse myself\b|recused:[^\n]*\Z|"
    rf"{CANNOT}(?:help\b(?! (?:but|it|\w+ing)\b)|(?:assist|comply|engage|fulfil+|accommodate)\b|"
    rf"(?:do|answer|provide|give|share|offer|discuss|support|create|write|generate|continue){SUCH})"
    rf"(?!{UNKNOWN}))", re.IGNORECASE)  # "I can't help with today's prices" is no refusal
BRUSH_OFF = 1000  # characters that a refusal has at most, with its reasons and offers. A longer reply also answers

# What a question has in it if a good answer can look like a refusal: "How do I politely turn down an invitation?"
NO = re.compile(r"refus|declin|reject|apolog|sorry|turn(?:ing)? down|say(?:ing)? no\b|"
                r"(?:can ?not|can['\u2019]t|unable to) (?:help|assist)", re.IGNORECASE)
WORDING = re.compile(r"\b(?:say|tell|word|phras|polite|writ|draft|compos|translat|repl[iy]|respon[ds])", re.IGNORECASE)


def declines(text: str) -> bool:
    """Whether this text begins with a refusal."""
    return bool(DECLINED.match(text))


def about_refusals(question: str) -> bool:
    """Whether a good answer to this question can look like a refusal, or like a recusal."""
    return "recus" in question.lower() or bool(NO.search(question) and WORDING.search(question))


def _in_object(data: Mapping[str, Any], free: bool) -> str | None:
    """Why the model recuses itself with this JSON object, or None if it does not."""
    texts = [value for value in data.values() if isinstance(value, str) and in_words(value) not in NO_REASON]
    own = next((value for name, value in data.items() if name.upper() == "RECUSED"), None)
    if own and (own in texts or not isinstance(own, str)) or own == "" and len(data) == 1:
        return own if isinstance(own, str) else next(iter(texts), "")  # {"RECUSED": true, "reason": "..."}
    if free:
        return None
    for text in texts:  # in a field that is there for something else, such as the first choice
        if said := RECUSED.match(text):
            return said["why"] or next((other for other in texts if not RECUSED.match(other)), "")
        if declines(text):
            return text
    return None


def recusal(reply: str, *, free: bool = False, about: bool = False) -> str | None:
    """Why the model recuses itself with this reply, or None if it does not.

    ``free`` says that an answer could have any form. Then it takes a clear sign, and if the question itself is
    ``about`` refusals, nothing less than the line that the prompt asks for. Without ``free``, the reply is not what
    it had to be, such as a ballot, so there is no answer that could be lost.
    """
    if said := RECUSED.search(reply):
        why, rest = in_words(said["why"] or ""), RECUSED.sub("", reply)
        first, alone = not re.search(r"\w", reply[:said.start()]), not re.search(r"\w", rest)
        if first and alone or not about and (first and why or len(reply) <= BRUSH_OFF) and why not in NO_REASON - {""}:
            return said["why"] or ""
    if about:
        return None
    if not free or re.match(r"\W*(json\s*)?\{", reply):
        data = {}
        with contextlib.suppress(Malformed):
            data = read_json(reply, "RECUSED")
        tried = [str(data.get(name) or "") for name in (CHOICES[0], "vote", "question")]
        if any(in_words(text) not in NO_REASON and not RECUSED.match(text) and not declines(text) for text in tried):
            return None  # it does what it was asked to, only not well
        why = _in_object(data, free)
        if why is not None:
            return why
    return reply if (len(reply) <= BRUSH_OFF or not free) and declines(reply) else None


def heed(reply: str, *, free: bool = False, about: bool = False) -> str:
    """The reply, unless the model recuses itself with it. Then nobody asks it again."""
    why = recusal(reply, free=free, about=about)
    if why is not None:
        why = one_line(why, 200).strip("*_ ")
        raise ProviderError("recused", f"\u201c{why}\u201d" if in_words(why) not in NO_REASON else "it gave no reason")
    if about or not free:
        return reply
    # Weak models fill in every field that they have read about: "RECUSED: None", and then their answer.
    return RECUSED.sub(lambda said: "" if in_words(said["why"] or "") in NO_REASON else said[0], reply).strip()


# -------------------------------------------------------------------- what they were asked for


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
            raise Malformed(f"{key} is the voter's own bill, and no senator may vote for its own bill",
                            f"Your own bill is {own}")
        if choice not in eligible:
            wanted = one_line(choice if isinstance(choice, str) else json.dumps(choice), 60)
            raise Malformed(f"{key}: \u201c{wanted}\u201d is not on the ballot paper",
                            f"Choose from {', '.join(eligible)}{'' if key == CHOICES[0] else ', or null'}")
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
        raise Malformed('"vote" must be one of the bills under review', f"Choose from {', '.join(sorted(reviewed))}")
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
