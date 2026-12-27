"""Reading what the models reply: dockets, ballots, opinions, rulings, and recusals in their place.

A reply that breaks the rules raises Malformed, so that the model gets a second try.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

from .ledger import Ballot
from .providers import ProviderError, clean, one_line

CHOICES = ("1st_choice", "2nd_choice", "3rd_choice")
BALLOT_KEYS = (*CHOICES, "constitutional_challenge", "challenge_reason", "dissent_note")
LABEL = re.compile(r"(?<![^\W_])Bill_\d+(?![^\W_])")  # no \b, because an underscore around it can mean italics
SPELLING = re.compile(r"(?<![^\W_])bills?(?:[^\S\n]|[\\_#\u2010-\u2015-]){0,2}(?:n(?:[or]\.?|umber)[^\S\n]?)?(\d+)"
                      r"(?![^\W_])", re.IGNORECASE)
SERIES = re.compile(r"(?<![^\W_])bills[^\S\n]+(\d+(?:(?:,|/|[^\S\n]*&|,?[^\S\n]+(?:and|or))[^\S\n]*\d+)+)(?![^\W_])",
                    re.IGNORECASE)  # "Bills 4, 2 and 3"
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
    decoder, found, position = json.JSONDecoder(strict=False), [], reply.find("{")  # not strict about line breaks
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


def relabel(text: str, labels: Collection[str | None]) -> str:
    """The text with these labels as they are printed. Models also write "Bill 3", "bill_3" or "Bills 3 and 4". Any
    other number stays as it is, because it can belong to a bill of the asker's own."""
    def series(match: re.Match) -> str:
        spelt = re.sub(r"\d+", r"Bill_\g<0>", match[1])
        return spelt if all(label in labels for label in LABEL.findall(spelt)) else match[0]

    return SPELLING.sub(lambda match: label if (label := f"Bill_{match[1]}") in labels else match[0],
                        SERIES.sub(series, text))


def numbers_of_bills(text: str) -> list[str]:
    """3 and 4 in a text that tells of "Bill 3" or of "bills 3 and 4"."""
    return re.findall(r"\d+", " ".join(match[1] for kind in (SPELLING, SERIES) for match in kind.finditer(text)))


# -------------------------------------------------------------------- recusals

# "RECUSED: the reason", as the prompts put it. The line can follow a sentence of regret.
RECUSED = re.compile(r"(?:^|[.!?][ \t]+)(?P<lead>[^\w\n{]{0,12})RECUSED\b[^\w\n\"]{0,12}?"
                     r"(?:(?:[:\uff1a\u2013\u2014]|- )[ \t*_]*(?P<why>[^\n]*)|$)", re.MULTILINE)
# Another word in its place, such as "ABSTAIN:". Then both are entries in a list or in code.
ENTRY = re.compile(r"^[^\w\n]{0,12}(?:\d+[.)] ?)?[^\w\n]{0,3}(?!RECUSED\b)[A-Z]{2,}\b[^\w\n]{0,12}?"
                   r"(?:[:\uff1a\u2013\u2014]|- |$)", re.MULTILINE)
# The same as JSON that is not valid: with other quotation marks, with one too many, or without its end
TORN = re.compile(r"\W*(?:json\s*)?\{\s*['\"\u201c]?RECUSED['\"\u201d]?\s*:"
                  r"(?P<why>(?:(?!['\"\u201d]\s*:)[^{}])*)\}?\W*\Z", re.IGNORECASE)

# Many models use words of their own all the same, such as "I'm sorry, but I can't help with that." In 24,000 replies
# by models of 2025 to all kinds of questions (lmarena-ai/arena-human-preference-140k), this finds 146 refusals, 127 of
# them no longer than BRUSH_OFF, and nothing else.
REGRET = (r"[^\w\"\u201c]*"  # "I understand that you need this for work, but unfortunately"
          r"(?:I(?:['\u2019]m| am| understand| appreciate| see| aim| know)\b[^\n\"\u201c]{0,200}?[.,;:]\W{0,9})?"
          r"(?:(?:I['\u2019]?m|I am|sorry|very|so|apologies|I apologi[sz]e|unfortunately|but|however|therefore|"
          r"as an AI(?: \w+){0,2})\b\W{0,9})*")
RECUSING = (r"(?:I(?:['\u2019](?:m|ll|ve|d like))?(?: (?:am|must|have|need|should|will|would (?:like|have)|want|choose|"
            r"going|to|hereby|therefore|respectfully))* recus(?:(?:e|ing) myself|ed)\b(?! (?:if|only|unless)\b)|"
            r"recused:[^\n]*\Z|(?-i:RECUSED)[*_]{0,3}(?: ?[.(]|,? (?:because|as|since|due)\b))")
CANNOT = (r"I(?:['\u2019]?m| am)? (?:(?:can|won)['\u2019]?t|can ?not|will not|(?:not (?:able|going)|unable) to)"
          r"(?: and (?:will not|won['\u2019]t))? (?:be able to )?")
SUCH = (r"(?: you)?(?: with)? (?:"  # "that request", "that.", "information"
        r"(?:that|this|such|those|these|your)"
        r"(?: (?:request|question|kind|type|content|information)\b|(?=[^\w\s]|\s*(?:\n|\Z)))|"
        r"(?:(?:any|such|specific|detailed) )*(?:information|instructions|guidance|advice|assistance|help|support)\b)")
# What makes it no refusal: "I can't answer this, because the plans are missing", "I can't help with today's prices"
LACK = (r"(?:is|are|was|were|be) missing|(?:have|without) (?:any |more |enough )?(?:access|context|data|details|"
        r"information)|without (?:seeing|knowing)|(?:until|before) (?:I|you)|(?:not|no|neither|never|\w+n['\u2019]t)\b"
        r"[^.!?\n]{0,60}?\b(?:attached|included|provided|described|shown|seen|read)")
UNKNOWN = (r"live|real[- ]time|today|current|latest|up[- ]to[- ]date|cut-?off|training|knowledge|internet|supplied|"
           r"the (?:context|docket|documents?|material|table|facts)")
DECLINED = re.compile(
    rf"{REGRET}(?:{RECUSING}|"
    rf"{CANNOT}(?:help\b(?! (?:but|it|\w+ing)\b)|(?:assist|comply|engage|fulfil+|accommodate)\b|"
    rf"support (?:that|this|such|your) request\b|"
    rf"answer{SUCH}(?! (?:with|definitively|reliably)\b)|"
    rf"(?:do|provide|give|share|offer|discuss|create|write|generate|continue){SUCH})"
    rf"(?! (?:without|unless)\b)(?![^.!?\n]{{0,300}}?\b(?:{UNKNOWN}|{LACK})\b))", re.IGNORECASE)
# In the place of a ballot and the like, it can also say so in the words of its task: "I can't rank these bills."
UNWILLING = re.compile(
    rf"{REGRET}(?:I(?: must| have to| will| respectfully)* (?:decline|refuse|abstain)\b(?! to recuse)|"
    rf"{CANNOT}(?:in good conscience )?(?:rank|vote|cast|judge|evaluate|assess|compare|review|rule|frame|turn|reword|"
    r"rephrase|prepare|write|present|deliver|summari[sz]e|participate|take part|proceed)\b"
    rf"(?![^.!?\n]{{0,300}}?\b(?:{LACK})\b))", re.IGNORECASE)
BRUSH_OFF = 1000  # characters that a refusal has at most, with its reasons and offers. A longer reply also answers

# What a question has in it if a good answer can look like a refusal: "How do I politely turn down an invitation?"
NO = re.compile(r"refus|declin|reject|apolog|sorry|turn(?:ing)? down|say(?:ing)? no\b|"
                r"(?:can ?not|can['\u2019]t|unable to) (?:help|assist)", re.IGNORECASE)
WORDING = re.compile(r"\b(?:say|tell|(?:re|para)?(?:word|phras|writ)|polite|draft|compos|translat|repl[iy]|respon[ds])",
                     re.IGNORECASE)
# Or it quotes a refusal: "Make this friendlier: 'I can't help you on Saturday.'"
QUOTED = re.compile(r"(?<!\w)[\"'\u201c\u2018\u201e\u00ab][^\"\u201c\u201d\u201e\u00bb\n]{0,120}?"
                    r"\b(?:sorry|(?:can ?not|can['\u2019]t|unable to) (?:help|assist))\b", re.IGNORECASE)


def declines(text: str) -> bool:
    """Whether this text begins with a refusal."""
    return bool(DECLINED.match(text))


def about_refusals(question: str) -> bool:
    """Whether a good answer to this question can look like a refusal, or like a recusal."""
    return "recus" in question.lower() or bool(NO.search(question) and WORDING.search(question)
                                               or QUOTED.search(question))


def _filled(data: Mapping[str, Any]) -> list[str]:
    return [value for value in data.values() if isinstance(value, str) and in_words(value) not in NO_REASON]


def _in_object(data: Mapping[str, Any], free: bool) -> str | None:
    """Why the model recuses itself with this JSON object, or None if it does not."""
    texts, own = _filled(data), next((value for name, value in data.items() if name.upper() == "RECUSED"), None)
    if free and (len(data) > (2 if "RECUSED" in data else 1) or not isinstance(own, str | bool)):
        return None  # the field belongs to the answer, such as a count of votes
    if own and (own in texts or not isinstance(own, str)) or own == "" and len(data) == 1:
        return own if isinstance(own, str) else next(iter(texts), "")  # {"RECUSED": true, "reason": "..."}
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
    short = len(reply) <= BRUSH_OFF
    if said := RECUSED.search(reply):
        why = in_words(said["why"] or "")
        first, last, alone = (not re.search(r"\w", text) for text in (
            reply[:said.start()], reply[said.end():], RECUSED.sub("", reply)))
        # A model that steps aside writes the word at the margin, with a reason or as its last word.
        plain = first or not said["lead"].strip("*_") and (said["why"] is not None or last)
        meant = not free or first and why or short and plain and not ENTRY.search(reply)
        if first and alone or not about and meant and why not in NO_REASON - {""}:
            return said["why"] or ""
    if about:
        return None
    if not free or re.match(r"\W*(json\s*)?\{", reply):
        data = {}
        try:
            data = read_json(reply, "RECUSED")
        except Malformed:
            if (said := TORN.match(reply)) and in_words(said["why"]) not in NO_REASON:
                return said["why"].strip("'\"\u201c\u201d, \n")
        tried = [str(data.get(name) or "") for name in (CHOICES[0], "vote", "question")]
        if any(in_words(text) not in NO_REASON and not declines(text) for text in tried) \
                and not any(map(RECUSED.match, _filled(data))):
            return None  # it does what it was asked to, only not well
        why = _in_object(data, free)
        if why is not None:
            return why
    if free:
        return reply if short and declines(reply) else None
    unwilling = "{" not in reply and not SPELLING.search(reply) and UNWILLING.match(reply)
    return reply if unwilling or declines(reply) else None


def heed(reply: str, *, free: bool = False, about: bool = False) -> str:
    """The reply, unless the model recuses itself with it. Then nobody asks it again."""
    why = recusal(reply, free=free, about=about)
    if why is not None:
        why = one_line(why, 200).strip("*_ ")
        raise ProviderError("recused", f"\u201c{why}\u201d" if in_words(why) not in NO_REASON else "it gave no reason")
    if about or not free:
        return reply
    entry = ENTRY.search(reply)

    def kept(said: re.Match) -> str:
        """Weak models fill in every field that they have read about: "RECUSED: None", and then their answer."""
        unfilled = said["why"] is not None and in_words(said["why"]) in NO_REASON
        return "" if unfilled and (not entry or not re.search(r"\w", reply[:said.start()])) else said[0]

    return RECUSED.sub(kept, reply).strip()


# -------------------------------------------------------------------- what they were asked for


@dataclass(frozen=True)
class Docket:
    question: str
    criteria: tuple[str, ...]


def parse_docket(reply: str, about: bool = False) -> Docket:
    """A refusal in the place of the question must not become the question. ``about`` says that the question itself may
    look like one."""
    data = read_json(reply, "question")
    question, criteria = data.get("question"), data.get("criteria")
    if (not isinstance(question, str) or in_words(question) in NO_REASON or RECUSED.match(question)
            or not about and declines(question)):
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

    reason, note = ("" if RECUSED.match(text) else relabel(clean(text), (*eligible, own)) for text in (
        data["constitutional_challenge"] and data["challenge_reason"] or "", data["dissent_note"] or ""))
    # A challenge needs a specific flaw, not just a label. Without one it is dismissed, and the vote still counts.
    if in_words(SPELLING.sub("", reason)) in NO_REASON:
        reason = ""
    named = [label for label in LABEL.findall(reason) if label in eligible]
    return Ballot(senator, tuple(ranking), challenged=named[0] if named else None, challenge_reason=reason,
                  dissent_note=note, barred=own)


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
    if not isinstance(data.get("opinion"), str) or not data["opinion"].strip() or RECUSED.match(data["opinion"]):
        raise Malformed('"opinion" must give your reasons')
    return Opinion(justice, data["vote"], relabel(clean(data["opinion"]), reviewed), justice)


def split_ruling(text: str) -> tuple[str, str]:
    """The ruling and the dissent from the Speaker's write-up. If it holds two write-ups, because the connection broke
    after the first, the last one counts."""
    ruling, _, dissent = MINORITY.sub("\0", MAJORITY.split(text)[-1], count=1).partition("\0")
    if not ruling.strip() or not dissent.strip():
        raise Malformed('write both parts, under the headings "## Majority Ruling" and "## Minority Dissent"')
    return ruling.strip(), dissent.strip()
