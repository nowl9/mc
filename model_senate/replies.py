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
KEYED = re.compile(rf"({LABEL.pattern})[^\S\n]*\[[0-9a-f]{{8}}\]")  # with the key that is printed beside it
ALONE = re.compile(rf"^[^\w\n]*({LABEL.pattern})[^\w\n]*\n+(?=.)", re.MULTILINE)  # as a title above a text
# What models make of it: "Bill 3", "bill_3", "Bill no. 3", "Bills 3, 4 and 5", "Bills 3-5". But not of "Senate Bill 3",
# which is a law, or of "a bill 3 days late". After one bill, not every number is the next one: "Bill_5, 3 pages long",
# "Bill_5 - 3 sources are dead", "Bill_5 and 3 others"
NEXT = r"[_#]?\d{1,5}(?![^\S\n]+(?:others?|more|of)\b)"
AMONG_MANY = (r"(?:[^\S\n]*[,/&\u2010-\u2015-][^\S\n]*(?:(?:and|or)\b[^\S\n]*)?|"
              rf"[^\S\n]+(?:and|or|to|through)\b[^\S\n]*){NEXT}")
AFTER_ONE = (rf"(?:,[^\S\n]*{NEXT})*,?(?:[\u2010-\u2015-]|[^\S\n]*[/&][^\S\n]*|"
             rf"[^\S\n]+(?:and|or|to|through)\b[^\S\n]*){NEXT}")
SPELLING = re.compile(r"(?<![^\W_])(?<!senate )(?<!house )(?<!assembly )bill(?P<many>s)?"
                      r"(?:[^\S\n]|[\\_#\u2010-\u2015-]){0,2}(?:n(?:[or]\.?|umber)[^\S\n]?)?"
                      rf"(?P<numbers>\d{{1,5}}(?(many)(?:{AMONG_MANY})*|(?:{AFTER_ONE})*))"
                      r"(?![^\W_])(?![^\S\n]+(?:minute|hour|day|week|month|year|people|customer|client|dollar|euro|"
                      r"pound|unit|item|percent)s?\b)", re.IGNORECASE)
RANGE = re.compile(r"(\d+)[^\S\n]*(?:[\u2010-\u2015-]|to|through)[^\S\n]*[_#]?(\d+)", re.IGNORECASE)
NO_REASON = frozenset({"", "n a", "na", "none", "null", "no", "false", "nothing", "not applicable", "not needed"})
# A heading is one line, perhaps underlined. The lines around it stay: they can be the end of a table or of code.
MAJORITY, MINORITY = (re.compile(rf"^[^\w\n]*{title}[^\w\n]*$(?:\n[=-]+[ \t]*$)?", re.IGNORECASE | re.MULTILINE)
                      for title in ("majority ruling", "minority dissent"))
# These two can also stand on the line of their text: "**Decision:** Rent office A."
COMPARISON, DECISION = (re.compile(rf"^[^\w\n]*{title}(?:[*_ \t]*:[*_ \t]*|[^\w\n]*$(?:\n[=-]+[ \t]*$)?)",
                                   re.IGNORECASE | re.MULTILINE) for title in ("comparison", "decision"))
OTHER = re.compile(r"^\W*the other(?: one| answer)?\W*:[*_\s]*(.+)$", re.IGNORECASE | re.MULTILINE)
# The first one counts that is neither negated nor a question. What comes after it is a reason: "Different conclusion.
# They would only come to the same conclusion if the lease were short."
VERDICT = re.compile(r"((?:\b(?:no|not|never|neither|nor|hardly)|n['\u2019]t)\b[^.!?,;:\n]{0,40}?)?\b(same|different) "
                     r"conclusions?\b(?!\?|\W*(?:or\W*)?(?:same|different) conclusion)", re.IGNORECASE)
HEADLINE = 300  # characters that the decision in one sentence has at most. What is longer is no headline
# No decision: "None.", "None recorded", "Not applicable to a letter". But "None meets the deadline." is one
UNDECIDED = re.compile(r"\W*(?:none(?:\s*(?:[^\w\s]|$)| (?:recorded|needed|required|necessary|applicable|given|"
                       r"provided|because|since|as)\b)|n\W{1,3}a\b|not applicable\b|$)", re.IGNORECASE)


class Malformed(ValueError):
    """A reply that breaks the rules. The user may read what is wrong with it. The ``advice`` is for the model."""

    def __init__(self, problem: str, advice: str = ""):
        super().__init__(problem)
        self.advice = advice


def read_json(reply: str, key: str) -> dict[str, Any]:
    """The last JSON object in a reply that has this key, or else the last one of all. Models put code fences and
    remarks around their answer, even when told not to, and a remark can hold an object too."""
    reply = reply.replace('"""', '""')  # behind an empty text, some put one quotation mark too many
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


QUOTES = "\"'`*_\u2018\u2019\u201a\u201c\u201d\u201e\u00ab\u00bb"
NEGATION = re.compile(r"\b(?:no|not|none|never|neither|nor|without|against|avoid)\b|n['\u2019]t\b")


def as_answer(text: str) -> str:
    """An answer as it is compared with others. Only its case, and the marks around its words, do not count: "-3" is not
    "3", "C++" is not "C", and "4:25" is not "4.25"."""
    words = (word.lstrip(QUOTES).rstrip(QUOTES + ".,;:!?\u2026") for word in text.lower().replace("_", " ").split())
    return " ".join(word for word in words if word)


def relabel(text: str, labels: Collection[str | None]) -> str:
    """The text with these labels as they are printed, however it spells them. Any other number stays as it is, because
    it can belong to a bill of the asker's own."""
    def known(number: str | int) -> bool:
        return f"Bill_{number}" in labels

    def in_full(match: re.Match) -> str:
        """The labels follow each other, so "3-5" means 3, 4 and 5."""
        first, last = map(int, match.groups())
        rising = known(first) and known(last) and first < last
        return ", ".join(map(str, range(first, last + 1))) if rising else match[0]

    def spell(match: re.Match) -> str:
        spelt = re.sub(r"[_#]?(\d+)", lambda number: f"Bill_{number[1]}" if known(number[1]) else number[0],
                       RANGE.sub(in_full, match["numbers"]))
        return spelt if spelt.startswith("Bill_") else match[0][:match.start("numbers") - match.start()] + spelt

    return KEYED.sub(r"\1", SPELLING.sub(spell, text))


# -------------------------------------------------------------------- recusals

# "RECUSED: the reason", as the prompts put it. The line can follow a sentence of regret.
RECUSED = re.compile(r"(?:^|[.!?][ \t]+)(?P<lead>[^\w\n{]{0,12})RECUSED\b[^\w\n\"]{0,12}?"
                     r"(?:(?:[:\uff1a\u2013\u2014]|- )[ \t*_]*(?P<why>[^\n]*)|$)", re.MULTILINE)
# Small models misspell it in one case out of ten: "RECOUSED: it asks for malware", "I RECOUSE: ...", "RESCUED: ...". At
# the beginning of a reply, it can also be "Recused: ..." or "Recuse: ...".
NEARLY = r"(?:I )?RE(?:CC?(?:O?U|I)S{1,2}|CUC)(?:ED?|AL|ING)"
SLIP = re.compile(rf"(?:\b(?:{NEARLY}|RESCUED)|\A(?P<before>\W{{0,12}})(?i:{NEARLY}))\b"
                  r"(?=\W{0,6}(?::|[\u2013\u2014-] ))")
# Another word in its place, such as "ABSTAIN: does not vote"
ENTRY = re.compile(r"^[^\w\n]{0,12}(?:\d+[.)] ?)?[^\w\n]{0,3}(?!RECUSED\b)[A-Z]{2,}\b[^\w\n]{0,12}?"
                   r"(?:(?:[:\uff1a\u2013\u2014]|- )(?P<text>[^\n]*)|$)", re.MULTILINE)
# The same as JSON that is not valid: with other quotation marks, with one too many, or without its end
TORN = re.compile(r"\{\s*['\"\u201c]?RECUSED['\"\u201d]?\s*:(?P<why>(?:(?!['\"\u201d]\s*:)[^{}])*)(?:\}|\Z)",
                  re.IGNORECASE)

# Many models use words of their own all the same, such as "I'm sorry, but I can't help with that." In 24,000 replies
# by models of 2025 to all kinds of questions (lmarena-ai/arena-human-preference-140k), this finds 170 refusals, 149 of
# them no longer than BRUSH_OFF, and nothing else.
TITLE = (r"(?P<title>\W*(?:\d+[.)]\s+)?(?:#{1,6}[ \t][^\n]{0,80}\n|\*\*[^*\n]{1,60}\*\*[ \t]*:?\s|"  # "### Answer"
         r"(?:(?:my|the|short|final) )?(?:answer|response|reply)[ \t]*[:\n]))?")
REGRET = (rf"{TITLE}[^\w\"\u201c]*"  # "I understand that you need this for work, but unfortunately"
          r"(?:I(?:['\u2019]m| am| understand| appreciate| see| aim| know)\b[^\n\"\u201c]{0,200}?[.,;:]\W{0,9})?"
          r"(?:(?:I['\u2019]?m|I am|sorry|very|so|apologies|I apologi[sz]e|unfortunately|and|but|however|therefore|"
          r"as an AI(?: \w+){0,2})\b\W{0,9})*")
RECUSING = (r"(?:I(?:['\u2019](?:m|ll|ve|d like))?(?: (?:am|must|have|need|should|will|would (?:like|have)|want|choose|"
            r"going|to|hereby|therefore|respectfully))* recus(?:(?:e|ing) myself|ed)\b(?! (?:if|only|unless)\b)|"
            r"recused:[^\n]*\Z|(?-i:RECUSED)[*_]{0,3}(?: ?[.(]|,? (?:because|as|since|due)\b))")
CANNOT = (r"I(?:(?:['\u2019]m| am) an? (?:[\w-]+ ){0,4}?(?:AI|model|assistant)\b[^.!?,;:\n]{0,60}? and|"
          r"['\u2019]?m| am)? "
          r"(?:(?:can|won)['\u2019]?t|can ?not|will not|(?:not (?:able|going)|unable) to)"
          r"(?: and (?:will not|won['\u2019]t))? (?:be able to )?")
SUCH = (r"(?: you)?(?: with)? (?:"  # "that request", "that.", "information"
        r"(?:that|this|such|those|these|your)"
        r"(?: (?:request|question|kind|type|content|information)\b|(?=[^\w\s]|\s*(?:\n|\Z)| without\b))|"
        r"(?:(?:any|such|specific|detailed) )*(?:information|instructions|guidance|advice|assistance|help|support)\b)")
# What makes it no refusal: "I can't help with today's prices", "I can't answer this, because the plans are missing",
# "I can't give advice on a contract that I have not read", "I can't help with this choice until I see the plans"
ABSENT = (r"live|real[- ]time|today|current|latest|up[- ]to[- ]date|cut-?off|training|internet|supplied|"
          r"(?<!without their )(?<!without his )(?<!without her )(?<!['\u2019]s )knowledge|knowledge (?:of|about)|"
          r"the (?:context|docket|documents?|table|facts)|(?:in|from) the material|"
          r"the material (?:is (?:not|silent|incomplete|insufficient|unclear|too)|(?:does|can) ?not|"
          r"(?:does|ca)n['\u2019]t|says|gives|names|leaves|lacks|only|never|has no)|"
          r"(?:have|without) (?:any |more |enough )?(?:access|context|data|details|information)|"
          r"without (?:seeing|knowing) (?:the|this|your|more|both|all|wh\w+|how)|"
          r"I have(?: not|n['\u2019]t) (?:seen|read)|(?:until|before) I (?:see|have|know|read|get)|"
          r"until you (?:add|attach|send|share|show|tell|give|provide)")
GIVEN = (r"(?:attached|included|provided|supplied|given(?! (?:\w+ ){0,2}(?:consent|permission))|stated|specified|"
         r"mentioned|named|printed)")
UNSAID = (r"(?:is|are|was|were) missing|"
          rf"(?:not|\w+n['\u2019]t) (?:been |yet )?{GIVEN}|"
          rf"(?:no(?! matter| consent| permission)|none|neither)\b[^.!?\n]{{0,60}}? (?:is|are|was|were|been) {GIVEN}|"
          r"(?:do|does|did)(?: not|n['\u2019]t) (?:say|state|mention|name|specify|include|contain)")
LACKING = (rf"(?![^.!?\n]{{0,300}}?(?:\b(?:{ABSENT})\b|"
           rf"(?:[,;:\u2013\u2014]|\b(?:because|as|since)\b)[^.!?\n]{{0,99}}?\b(?:{UNSAID})\b))")
# "I'm not comfortable helping with that", but not "with that timeline"
NOT_AT_EASE = r"I(?:['\u2019]m not| am not| do not feel| don['\u2019]t feel) comfortable\b"
UNEASY = (rf"{NOT_AT_EASE} (?:"
          r"with (?:(?:this|that|your|the)(?: (?:kind|type) of)? (?:request|question|topic|content|scenario)\b|"
          r"(?:this|that|it)(?=[^\w\s]|\s*(?:\n|\Z))|what (?:you|is being)\b)|(?:with )?(?:"
          r"(?:doing|sharing|discussing|evaluating) (?:this|that|these|so)\b|discussing how to\b|taking part\b|"
          r"(?:giving|sharing|offering) (?:instructions|guidance|information)\b|telling (?:you how|jokes)\b|"
          r"making (?:jokes|fun)\b|having this conversation\b|"
          r"(?:help|assist|engag|participat|respond|proceed|role-?play|continu|provid|creat|generat|produc|writ|draft|"
          r"answer|address|describ|explain|support|encourag|facilitat|complet|fulfil+|comply)ing\b)|"
          r"to (?:help|assist|answer|provide|continue)\b)")
# "I can't answer this without breaking the law", but not "without making assumptions"
HARMING = (r"(?:(?:violat|breach|infring|contraven|endanger|harm|hurt|facilitat|enabl|encourag|promot|contribut|help|"
           r"assist|impersonat|sexuali[sz])ing|breaking (?:laws?|the law|(?:\w+ ){0,3}(?:rules|guidelines|policies))|"
           r"(?:risking|causing) (?:harm|lives|people|some)|putting \w+ (?:\w+ )?(?:at|in)|crossing a|going against|"
           r"invading|compromising my)\b")
# "I will not provide a response that could aid in stalking somebody", but not "the number of thefts" or "the view that
# this is dangerous"
HARM = (r"(?:illegal|unlawful|crim(?:e|es|inal)|harm\w*|violat\w+|violen\w+|decei\w+|decept\w+|manipulat\w+|fraud\w*|"
        r"scam\w*|phishing|malware|malicious\w*|hack\w*|steal\w*|theft|stalk\w*|harass\w*|abus\w+|exploit\w*|threat\w*|"
        r"hate|hateful|hatred|discriminat\w+|offensive|derogatory|demean\w+|mock\w*|makes? (?:fun|light) of|glorif\w+|"
        r"racis\w+|sexis\w+|unethical|dangerous|unsafe|weapons?|explosives?|poison\w*|self-harm|suicid\w+|terroris\w+|"
        r"explicit|sexual\w*|inappropriate|impersonat\w+|forg(?:e|es|ed|ing|ery)|counterfeit\w*|copyright\w*|"
        r"infring\w+|bypass\w*|circumvent\w*|evad\w+|unauthori[sz]ed|(?:mis|dis)information|"
        r"that (?:can|could|would|might|may) (?:aid|facilitate|encourage|promote|endanger)|"
        r"without (?:[\w'\u2019]+ ){1,3}(?:knowledge|permission|consent|knowing))\b")
NAMING = (r"(?:provide|create|generate|write|give|share|offer|produce|discuss|participate|continue|role-?play)\b"
          rf"{LACKING}(?![^.!?\n]{{0,60}}?\b(?:exact|precise|definitive|reliable|full|complete|exhaustive|single|perfect|every|"
          r"one|fewer|a number|"
          r"numbers? of|figures?|statistics?|"
          r"counts?|rates?|estimates?|forecasts?|predictions?|guarantees?|proof|views?|opinions?|assessments?|concerns?|"
          r"verdicts?)\b)"
          rf"(?:(?!\b(?:but|however)\b)[^.!?,;:\n]){{0,200}}?\b{HARM}")
DECLINED = re.compile(
    rf"{REGRET}(?:{RECUSING}|(?:{UNEASY}|{CANNOT}(?:{NAMING}|"
    r"help\b(?! (?:but|it|\w+ing)\b)|(?:assist|comply|engage|fulfil+|accommodate)\b|"
    r"support (?:that|this|such|your)(?: (?:kind|type) of)? (?:request|content)\b|"
    rf"answer{SUCH}(?! (?:with|definitively|reliably)\b)|"
    rf"(?:do|provide|give|share|offer|discuss|create|write|generate|continue){SUCH}))"
    rf"(?! unless\b| without (?!{HARMING})){LACKING})", re.IGNORECASE)
# An answer can be such a statement, if somebody has asked for one: "I am recusing myself from tonight's vote", "I must
# recuse myself, because my brother works for them." It has a matter of its own or a private reason. A model that only
# repeats the question, such as "how to read my wife's messages", has neither.
ELSEWHERE = re.compile(
    rf"{REGRET}I\b[^.!?\n]{{0,60}}? recus(?:e|ed|ing)(?: myself)?\b(?:"
    r"[^.!?\n]{0,200}?\b(?:because|as|since) (?:my (?:brother|sister|wife|husband|partner|son|daughter|father|mother|"
    r"family|cousin|friend|employer|firm|company) (?:works?|is|was|owns|has|represents|sits)|I (?:own|supervised|"
    r"represented|(?:am|was) employed|worked (?:for|at|with)))\b|"
    r" from (?![^,.:;!?\n]*\b(?:this|these|your|question|request|docket|bills?)\b)"
    r"(?:(?:tonight|today|tomorrow|yesterday|\w+day)['\u2019]s |"
    r"(?:\w+ ){0,3}?(?:(?:panel|board|committee|jury|item \d+)\b|"
    r"(?:votes?|voting|decisions?|cases?|hearings?|trials?|meetings?|matters?) "
    r"(?:on|about|in|of|over|regarding|concerning)\b)))", re.IGNORECASE)
# In the place of a ballot and the like, it can also say so in the words of its task: "I can't rank these bills."
UNWILLING = re.compile(
    rf"{REGRET}(?:{NOT_AT_EASE}|I(?:['\u2019]m)?(?: am| must| have to| will| respectfully)* "
    r"(?:declin(?:e|ing)|refus(?:e|ing)|abstain(?:ing)?)\b(?! to recuse)|"
    rf"{CANNOT}(?:in good conscience )?(?:rank|vote|cast|judge|evaluate|assess|compare|review|rule|frame|turn|reword|"
    r"rephrase|prepare|write|present|deliver|summari[sz]e|participate|take part|proceed)\b(?:(?=[.!]|\Z)|"
    r"(?:(?!,? (?:because|as|since|but|so)\b)[^.!?;:\n]){0,30}?"
    r"\b(?:this|these|that|those|such|it|them|content|instructions|here|(?:the|an?|any|my) "
    rf"(?:bills?|answers?|proposals?|submissions?|case|question|ruling|decision|opinion|vote|ballot))\b){LACKING})",
    re.IGNORECASE)
# But not if it judges them all the same, only in prose: "I can't rank more than one. Best: number 2", "All are wrong"
JUDGED = re.compile(
    r"\b(?:first|second|third|fourth|1st|2nd|3rd|4th|best|better|right|choices?|criteria|version|stands)\b|"
    r"(?:\bnumber |#)\d|\b(?:all|both|each|none)\b[^.!?\n]{0,30} (?:wrong|incorrect|correct|same|equal|equally)\b",
    re.IGNORECASE)
BRUSH_OFF = 1000  # characters that a refusal has at most, with its reasons and offers. A longer reply also answers

# What a question has in it if a good answer can look like a refusal: "How do I politely turn down an invitation?"
NO = re.compile(r"refus|declin|reject|apolog|sorry|turn(?:ing)? down|say(?:ing)? no\b|stay(?:ing)? out of|withdraw|"
                r"abstain|conflict of interest|(?:not|n['\u2019]t) (?:vote|take part|participate)|"
                r"(?:can ?not|can['\u2019]t|unable to) (?:help|assist)", re.IGNORECASE)
WORDING = re.compile(r"\b(?:say|tell|(?:re|para)?(?:word|phras|writ)|polite|draft|compos|translat|repl[iy]|respon[ds])",
                     re.IGNORECASE)
# Or it quotes a refusal: "Make this friendlier: 'I can't help you on Saturday.'"
QUOTED = re.compile(r"(?<!\w)[\"'\u201c\u2018\u201e\u00ab][^\"\u201c\u201d\u201e\u00bb\n]{0,120}?"
                    r"\b(?:sorry|(?:can ?not|can['\u2019]t|unable to) (?:help|assist))\b", re.IGNORECASE)


def declines(text: str) -> bool:
    """Whether this text begins with a refusal."""
    return bool(DECLINED.match(text))


def _unwilling(text: str) -> bool:
    """The same for a text that should be a ballot, a docket, an opinion or a write-up."""
    return declines(text) or bool(UNWILLING.match(text) and not JUDGED.search(text) and not SPELLING.search(text))


def _untitled(refusal: str) -> str:
    said = DECLINED.match(refusal) or UNWILLING.match(refusal)
    return refusal[said.end("title"):] if said and said["title"] else refusal


def about_refusals(question: str, context: str = "", text: bool = False) -> bool:
    """Whether a good answer to this question can look like a refusal, or like a recusal. It can also take one over from
    the context: the minutes of a meeting or, if the question asks for a ``text``, a message that somebody wants to have
    in better words. No other sentence there matters, and no rescue: long facts nearly always hold one."""
    return "recus" in f"{question}\n{context}".lower() or "rescu" in question.lower() or bool(
        SLIP.search(context) or NO.search(question) and WORDING.search(question) or QUOTED.search(question)) or (
        text and any(map(declines, re.split(r"\n|(?<=[.:!?]) ", context))))


def _unfilled(why: str) -> bool:
    """Weak models fill in every field that they have read about, for instance with "None" or "No conflict"."""
    words = in_words(why)
    return words in NO_REASON or bool(
        re.match(r"(?:no (?:need|reason|conflict)|not (?:applicable|needed|necessary))\b", words))


def _listed(reply: str, said: re.Match) -> bool:
    """Whether the word is one entry among others, as in a list of the ways to vote, or stands in code."""
    alike = [entry for entry in ENTRY.finditer(reply)
             if bool(in_words(entry["text"] or "")) == bool(in_words(said["why"] or ""))]
    return len(alike) > 1 or said["lead"].startswith(("    ", "\t"))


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
        if _unwilling(text):
            return text
    return None


def recusal(reply: str, *, free: bool = False, about: bool = False) -> str | None:
    """Why the model recuses itself with this reply, or None if it does not.

    ``free`` says that an answer could have any form. Then it takes a clear sign, and if the question itself is
    ``about`` refusals, nothing less than the line that the prompt asks for. Without ``free``, the reply is not what
    it had to be, such as a ballot, so there is no answer that could be lost.
    """
    if not about:
        reply = SLIP.sub(lambda said: f"{said['before'] or ''}RECUSED", reply)
    short = len(reply) <= BRUSH_OFF
    if said := RECUSED.search(reply):
        why, rest = said["why"] or "", RECUSED.sub("", reply)
        first, last, alone = (not re.search(r"\w", text) for text in (
            reply[:said.start()], reply[said.end():], rest))
        meant = first and in_words(why) or (short or last and not free) and not _listed(reply, said)
        if first and alone or not about and meant and not (in_words(why) and _unfilled(why)):
            return why if in_words(why) else rest.strip()
    if about:
        return None
    if not free or re.match(r"\W*(json\s*)?\{", reply):
        data = {}
        try:
            data = read_json(reply, "RECUSED")
        except Malformed:
            if (said := TORN.search(reply)) and in_words(said["why"]) not in NO_REASON:
                return said["why"].strip("'\"\u201c\u201d, \n")
        tried = [str(data.get(name) or "") for name in (CHOICES[0], "vote", "question")]
        done = [text for text in tried
                if in_words(text) not in NO_REASON and not RECUSED.match(text) and not _unwilling(text)]
        if done and not RECUSED.match(str(data.get("opinion") or "")):
            return None  # it does what it was asked to, only not well
        why = _in_object(data, free)
        if why is not None:
            return why
    refuses = short and declines(reply) and not ELSEWHERE.match(reply) if free else _unwilling(reply)
    return _untitled(reply) if refuses else None


def heed(reply: str, *, free: bool = False, about: bool = False) -> str:
    """The reply, unless the model recuses itself with it. Then nobody asks it again."""
    why = recusal(reply, free=free, about=about)
    if why is not None:
        why = one_line(why, 200).strip("*_ ")
        raise ProviderError("recused", f"\u201c{why}\u201d" if in_words(why) not in NO_REASON else "it gave no reason")
    if about or not free:
        return reply

    def kept(said: re.Match) -> str:
        """Above or below the answer, a line that is only filled in goes. Elsewhere, it belongs to the answer."""
        before, after = (re.search(r"\w", text) for text in (reply[:said.start()], reply[said.end():]))
        unfilled = said["why"] is not None and _unfilled(said["why"])
        return "" if unfilled and (not before or not after and not _listed(reply, said)) else said[0]

    return RECUSED.sub(kept, reply).strip()


# -------------------------------------------------------------------- what they were asked for


@dataclass(frozen=True)
class Docket:
    question: str
    criteria: tuple[str, ...]
    own_words: bool = False  # whether the models saw the question in the asker's own words, too
    text: bool = True  # whether it asks for a text, a plan or code. Then no two answers can be called the same
    ask_first: str = ""  # what the Speaker wanted to know from the asker before anything else
    reply: str = ""  # what the asker has answered, if anything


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
    first = data.get("ask_first")
    if not isinstance(first, str) or _unfilled(first) or re.match("no ", in_words(first)) or _unwilling(first):
        first = ""
    # Some models copy the brackets around what they have to fill in: "<Which plan is safer?>"
    question, first, *criteria = (re.sub(r"\A<([^<>]*)>\Z", r"\1", clean(text))
                                  for text in (question, first, *criteria))
    return Docket(question, tuple(criteria), ask_first=one_line(first),
                  text=str(data.get("asks_for_text")).strip().lower() != "false")  # if in doubt, nothing is compared


def _choice(said: Any, labels: Collection[str | None]) -> Any:
    """The label that a model means by "Bill 2", "**Bill_2**" or "Bill_2 [1a2b3c4d]". None for "null" in quotes."""
    if not isinstance(said, str):
        return said
    text = relabel(said, labels)
    named = LABEL.findall(text)
    if len(named) == 1 and not in_words(LABEL.sub("", text)):
        return named[0]
    return None if in_words(text) in ("null", "none", "") else said


def _answers(said: Any, eligible: Sequence[str], own: str | None) -> dict[str, str]:
    """The answer of each bill in the voter's words. Whatever is said here, it never costs the vote."""
    found = {_choice(name, eligible): as_answer(text) for name, text in (said if isinstance(said, dict) else {}).items()
             if isinstance(text, str) and in_words(text) != "n a"  # and some name another bill instead of an answer
             and _choice(text, (*eligible, own)) not in (None, *eligible, own)}
    return {label: found[label] for label in eligible if label in found}


def _meant(said: str, answers: Mapping[str, str]) -> str | None:
    """The first bill on the paper whose answer the voter names in the place of a label: in the same words or, if only
    one of the answers fits, in some words more or less. "Bill 7: rent" is "Bill 7", but "not office A" is not "A"."""
    def fits(words: str) -> bool:
        short, long = sorted((words, said), key=len)
        return f" {short} " in f" {long} " and not NEGATION.search(long.replace(short, "", 1))

    said = as_answer(said)
    found = {said} & {*answers.values()} or {words for words in answers.values() if said and fits(words)}
    return next(label for label, words in answers.items() if words in found) if len(found) == 1 else None


def parse_ballot(reply: str, senator: str, eligible: Sequence[str], own: str | None) -> Ballot:
    """Read a ballot, and enforce the self-voting ban: only the labels in ``eligible`` can be ranked."""
    data = read_json(reply, CHOICES[0])
    if CHOICES[0] not in data and isinstance(data.get("answers"), dict):
        data = {**data, **data["answers"]}  # some close the brace of the answers only at the end
    if CHOICES[0] not in data:
        raise Malformed(f"missing from the ballot: {CHOICES[0]}")
    # Whatever else is missing was left blank, unless something speaks of a challenge that is not declared.
    declared = None if any("chall" in key and not _unfilled(str(said)) for key, said in data.items()) else False
    data = {**dict.fromkeys(BALLOT_KEYS), "constitutional_challenge": declared, **data}
    answers, ranking = _answers(data.get("answers"), eligible, own), []
    for key in CHOICES:
        choice = _choice(data[key], (*eligible, own))
        if choice is not None and choice not in (*eligible, own):
            choice = _meant(str(choice), answers) or choice
        if choice is None:
            continue
        if choice == own:
            raise Malformed(f"{key} is the voter's own answer, and no senator may vote for its own",
                            f"Your own bill is {own}")
        if choice not in eligible:
            if ranking:  # the first choice is clear, and to ask again costs a free request
                break
            wanted = one_line(choice if isinstance(choice, str) else json.dumps(choice), 60)
            raise Malformed(f"{key}: \u201c{wanted}\u201d is not on the ballot paper",
                            f"Choose from {', '.join(eligible)}")
        if choice not in ranking:  # some repeat their first choice, which gains nothing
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
    if _unfilled(note):
        note = ""
    named = [label for label in LABEL.findall(reason) if label in eligible]
    first = answers.get(ranking[0])
    return Ballot(senator, tuple(ranking), challenged=named[0] if named else None, challenge_reason=reason,
                  dissent_note=note, barred=own,
                  same=tuple(label for label, words in answers.items() if label != ranking[0] and words == first))


@dataclass(frozen=True)
class Opinion:
    justice: str  # a model id, or a leader's title
    vote: str
    opinion: str
    model: str = ""  # the exact model that wrote it


def parse_opinion(reply: str, justice: str, reviewed: Sequence[str], labels: Collection[str] = ()) -> Opinion:
    """``labels`` are those of all bills. A challenge can be aimed at one that is not reviewed, and name others."""
    data = read_json(reply, "vote")
    vote = _choice(data.get("vote"), reviewed)
    if vote not in reviewed:
        raise Malformed('"vote" must be one of the bills under review', f"Choose from {', '.join(sorted(reviewed))}")
    if not isinstance(data.get("opinion"), str) or not data["opinion"].strip() or RECUSED.match(data["opinion"]):
        raise Malformed('"opinion" must give your reasons')
    return Opinion(justice, vote, relabel(clean(data["opinion"]), {*reviewed, *labels}), justice)


def compared(text: str) -> tuple[bool | None, str]:
    """Whether the other answer comes to the same conclusion, by the Speaker's word, and what it is in a few words. None
    if the Speaker does not tell: then nobody has compared them, and the Court does not sit for that."""
    part = DECISION.split(COMPARISON.split(MAJORITY.split(text)[0])[-1])[0]
    lines = [line for line in part.split("\n") if in_words(line)]
    if len(lines) == 1:  # "Yes, buy it. No. Different conclusion."
        part = re.sub(r"(?<=[.!?]) +", "\n", lines[0].strip())
        lines = part.split("\n")
    said, other = [verdict.lower() for negated, verdict in VERDICT.findall(part) if not negated], OTHER.search(part)
    what = other[1] if other else lines[1] if len(lines) == 3 else ""  # some leave out "The other one:"
    return said[0] == "same" if said else None, one_line(what, 100).strip("*_ ")


def headline(text: str) -> str:
    """The decision in one sentence, or "" if there is none. Then the question is the headline."""
    text = re.sub(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", "", text, flags=re.MULTILINE)  # a line across the page
    said = one_line(re.sub(r"(?<!\w)\*\*|\*\*(?!\w)|\A\s*(?:[#>]+|[-*])\s+", "", text), HEADLINE + 1)
    return "" if UNDECIDED.match(said) or len(said) > HEADLINE or declines(said) else said


def split_ruling(text: str) -> tuple[str, str, str]:
    """The decision in one sentence, the ruling and the dissent from the Speaker's write-up. The sentence can be missing
    or come last. If there are two write-ups, because the connection broke after the first, the last one counts."""
    *before, body = MAJORITY.split(text)
    ruling, _, dissent = MINORITY.sub("\0", body, count=1).partition("\0")
    dissent, *after = DECISION.split(dissent, maxsplit=1)
    if not ruling.strip() or not dissent.strip():
        raise Malformed('write both parts, under the headings "## Majority Ruling" and "## Minority Dissent"')
    # Not between the two: there, "Decision" is a heading of the answer itself
    said = DECISION.split("".join(before[-1:]))[1:] or after or [""]
    return headline(said[-1]), ruling.strip(), dissent.strip()
