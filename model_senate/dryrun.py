"""A dry run: the whole procedure with scripted models. It needs no key, no login and no network, and costs nothing.

Only the models are scripted. The whip reads a catalogue, the OpenRouter client paces its calls and handles their
errors, every ballot is checked, and the ledger keeps the merit, in a file of its own. The families and their models
are fictional. Time is simulated, so that nobody has to wait for the pacer.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from . import prompts
from .chamber import Chamber
from .config import LEADERS, ConstitutionConfig
from .ledger import Ledger
from .providers import OpenRouter
from .whip import Pacer

SEATS = 7  # fewer than there are families, so that the bench has candidates for the midterms
NOTICE = "Dry run: every model is scripted, nothing leaves this machine, and the live ledger is not touched."

SCENARIOS = {
    "consensus": "one senator is rate-limited, one votes for its own bill, and the floor still passes a bill",
    "challenge": "the leading bill contains an error, a senator challenges it, and its author has to recuse itself",
    "congestion": "most free endpoints are rate-limited, so there is no quorum",
}

# model -> the plan that it proposes, by the first word of its bill
PLANS = {
    "northwind/compass-300b:free": ("Prototype", "Build a rough version of each option in one week and compare them. "
                                                 "Assumption: a rough version is enough to show the difference."),
    "contoso/harbor-large:free": ("Stepwise", "Take the smallest step that can be undone, measure it for a month, and "
                                              "decide about the rest with the numbers. Assumption: a step can be "
                                              "undone within a day."),
    "litware/quill-120b:free": ("Wait", "Change nothing until there is a measured problem. Uncertain: whether waiting "
                                        "makes a later change dearer."),
    "fabrikam/loom-70b:free": ("Ask", "Interview the five people who are most affected, then choose what removes "
                                      "their biggest obstacle."),
    "tailspin/glider-32b:free": ("Buy", "Buy a finished product and spend the time saved on what only you can do."),
    "proseware/stanza-24b:free": ("Deadline", "Set a date, list what must work on that date, and drop the rest."),
    "wingtip/aero-12b:free": ("Copy", "Copy the choice of a comparable team that has lived with it for two years."),
    "woodgrove/ledger-8b:free": ("Budget", "Fix the budget first and take the best option that it pays for."),
    "adatum/abacus-3b:free": ("Coin", "The options are close, so choose one now and review it in a quarter."),
    "northwind/compass-30b:free": ("Sketch", "Draw both end states on one page and choose the one that is easier to "
                                             "explain."),
}
FLAWED = ("Sprint", "Change all six parts at once. At two weeks for each part, one after the other, everything is done "
                    "in ten weeks, well before the eleven-week deadline.")
FLAW = "six parts at two weeks each take twelve weeks, not ten, so the plan misses the eleven-week deadline."
EXCLUDED = ("openai/gpt-scripted:free", "google/gemma-scripted:free", "litware/quill-embed:free")

LEADER = "contoso/harbor-large:free"  # its bill leads the vote in every scenario
RATE_LIMITED, SELF_VOTER, CHALLENGER = (
    "tailspin/glider-32b:free", "fabrikam/loom-70b:free", "litware/quill-120b:free")
STILL_ANSWERING = ("contoso/harbor-large:free", "litware/quill-120b:free", "northwind/compass-300b:free")  # congestion

PRINTED = re.compile(r"^===== (?P<title>[^\[\n]+) \[(?P<key>\w+)\] =====\n(?P<body>.*?)\n===== end of (?P=title) "
                     r"\[(?P=key)\] =====$", re.MULTILINE | re.DOTALL)


def printed(user: str) -> list[tuple[str, str]]:
    """The titles and texts that a prompt prints between fences."""
    return [(match["title"], match["body"]) for match in PRINTED.finditer(user)]


def catalogue() -> list[dict[str, Any]]:
    """An OpenRouter model list."""
    return [{"id": model_id, "name": model_id, "created": 1_790_000_000 - place, "context_length": 131_072,
             "architecture": {"input_modalities": ["text"], "output_modalities": ["text"], "tokenizer": "Other"},
             "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": ["max_tokens", "response_format"]}
            for place, model_id in enumerate((*PLANS, *EXCLUDED))]


class SimulatedTime:
    def __init__(self, start: datetime):
        self._moment = start

    def now(self) -> datetime:
        return self._moment

    def time(self) -> float:
        return self._moment.timestamp()

    def sleep(self, seconds: float) -> None:
        self._moment += timedelta(seconds=seconds)


@dataclass
class ScriptedOpenRouter:
    """Stands in for the network: takes the client's HTTP requests and answers them in OpenRouter's format."""

    scenario: str

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> tuple[int, bytes]:
        if url.endswith("/models"):
            return 200, json.dumps({"data": catalogue()}).encode()
        if url.endswith("/key"):
            return 200, b'{"data": {"free_model_daily_requests": {"used": 0, "limit": 1000, "remaining": 1000}}}'
        request = json.loads(body)
        model, (system, user) = request["model"], (message["content"] for message in request["messages"])
        limited = model not in STILL_ANSWERING if self.scenario == "congestion" else model == RATE_LIMITED
        if limited:
            return 429, json.dumps({"error": {"code": 429, "message": "Rate limit exceeded", "metadata": {
                "limit_source": "upstream_provider_shared_pool", "provider_name": "scripted"}}}).encode()
        reply = {"finish_reason": "stop", "message": {"role": "assistant", "content": self.reply(model, system, user)}}
        return 200, json.dumps({"choices": [reply], "usage": {"cost": 0}}).encode()

    def reply(self, model: str, system: str, user: str) -> str:
        if system == prompts.VOTE:
            return json.dumps(self.ballot(model, user))
        if system == prompts.REVIEW:
            return json.dumps(opinion(user, sound=model != CHALLENGER))
        name, text = FLAWED if self.scenario == "challenge" and model == LEADER else PLANS[model]
        return f"{name}. {text}"

    def ballot(self, model: str, user: str) -> dict[str, Any]:
        """Rank the plans in a fixed order. The labels are random, so a scripted senator has to read its paper too."""
        plans = {body.split(".")[0]: label for label, body in printed(user)}
        taste = ("Prototype", "Wait") if model == CHALLENGER else ("Stepwise", "Sprint", "Prototype", "Wait")
        choices = [plans[plan] for plan in (*taste, *plans) if plan in plans]
        choices = [*dict.fromkeys(choices), None, None, None][:3]
        if model == SELF_VOTER and "previous reply was rejected" not in user:
            choices[0] = re.search(r"Your own bill is (\w+)", user)[1]
        challenge = f"{plans['Sprint']}: {FLAW}" if model == CHALLENGER and "Sprint" in plans else ""
        return {"1st_choice": choices[0], "2nd_choice": choices[1], "3rd_choice": choices[2],
                "constitutional_challenge": bool(challenge), "challenge_reason": challenge,
                "dissent_note": "The leading plans do not say who decides when the numbers are unclear."
                if model == CHALLENGER else ""}


def opinion(user: str, *, sound: bool) -> dict[str, str]:
    """A justice's vote: against a bill whose challenge is right, unless this justice is scripted to dissent."""
    texts = dict(printed(user))
    bills = {label: body.split(".")[0] for label, body in texts.items() if label.startswith("Bill_")}
    flawed = next((label for label, plan in bills.items() if plan == "Sprint"), None)
    if flawed and sound:
        other = next(label for label in bills if label != flawed)
        return {"vote": other, "opinion": f"The challenge is right: {FLAW} The other plan has no such error."}
    vote = flawed or next((label for label, plan in bills.items() if plan == "Stepwise"), next(iter(bills)))
    return {"vote": vote, "opinion": "This plan names its assumption, and it can be corrected if that proves wrong."}


@dataclass
class ScriptedLeader:
    name: str

    def missing(self) -> str:
        return ""

    def complete(self, system: str, user: str, *, court: bool = False) -> str:
        if system == prompts.FRAME:
            question = re.search(r"<question>\n(.*?)\n</question>", user, re.DOTALL)[1]
            return json.dumps({"question": question, "criteria": [
                "Its figures and its reasoning hold", "It can be carried out with what the asker has",
                "It says what it assumes and what is uncertain"]})
        if system == prompts.REVIEW:
            return json.dumps(opinion(user, sound=self.name != "gemini"))

        def quote(*titles: str) -> str:
            texts = dict.fromkeys(re.sub(r"\bBill_\d+: ", "", text) for title, text in printed(user) if title in titles)
            return "[scripted] " + ("\n\n".join(texts) or "None recorded.")

        return (f"## Majority Ruling\n\n{quote('Winning bill', prompts.MAJORITY_OPINIONS)}\n\n"
                f"## Minority Dissent\n\n{quote(prompts.MINORITY_OPINIONS, prompts.OBJECTIONS)}")


def open_dry_run(config: ConstitutionConfig, db_path: str | Path, scenario: str,
                 start: datetime | None = None) -> Chamber:
    """A senate of scripted models. The rules are the constitution's, except that at most SEATS senators sit."""
    config = replace(config, max_seats=min(config.max_seats, SEATS))
    ledger = Ledger(db_path, dry_run=True)
    # The last dry run may have ended, by its own clock, later than now.
    clock = SimulatedTime(max(start or datetime.now(timezone.utc),
                              datetime.fromtimestamp(ledger.booked_until(), timezone.utc)))
    floor = OpenRouter(config, Pacer(ledger, config, clock=clock.time, sleep=clock.sleep), "scripted",
                       send=ScriptedOpenRouter(scenario))
    return Chamber(config, ledger, floor, {name: ScriptedLeader(name) for name in LEADERS}, now=clock.now,
                   clock=clock.time, rng=random.Random(scenario), workers=1)
