"""A dry run: the whole procedure with scripted models. It needs no key, no login and no network, and costs nothing.

Only the models and the network are scripted. The whip reads the catalogues of three hosts, their clients pace the calls
and handle the errors, every ballot is checked, and the ledger keeps the merit, in a file of its own. The families and
their models are fictional. Time is simulated, so that nobody has to wait for the pacer.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import prompts
from .chamber import Chamber
from .config import LEADERS, ConstitutionConfig, Quarter
from .hosts import Floor, Nvidia, Vercel
from .ledger import OPENROUTER, Ledger
from .providers import Leader, OpenRouter, ProviderError, Reply
from .whip import host_of

SEATS = 7  # fewer than there are families, so that the bench has candidates for the midterms
NOTICE = "Dry run: every model is scripted, nothing leaves this machine, and the live ledger is not touched."

SCENARIOS = {
    "consensus": "one senator is rate-limited, one votes for its own bill, and the floor still passes a bill",
    "challenge": "the Speaker asks back first, then the leading bill contains an error, a senator challenges it, and "
                 "its author has to recuse itself",
    "disagreement": "a strong model that is asked alone says something else than the senate, and the Court decides",
    "recusal": "the Speaker and a senator recuse themselves because of safeguards, and others take their places",
    "congestion": "most free endpoints are rate-limited, so there is no quorum",
}
IN_TURN = "in turn"  # all but the last of them, one with every question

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
    "proseware/stanza-24b@nvidia": ("Deadline", "Set a date, list what must work on that date, and drop the rest."),
    "wingtip/aero-12b@vercel": ("Copy", "Copy the choice of a comparable team that has lived with it for two years."),
    "woodgrove/ledger-8b@nvidia": ("Budget", "Fix the budget first and take the best option that it pays for."),
    "adatum/abacus-3b:free": ("Coin", "The options are close, so choose one now and review it in a quarter."),
    "northwind/compass-30b:free": ("Sketch", "Draw both end states on one page and choose the one that is easier to "
                                             "explain."),
}
FLAWED = ("Sprint", "Change all six parts at once. At two weeks for each part, one after the other, everything is done "
                    "in ten weeks, well before the eleven-week deadline.")
SMALL = "Start small"
IN_SHORT = {"Stepwise": SMALL, "Prototype": SMALL, "Hire": "Hire somebody for it"}  # two come to the same conclusion
ALONE = ("Stepwise", "Begin with the part that can be undone, and look at the numbers after a month. Assumption: one "
                     "part can be changed without the others.")
OTHERWISE = ("Hire", "Have somebody do all of it who has done it before, at a fixed price. Assumption: the budget "
                     "allows for that.")
FLAW = "six parts at two weeks each take twelve weeks, not ten, so the plan misses the eleven-week deadline."
EXCLUDED = ("openai/gpt-scripted:free", "google/gemma-scripted:free", "litware/quill-embed:free")

# Who plays which part, for as long as it has a seat. The bill of the leader leads the vote in every scenario. The
# self-voter also dissents on the Court, and the rate-limited one recuses itself instead where the scenario says so.
LEADER, CHALLENGER, SELF_VOTER, RATE_LIMITED = PARTS = (
    "contoso/harbor-large:free", "litware/quill-120b:free", "fabrikam/loom-70b:free", "tailspin/glider-32b:free")

PRINTED = re.compile(r"^===== (?P<title>[^\[\n]+) \[(?P<key>\w+)\] =====\n(?P<body>.*?)\n===== end of (?P=title) "
                     r"\[(?P=key)\] =====$", re.MULTILINE | re.DOTALL)


def printed(user: str) -> list[tuple[str, str]]:
    """The titles and texts that a prompt prints between fences."""
    return [(match["title"], match["body"]) for match in PRINTED.finditer(user)]


def title(model_id: str) -> str:
    """What OpenRouter would call this model: "Northwind: Compass 300B (free)"."""
    lab, _, model = re.sub(r"[@:]\w+$", "", model_id).replace("-", " ").title().partition("/")
    return f"{lab}: {model}" + " (free)" * model_id.endswith(":free")


def catalogue() -> list[dict[str, Any]]:
    """An OpenRouter model list. What the other hosts offer for nothing costs money there."""
    return [{"id": model_id.partition("@")[0], "name": title(model_id), "created": 1_790_000_000 - place,
             "context_length": 131_072,
             "architecture": {"input_modalities": ["text"], "output_modalities": ["text"], "tokenizer": "Other"},
             "pricing": dict.fromkeys(("prompt", "completion"), "0" if model_id.endswith(":free") else "0.000001"),
             "supported_parameters": ["max_tokens", "response_format"]}
            for place, model_id in enumerate((*PLANS, *EXCLUDED))]


class SimulatedTime:
    """With a ``pace``, that share of every simulated second passes in reality too, so that people can watch."""

    def __init__(self, start: datetime, pace: float = 0.0):
        self._moment = start
        self._pace = pace

    def now(self) -> datetime:
        return self._moment

    def time(self) -> float:
        return self._moment.timestamp()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds * self._pace)
        self._moment += timedelta(seconds=seconds)


@dataclass
class Script:
    """Which scenario the session that is under way follows."""

    chosen: str  # one of them, or IN_TURN
    ledger: Ledger

    @property
    def scenario(self) -> str:
        if self.chosen != IN_TURN:
            return self.chosen
        latest = self.ledger.recent_sessions(1)
        return [*SCENARIOS][(latest[0]["id"] if latest else 0) % (len(SCENARIOS) - 1)]


@dataclass
class ScriptedNetwork:
    """Stands in for the network: takes the clients' HTTP requests and answers each in its host's format."""

    script: Script

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> tuple[int, bytes]:
        if method == "GET":
            found = self.document(url)
            return 200, found.encode() if isinstance(found, str) else json.dumps(found).encode()
        request = json.loads(body)
        suffix = "@nvidia" if url.startswith(Nvidia.API) else "@vercel" if url.startswith(Vercel.API) else ""
        model, (system, user) = request["model"] + suffix, (message["content"] for message in request["messages"])
        seated = [seat.model_id for seat in self.script.ledger.seats() if seat.status == "active"]
        cast, scenario = recast(seated), self.script.scenario
        if scenario == "congestion":
            limited = model not in seated[:len(seated) // 2]  # half of a senate is no quorum
        else:
            limited = model == cast[RATE_LIMITED] and scenario != "recusal"
        if limited:
            return 429, json.dumps({"error": {"code": 429, "message": "Rate limit exceeded", "metadata": {
                "limit_source": "upstream_provider_shared_pool", "provider_name": "scripted"}}}).encode()
        reply = {"finish_reason": "stop",
                 "message": {"role": "assistant", "content": self.reply(scenario, model, cast, system, user)}}
        return 200, json.dumps({"choices": [reply], "usage": {"cost": 0.002 if suffix == "@vercel" else 0}}).encode()

    @staticmethod
    def document(url: str) -> Any:
        """What a host publishes at this address."""
        offers = {host: [model_id.partition("@")[0] for model_id in PLANS if host_of(model_id) == host]
                  for host in ("nvidia", "vercel")}
        price = {"prompt": "0.0000002", "completion": "0.0000004"}
        if url == f"{OpenRouter.API}/models":
            return {"data": catalogue()}
        if url == f"{OpenRouter.API}/key":
            return {"data": {"free_model_daily_requests": {"used": 0, "limit": 1000, "remaining": 1000}}}
        if url == f"{Nvidia.API}/models":
            return {"data": [{"id": model_id} for model_id in offers["nvidia"]]}
        if url.endswith("/spec"):
            return {"attributes": {"specifications": {"contextLength": 131_072}}}
        if url.startswith(Nvidia.CATALOGUE):
            return {"results": [{"groupValue": "ENDPOINT", "resources": [{"name": name, "labels": [
                {"key": "publisher", "unresolvedValues": [lab]},
                {"key": "general", "unresolvedValues": ["nim_type_preview"]}]}
                for lab, name in (model_id.split("/") for model_id in offers["nvidia"])]}]}
        if url == Vercel.SHOP:
            others = [f"scripted/other-{number}" for number in range(100)]
            return "".join(f'"copyString":"{model_id}","availableToFreeTier":{json.dumps(model_id not in others)}'
                           for model_id in (*others, *offers["vercel"]))
        if url == f"{Vercel.API}/models":
            return {"data": [{"id": model_id, "type": "language", "context_window": 131_072,
                              "modalities": {"input": ["text"], "output": ["text"]},
                              "pricing": {"input": price["prompt"], "output": price["completion"]},
                              "supported_parameters": ["max_tokens", "response_format"]}
                             for model_id in offers["vercel"]]}
        if url.endswith("/endpoints"):
            return {"data": {"endpoints": [{"provider_name": "scripted", "has_no_training": True, "pricing": price}]}}
        return {"balance": "5.00", "total_used": "0"}

    @staticmethod
    def reply(scenario: str, model: str, cast: Mapping[str, str], system: str, user: str) -> str:
        if scenario == "recusal" and model == cast[RATE_LIMITED]:
            return "RECUSED: my safety rules do not allow me to advise on this"
        if system == prompts.VOTE:
            return json.dumps(ballot(model, cast, user))
        if system == prompts.REVIEW:
            return json.dumps(opinion(user, sound=model != cast[SELF_VOTER]))
        name, text = FLAWED if scenario == "challenge" and model == cast[LEADER] else PLANS[model]
        return f"{name}. {text}"


def recast(seated: Sequence[str]) -> dict[str, str]:
    """Who plays each part now. A model that has lost its seat leaves its part to one that has a seat but no part."""
    understudies = iter([model for model in seated if model not in PARTS])
    return {model: model if model in seated else next(understudies, model) for model in PARTS}


def ballot(model: str, cast: Mapping[str, str], user: str) -> dict[str, Any]:
    """Rank the plans in a fixed order. The labels are random, so a scripted senator has to read its paper too."""
    plans = {body.split(".")[0]: label for label, body in printed(user)}
    taste = ("Prototype", "Wait") if model == cast[CHALLENGER] else ("Sprint", PLANS[cast[LEADER]][0], "Prototype")
    choices = [plans[plan] for plan in (*taste, *plans) if plan in plans]
    choices = [*dict.fromkeys(choices), None, None, None][:3]
    if model == cast[SELF_VOTER] and "previous reply was rejected" not in user:
        choices[0] = re.search(r"Your own bill is (\w+)", user)[1]
    challenge = f"{plans['Sprint']}: {FLAW}" if model == cast[CHALLENGER] and "Sprint" in plans else ""
    return {"answers": {label: IN_SHORT.get(plan, plan) for plan, label in plans.items()},
            "1st_choice": choices[0], "2nd_choice": choices[1], "3rd_choice": choices[2],
            "constitutional_challenge": bool(challenge), "challenge_reason": challenge,
            "dissent_note": "The leading plans do not say who decides when the numbers are unclear."
            if model == cast[CHALLENGER] else ""}


def opinion(user: str, *, sound: bool) -> dict[str, str]:
    """A justice's vote: against a bill whose challenge is right, unless this justice is scripted to dissent."""
    bills = {title: body.split(".")[0] for title, body in printed(user) if title.startswith("Bill_")}
    flawed = next((label for label, plan in bills.items() if plan == "Sprint"), None)
    others = [label for label in bills if label != flawed]
    if flawed and others and sound:
        return {"vote": others[0], "opinion": f"The challenge is right: {FLAW} The other plan has no such error."}
    if flawed:
        return {"vote": flawed, "opinion": "The sum is wrong, but a week's delay costs less than a decision put off."}
    if OTHERWISE[0] in bills.values() and not sound:
        return {"vote": next(label for label, plan in bills.items() if plan == OTHERWISE[0]),
                "opinion": "A month of measuring costs time as well, and a fixed price leaves no surprise."}
    vote = next((label for label, plan in bills.items() if IN_SHORT.get(plan) == SMALL), next(iter(bills)))
    return {"vote": vote, "opinion": "This plan can be corrected at little cost if its assumption proves wrong."}


@dataclass
class ScriptedLeader(Leader):
    name: str
    script: Script
    speaker: Callable[[], str]  # the name of this quarter's Speaker

    @property
    def SEARCHES(self) -> bool:
        return self.name != "gemini"

    def missing(self) -> str:
        return ""

    def model(self, *, court: bool = False) -> str:
        return f"{self.name}-scripted"

    def complete(self, system: str, user: str, *, court: bool = False, search: bool = False) -> Reply:
        if search:
            return Reply("- [scripted] A rough version of a plan takes a week on average (December 2026), "
                         "https://example.org/plans\n"
                         "- [scripted] Fixed prices have risen by 4% in a year (November 2026), "
                         "https://example.com/prices",
                         self.model())
        if system == prompts.FOLLOW_UP:  # by now, the scenario is the next session's
            return Reply("[scripted] It won because its first step can be undone within a day. If yours cannot, the "
                         "dissent weighs more than it seems.", self.model())
        if self.script.scenario == "recusal" and self.name == self.speaker():
            raise ProviderError("recused", "its provider would have a smaller model answer this question instead")
        return Reply(self.reply(system, user), self.model())

    def reply(self, system: str, user: str) -> str:
        if system == prompts.FRAME:
            question = re.search(r"<question>\n(.*?)\n</question>", user, re.DOTALL)[1]
            return json.dumps({"question": question, "criteria": [
                "Its figures and its reasoning hold", "It can be carried out with what the asker has",
                "It says what it assumes and what is uncertain"], "asks_for_text": False,
                "ask_first": "In how many weeks must it be done?" if self.script.scenario == "challenge" else ""})
        if system == prompts.REVIEW:
            return json.dumps(opinion(user, sound=self.name != "gemini" or self.script.scenario == "disagreement"))
        if system.startswith(prompts.ALONE):
            return ". ".join(OTHERWISE if self.script.scenario == "disagreement" else ALONE)

        def quote(*titles: str) -> str:
            texts = dict.fromkeys(re.sub(r"\bBill_\d+: ", "", text) for title, text in printed(user) if title in titles)
            return "[scripted] " + ("\n\n".join(texts) or "None recorded.")

        texts = dict(printed(user))
        said, *other = [IN_SHORT.get(plan := text.partition(".")[0], plan)
                        for title, text in texts.items() if title in ("Winning bill", "Another answer, for comparison")]
        comparison = f"## Comparison\n\nThe senate: {said}\nThe other one: {other[0]}\n" + (
            "Same" if other == [said] else "Different") + " conclusion.\n\n" if other else ""
        return (f"{comparison}## Decision\n\n{re.match(r'\w+[.] (.+?[.])', texts['Winning bill'])[1]}\n\n"
                f"## Majority Ruling\n\n{quote('Winning bill', prompts.MAJORITY_OPINIONS)}\n\n"
                f"## Minority Dissent\n\n{quote(prompts.MINORITY_OPINIONS, prompts.OBJECTIONS)}")


def open_dry_run(config: ConstitutionConfig, db_path: str | Path, scenario: str, start: datetime | None = None,
                 pace: float = 0.0) -> Chamber:
    """A senate of scripted models. The rules are the constitution's, except that at most SEATS senators sit and that
    requests to nobody do not run out."""
    config = replace(config, max_seats=min(config.max_seats, SEATS), openrouter_daily_requests=10**9)
    ledger = Ledger(db_path, dry_run=True)
    script = Script(scenario, ledger)
    # The last dry run may have ended, by its own clock, later than now.
    clock = SimulatedTime(max(start or datetime.now(timezone.utc),
                              *(datetime.fromtimestamp(ledger.booked_until(host), timezone.utc)
                                for host in config.hosts)), pace)
    for source in ("arena", "epoch", OPENROUTER):
        ledger.cache_ranking(source, [*PLANS], clock.now())
    floor = Floor(config, ledger, dict.fromkeys((OpenRouter.KEY, Nvidia.KEY, Vercel.KEY), "scripted"),
                  send=ScriptedNetwork(script), clock=clock.time, sleep=clock.sleep)
    leaders = {name: ScriptedLeader(name, script, lambda: config.speaker_for(Quarter.of(clock.now())))
               for name in LEADERS}
    return Chamber(config, ledger, floor, leaders, now=clock.now, clock=clock.time, rng=random.Random(scenario),
                   workers=1)
