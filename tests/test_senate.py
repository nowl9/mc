"""The senate's tests. They need no key, no login and no network, and they do not wait: the models, the transport and
the clock are scripted. Everything between them is the real package."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import random
import re
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import types
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model_senate import cli, dryrun, mcp_server, prompts, providers  # noqa: E402
from model_senate.chamber import Chamber, Malformed, Outcome, count_votes, parse_ballot, parse_docket  # noqa: E402
from model_senate.config import (  # noqa: E402
    LEADERS, ConfigError, ConstitutionConfig, SenateError, from_dict, load_constitution, resolve_db_path)
from model_senate.ledger import Ballot, Bill, Ledger, LedgerError, Score, Seat, SessionRecord  # noqa: E402
from model_senate.providers import ChatGPT, Claude, Gemini, OpenRouter, ProviderError  # noqa: E402
from model_senate.whip import ModelCard, Pacer, Whip, WhipError, elect, screen  # noqa: E402

KEY = "sk-or-secret"
Q4 = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)  # ChatGPT is the Speaker
HOUR = timedelta(hours=1)
FAMILIES = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
STAGES = {"frame": prompts.FRAME, "propose": prompts.PROPOSE, "vote": prompts.VOTE, "review": prompts.REVIEW,
          "write_up": prompts.WRITE_UP}
FENCED = re.compile(r"^===== (?P<title>[^\[\n]+) \[(?P<key>\w+)\] =====\n(?P<body>.*?)\n===== end of (?P=title) "
                    r"\[(?P=key)\] =====$", re.MULTILINE | re.DOTALL)


def model(family: str) -> str:
    return f"{family}/{family}-120b:free"


def title(family: str) -> str:
    return f"{family.title()} 120B"


def family(model_id: str) -> str:
    return model_id.split("/")[0]


def entry(model_id: str, **changes) -> dict:
    """A model in OpenRouter's catalogue."""
    org, slug = model_id.lstrip("~").split("/")
    return {"id": model_id, "name": f"{org.title()}: {title(org)} (free)", "created": 1_790_000_000,
            "context_length": 131_072, "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"], "tokenizer": "Other"},
            "supported_parameters": ["max_tokens", "response_format"], **changes}


def failure(code: int, message: str, **metadata) -> tuple[int, dict]:
    return code, {"error": {"code": code, "message": message, "metadata": metadata}}


RATE_LIMITED = failure(429, "Rate limit exceeded", limit_source="upstream_provider_shared_pool")
CONFIG = ConstitutionConfig()


class Clock:
    def __init__(self, moment: datetime):
        self.moment = moment

    def now(self) -> datetime:
        return self.moment

    def time(self) -> float:
        return self.moment.timestamp()

    def sleep(self, seconds: float) -> None:
        self.moment += timedelta(seconds=seconds)


@dataclass
class Call:
    stage: str
    who: str  # a family, or a leader
    at: float
    user: str
    court: bool


class ScriptedLeader:
    def __init__(self, name: str, senate: Senate):
        self.name = name
        self.senate = senate

    def missing(self) -> str:
        return self.senate.missing.get(self.name, "")

    def complete(self, system: str, user: str, *, court: bool = False) -> str:
        return self.senate.reply(self.name, system, user, court)


class Senate:
    """A chamber in which every model does what the test says, and otherwise what it is told to."""

    def __init__(self, path, *, seats: int = 7, bench: int = 0, start: datetime = Q4, workers: int = 1, seed: int = 1,
                 **rules):
        self.clock = Clock(start)
        self.catalogue = [entry(model(name)) for name in FAMILIES[:seats + bench]]
        self.config = ConstitutionConfig(**{"max_seats": seats, **rules})
        self.ledger = Ledger(path)
        pacer = Pacer(self.ledger, self.config, clock=self.clock.time, sleep=self.clock.sleep)
        self.chamber = Chamber(self.config, self.ledger, OpenRouter(self.config, pacer, KEY, send=self.send),
                               {name: ScriptedLeader(name, self) for name in LEADERS}, now=self.clock.now,
                               clock=self.clock.time, rng=random.Random(seed), workers=workers)
        self.requests: list[tuple[str, str]] = []
        self.calls: list[Call] = []
        # The script. Models are named by their family.
        self.favourites = list(FAMILIES)  # what everyone votes for, in this order
        self.votes: dict[str, list[str]] = {}  # voter -> a ranking for each attempt, such as "alpha bravo"
        self.challenges: dict[str, str] = {}  # challenger -> reason, in which "{alpha}" is the label of alpha's bill
        self.notes: dict[str, str] = {}  # voter -> dissent note
        self.opinions: dict[str, str] = {}  # justice -> the family whose bill it votes for
        self.raw: dict[tuple[str, str], list[str]] = {}  # (who, stage) -> replies that are used up first
        self.down: dict = {}  # who, or (who, stage) -> what the call fails with; a list is used up
        self.missing: dict[str, str] = {}  # leader -> why it cannot be used
        self.offline = False  # whether the catalogue cannot be fetched
        self.remaining: int | None = 1000  # free requests that OpenRouter grants today

    # ---- the transport

    def send(self, method, url, headers, body, timeout):
        self.requests.append((method, url))
        if url.endswith("/models"):
            if self.offline:
                raise OSError("no route to host")
            return 200, json.dumps({"data": self.catalogue}).encode()
        if url.endswith("/key"):
            return 200, json.dumps({"data": {"free_model_daily_requests": {"remaining": self.remaining}}}).encode()
        request = json.loads(body)
        who, (system, user) = family(request["model"]), (message["content"] for message in request["messages"])
        try:
            text = self.reply(who, system, user)
        except TimeoutError:
            self.clock.sleep(timeout)
            raise
        if not isinstance(text, str):
            return text[0], json.dumps(text[1]).encode()
        return 200, json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": text}}]}).encode()

    def reply(self, who: str, system: str, user: str, court: bool = False):
        stage = next(name for name, text in STAGES.items() if system.startswith(text))
        call = Call(stage, who, self.clock.time(), user, court)
        self.calls.append(call)
        trouble = self.down.get(who) or self.down.get((who, stage))
        if isinstance(trouble, list):
            trouble = trouble.pop(0) if trouble else None
        if isinstance(trouble, Exception):
            raise trouble
        if trouble:
            return trouble
        prepared = self.raw.get((who, stage))
        return prepared.pop(0) if prepared else getattr(self, stage)(call)

    # ---- the models

    def frame(self, call: Call) -> str:
        return json.dumps({"question": "NEUTRAL QUESTION", "criteria": ["CRITERION ONE", "CRITERION TWO"]})

    def propose(self, call: Call) -> str:
        return f"Plan {call.who[0].upper()}. Signed: {model(call.who)}, known as {title(call.who)}."

    @staticmethod
    def labels(call: Call) -> dict[str, str]:
        """Family -> label. A bill starts with "Plan A", which tells the test, but no model, that alpha wrote it."""
        names = {name[0].upper(): name for name in FAMILIES}
        found = {names[body[5]]: label for label, _, body in FENCED.findall(call.user) if label.startswith("Bill_")}
        own = re.search(r"Your own bill is (Bill_\d+)", call.user)
        return {**found, call.who: own[1]} if own else found

    def vote(self, call: Call) -> str:
        labels = self.labels(call)
        usual = " ".join([name for name in self.favourites if name in labels and name != call.who][:3])
        attempts = self.votes.get(call.who, [usual])
        ranking = attempts[min("previous reply was rejected" in call.user, len(attempts) - 1)].split()
        return ballot_json(*(labels[name] for name in ranking), note=self.notes.get(call.who, ""),
                           reason=self.challenges.get(call.who, "").format(**labels))

    def review(self, call: Call) -> str:
        labels = self.labels(call)
        choice = self.opinions.get(call.who) or next(name for name in self.favourites if name in labels)
        return json.dumps({"vote": labels[choice], "opinion": f"OPINION OF {call.who}"})

    def write_up(self, call: Call) -> str:
        texts = [(name, body) for name, _, body in FENCED.findall(call.user)]
        ruling = [body for name, body in texts if name in ("Winning bill", prompts.MAJORITY_OPINIONS)]
        dissent = [body for name, body in texts if name in (prompts.MINORITY_OPINIONS, prompts.OBJECTIONS)]
        return (f"## Majority Ruling\n\n[{call.who}] " + " ".join(ruling)
                + f"\n\n## Minority Dissent\n\n[{call.who}] " + (" ".join(dissent) or "None recorded."))

    # ---- what a test does and sees

    def ask(self, question: str = "RAW QUESTION", context: str = "") -> Outcome:
        self.calls.clear()
        return self.chamber.consult(question, context)

    def asked(self, *stages: str) -> list[str]:
        """Who was called at these stages in the latest session, in order."""
        return [call.who for call in self.calls if call.stage in stages]

    def give_merit(self, **points: int) -> None:
        """Sign that many bills by each family."""
        for name, count in points.items():
            for _ in range(count):
                self.ledger.record_session(SessionRecord(
                    self.clock.now(), self.clock.now(), "an old question", "", "ChatGPT", "floor", "", "",
                    [Bill("Bill_1", model(name), "an old bill")], [], "Bill_1", {}))
        self.ledger.pocket_sign(self.clock.now(), timedelta(0))

    def merit(self) -> dict[str, int]:
        return {family(name): score.score for name, score in self.ledger.scores().items()}

    def seated(self, status: str = "active") -> list[str]:
        return [seat.org for seat in self.ledger.seats() if seat.status == status]


def ballot_json(*ranking: str, reason: str = "", note: str = "", **changes) -> str:
    first, second, third = (*ranking, None, None, None)[:3]
    return json.dumps({"1st_choice": first, "2nd_choice": second, "3rd_choice": third,
                       "constitutional_challenge": bool(reason), "challenge_reason": reason, "dissent_note": note,
                       **changes})


@pytest.fixture(autouse=True)
def isolation(tmp_path, monkeypatch):
    """No test can reach the network, the user's files, logins or keys, or an installed codex or agy."""
    def refuse(*args):
        raise AssertionError("a test tried to use the network")

    for name in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CODEX_HOME", "MODEL_PROXY_HOST",
                 "MODEL_PROXY_API_KEY", "MODEL_SENATE_DB", "MODEL_SENATE_CONSTITUTION"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def make(tmp_path):
    def build(**options) -> Senate:
        return Senate(tmp_path / "senate.db", **options)

    return build


# ------------------------------------------------------------------------------------------ a package of its own


def test_nothing_is_imported_from_council():
    files = [*(ROOT / "model_senate").glob("*.py"), Path(__file__)]
    imported = set()
    for file in files:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
    assert len(files) >= 9
    assert not [name for name in imported if "council" in name]

    code = "import sys, model_senate.cli, model_senate.mcp_server; print([m for m in sys.modules if 'council' in m])"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == "[]", result.stderr


# ------------------------------------------------------------------------------------------ the constitution


def test_default_rules():
    assert CONFIG.speaker_rotation == {"Q1": "chatgpt", "Q2": "claude", "Q3": "gemini", "Q4": "chatgpt"}
    assert (CONFIG.quorum, CONFIG.supermajority, CONFIG.openrouter_spacing_seconds) == (0.6, 0.6, 3.5)
    assert CONFIG.excluded_prefixes == {"openai", "google", "anthropic"}
    assert CONFIG.allow_micro_budget_seats is False and CONFIG.max_cost_per_1m_tokens == 0.10
    assert (CONFIG.claude_model, CONFIG.claude_court_model) == ("claude-sonnet-4-6", "claude-opus-4-6")
    assert (CONFIG.merit_justices, CONFIG.midterm_seats, CONFIG.model_cache_hours) == (3, 2, 24)


@pytest.mark.parametrize("rules, complaint", [
    ({"quorom": 0.5}, "did you mean 'quorum'"),
    ({"quorum": 60}, "quorum: must be above 0 and at most 1"),
    ({"supermajority": 0.5}, "must be above 0.5"),
    ({"openrouter_spacing_seconds": 2}, "must be at least 3"),
    ({"allow_micro_budget_seats": "false"}, "expected true or false"),
    ({"max_seats": True}, "expected a whole number"),
    ({"speaker_rotation": {"Q1": "grok"}}, "'grok' is not one of"),
    ({"speaker_rotation": {"Q5": "claude"}}, "keys must be Q1, Q2, Q3 and Q4"),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else "")
def test_a_wrong_rule_is_an_error(rules, complaint):
    with pytest.raises(ConfigError, match=re.escape(complaint)):
        from_dict(rules)


def test_the_frontier_labs_stay_excluded_whatever_the_file_says():
    assert from_dict({"excluded_prefixes": ["acme"]}).excluded_prefixes == {"acme", "openai", "google", "anthropic"}


def test_where_the_constitution_and_the_ledger_live(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "constitution.json").write_text('{"allow_micro_budget_seats": true}')
    assert load_constitution() == CONFIG, "the working directory must not be able to turn on paid seats"

    home = tmp_path / ".config/model_senate"
    home.mkdir(parents=True)
    (home / "constitution.json").write_text('{"quorum": 0.7}')
    assert load_constitution().quorum == 0.7
    monkeypatch.setenv("MODEL_SENATE_CONSTITUTION", str(tmp_path / "constitution.json"))
    assert load_constitution().allow_micro_budget_seats
    with pytest.raises(ConfigError, match="missing.json"):
        load_constitution(tmp_path / "missing.json")

    assert resolve_db_path(CONFIG) == tmp_path / ".local/share/model_senate/senate.db"
    monkeypatch.setenv("MODEL_SENATE_DB", "/elsewhere/senate.db")
    assert resolve_db_path(CONFIG) == Path("/elsewhere/senate.db")


# ------------------------------------------------------------------------------------------ the Speaker


@pytest.mark.parametrize("day, speaker", [
    ("2026-12-31T23:59:59+00:00", "ChatGPT"), ("2027-01-01T00:00:00+00:00", "ChatGPT"),
    ("2027-03-31T23:59:59+00:00", "ChatGPT"), ("2027-04-01T00:00:00+00:00", "Claude"),
    ("2027-06-30T23:59:59+00:00", "Claude"), ("2027-07-01T00:00:00+00:00", "Gemini"),
    ("2027-09-30T23:59:59+00:00", "Gemini"), ("2027-10-01T00:00:00+00:00", "ChatGPT"),
    ("2027-04-01T01:00:00+02:00", "ChatGPT"),  # still March in UTC
])
def test_the_calendar_quarter_picks_the_speaker(make, day, speaker):
    senate = make(start=datetime.fromisoformat(day))
    senate.favourites = ["alpha", "bravo"]
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    outcome = senate.ask()
    assert outcome.speaker == speaker
    assert senate.asked("frame", "write_up") == [speaker.lower()] * 2
    others = {name for name in LEADERS if name != speaker.lower()}
    assert others <= set(senate.asked("review")) and speaker.lower() not in senate.asked("review")


def test_the_constitution_can_name_another_speaker(make):
    outcome = make(speaker_rotation={"Q4": "gemini"}).ask()
    assert (outcome.speaker, outcome.quarter) == ("Gemini", "2026-Q4")


def test_the_next_leader_takes_the_chair_of_an_absent_speaker(make):
    senate = make()
    senate.missing["chatgpt"] = "the Codex CLI has no ChatGPT login"
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    outcome = senate.ask()
    assert outcome.speaker == "Claude"
    assert "ChatGPT is absent: the Codex CLI has no ChatGPT login" in outcome.warnings
    assert [who for who in senate.asked("review") if who in LEADERS] == ["gemini"]  # Claude cannot be a justice too


def test_the_senate_rules_without_any_leader(make):
    senate = make()
    senate.missing = dict.fromkeys(LEADERS, "not signed in")
    senate.notes["golf"] = "It leaves out the cost."
    outcome = senate.ask()
    assert (outcome.speaker, outcome.decided_by) == ("none", "floor")
    assert outcome.ruling.startswith("Plan A") and outcome.dissent == "- It leaves out the cost."
    assert "RAW QUESTION" in next(call.user for call in senate.calls if call.stage == "propose")


# ------------------------------------------------------------------------------------------ the whip: who may sit


def test_one_seat_per_family_and_the_rest_on_the_bench(make):
    senate = make(max_seats=12)
    listed = [entry("nvidia/nemotron-3-nano-9b:free"), entry("nvidia/nemotron-3-ultra-550b:free"),
              entry("nvidia/nemotron-3-super-vl:free"), entry("z-ai/glm-5.3:free"), entry("z-ai/glm-5.3-air:free"),
              entry("meta-llama/llama-5-70b:free"), entry("meta/muse-2:free", created=1_790_000_001)]
    choices = set()
    for _ in range(20):
        random.shuffle(listed)
        senate.catalogue = listed
        roster = Whip(senate.config, Ledger(":memory:"), senate.chamber.floor.models).convene(Q4)
        assert len({seat.org for seat in roster.active}) == len(roster.active)
        choices.add((tuple(seat.model_id for seat in roster.active), tuple(seat.model_id for seat in roster.bench)))
    (seated, bench), = choices  # the order of the list does not matter
    assert set(seated) == {"nvidia/nemotron-3-ultra-550b:free", "z-ai/glm-5.3:free", "meta/muse-2:free"}
    assert set(bench) == {listing["id"] for listing in listed} - set(seated)
    assert bench.index("nvidia/nemotron-3-super-vl:free") < bench.index("nvidia/nemotron-3-nano-9b:free")


SOUND = {"input_modalities": ["text"], "output_modalities": ["audio"]}
PAID = {"prompt": "0.0000001", "completion": "0.0000001"}


@pytest.mark.parametrize("model_id, changes, reason", [
    ("openai/gpt-oss-120b:free", {}, "openai is excluded"),
    ("google/gemma-4-31b-it:free", {}, "google is excluded"),
    ("anthropic/claude-tiny:free", {}, "anthropic is excluded"),
    ("~openai/gpt-latest:free", {}, "openai is excluded"),
    ("~z-ai/glm-latest:free", {"alias_target": {"slug": "z-ai/glm-5.3"}}, "an alias of z-ai/glm-5.3"),
    ("qwen/qwen4-embedding-8b:free", {}, "a specialist model (embedding)"),
    ("cohere/rerank-5:free", {}, "a specialist model (rerank)"),
    ("scaledown/toolcall:free", {}, "a specialist model (toolcall)"),
    ("acme/singer:free", {"architecture": SOUND}, "not a text model"),
    ("acme/router:free", {"architecture": {**SOUND, "tokenizer": "Router"}}, "a router"),
    ("perplexity/decider:free", {"endpoints": ["/api/v1/decisions"]}, "not a general chat model"),
    ("acme/old:free", {"expiration_date": "2026-12-24"}, "retired on 2026-12-24"),
    ("acme/catch:free", {"pricing": PAID}, "its price is not zero"),
    ("acme/fee:free", {"pricing": {"prompt": "0", "completion": "0", "request": "0.01"}}, "its price is not zero"),
    ("acme/plain", {"pricing": PAID}, "a paid model"),
])
def test_who_may_not_sit(model_id, changes, reason):
    assert reason in screen(entry(model_id, **changes), CONFIG, date(2026, 12, 24))


def test_an_unreadable_entry_excludes_only_that_model(make):
    senate = make(seats=2)
    senate.catalogue += [entry("acme/broken:free", architecture="?"), {"id": "no-family"}, {"id": "acme/bare:free"}]
    roster = senate.chamber.roster()
    assert senate.seated() == ["alpha", "bravo"]
    assert {model_id for model_id, _ in roster.excluded} == {"acme/broken:free", "acme/bare:free"}


HY4 = entry("tencent/hy4-flash", pricing={"prompt": "0.000000035", "completion": "0.0000001405"})  # $0.088 on average
ERGO = entry("amazon/ergo-1.0", pricing={"prompt": "0.000001", "completion": "0.000003"})  # $2.00
UNKNOWN = entry("amazon/ergo-1.0", pricing={"prompt": "-1", "completion": "-1"})


@pytest.mark.parametrize("rules, extra, paid", [
    ({}, [HY4, ERGO], []),
    ({"allow_micro_budget_seats": True}, [HY4, ERGO], ["tencent"]),
    ({"allow_micro_budget_seats": True, "max_cost_per_1m_tokens": 0.05}, [HY4, ERGO], []),
    ({"allow_micro_budget_seats": True}, [UNKNOWN], []),
    ({"allow_micro_budget_seats": True, "micro_budget_models": ()}, [HY4], []),
], ids=["off by default", "on", "lower cap", "unknown price", "not on the list"])
def test_paid_seats_need_the_toggle_and_a_price_under_the_cap(make, rules, extra, paid):
    senate = make(seats=3, max_seats=12, **rules)
    senate.catalogue += extra
    senate.chamber.roster()
    assert senate.seated() == ["alpha", "bravo", "charlie", *paid]


def test_a_paid_model_is_refused_before_money_is_spent(make):
    senate = make()
    card = ModelCard("tencent/hy4-flash", "tencent", "Hy4", 0, 1000, prompt_price=0.035, completion_price=0.1405)
    with pytest.raises(ProviderError, match="costs money"):
        senate.chamber.floor.complete(card, prompts.PROPOSE, "")
    assert senate.requests == []


def test_a_paid_seat_never_pays_more_than_the_listed_price(make):
    bodies = []

    def send(method, url, headers, body, timeout):
        bodies.append(json.loads(body))
        return 200, b'{"choices": [{"message": {"content": "ok"}}]}'

    senate = make(allow_micro_budget_seats=True)
    floor = OpenRouter(senate.config, Pacer(senate.ledger, senate.config, sleep=lambda seconds: None), KEY, send=send)
    card = ModelCard("tencent/hy4-flash", "tencent", "Hy4", 0, 1000, prompt_price=0.035, completion_price=0.1405)
    floor.complete(card, "", "")
    assert bodies[0]["provider"] == {"max_price": {"prompt": 0.03535, "completion": 0.141905}}


def test_the_model_list_is_cached_for_a_day(tmp_path):
    fetched = []

    def convene(age: timedelta, **options):
        ledger = Ledger(tmp_path / "senate.db")  # as a new process would
        return Whip(CONFIG, ledger, lambda: fetched.append(age) or [entry(model("alpha"))]).convene(Q4 + age, **options)

    convene(0 * HOUR)
    convene(24 * HOUR - timedelta(seconds=1))
    assert fetched == [0 * HOUR]
    convene(1 * HOUR, refresh=True)
    convene(25 * HOUR)
    assert fetched == [0 * HOUR, 1 * HOUR, 25 * HOUR]


def test_a_stale_model_list_is_better_than_none(make):
    senate = make()
    senate.offline = True
    with pytest.raises(WhipError, match="cannot read OpenRouter's model list, and none is cached"):
        senate.ask()
    senate.offline = False
    senate.ask()
    senate.offline = True
    senate.clock.sleep(48 * 3600)
    outcome = senate.ask()
    assert outcome.decided_by == "floor"
    assert "using the one cached 2026-12-24 12:00 UTC" in outcome.warnings[0]


def test_a_sitting_senator_loses_its_seat_only_with_its_model(make):
    senate = make(seats=3)
    senate.chamber.roster()
    senate.catalogue += [entry("alpha/alpha-900b-ultra:free"), entry("zulu/zulu-900b-ultra:free")]
    senate.chamber.roster(refresh=True)
    assert [seat.model_id for seat in senate.ledger.seats() if seat.status == "active"].count(model("alpha")) == 1
    assert sorted(senate.seated()) == ["alpha", "bravo", "charlie"]

    senate.catalogue = [listed for listed in senate.catalogue if listed["id"] not in (model("alpha"), model("bravo"))]
    roster = senate.chamber.roster(refresh=True)
    assert {seat.model_id for seat in roster.active} == {
        "alpha/alpha-900b-ultra:free", model("charlie"), "zulu/zulu-900b-ultra:free"}


# ------------------------------------------------------------------------------------------ pacing


def test_calls_start_at_least_three_and_a_half_seconds_apart(make):
    senate = make(bench=2)
    senate.down = {"alpha": RATE_LIMITED, "bravo": RATE_LIMITED}
    senate.votes["charlie"] = ["charlie delta"]  # is asked twice
    senate.challenges["golf"] = "{delta}: its total is wrong"
    senate.ask()
    starts = [call.at for call in senate.calls if call.who not in LEADERS]
    assert len(starts) == 20 and {call.stage for call in senate.calls} == set(STAGES)
    assert min(later - earlier for earlier, later in pairwise(starts)) >= 3.5 - 1e-6
    assert max(sum(start <= other < start + 60 for other in starts) for start in starts) <= 18


def test_the_pace_holds_across_threads_and_processes(tmp_path):
    starts, lock = [], threading.Lock()

    def sleep(seconds: float) -> None:
        with lock:
            starts.append(seconds)  # the clock stands still, so this is when the call starts

    pacers = [Pacer(Ledger(tmp_path / "senate.db"), CONFIG, clock=lambda: 1e9, sleep=sleep) for _ in range(3)]
    threads = [threading.Thread(target=pacers[number % 3].wait) for number in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sorted(starts) == [3.5 * number for number in range(1, 12)]


def test_a_minute_limit_pauses_every_call_and_then_repeats_this_one(make):
    senate = make()
    reset = Q4 + timedelta(seconds=40)
    senate.down["bravo", "propose"] = [failure(429, "Rate limit exceeded: free-models-per-min", headers={
        "X-RateLimit-Reset": str(int(reset.timestamp() * 1000))}, limit_source="openrouter_free_tier_per_minute")]
    outcome = senate.ask()
    proposals = [(call.who, call.at - Q4.timestamp()) for call in senate.calls if call.stage == "propose"]
    assert proposals[:4] == [("alpha", 0), ("bravo", 3.5), ("bravo", 41), ("charlie", 44.5)]
    assert len(outcome.bills) == 7 and not outcome.warnings


def test_a_spent_daily_budget_stops_the_session_before_it_starts(make):
    senate = make(openrouter_daily_requests=20)
    assert senate.ask().decided_by == "floor"  # 14 requests
    outcome = senate.ask()
    assert "Only 6 OpenRouter requests are left for today, and a session needs at least 14." in outcome.warnings
    assert len(outcome.bills) == 6 and "20 OpenRouter requests are spent" in " ".join(outcome.warnings)
    with pytest.raises(SenateError, match="requests are used up"):
        senate.ask()
    assert senate.calls == []
    senate.clock.sleep(24 * 3600)
    assert senate.ask().decided_by == "floor"

    senate.remaining = 0
    with pytest.raises(SenateError, match="requests are used up"):
        senate.ask()


# ------------------------------------------------------------------------------------------ the OpenRouter client


def answer(content="fine", finish="stop", **extra) -> dict:
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}], **extra}


@pytest.mark.parametrize("status, body, kind, text", [
    (*RATE_LIMITED, "busy", "Rate limit exceeded"),
    (200, RATE_LIMITED[1], "busy", "Rate limit exceeded"),  # OpenRouter sends 200 before a host has answered
    (*failure(429, "x", limit_source="openrouter_free_tier_daily"), "account", "free requests for today are used up"),
    (*failure(401, f"bad key {KEY}"), "account", "bad key [key]"),
    (*failure(402, "Insufficient credits"), "account", "wants payment"),
    (*failure(404, "No endpoints match your data policy"), "gone", "openrouter.ai/settings/privacy"),
    (*failure(502, "Provider returned error", provider_name="Acme"), "busy", "Provider returned error (Acme)"),
    (200, {"choices": [{"error": {"code": 502, "message": "broke off"}, "message": {"content": "half"}}]}, "busy",
     "broke off"),
    (200, answer("half an answer", "length"), "unusable", "cut off"),
    (200, answer(""), "unusable", "empty"),
    (200, answer("x", "content_filter"), "refused", "blocked"),
    (200, {"choices": []}, "busy", "holds no answer"),
    (200, [], "busy", "no JSON object"),
    (200, answer(usage={"cost": 0.02}), "account", "charged $0.02"),
], ids=["429", "429 inside a 200", "daily limit", "bad key", "no credit", "privacy", "502", "502 inside a choice",
        "cut off", "empty", "filtered", "no choices", "not an object", "a free model that charges"])
def test_what_an_openrouter_failure_means(make, status, body, kind, text):
    floor = make().chamber.floor
    floor._send = lambda *args: (status, b"\n    \n" + json.dumps(body).encode())
    with pytest.raises(ProviderError, match=re.escape(text)) as caught:
        floor.complete(ModelCard(model("alpha"), "alpha", "Alpha", 0, 1000), "", "")
    assert caught.value.kind == kind and KEY not in str(caught.value)


def test_the_key_goes_to_the_model_calls_only():
    seen = {}

    def send(method, url, headers, body, timeout):
        seen[method, url] = headers.get("Authorization")
        return 200, json.dumps({"data": [], **answer("<think>hm</think>\n the answer ")}).encode()

    floor = OpenRouter(CONFIG, Pacer(Ledger(":memory:"), CONFIG), KEY + "\n", send=send)
    floor.models()
    assert floor.complete(ModelCard(model("alpha"), "alpha", "Alpha", 0, 1000), "", "") == "the answer"
    assert seen == {("GET", "https://openrouter.ai/api/v1/models"): None,
                    ("POST", "https://openrouter.ai/api/v1/chat/completions"): f"Bearer {KEY}"}


def test_a_model_that_never_answers_is_cut_off():
    config, forever = replace(CONFIG, senator_timeout_seconds=0.05), threading.Event()
    floor = OpenRouter(config, Pacer(Ledger(":memory:"), config), KEY, send=lambda *args: forever.wait(30))
    started = time.monotonic()
    with pytest.raises(ProviderError, match="no answer within 0.05 s") as caught:
        floor.complete(ModelCard(model("alpha"), "alpha", "Alpha", 0, 1000), "", "")
    forever.set()
    assert caught.value.kind == "timeout" and time.monotonic() - started < 5


def test_no_call_is_ever_made_to_a_paid_model_by_default(make):
    senate = make(bench=3)
    senate.catalogue += [HY4, ERGO]
    senate.down = {name: RATE_LIMITED for name in FAMILIES[:5]}
    senate.challenges["golf"] = "{foxtrot}: its total is wrong"
    outcome = senate.ask()
    assert outcome.court and {call.who for call in senate.calls} == {*FAMILIES, *LEADERS}


# ------------------------------------------------------------------------------------------ the docket


def test_the_senators_get_the_speakers_docket_and_the_context(make):
    senate = make()
    outcome = senate.ask("Isn't B obviously best?", "THE CONTEXT")
    framing = senate.calls[0]
    assert framing.stage == "frame" and "Isn't B obviously best?" in framing.user and "THE CONTEXT" in framing.user
    for call in senate.calls:
        if call.stage in ("propose", "vote"):
            assert "NEUTRAL QUESTION" in call.user and "1. CRITERION ONE\n2. CRITERION TWO" in call.user
            assert "THE CONTEXT" in call.user and "obviously" not in call.user
    assert outcome.docket.question == "NEUTRAL QUESTION"
    assert senate.ledger.recent_sessions()[0]["question"] == "Isn't B obviously best?"


@pytest.mark.parametrize("count, accepted", [(1, False), (2, True), (3, True), (4, False)])
def test_a_docket_has_two_or_three_criteria(count, accepted):
    reply = "Here it is:\n```json\n" + json.dumps({"question": "Q", "criteria": ["c"] * count}) + "\n```"
    with contextlib.nullcontext() if accepted else pytest.raises(Malformed, match="two or three"):
        assert len(parse_docket(reply).criteria) == count


def test_a_speaker_that_cannot_write_a_docket_loses_the_chair(make):
    senate = make()
    senate.raw["chatgpt", "frame"] = ["Sure! Let me think.", '{"question": "Q", "criteria": []}']
    outcome = senate.ask()
    assert senate.asked("frame") == ["chatgpt", "chatgpt", "claude"] and outcome.speaker == "Claude"
    assert "there is no valid JSON object in the reply" in senate.calls[1].user


def test_there_must_be_a_question(make):
    with pytest.raises(SenateError, match="no question"):
        make().ask("  \n")


# ------------------------------------------------------------------------------------------ blind proposals


def test_the_stages_run_in_order(make):
    senate = make()
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    senate.ask()
    stages = [call.stage for call in senate.calls]
    assert stages == ["frame"] + ["propose"] * 7 + ["vote"] * 7 + ["review"] * 5 + ["write_up"]


def test_no_senator_sees_another_bill_while_it_drafts(make):
    senate = make(bench=1)
    senate.down["bravo"] = RATE_LIMITED
    outcome = senate.ask()
    drafts = [call for call in senate.calls if call.stage == "propose"]
    assert [call.who for call in drafts] == ["alpha", "bravo", "hotel", "charlie", "delta", "echo", "foxtrot", "golf"]
    assert len({call.user for call in drafts}) == 1 and "Plan " not in drafts[0].user
    assert len(outcome.bills) == 7


def test_the_senators_draft_side_by_side(make):
    senate = make(workers=64)
    together = threading.Barrier(7, timeout=20)  # breaks unless all seven calls are under way at once
    usual = senate.propose
    senate.propose = lambda call: together.wait() * 0 or usual(call)
    outcome = senate.ask()
    assert len(outcome.bills) == 7 and not together.broken


# ------------------------------------------------------------------------------------------ the roll call


def test_no_voter_or_justice_can_tell_who_wrote_a_bill(make):
    senate = make()
    senate.challenges["golf"] = "{alpha}: golf/golf-120b says its total is wrong"
    outcome = senate.ask()
    seen = [call.user for call in senate.calls if call.stage in ("vote", "review")]
    assert len(seen) == 12 and "Plan A. Signed: [name withheld], known as [name withheld]." in seen[1]
    for name in FAMILIES[:7]:
        assert not [text for text in seen if f"{name}-120b" in text or title(name) in text]
    assert {bill.body for bill in outcome.bills} >= {f"Plan A. Signed: {model('alpha')}, known as Alpha 120B."}


def test_the_labels_are_random_and_complete(make):
    senate, labels, orders = make(), set(), set()
    for _ in range(12):
        outcome = senate.ask()
        assert sorted(bill.label for bill in outcome.bills) == [f"Bill_{number}" for number in range(1, 8)]
        labels.add(next(bill.label for bill in outcome.bills if family(bill.author) == "alpha"))
        orders |= {tuple(Senate.labels(call)) for call in senate.calls if call.stage == "vote"}
    assert len(labels) > 3 and len(orders) > 40


def test_a_model_that_is_part_of_the_question_keeps_its_name(make):
    senate = make()
    senate.ask("Which is better?", "The candidates are alpha/alpha-120b and bravo/bravo-120b.")
    paper = next(call.user for call in senate.calls if call.stage == "vote" and call.who == "golf")
    assert "Signed: alpha/alpha-120b:free" in paper and "Signed: [name withheld]" in paper


def test_a_long_bill_is_cut_visibly(make):
    senate = make(max_bill_chars=100)
    senate.raw["alpha", "propose"] = ["Plan A " + "x" * 200]
    outcome = senate.ask()
    paper = next(call.user for call in senate.calls if call.stage == "vote" and call.who == "golf")
    assert "x" * 93 + "\n[cut: the bill goes on for another 107 characters]" in paper
    assert max(len(bill.body) for bill in outcome.bills) == 207


ON_PAPER = ("Bill_1", "Bill_2", "Bill_3", "Bill_4")


def test_a_valid_ballot():
    ballot = ballot_json("Bill_2", "Bill_4", reason="Bill_4: 2 + 2 is not 5", note=" Thin. ")
    assert parse_ballot(f"My ballot:\n```json\n{ballot}\n```", "voter", ON_PAPER, "Bill_7") == Ballot(
        "voter", ("Bill_2", "Bill_4"), "Bill_4", "Bill_4: 2 + 2 is not 5", "Thin.", "Bill_7")


@pytest.mark.parametrize("reply, complaint", [
    (ballot_json("Bill_7", "Bill_1", "Bill_2"), "Bill_7 is your own bill"),
    (ballot_json("Bill_1", "Bill_7", "Bill_2"), "Bill_7 is your own bill"),
    (ballot_json("Bill_1", "Bill_2", "Bill_7"), "Bill_7 is your own bill"),
    (ballot_json("Bill_9"), "not on your ballot paper"),
    (ballot_json("Bill_1", "Bill_1"), "ranked twice"),
    (ballot_json(None, "Bill_1"), "in order"),
    (ballot_json(), "in order"),
    (ballot_json("Bill_1", constitutional_challenge="true"), "must be true or false"),
    (ballot_json("Bill_1", dissent_note=["x"]), "must be text"),
    ('{"1st_choice": "Bill_1"}', "missing from the ballot"),
    ("I vote for Bill_1.", "no valid JSON object"),
], ids=["own bill 1st", "own bill 2nd", "own bill 3rd", "unknown bill", "same bill twice", "no 1st choice",
        "no choice", "flag as text", "note as list", "missing fields", "prose"])
def test_an_invalid_ballot_is_rejected(reply, complaint):
    with pytest.raises(Malformed, match=complaint):
        parse_ballot(reply, "voter", ON_PAPER, "Bill_7")


@pytest.mark.parametrize("ranking", ["alpha bravo charlie", "bravo alpha charlie", "bravo charlie alpha"])
def test_a_senator_that_votes_for_itself_is_asked_again(make, ranking):
    senate = make()
    senate.votes["alpha"] = [ranking, "charlie"]
    outcome = senate.ask()
    assert senate.asked("vote").count("alpha") == 2
    assert "is your own bill, and no senator may vote for its own bill" in senate.calls[9].user
    own = next(bill.label for bill in outcome.bills if family(bill.author) == "alpha")
    ballot = next(ballot for ballot in outcome.ballots if family(ballot.senator) == "alpha")
    assert own == ballot.barred and own not in ballot.ranking and not ballot.problem
    assert outcome.tally.ballots == 7 and outcome.tally.first_choices[own] == 6


def test_a_senator_that_insists_on_itself_loses_its_ballot(make):
    senate = make()
    senate.votes["alpha"] = ["alpha bravo", "alpha charlie"]
    outcome = senate.ask()
    assert outcome.tally.ballots == 6 and senate.asked("vote").count("alpha") == 2
    dropped = next(ballot for ballot in outcome.ballots if family(ballot.senator) == "alpha")
    assert dropped.ranking == () and "your own bill" in dropped.problem
    assert any("alpha/alpha-120b:free's ballot was dropped" in warning for warning in outcome.warnings)
    assert outcome.summary()["floor_vote"][0] == {"author": model("alpha"), "first_choices": 6, "points": 18}


# ------------------------------------------------------------------------------------------ the count


def tally(*rankings: str, labels: str = "ABCDEFG", supermajority: float = 0.6):
    return count_votes(labels, [Ballot(str(number), tuple(ranking)) for number, ranking in enumerate(rankings)],
                       supermajority)


@pytest.mark.parametrize("rankings, winner, why", [
    (["A"] * 5 + ["B"] * 2, "A", "5 of 7 first choices"),
    (["A"] * 4 + ["B"] * 3, None, "4 of 7 first choices, 12 of 21 points"),
    (["A"] * 3 + ["B"] * 2, "A", "3 of 5 is exactly 60%, whatever floating point says"),
    (["AB", "AB", "BA", "BA", "CA", "CA", "CA"], "A", "2 first choices, but 16 of 21 points"),
    (["AB", "BA", "AB", "BA"], None, "two bills with 10 of 12 points each"),
    (["A"], "A", "the only ballot"),
    ([], None, "no ballot"),
], ids=lambda value: value if isinstance(value, str) and " " in value else "")
def test_what_counts_as_a_supermajority(rankings, winner, why):
    assert tally(*rankings).winner == winner, why


def test_the_count():
    result = tally("ABC", "ACB", "BCD", "CBA")
    assert result.points == {"A": 7, "B": 8, "C": 8, "D": 1, "E": 0, "F": 0, "G": 0}
    assert result.first_choices == {"A": 2, "B": 1, "C": 1, "D": 0, "E": 0, "F": 0, "G": 0}
    assert result.order == tuple("BCADEFG") and result.winner is None
    assert tally("A", "A", "B", supermajority=0.7).winner is None
    dropped = count_votes("AB", [Ballot("1", ("A",)), Ballot("2", problem="voted for itself")], 0.6)
    assert (dropped.ballots, dropped.winner) == (1, "A")


# ------------------------------------------------------------------------------------------ adjudication


def test_the_floor_passes_a_bill_with_a_supermajority(make):
    senate = make()
    senate.votes = {"foxtrot": ["bravo alpha"], "alpha": ["bravo"]}
    senate.notes = {"foxtrot": "NOTE ONE", "golf": "NOTE TWO"}
    outcome = senate.ask()
    assert outcome.decided_by == "floor" and family(outcome.author) == "alpha" and outcome.court is None
    assert senate.asked("review") == []
    assert outcome.ruling.startswith("[chatgpt] Plan A.") and outcome.dissent == "[chatgpt] NOTE ONE NOTE TWO"
    assert outcome.decision.startswith("The floor passed the bill with 5 of 7 first choices")


def test_no_dissent_is_said_plainly(make):
    assert make().ask().dissent == "[chatgpt] None recorded."


def test_the_court_convenes_without_a_supermajority(make):
    senate = make()
    senate.votes = {name: ["alpha"] for name in FAMILIES} | {name: ["bravo"] for name in ("alpha", "delta", "echo")}
    outcome = senate.ask()
    assert outcome.tally.first_choices[outcome.court.reviewed[0]] == 4
    assert outcome.decided_by == "court" and outcome.court.why == ("No bill won a supermajority of 60%.",)


def test_one_challenge_convenes_the_court_despite_a_supermajority(make):
    senate = make()
    senate.challenges["golf"] = "{alpha}: 6 x 2 is 12, not 10"
    outcome = senate.ask()
    assert outcome.tally.winner == outcome.enacted and outcome.tally.first_choices[outcome.enacted] == 6
    assert outcome.decided_by == "court"
    assert outcome.court.why == ("A senator raised a constitutional challenge.",)


@pytest.mark.parametrize("reason", ["", "n/a", "None.", "-"])
def test_a_challenge_without_a_reason_is_dismissed(make, reason):
    senate = make()
    senate.raw["golf", "vote"] = [ballot_json("Bill_1", constitutional_challenge=True, challenge_reason=reason)]
    outcome = senate.ask()
    assert outcome.court is None and outcome.tally.ballots == 7


def test_every_justice_reads_the_top_two_bills_and_every_challenge(make):
    senate = make()
    senate.challenges = {"golf": "{alpha}: REASON ONE", "echo": "REASON TWO", "delta": "{charlie}: REASON THREE"}
    outcome = senate.ask()
    files = [call.user for call in senate.calls if call.stage == "review"]
    assert len(files) == 5 and len(set(files)) == 1
    printed = [(name, body) for name, _, body in FENCED.findall(files[0])]
    label = {family(bill.author): bill.label for bill in outcome.bills}
    assert [name for name, _ in printed[:2]] == sorted([label["alpha"], label["bravo"]])
    assert sorted(printed[2:]) == sorted([  # a challenge that names no bill is aimed at the leading one
        (f"Challenge to {label['alpha']}", f"{label['alpha']}: REASON ONE"),
        (f"Challenge to {label['alpha']}", f"{label['alpha']}: REASON TWO"),
        (f"Challenge to {label['charlie']}, which is not under review", f"{label['charlie']}: REASON THREE")])


MERIT = {name: 14 - 2 * place for place, name in enumerate(FAMILIES[:7])}  # alpha 14 ... golf 2


def test_the_court_is_the_top_three_and_the_leaders_who_are_not_speaker(make):
    senate = make()
    senate.give_merit(**MERIT)
    senate.favourites = ["foxtrot", "golf"]
    senate.challenges["delta"] = "{foxtrot}: its total is wrong"
    outcome = senate.ask()
    assert sorted(senate.asked("review")) == ["alpha", "bravo", "charlie", "claude", "gemini"]
    assert outcome.court.recused == ()
    assert all(call.court for call in senate.calls if call.who in ("claude", "gemini") or call.stage == "write_up")


def test_a_justice_who_wrote_the_challenged_bill_is_recused(make):
    senate = make()
    senate.give_merit(**MERIT)
    senate.favourites = ["alpha", "golf"]
    senate.challenges["echo"] = "{alpha}: its total is wrong"
    outcome = senate.ask()
    assert [family(name) for name in outcome.court.recused] == ["alpha"]
    assert sorted(senate.asked("review")) == ["bravo", "charlie", "claude", "delta", "gemini"]  # delta is number four

    senate.favourites = ["foxtrot", "golf"]
    senate.challenges["echo"] = "{foxtrot}: its total is wrong"
    senate.ask()
    assert sorted(senate.asked("review")) == ["alpha", "bravo", "charlie", "claude", "gemini"]  # for that case only


@pytest.mark.parametrize("favourites, challenge, recused, justices", [
    ("foxtrot golf bravo", "{bravo}: its total is wrong", ["bravo"], "alpha charlie delta"),
    ("alpha bravo", "{alpha}: its total is wrong", ["alpha", "bravo"], "charlie delta echo"),
    ("alpha bravo charlie", "{charlie}: its total is wrong", ["alpha", "bravo", "charlie"], "delta echo foxtrot"),
], ids=["a challenged bill in third place", "both bills under review", "the whole top three"])
def test_nobody_judges_their_own_bill(make, favourites, challenge, recused, justices):
    senate = make()
    senate.give_merit(**MERIT)
    senate.favourites = favourites.split()
    senate.challenges["golf" if "golf" not in favourites else "echo"] = challenge
    outcome = senate.ask()
    assert [family(name) for name in outcome.court.recused] == recused
    assert sorted(set(senate.asked("review")) - set(LEADERS)) == justices.split()


def test_the_courts_majority_decides_and_its_minority_dissents(make):
    senate = make()
    senate.challenges["golf"] = "{alpha}: ITS TOTAL IS WRONG"
    senate.opinions = {"charlie": "bravo", "delta": "bravo", "echo": "alpha", "claude": "bravo", "gemini": "alpha"}
    outcome = senate.ask()
    assert family(outcome.author) == "bravo" and outcome.ruling.startswith("[chatgpt] Plan B.")
    assert outcome.decision.startswith("The Supreme Court chose the bill by 3 to 2")
    for name, text in (("charlie", outcome.ruling), ("claude", outcome.ruling), ("echo", outcome.dissent),
                       ("gemini", outcome.dissent), ("golf", "OPINION OF golf")):
        assert f"OPINION OF {name}" in text
    assert "ITS TOTAL IS WRONG" in outcome.dissent
    assert outcome.summary()["court"]["votes"] == {
        model("charlie"): model("bravo"), model("delta"): model("bravo"), model("echo"): model("alpha"),
        "Claude": model("bravo"), "Gemini": model("alpha")}


def test_a_split_court_leaves_the_floors_leader(make):
    senate = make()
    senate.missing["gemini"] = "not signed in"
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    senate.opinions = {"charlie": "bravo", "delta": "bravo"}
    outcome = senate.ask()
    assert family(outcome.author) == "alpha" and "split 2 to 2" in outcome.decision


def test_the_next_senator_replaces_a_justice_who_does_not_answer(make):
    senate = make()
    senate.give_merit(**MERIT)
    senate.favourites = ["foxtrot", "golf"]
    senate.challenges["delta"] = "{foxtrot}: its total is wrong"
    senate.down["bravo", "review"] = RATE_LIMITED
    senate.raw["charlie", "review"] = ["no", "no"]
    outcome = senate.ask()
    assert {opinion.justice for opinion in outcome.court.opinions} == {
        model("alpha"), model("delta"), model("echo"), "Claude", "Gemini"}


def test_without_any_justice_the_floors_leader_stands_unreviewed(make):
    senate = make()
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    senate.down = {(name, "review"): RATE_LIMITED for name in FAMILIES}
    senate.missing = {"claude": "no key", "gemini": "not signed in"}
    outcome = senate.ask()
    assert outcome.decided_by == "plurality" and family(outcome.author) == "alpha"
    assert "No justice could be reached" in " ".join(outcome.warnings)


# ------------------------------------------------------------------------------------------ 429s and the quorum


@pytest.mark.parametrize("seats, quorum, failing, decided_by", [
    (7, 0.6, 0, "floor"), (7, 0.6, 1, "floor"), (7, 0.6, 2, "floor"), (7, 0.6, 3, "court"), (7, 0.6, 4, "court"),
    (7, 0.6, 7, "nobody"), (5, 0.6, 2, "floor"), (5, 0.6, 3, "court"), (7, 0.8, 1, "floor"), (7, 0.8, 2, "court"),
])
def test_rate_limits_never_crash_a_session(make, seats, quorum, failing, decided_by):
    senate = make(seats=seats, quorum=quorum)
    senate.down = {name: RATE_LIMITED for name in FAMILIES[:seats][-failing:]} if failing else {}
    outcome = senate.ask()
    answered = seats - failing
    assert (outcome.decided_by, len(outcome.bills)) == (decided_by, answered)
    if decided_by == "court":
        assert outcome.court.why[0].startswith(f"There was no quorum: {answered} of {seats} seats filed a bill")
    if decided_by == "nobody":
        assert (outcome.bill_id, outcome.ruling) == (None, "") and "adjourned" in outcome.decision
        assert senate.ledger.recent_sessions()[0]["decided_by"] == "nobody"
    else:
        assert outcome.ruling and outcome.bill_id
    assert sum("Rate limit exceeded" in warning for warning in outcome.warnings) == failing


def test_the_roll_call_needs_a_quorum_too(make):
    senate = make()
    senate.down = {(name, "vote"): RATE_LIMITED for name in ("alpha", "bravo", "charlie")}
    outcome = senate.ask()
    assert outcome.court.why == ("There was no quorum: 4 of 7 seats cast a valid ballot, and 5 must.",)


def test_the_bench_stands_in_for_a_rate_limited_senator(make):
    senate = make(bench=2)
    senate.down["bravo"] = RATE_LIMITED
    outcome = senate.ask()
    assert outcome.stand_ins == {model("bravo"): model("hotel")} and "india" not in senate.asked("propose", "vote")
    assert {family(bill.author) for bill in outcome.bills} == {*FAMILIES[:8]} - {"bravo"}
    assert {family(ballot.senator) for ballot in outcome.ballots} == {*FAMILIES[:8]} - {"bravo"}
    assert senate.asked("vote").count("bravo") == 0, "it should not be asked again while its stand-in answers"
    assert "bravo" in senate.seated() and "hotel" in senate.seated("bench"), "the seat stays its own"
    senate.down.clear()
    senate.ask()
    assert "bravo" in senate.asked("propose") and "hotel" not in senate.asked("propose")


def test_a_stand_in_never_gives_a_family_two_voices(make):
    senate = make(seats=2)
    senate.catalogue.append(entry("alpha/alpha-8b:free"))
    senate.down["bravo"] = RATE_LIMITED
    outcome = senate.ask()
    assert [family(bill.author) for bill in outcome.bills] == ["alpha"] and outcome.stand_ins == {}


def test_a_senator_that_recovers_gets_its_seat_back(make):
    senate = make()
    senate.down["bravo", "propose"] = [RATE_LIMITED] * 2
    outcome = senate.ask()
    assert len(outcome.bills) == 6 and len(outcome.ballots) == 7


def test_a_silent_model_costs_its_seat_one_round(make):
    senate = make(bench=1)
    senate.down["bravo"] = TimeoutError()
    outcome = senate.ask()
    assert len(outcome.bills) == 6 and "hotel" not in senate.asked("propose")
    assert "hotel" in senate.asked("vote") and outcome.tally.ballots == 7
    assert "bravo/bravo-120b:free did not answer: no answer within 240 s" in outcome.warnings


def test_a_closed_account_ends_the_calls(make):
    senate = make()
    senate.down["bravo"] = failure(401, "User not found")
    outcome = senate.ask()
    assert senate.asked("propose") == ["alpha", "bravo"] and senate.asked("vote") == []
    assert [family(bill.author) for bill in outcome.bills] == ["alpha"]
    assert {opinion.justice for opinion in outcome.court.opinions} == {"Claude", "Gemini"}


# ------------------------------------------------------------------------------------------ the Executive


def test_a_veto_moves_every_score_it_should(make):
    senate = make()
    senate.votes = {"bravo": ["alpha charlie"], "charlie": ["alpha bravo"], "delta": ["bravo alpha"],
                    "echo": ["charlie bravo delta"], "foxtrot": ["bravo alpha"], "golf": ["alpha bravo"]}
    senate.raw["golf", "vote"] = ["no ballot", "no ballot"]
    senate.challenges["foxtrot"] = "{alpha}: its total is wrong"
    outcome = senate.ask()
    assert family(outcome.author) == "alpha" and set(senate.merit().values()) == {0}

    veto = senate.chamber.veto(outcome.bill_id, " It ignores the budget ")
    assert {family(change.senator): (change.after, change.reasons) for change in veto.changes} == {
        "alpha": (-2, ("wrote the bill",)),
        "bravo": (-2, ("voted YEA",)),
        "charlie": (-2, ("voted YEA",)),
        "echo": (2, ("challenged it or voted NAY",)),  # left it off the ballot
        "foxtrot": (2, ("challenged it or voted NAY",)),  # challenged it, though it was the second choice
    }
    # Delta ranked it second, which is neither YEA nor NAY. Golf's ballot was dropped.
    assert senate.merit() == {"alpha": -2, "bravo": -2, "charlie": -2, "delta": 0, "echo": 2, "foxtrot": 2, "golf": 0}
    assert senate.ledger.recent_sessions()[0]["veto_reason"] == "It ignores the budget"


def test_a_challenge_and_a_nay_count_once(make):
    senate = make()
    senate.votes["golf"] = ["bravo"]
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    senate.chamber.veto(senate.ask().bill_id, "no")
    assert senate.merit()["golf"] == 2


def test_a_challenge_to_another_bill_is_not_rewarded(make):
    senate = make()
    senate.challenges["golf"] = "{charlie}: its total is wrong"  # golf ranked alpha first
    outcome = senate.ask()
    assert family(outcome.author) == "alpha"
    senate.chamber.veto(outcome.bill_id, "no")
    assert senate.merit()["golf"] == -2


def test_the_merit_formula(make):
    senate = make()
    senate.give_merit(golf=3)
    senate.votes["golf"] = ["bravo"]
    for _ in range(2):  # two vindicated dissents
        senate.chamber.veto(senate.ask().bill_id, "no")
    senate.votes = {name: ["golf"] for name in FAMILIES[:6]}  # one vetoed bill of its own
    senate.chamber.veto(senate.ask().bill_id, "no")
    assert senate.ledger.scores()[model("golf")] == Score(
        model("golf"), ballots_cast=3, surviving_authored=3, vindicated_dissents=2, vetoed_authored=1, vetoed_yeas=0,
        score=3 + 2 * 2 - 2 * 1)


@pytest.mark.parametrize("hours", [24, 6])
def test_a_bill_is_signed_when_its_window_closes(make, hours):
    senate = make(pocket_sign_hours=hours)
    outcome = senate.ask()
    enacted = senate.clock.now()
    assert outcome.veto_until == enacted + hours * HOUR
    senate.clock.moment = enacted + hours * HOUR - timedelta(seconds=1)
    assert senate.chamber.status()["pending_bills"][0]["bill_id"] == outcome.bill_id and senate.merit()["alpha"] == 0
    senate.clock.sleep(1)
    with pytest.raises(LedgerError, match="already signed"):
        senate.chamber.veto(outcome.bill_id, "too late")
    assert senate.chamber.status()["pending_bills"] == [] and senate.merit()["alpha"] == 1


@pytest.mark.parametrize("on_next_query, status", [(True, "signed"), (False, "pending")])
def test_the_next_question_signs_the_previous_bill(make, on_next_query, status):
    senate = make(pocket_sign_on_next_query=on_next_query)
    senate.ask()
    senate.ask()
    assert [session["status"] for session in senate.ledger.recent_sessions()] == ["pending", status]


def test_a_vetoed_bill_is_never_signed(make):
    senate = make()
    outcome = senate.ask()
    senate.chamber.veto(outcome.bill_id, "no")
    senate.clock.sleep(48 * 3600)
    senate.ask()
    assert senate.ledger.recent_sessions()[1]["status"] == "vetoed" and senate.merit()["alpha"] == -2
    with pytest.raises(LedgerError, match="already vetoed"):
        senate.chamber.veto(outcome.bill_id, "again")


def test_only_a_pending_bill_can_be_vetoed(make):
    senate = make()
    outcome = senate.ask()
    defeated = next(number for number in range(1, 8) if number != outcome.bill_id)
    for bill_id, reason, complaint in ((99, "no", "there is no bill 99"), (defeated, "no", "was defeated"),
                                       (outcome.bill_id, " \n", "needs a reason")):
        with pytest.raises(LedgerError, match=complaint):
            senate.chamber.veto(bill_id, reason)
    assert senate.merit()["alpha"] == 0


# ------------------------------------------------------------------------------------------ midterms


def test_midterms_unseat_the_bottom_two(make):
    senate = make(bench=3)
    senate.give_merit(golf=7, foxtrot=6, echo=5, delta=4, charlie=3, bravo=2, alpha=1)
    senate.ask()
    held = senate.chamber.midterms()
    assert [(family(swap.unseated), family(swap.seated)) for swap in held.swaps] == [
        ("alpha", "hotel"), ("bravo", "india")]
    assert sorted(senate.seated()) == ["charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india"]
    assert senate.seated("bench") == ["juliet"] and senate.seated("unseated") == ["alpha", "bravo"]

    senate.down["golf"] = senate.down["echo"] = RATE_LIMITED
    senate.ask()
    assert not {"alpha", "bravo"} & set(senate.asked("propose", "vote", "review")), "not even as stand-ins"
    assert senate.chamber.midterms() is None, "once a quarter"
    assert [swap.score for swap in senate.chamber.midterms(again=True).swaps] == [0, 0]


def test_midterms_come_with_the_first_question_of_a_quarter(make):
    senate = make(bench=2)
    assert senate.ask().midterms is None, "nobody has had a term yet"
    senate.clock.moment = datetime(2027, 1, 2, tzinfo=timezone.utc)
    assert senate.chamber.status()["midterms_due"]
    held = senate.ask().midterms
    assert held.quarter == "2027-Q1" and len(held.swaps) == 2
    assert set(senate.asked("propose")) == set(senate.seated())
    assert senate.ask().midterms is None
    senate.clock.moment = datetime(2027, 4, 1, tzinfo=timezone.utc)
    assert senate.ask().midterms.quarter == "2027-Q2"


def test_a_pending_bill_is_signed_before_the_midterms_count_the_merit(make):
    senate = make(bench=2, midterm_seats=6)
    senate.ask()  # a bill by alpha
    senate.clock.moment = datetime(2027, 1, 2, tzinfo=timezone.utc)
    assert model("alpha") not in [swap.unseated for swap in senate.ask().midterms.swaps]


def test_a_senator_keeps_its_seat_if_nobody_may_take_it():
    seats = [Seat("a/1", "a", "active", 1), Seat("b/1", "b", "active", 2), Seat("c/1", "c", "active", 3),
             Seat("a/2", "a", "bench", 4), Seat("c/2", "c", "bench", 5)]
    result, swaps = elect(seats, {"a/1": Score("a/1", score=5)}, 2)
    assert [(swap.unseated, swap.seated) for swap in swaps] == [("c/1", "c/2")]  # a/2 would give a's family two seats
    assert sorted(seat.model_id for seat in result if seat.status == "active") == ["a/1", "b/1", "c/2"]


def test_a_senator_that_never_votes_goes_before_one_that_does():
    seats = [Seat(f"{name}/1", name, "active", place) for place, name in enumerate("abc", 1)] + [
        Seat("d/1", "d", "bench", 4)]
    _, swaps = elect(seats, {"b/1": Score("b/1", ballots_cast=4), "c/1": Score("c/1", ballots_cast=4)}, 1)
    assert [swap.unseated for swap in swaps] == ["a/1"]


# ------------------------------------------------------------------------------------------ the ledger


def test_the_ledger_records_everything_and_outlives_the_process(make, tmp_path):
    senate = make(bench=2)
    senate.chamber.veto(senate.ask().bill_id, "no")
    senate.chamber.midterms()
    senate.ledger.close()
    db = sqlite3.connect(tmp_path / "senate.db")
    rows = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in (
        "bills", "ballots", "vetoes", "senator_scores", "cached_models", "midterm_history")}
    assert rows == {"bills": 7, "ballots": 7, "vetoes": 1, "senator_scores": 7, "cached_models": 9,
                    "midterm_history": 1}
    db.close()
    again = Senate(tmp_path / "senate.db", bench=2)
    assert again.merit()["alpha"] == -2 and again.ledger.recent_sessions()[0]["status"] == "vetoed"
    assert stat.S_IMODE((tmp_path / "senate.db").stat().st_mode) == 0o600


def test_a_dry_run_and_a_live_senate_cannot_share_a_ledger(tmp_path):
    for dry_run in (True, False):
        path = tmp_path / f"{dry_run}.db"
        Ledger(path, dry_run=dry_run)
        with pytest.raises(LedgerError, match="must not share"):
            Ledger(path, dry_run=not dry_run)


def test_a_foreign_file_is_left_alone(tmp_path):
    path = tmp_path / "other.db"
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE theirs (x)")
    with pytest.raises(LedgerError, match="not a senate ledger"):
        Ledger(path)
    (tmp_path / "notes.txt").write_text("not a database, but long enough to be read as a broken one " * 20)
    with pytest.raises(LedgerError, match="cannot open the ledger"):
        Ledger(tmp_path / "notes.txt")


# ------------------------------------------------------------------------------------------ the leaders' commands


@pytest.fixture
def command(tmp_path):
    """Installs a scripted command. ``replies`` maps its first argument to an exit code and an output."""
    def install(name: str, **replies) -> Path:
        script = tmp_path / "bin" / name
        script.write_text(f"""#!{sys.executable}
import json, os, pathlib, sys
code, output = json.loads({json.dumps(json.dumps(replies))})[sys.argv[1].strip("-")]
room = pathlib.Path.cwd()
found = [file for file in room.rglob("*") if file.is_file()] if room.name.startswith("senate-") else []
files = {{str(file.relative_to(room)): file.read_text() for file in found}}
with open({str(tmp_path / name)!r} + ".jsonl", "a") as log:
    print(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ), "stdin": sys.stdin.read(), "files": files}}),
          file=log)
print(output)
sys.exit(code)
""")
        script.chmod(0o755)
        return script

    return install


def runs(tmp_path: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]


def events(*items: dict) -> str:
    return "\n".join(["a line that is not JSON", *map(json.dumps, items)])


def said(text: str, phase: str | None = None) -> dict:
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text, "phase": phase}}


CODEX = {"login": [0, "Logged in using ChatGPT"], "features": [0, "shell_tool stable true\nview_image stable true\n"
                                                                 "unbounded_connection_retries stable true"]}


def test_chatgpt_runs_through_a_locked_codex_on_the_plan(command, tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "a secret")
    output = events(said("thinking aloud", "commentary"), said("THE ANSWER", "final_answer"))
    command("codex", **CODEX, exec=[0, output])
    chatgpt = ChatGPT(CONFIG)
    assert chatgpt.missing() == ""
    assert chatgpt.complete("SYSTEM", "it's a \"user\" prompt\n$HOME") == "THE ANSWER"
    call = runs(tmp_path, "codex")[-1]
    assert call["argv"][:4] == ["exec", "--sandbox", "read-only", "--ephemeral"] and call["argv"][-1] == "-"
    assert call["stdin"] == "SYSTEM\n\nit's a \"user\" prompt\n$HOME" and call["files"] == {}
    disabled = [call["argv"][place + 1] for place, part in enumerate(call["argv"]) if part == "--disable"]
    assert disabled == ["shell_tool", "view_image", "unbounded_connection_retries"]
    assert "a secret" not in call["env"].values()


@pytest.mark.parametrize("replies, complaint", [
    ({"login": [0, "Logged in using an API key"]}, "no ChatGPT login"),
    ({"login": [1, "Not logged in"]}, "codex login"),
], ids=["an API key would cost money", "logged out"])
def test_codex_without_a_chatgpt_login_is_not_used(command, replies, complaint):
    command("codex", **replies)
    assert complaint in ChatGPT(CONFIG).missing()


@pytest.mark.parametrize("replies, kind, text", [
    ({"exec": [1, events({"type": "error", "message": "reconnecting"},
                         {"type": "turn.failed", "error": {"message": "You've hit your usage limit"}})]}, "busy",
     "You've hit your usage limit"),
    ({"exec": [0, events()]}, "unusable", "empty"),
    ({"features": [0, "some_other_tool stable true"]}, "account", "cannot be locked down"),
], ids=["plan limit", "no answer", "a version that cannot be locked"])
def test_codex_failures(command, replies, kind, text):
    command("codex", **{**CODEX, **replies})
    with pytest.raises(ProviderError, match=text) as caught:
        ChatGPT(CONFIG).complete("", "")
    assert caught.value.kind == kind


def test_a_command_that_hangs_is_killed_with_its_children(tmp_path):
    script = tmp_path / "bin" / "codex"
    script.write_text(f"#!/bin/sh\n/bin/sleep 60 &\necho $! > {tmp_path}/child\nwait\n")
    script.chmod(0o755)
    with pytest.raises(ProviderError, match="no answer within 0.5 s"):
        providers.run([str(script)], seconds=0.5)
    child = int((tmp_path / "child").read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        with contextlib.suppress(OSError):  # a killed orphan can stay as a zombie until its new parent notices
            if ") Z" in Path(f"/proc/{child}/stat").read_text():
                break
        time.sleep(0.02)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("the child of a killed command is still running")
    assert not providers._running


def test_gemini_runs_through_a_locked_agy_on_the_plan(command, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "a secret")
    command("agy", login=[0, "signed in"], agent=[0, json.dumps({"status": "SUCCESS", "response": "THE ANSWER\n"})])
    gemini = Gemini(CONFIG)
    assert gemini.missing() == "" and gemini.complete("SYSTEM", "USER") == "THE ANSWER"
    call = runs(tmp_path, "agy")[-1]
    assert call["argv"][-2:] == ["-p", "USER"] and "--sandbox" in call["argv"]
    assert "a secret" not in call["env"].values()
    agent = call["files"][".agents/agents/senate.md"]
    assert "tools: []" in agent and agent.endswith("SYSTEM")
    settings = json.loads(call["argv"][call["argv"].index("--settings") + 1])
    assert settings["useG1Credits"] is False and "command(*)" in settings["permissions"]["deny"]

    gemini.complete("SYSTEM", "x" * 150_000)  # too long for an argument
    call = runs(tmp_path, "agy")[-1]
    assert "-p" not in call["argv"] and len(call["stdin"]) == 150_000
    with pytest.raises(ProviderError, match="reads 180000 at most"):
        gemini.complete("SYSTEM", "x" * 180_001)


def test_gemini_falls_back_to_colab(monkeypatch):
    with pytest.raises(ProviderError, match="cannot start agy"):
        Gemini(CONFIG).complete("SYSTEM", "USER")
    assert "is not installed" in Gemini(CONFIG).missing()

    asked, colab = [], types.ModuleType("google.colab")
    colab.ai = SimpleNamespace(generate_text=lambda prompt: asked.append(prompt) or "COLAB'S ANSWER")
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setenv("MODEL_PROXY_HOST", "colab")
    assert Gemini(CONFIG).missing() == ""
    assert Gemini(CONFIG).complete("SYSTEM", "USER") == "COLAB'S ANSWER" and asked == ["SYSTEM\n\nUSER"]


@pytest.fixture
def anthropic_sdk(monkeypatch):
    """A stand-in for the ``anthropic`` package. ``sdk.reply`` answers the requests that end up in ``sdk.requests``."""
    sdk = types.ModuleType("anthropic")
    sdk.__spec__ = SimpleNamespace(name="anthropic")
    sdk.requests, sdk.keys, sdk.stop_reason = [], [], "end_turn"
    sdk.reply = lambda request: "THE ANSWER"

    class Client:
        def __init__(self, api_key):
            sdk.keys.append(api_key)
            self.messages = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *error):
            return None

        def stream(self, **request):
            sdk.requests.append(request)
            return self

        async def get_final_message(self):
            text = sdk.reply(sdk.requests[-1])
            return SimpleNamespace(stop_reason=sdk.stop_reason, content=[
                SimpleNamespace(type="thinking", thinking="hm"), SimpleNamespace(type="text", text=text)])

    sdk.AsyncAnthropic = Client
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    return sdk


def test_claude_needs_a_key_and_a_complete_answer(anthropic_sdk):
    assert Claude(CONFIG, " ").missing() == "ANTHROPIC_API_KEY is not set"
    assert Claude(CONFIG, "key").missing() == ""
    assert Claude(CONFIG, "key\n").complete("SYSTEM", "USER") == "THE ANSWER"
    assert anthropic_sdk.keys == ["key"]
    assert anthropic_sdk.requests[0]["system"] == "SYSTEM"
    assert anthropic_sdk.requests[0]["messages"] == [{"role": "user", "content": "USER"}]
    anthropic_sdk.stop_reason = "max_tokens"
    with pytest.raises(ProviderError, match="stop reason: max_tokens"):
        Claude(CONFIG, "key").complete("", "")


def test_claude_is_sonnet_for_routine_work_and_opus_in_court(make, anthropic_sdk):
    senate = make(start=datetime(2027, 4, 1, tzinfo=timezone.utc))  # Claude is the Speaker
    senate.chamber.leaders["claude"] = Claude(CONFIG, "key")
    anthropic_sdk.reply = lambda request: senate.reply("claude", request["system"], request["messages"][0]["content"])
    assert senate.ask().decided_by == "floor"
    assert [request["model"] for request in anthropic_sdk.requests] == ["claude-sonnet-4-6"] * 2

    anthropic_sdk.requests.clear()
    senate.clock.moment = datetime(2027, 10, 1, tzinfo=timezone.utc)  # Claude is a justice
    senate.challenges["golf"] = "{alpha}: its total is wrong"
    assert senate.ask().decided_by == "court"
    assert [request["model"] for request in anthropic_sdk.requests] == ["claude-opus-4-6"]


# ------------------------------------------------------------------------------------------ the MCP server


@contextlib.asynccontextmanager
async def connect(server):
    """An MCP client in this process, with the SDK of the 1.x or the 2.x line."""
    try:
        from mcp import Client
    except ImportError:
        from mcp.shared.memory import create_connected_server_and_client_session as Client
    async with Client(server) as client:
        yield client


async def use(client, tool: str, **arguments):
    """The tool's result, or the text of its error."""
    with anyio.fail_after(30):
        result = (await client.call_tool(tool, arguments)).model_dump(by_alias=True)
    return result["content"][0]["text"] if result.get("isError") else result["structuredContent"]


def test_the_mcp_tools(make):
    senate = make(bench=2)

    async def session():
        async with connect(mcp_server.build_server(lambda: senate.chamber)) as client:
            listed = (await client.list_tools()).tools
            tools = {tool.name: tool.model_dump(by_alias=True)["inputSchema"] for tool in listed}
            assert {name: list(schema.get("properties", {})) for name, schema in tools.items()} == {
                "consult_senate": ["question", "context"], "veto_bill": ["bill_id", "reason"], "senate_status": [],
                "run_midterms": []}
            assert tools["consult_senate"]["required"] == ["question"]

            ruling = await use(client, "consult_senate", question="RAW QUESTION", context="THE CONTEXT")
            assert ruling["status"] == "decided" and ruling["ruling"].startswith("[chatgpt] Plan A.")
            assert ruling["dissent"] == "[chatgpt] None recorded." and ruling["author"] == model("alpha")
            status = await use(client, "senate_status")
            assert status["speaker"] == "ChatGPT" and status["pending_bills"][0]["bill_id"] == ruling["bill_id"]
            veto = await use(client, "veto_bill", bill_id=ruling["bill_id"], reason="no")
            assert veto["changes"][0] == {
                "senator": model("alpha"), "before": 0, "after": -2, "reasons": ["wrote the bill"]}
            assert "already vetoed" in await use(client, "veto_bill", bill_id=ruling["bill_id"], reason="again")
            assert len((await use(client, "run_midterms"))["midterms"]["swaps"]) == 2
            assert (await use(client, "run_midterms"))["midterms"] is None
            assert "no question" in await use(client, "consult_senate", question=" ")

    anyio.run(session)


def test_a_long_session_is_fetched_with_senate_status(make):
    senate, gate = make(), threading.Event()
    usual = senate.propose
    senate.propose = lambda call: usual(call) if gate.wait(20) else ""

    async def session():
        async with connect(mcp_server.build_server(lambda: senate.chamber, wait_seconds=0)) as client:
            for _ in range(2):  # a client that asks again joins the session
                early = await use(client, "consult_senate", question="RAW QUESTION")
                assert early["status"] == "in session" and "senate_status" in early["next_step"]
            assert "in session on another question" in await use(client, "consult_senate", question="ANOTHER")
            gate.set()
            with anyio.fail_after(30):
                while (ruling := await use(client, "senate_status"))["status"] == "in session":
                    await anyio.sleep(0.01)
            assert ruling["decided_by"] == "floor" and senate.asked("frame") == ["chatgpt"]
            assert "quarter" in await use(client, "senate_status"), "a ruling is delivered once"

    anyio.run(session)


def test_a_senate_that_cannot_open_says_why(make):
    senate, faults = make(), [SenateError("unknown rule 'quorom'")]

    def open_senate():
        if faults:
            raise faults.pop()
        return senate.chamber

    async def session():
        async with connect(mcp_server.build_server(open_senate)) as client:
            assert "unknown rule 'quorom'" in await use(client, "senate_status")
            assert (await use(client, "senate_status"))["quarter"] == "2026-Q4", "and opens once that is fixed"

    anyio.run(session)


def test_the_mcp_server_speaks_only_the_protocol_on_stdout(tmp_path):
    server = subprocess.Popen(
        [sys.executable, "-m", "model_senate.mcp_server", "--dry-run", "--db", str(tmp_path / "dry.db")], cwd=ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def tell(**message):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        server.stdin.flush()

    def hear(number: int) -> dict:
        while (message := json.loads(server.stdout.readline())).get("id") != number:
            assert message["jsonrpc"] == "2.0"
        return message["result"]

    watchdog = threading.Timer(60, server.kill)
    watchdog.start()
    try:
        tell(id=1, method="initialize", params={"protocolVersion": "2025-06-18", "capabilities": {},
                                                "clientInfo": {"name": "test", "version": "1"}})
        assert hear(1)["serverInfo"]["name"] == "model-senate"
        tell(method="notifications/initialized")
        tell(id=2, method="tools/call", params={"name": "consult_senate", "arguments": {"question": "What now?"},
                                                "_meta": {"progressToken": "p"}})
        assert hear(2)["structuredContent"]["decided_by"] == "floor"
        server.stdin.close()
        assert server.stdout.read() == "" and server.wait(20) == 0
    finally:
        watchdog.cancel()
        server.kill()
        server.wait()


# ------------------------------------------------------------------------------------------ the command line


def run_cli(capsys, *argv: str) -> tuple[int, str, str]:
    code = cli.main(argv)
    output, errors = capsys.readouterr()
    return code, output, errors


@pytest.mark.parametrize("scenario, decided_by, telling", [
    ("consensus", "floor", "The floor passed the bill with 5 of 7 first choices"),
    ("challenge", "court", "contoso/harbor-large:free    (recused)"),
    ("congestion", "court", "There was no quorum: 3 of 7 seats filed a bill"),
])
def test_a_dry_run_needs_nothing_and_leaves_the_live_ledger_alone(capsys, tmp_path, scenario, decided_by, telling):
    code, output, errors = run_cli(capsys, "ask", "What now?", "--dry-run", "--scenario", scenario)
    assert code == 0 and telling in output and "MAJORITY RULING" in output and "MINORITY DISSENT" in output
    assert dryrun.NOTICE in errors and "Roll call" in errors
    home = tmp_path / ".local/share/model_senate"
    assert [file.name for file in home.iterdir()] == ["dry-run.db"]
    code, output, _ = run_cli(capsys, "--dry-run", "status", "--json")
    assert json.loads(output)["last_session"]["decided_by"] == decided_by


def test_every_command(capsys, tmp_path):
    db = ("--dry-run", "--db", str(tmp_path / "dry.db"))
    (tmp_path / "facts.txt").write_text("from the file")
    code, output, _ = run_cli(capsys, *db, "ask", "What now?", "--context", "typed", "--context-file",
                              str(tmp_path / "facts.txt"), "--json")
    bill = json.loads(output)["bill_id"]
    assert code == 0
    with contextlib.closing(sqlite3.connect(tmp_path / "dry.db")) as ledger:
        assert ledger.execute("SELECT context FROM sessions").fetchone()[0] == "typed\n\nfrom the file"
    code, output, _ = run_cli(capsys, *db, "veto", str(bill), "It costs too much")
    assert code == 0 and re.search(r"contoso/harbor-large:free +0 -> -2 +wrote the bill", output)
    code, _, errors = run_cli(capsys, *db, "veto", str(bill), "again")
    assert code == 1 and "already vetoed" in errors
    code, output, _ = run_cli(capsys, *db, "midterms")
    assert code == 0 and "gained it" in output
    code, output, _ = run_cli(capsys, *db, "midterms")
    assert code == 0 and "already held" in output
    code, output, _ = run_cli(capsys, *db, "roster")
    assert code == 0 and "openai/gpt-scripted:free    openai is excluded from the floor" in output
    code, output, _ = run_cli(capsys, *db, "status")
    assert code == 0 and "The Speaker is" in output and f"bill {bill}, vetoed" in output


def test_a_live_question_without_keys_is_a_clear_error(capsys, tmp_path):
    code, _, errors = run_cli(capsys, "ask", "What now?")
    assert code == 1 and errors.startswith("error: OPENROUTER_API_KEY is not set")
    assert (tmp_path / ".local/share/model_senate/senate.db").exists()
    code, output, _ = run_cli(capsys, "status")
    assert code == 0 and "npm install -g @openai/codex" in output and "ANTHROPIC_API_KEY is not set" in output


def test_the_command_line_starts_as_documented():
    result = subprocess.run([sys.executable, "-m", "model_senate.cli", "--help"], cwd=ROOT, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert all(name in result.stdout for name in ("ask", "veto", "status", "roster", "midterms"))
