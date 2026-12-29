"""The constitution: every tunable rule of the senate and its default.

Rules come from the defaults below unless a ``constitution.json`` overrides them. An unknown key or an impossible
value is an error, so a typo cannot quietly leave a rule at its default.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

DEFAULT_DB_PATH = "~/.local/share/model_senate/senate.db"
DEFAULT_CONSTITUTION_PATH = "~/.config/model_senate/constitution.json"
DB_ENV = "MODEL_SENATE_DB"
CONSTITUTION_ENV = "MODEL_SENATE_CONSTITUTION"

LEADERS = ("chatgpt", "claude", "gemini")
LEADER_TITLES = {"chatgpt": "ChatGPT", "claude": "Claude", "gemini": "Gemini"}
DEFAULT_ROTATION = {"Q1": "chatgpt", "Q2": "claude", "Q3": "gemini", "Q4": "chatgpt"}

# These labs hold the Speaker's chair and Court seats, so they never sit on the floor, whatever the file says.
FRONTIER_LABS = frozenset({"openai", "google", "anthropic"})
# Labs that go by another prefix at one of the hosts. One family gets one seat.
DEFAULT_ORG_ALIASES = {
    "meta-llama": "meta", "bytedance-seed": "bytedance",
    "minimaxai": "minimax", "stepfun-ai": "stepfun", "deepseek-ai": "deepseek", "perplexity-ai": "perplexity",  # NVIDIA
    "alibaba": "qwen", "mistral": "mistralai", "zai": "z-ai", "particle": "particle-ai", "spacexai": "x-ai"}  # Vercel

CLAUDE_ROUTES = ("auto", "login", "api")
HOSTS = ("openrouter", "nvidia", "vercel")
# The fewest seconds between two calls. OpenRouter allows 20 requests a minute on ":free" models, and NVIDIA 40.
MIN_SPACING_SECONDS = {"openrouter": 60 / 20, "nvidia": 60 / 40, "vercel": 0}
VERCEL_CREDIT = 5.0  # US dollars that Vercel gives away each month
LONGEST = 1_000_000  # the limit of every duration, in hours or seconds. Dates and timers overflow far beyond it.


class SenateError(Exception):
    """Something the user has to know about. The message says what happened and what to do."""


class ConfigError(SenateError):
    """The constitution is malformed."""


@dataclass(frozen=True, order=True)
class Quarter:
    """A calendar quarter (UTC)."""

    year: int
    number: int

    @classmethod
    def of(cls, moment: datetime) -> Quarter:
        moment = moment.astimezone(timezone.utc)
        return cls(moment.year, (moment.month - 1) // 3 + 1)

    @classmethod
    def parse(cls, text: str) -> Quarter:
        year, number = text.split("-Q")
        return cls(int(year), int(number))

    @property
    def key(self) -> str:
        return f"Q{self.number}"

    def next_start(self) -> datetime:
        """The first moment of the following quarter, when the next midterms fall due."""
        if self.number == 4:
            return datetime(self.year + 1, 1, 1, tzinfo=timezone.utc)
        return datetime(self.year, self.number * 3 + 1, 1, tzinfo=timezone.utc)

    def __str__(self) -> str:
        return f"{self.year}-Q{self.number}"


@dataclass(frozen=True)
class ConstitutionConfig:
    # The Speaker
    speaker_rotation: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_ROTATION))

    # The floor
    excluded_prefixes: frozenset[str] = FRONTIER_LABS
    org_aliases: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_ORG_ALIASES))
    max_seats: int = 12
    quorum: float = 0.60
    supermajority: float = 0.60
    points_from_ballots: int = 7  # with fewer, only first choices count: in a small vote, points let chance decide
    ask_first: bool = True  # whether the Speaker may ask you for one missing fact before the senate begins
    answer_alone: bool = True  # whether one leader also answers alone, on its plan. It is one more call per question
    ballot_reprompts: int = 1  # a ballot that breaks the rules is sent back this many times, then dropped

    # Paid seats. Off by default, so that a session on the floor costs nothing.
    allow_micro_budget_seats: bool = False
    micro_budget_models: tuple[str, ...] = ("tencent/hy4-flash", "amazon/ergo-1.0")
    max_cost_per_1m_tokens: float = 0.10  # US dollars, on the average of the input and the output price

    # The senators' hosts. Each is used if its key is set. If two offer the same model, the first one gets the seat.
    hosts: tuple[str, ...] = HOSTS
    openrouter_spacing_seconds: float = 3.5
    openrouter_daily_requests: int = 1000
    nvidia_spacing_seconds: float = 2.0
    vercel_spacing_seconds: float = 1.0
    vercel_cap_dollars: float = VERCEL_CREDIT  # for any 31 days. It can be lowered, but not raised
    allow_bought_credit: bool = False  # whether the senate may use a Vercel balance that is more than the free credit
    vercel_max_cost_per_1m_tokens: float = 0.75  # so that the credit lasts; an average, as above
    model_cache_hours: float = 24.0

    # The scout: how much each ranking counts. One with weight 0 is not read.
    arena_weight: float = 1.0
    epoch_weight: float = 1.0
    openrouter_weight: float = 0.5  # it ranks models by use, not by quality
    metr_weight: float = 1.0

    # Calls
    senator_timeout_seconds: float = 240.0
    leader_timeout_seconds: float = 300.0
    senator_max_tokens: int = 32000  # includes the model's reasoning
    senator_reasoning_effort: str = "high"
    leader_max_tokens: int = 32000
    max_bill_chars: int = 12000  # longer bills are cut, visibly, before they are printed on every ballot paper

    # The Supreme Court
    merit_justices: int = 3

    # The Executive
    pocket_sign_hours: float = 24.0
    pocket_sign_on_next_query: bool = True

    # Midterms
    midterm_seats: int = 2
    midterm_successions: bool = True  # a lab's seat passes to its other model if the rankings place that one higher

    # Frontier leaders
    chatgpt_command: str = "codex"
    chatgpt_model: str = ""  # empty: the Codex CLI's default
    gemini_command: str = "agy"
    gemini_model: str = "gemini-4-neon-high"  # always named, because agy would reuse its last model, even a Claude
    gemini_colab_model: str = ""  # for google.colab.ai, such as "google/gemini-3.8-flash". Empty: Colab's default
    claude_model: str = "claude-sonnet-5-6"
    claude_court_model: str = "claude-opus-5-6"
    claude_route: str = "auto"  # login: the claude command on your plan. api: ANTHROPIC_API_KEY. auto: login, else api
    claude_command: str = "claude"

    db_path: str = DEFAULT_DB_PATH

    def __post_init__(self) -> None:
        rotation = {**DEFAULT_ROTATION, **self.speaker_rotation}
        _require(set(rotation) == set(DEFAULT_ROTATION), "speaker_rotation: keys must be Q1, Q2, Q3 and Q4")
        for quarter, leader in rotation.items():
            _require(leader in LEADERS, f"speaker_rotation.{quarter}: {leader!r} is not one of {', '.join(LEADERS)}")
        object.__setattr__(self, "speaker_rotation", rotation)
        aliases = {**DEFAULT_ORG_ALIASES, **{_prefix("org_aliases", name): _prefix("org_aliases", family)
                                             for name, family in self.org_aliases.items()}}
        object.__setattr__(self, "org_aliases", aliases)
        excluded = {_prefix("excluded_prefixes", name) for name in self.excluded_prefixes} | FRONTIER_LABS
        # A lab that is excluded under one of its names is excluded under the other too.
        object.__setattr__(self, "excluded_prefixes", frozenset(excluded | {aliases.get(p, p) for p in excluded}))

        for name in ("quorum", "supermajority"):
            _require(0 < getattr(self, name) <= 1, f"{name}: must be above 0 and at most 1")
        _require(self.supermajority > 0.5, "supermajority: must be above 0.5, or two bills could both hold one")
        _require(self.claude_route in CLAUDE_ROUTES, f"claude_route: {self.claude_route!r} is not one of "
                                                     f"{', '.join(CLAUDE_ROUTES)}")
        for host in self.hosts:
            _require(host in HOSTS, f"hosts: {host!r} is not one of {', '.join(HOSTS)}")
        _require(self.hosts and len(set(self.hosts)) == len(self.hosts), "hosts: name at least one, and none twice")
        for host, least in MIN_SPACING_SECONDS.items():
            _require(self.spacing(host) >= least, f"{host}_spacing_seconds: must be at least {least:g}, because of the "
                                                  "host's limit for a minute")
        _require(0 <= self.vercel_cap_dollars <= VERCEL_CREDIT, f"vercel_cap_dollars: must be between 0 and "
                                                                f"{VERCEL_CREDIT:g}, the credit that Vercel gives away")
        for name in ("max_seats", "openrouter_daily_requests", "senator_max_tokens", "leader_max_tokens",
                     "max_bill_chars", "merit_justices", "points_from_ballots"):
            _require(getattr(self, name) >= 1, f"{name}: must be at least 1")
        for name in ("model_cache_hours", "senator_timeout_seconds", "leader_timeout_seconds"):
            _require(getattr(self, name) > 0, f"{name}: must be above 0")
        for name in ("ballot_reprompts", "midterm_seats", "pocket_sign_hours", "max_cost_per_1m_tokens",
                     "vercel_max_cost_per_1m_tokens", "arena_weight", "epoch_weight", "openrouter_weight",
                     "metr_weight"):
            _require(getattr(self, name) >= 0, f"{name}: must not be negative")
        for name in ("model_cache_hours", "pocket_sign_hours", "senator_timeout_seconds", "leader_timeout_seconds",
                     "openrouter_spacing_seconds", "nvidia_spacing_seconds", "vercel_spacing_seconds"):
            _require(getattr(self, name) <= LONGEST, f"{name}: must be at most {LONGEST}")

    def speaker_for(self, quarter: Quarter) -> str:
        return self.speaker_rotation[quarter.key]

    def spacing(self, host: str) -> float:
        return getattr(self, f"{host}_spacing_seconds")

    @property
    def ranking_weights(self) -> dict[str, float]:
        return {"arena": self.arena_weight, "epoch": self.epoch_weight, "openrouter": self.openrouter_weight,
                "metr": self.metr_weight}


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _prefix(rule: str, name: str) -> str:
    """A lab's prefix in its plain form: ``Z-AI/*`` is ``z-ai``. A name that can match no model is an error."""
    prefix = re.sub(r"/?\*?$", "", name.strip().lower())
    _require(re.fullmatch(r"[a-z0-9][a-z0-9._-]*", prefix), f"{rule}: {name!r} is not a lab's prefix, such as 'z-ai'")
    return prefix


def _coerce(name: str, value: Any, default: Any) -> Any:
    """Check a JSON value against the type of the field's default."""
    def fail(expected: str) -> ConfigError:
        return ConfigError(f"{name}: expected {expected}, got {json.dumps(value)}")

    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise fail("true or false")
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise fail("a whole number")
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise fail("a number")
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise fail("text")
        return value
    if isinstance(default, (tuple, frozenset)):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise fail("a list of text")
        return type(default)(value)
    if not isinstance(value, dict) or not all(isinstance(item, str) for item in value.values()):
        raise fail("an object with text values")
    return value


def from_dict(data: Mapping[str, Any]) -> ConstitutionConfig:
    if not isinstance(data, dict):
        raise ConfigError("the constitution must be a JSON object")
    defaults = ConstitutionConfig()
    known = {f.name for f in fields(ConstitutionConfig)}
    for name in data:
        if name not in known:
            close = difflib.get_close_matches(name, known, n=1)
            raise ConfigError(f"unknown rule {name!r}" + (f"; did you mean {close[0]!r}?" if close else ""))
    return ConstitutionConfig(**{name: _coerce(name, value, getattr(defaults, name)) for name, value in data.items()})


def load_constitution(path: str | Path | None = None, environ: Mapping[str, str] = os.environ) -> ConstitutionConfig:
    """Read ``path``, else ``$MODEL_SENATE_CONSTITUTION``, else ``~/.config/model_senate/constitution.json``.

    The working directory is never searched: an MCP server starts in whatever project the user has open, and that
    project must not be able to turn on paid seats.
    """
    named = path or environ.get(CONSTITUTION_ENV)
    file = Path(named or DEFAULT_CONSTITUTION_PATH).expanduser()
    if not named and not file.exists():
        return ConstitutionConfig()
    try:
        return from_dict(json.loads(file.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{file}: {exc}") from exc


def resolve_db_path(config: ConstitutionConfig, path: str | Path | None = None,
                    environ: Mapping[str, str] = os.environ) -> Path:
    return Path(path or environ.get(DB_ENV) or config.db_path).expanduser()
