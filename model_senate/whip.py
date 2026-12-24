"""The whip: finds the senators, seats one per family, counts the quorum, keeps the bench, and paces their calls.

The roster comes from OpenRouter's live catalogue (``GET /api/v1/models``, cached in the ledger). A model may sit if it
is free, or on the micro-budget list when paid seats are allowed, and can hold a plain text conversation. Frontier
labs, aliases of other models, routers and specialist models (embedding, reranking, audio, moderation, tool calling)
may not.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from .config import ConstitutionConfig, Quarter, SenateError
from .ledger import Ledger, Midterms, Score, Seat, Swap

SPECIALIST_WORDS = frozenset(
    "embed embedding embeddings rerank reranker audio speech voice tts stt asr whisper music image video ocr "
    "guard safeguard shield safety moderation moderator translate translation mt toolcall extract summarize".split())
HEAVY_WORDS = frozenset("ultra max pro large opus huge xl".split())
LIGHT_WORDS = frozenset("mini nano lite small tiny flash lightning air fast turbo instant micro edge".split())
HEAVY_BILLIONS, LIGHT_BILLIONS = 200, 15

# What the package reads from a catalogue entry. The rest (descriptions, benchmarks) is not cached.
CATALOGUE_FIELDS = ("id", "name", "created", "context_length", "architecture", "pricing", "top_provider",
                    "supported_parameters", "alias_target", "expiration_date", "endpoints")
CHAT_ENDPOINT = "/api/v1/chat/completions"
ROUNDING = 1e-9  # 0.56 * 25 must count as 14, but is a little more in floating point


class WhipError(SenateError):
    """No senate can be seated."""


@dataclass(frozen=True)
class ModelCard:
    """A model that may sit in the senate."""

    model_id: str
    org: str
    name: str
    created: int
    context_length: int
    prompt_price: float = 0.0  # US dollars per million tokens, as is the next one
    completion_price: float = 0.0
    max_output: int | None = None
    parameters: frozenset[str] = frozenset()

    @property
    def price(self) -> float:
        """What a million tokens cost, if half of them are input and half are output."""
        return (self.prompt_price + self.completion_price) / 2

    @property
    def strength(self) -> tuple[int, int, int]:
        """Orders models by weight class, then by age, then by context. OpenRouter publishes no complete quality
        score for free models, so the weight class is read from the model's name and size."""
        slug = self.model_id.split("/", 1)[1].split(":")[0].lower()
        words = set(re.split(r"[^a-z0-9]+", slug))
        sizes = [float(number) * (1000 if unit == "t" else 1)
                 for number, unit in re.findall(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)([bt])(?![a-z0-9])", slug)]
        size = max(sizes, default=0)
        if words & HEAVY_WORDS or size >= HEAVY_BILLIONS:
            weight = 1
        elif words & LIGHT_WORDS or 0 < size <= LIGHT_BILLIONS:
            weight = -1
        else:
            weight = 0
        return weight, self.created, self.context_length


@dataclass(frozen=True)
class Roster:
    seats: tuple[Seat, ...]
    cards: Mapping[str, ModelCard]
    excluded: tuple[tuple[str, str], ...]  # free or listed models that may not sit, and why
    fetched_at: datetime
    warnings: tuple[str, ...] = ()

    def by_status(self, status: str) -> list[Seat]:
        return [seat for seat in self.seats if seat.status == status]

    @property
    def active(self) -> list[Seat]:
        return self.by_status("active")

    @property
    def bench(self) -> list[Seat]:
        return self.by_status("bench")

    def quorum(self, share: float) -> int:
        """How many seats have to take part before the floor may pass a bill."""
        return math.ceil(share * len(self.active) - ROUNDING)


def org_of(model_id: str, aliases: Mapping[str, str]) -> str:
    """The family a model belongs to. ``~z-ai/glm-latest`` is z-ai's, and ``meta-llama`` is Meta's older prefix."""
    prefix = model_id.split("/", 1)[0].lstrip("~").lower()
    return aliases.get(prefix, prefix)


def dearest_rates(pricing: Any) -> tuple[float, float] | None:
    """US dollars per million prompt and completion tokens, at the dearest rate that can apply.

    None if the price is missing, unknown or variable (OpenRouter writes -1), or if there is a fee per request.
    """
    try:
        if float(pricing.get("request") or 0) != 0:
            return None
        rates = [pricing, *(pricing.get("overrides") or [])]  # overrides: long prompts, peak hours
        prompts = [float(rate.get("prompt", pricing["prompt"])) for rate in rates]
        completions = [float(rate.get("completion", pricing["completion"])) for rate in rates]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not all(0 <= rate < math.inf for rate in (*prompts, *completions)):  # false for "not a number" as well
        return None
    return max(prompts) * 1_000_000, max(completions) * 1_000_000


def screen(entry: Mapping[str, Any], config: ConstitutionConfig, today: date) -> ModelCard | str:
    """The model's card, or the reason it may not sit."""
    model_id = entry["id"]
    org = org_of(model_id, config.org_aliases)
    if org in config.excluded_prefixes:
        return f"{org} is excluded from the floor"
    if model_id.startswith("~") or entry.get("alias_target"):
        target = (entry.get("alias_target") or {}).get("slug", "another model")
        return f"an alias of {target}"
    architecture = entry.get("architecture") or {}
    if architecture.get("tokenizer") == "Router":
        return "a router, not a model"
    if architecture.get("output_modalities") != ["text"] or "text" not in architecture.get("input_modalities", ()):
        return "not a text model"
    specialty = set(re.split(r"[^a-z0-9]+", model_id.lower())) & SPECIALIST_WORDS
    if specialty:
        return f"a specialist model ({', '.join(sorted(specialty))})"
    parameters = frozenset(entry.get("supported_parameters") or ())
    if not parameters & {"max_tokens", "max_completion_tokens"} or CHAT_ENDPOINT not in entry.get(
            "endpoints", (CHAT_ENDPOINT,)):
        return "not a general chat model"
    expires = entry.get("expiration_date")
    if expires and date.fromisoformat(expires[:10]) <= today:
        return f"retired on {expires[:10]}"

    rates = dearest_rates(entry.get("pricing"))
    card = ModelCard(
        model_id=model_id, org=org, name=entry.get("name") or model_id, created=int(entry.get("created") or 0),
        context_length=int(entry.get("context_length") or 0), prompt_price=rates[0] if rates else 0.0,
        completion_price=rates[1] if rates else 0.0, parameters=parameters,
        max_output=(entry.get("top_provider") or {}).get("max_completion_tokens"))
    if model_id.endswith(":free"):
        return card if rates == (0, 0) else "named :free, but its price is not zero"
    if not config.allow_micro_budget_seats or model_id not in config.micro_budget_models:
        return "a paid model"
    if rates is None:
        return "its price varies or is unknown"
    if card.price > config.max_cost_per_1m_tokens + 1e-9:
        return f"its price (${card.price:.2f} per 1M tokens) is over the ${config.max_cost_per_1m_tokens:.2f} cap"
    return card


def is_candidate(model_id: str, config: ConstitutionConfig) -> bool:
    """Whether a model is worth explaining when it is excluded: free, or named on the micro-budget list."""
    return model_id.endswith(":free") or (config.allow_micro_budget_seats and model_id in config.micro_budget_models)


def rank(cards: Iterable[ModelCard]) -> list[ModelCard]:
    """The whip's order: every family's flagship before any family's second model. Free before paid, then strength."""
    def merit(card: ModelCard) -> tuple:
        weight, created, context = card.strength
        return card.price > 0, -weight, -created, -context, card.model_id

    place: dict[str, int] = {}
    seen: dict[str, int] = defaultdict(int)
    ordered = sorted(cards, key=merit)
    for card in ordered:
        place[card.model_id] = seen[card.org]
        seen[card.org] += 1
    return sorted(ordered, key=lambda card: place[card.model_id])


def apportion(ranked: Sequence[ModelCard], current: Sequence[Seat], max_seats: int,
              sitting_out: Collection[str] = ()) -> list[Seat]:
    """Fit the roster to the catalogue. Sitting senators keep their seats while their model is still listed. If there
    are fewer seats than before, those who come first in ``current`` stay. Free seats go to the best model of each
    family that has none, but not to those who are ``sitting_out``: they lost their seats at the last midterms."""
    cards = {card.model_id: card for card in ranked}
    sitting = [cards[seat.model_id] for seat in current if seat.status == "active" and seat.model_id in cards]
    seated: dict[str, str] = {}  # family -> model
    for card in (*sitting, *(card for card in ranked if card.model_id not in sitting_out)):
        if len(seated) < max_seats:
            seated.setdefault(card.org, card.model_id)

    def standing(card: ModelCard) -> str:
        if seated.get(card.org) == card.model_id:
            return "active"
        return "unseated" if card.model_id in sitting_out else "bench"

    return [Seat(card.model_id, card.org, standing(card), place) for place, card in enumerate(ranked, 1)]


def merit_order(seats: Iterable[Seat], scores: Mapping[str, Score]) -> list[Seat]:
    """The leaderboard: best score first. Ties go to the senator with more ballots cast, so that one who never answers
    does not outrank those who do the work, and then to the one higher on the whip's list."""
    def standing(seat: Seat) -> tuple[int, int, int]:
        score = scores.get(seat.model_id, Score(seat.model_id))
        return -score.score, -score.ballots_cast, seat.priority

    return sorted(seats, key=standing)


def elect(seats: Sequence[Seat], scores: Mapping[str, Score], count: int,
          newcomers: Collection[str] = ()) -> tuple[list[Seat], list[Swap]]:
    """Midterms: the ``count`` senators with the least merit give way to the bench, in the bench's order.

    One seat per family still holds, so a senator keeps its seat if no bench model could legally take it. The
    ``newcomers`` keep theirs too: they have not sat in a session yet, so there is nothing to judge them by.
    """
    roster = {seat.model_id: seat for seat in seats}
    swaps = []
    active = [seat for seat in roster.values() if seat.status == "active" and seat.model_id not in newcomers]
    for loser in reversed(merit_order(active, scores)[-count:] if count else []):
        held = {seat.org for seat in roster.values() if seat.status == "active" and seat != loser}
        bench = [seat for seat in roster.values() if seat.status == "bench" and seat.org not in held]
        if not bench:
            continue
        winner = min(bench, key=lambda seat: seat.priority)
        roster[loser.model_id] = replace(loser, status="unseated")
        roster[winner.model_id] = replace(winner, status="active")
        swaps.append(Swap(loser.model_id, scores.get(loser.model_id, Score(loser.model_id)).score, winner.model_id))
    return list(roster.values()), swaps


class Bench:
    """The stand-ins for one session. A stand-in covers an offline or rate-limited senator for that session only: the
    seat still belongs to the senator, because free endpoints usually come back."""

    def __init__(self, roster: Roster):
        self._waiting = roster.bench
        self._voices = {seat.model_id: seat.org for seat in roster.active}  # senator -> the family now in its seat
        self._lock = threading.Lock()

    def _others(self, senator: Seat) -> set[str]:
        return {org for model_id, org in self._voices.items() if model_id != senator.model_id}

    def promote(self, senator: Seat) -> Seat | None:
        """The next stand-in for this senator's seat that leaves one voice per family, or None."""
        with self._lock:
            others = self._others(senator)
            for stand_in in self._waiting:
                if stand_in.org not in others:
                    self._waiting.remove(stand_in)
                    self._voices[senator.model_id] = stand_in.org
                    return stand_in
            return None

    def recall(self, senator: Seat) -> bool:
        """Hand the seat back to its senator. False if its family has meanwhile found a voice in another seat."""
        with self._lock:
            if senator.org in self._others(senator):
                return False
            self._voices[senator.model_id] = senator.org
            return True


class Pacer:
    """Starts OpenRouter calls at least ``openrouter_spacing_seconds`` apart, across threads and, through the ledger,
    across every process that shares it. Calls may overlap; only their starts are spaced."""

    def __init__(self, ledger: Ledger, config: ConstitutionConfig, *, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self._ledger = ledger
        self._config = config
        self._clock = clock
        self._sleep = sleep

    def wait(self) -> None:
        """Sleep until this call may start, and count it. Raises WhipError if today's requests are spent."""
        while True:
            delay = self._ledger.book_slot(self._clock(), self._config.openrouter_spacing_seconds) - self._clock()
            if delay > 0:
                self._sleep(delay)
            if not self._paused():  # a pause can begin while a call is waiting for its slot
                break
        if not self._ledger.count_request(self._clock(), self._config.openrouter_daily_requests):
            raise WhipError(f"today's {self._config.openrouter_daily_requests} OpenRouter requests are spent; "
                            "the count restarts at 00:00 UTC")

    def hold(self, until: float) -> None:
        """Start nothing before ``until``, in any process: the account has used up its requests for this minute."""
        self._ledger.hold_requests(min(until, self._clock() + 60))

    def _paused(self) -> bool:
        """Whether a pause is on. The last second does not matter, because clocks are not exact. What seems to last
        longer than a minute is no pause: the clock was set back."""
        return 1 < self._ledger.held_until() - self._clock() <= 60


class Whip:
    def __init__(self, config: ConstitutionConfig, ledger: Ledger, fetch: Callable[[], Sequence[Mapping[str, Any]]]):
        self.config = config
        self.ledger = ledger
        self._fetch = fetch

    def catalogue(self, now: datetime, *, refresh: bool = False) -> tuple[list[dict[str, Any]], datetime, str]:
        """The model list, its age and a warning. A list past its cache time is still used if OpenRouter is down."""
        models, fetched_at = self.ledger.cached_models()
        refresh = refresh or self.ledger.models_outdated()
        if models and not refresh and now - fetched_at < timedelta(hours=self.config.model_cache_hours):
            return models, fetched_at, ""
        try:
            live = [{name: entry[name] for name in CATALOGUE_FIELDS if name in entry} for entry in self._fetch()
                    if "/" in entry["id"]]
            if not live:
                raise WhipError("the list is empty")
        except Exception as exc:
            if not models:
                raise WhipError(f"cannot read OpenRouter's model list, and none is cached: {exc}") from exc
            return models, fetched_at, f"OpenRouter's model list is unreachable ({exc}); using the one cached " \
                                       f"{fetched_at:%Y-%m-%d %H:%M} UTC"
        self.ledger.cache_models(live, now)
        return live, now, ""

    def convene(self, now: datetime, *, refresh: bool = False) -> Roster:
        """The current roster, brought up to date with the catalogue."""
        models, fetched_at, warning = self.catalogue(now, refresh=refresh)
        cards, excluded = [], []
        for entry in models:
            try:
                verdict = screen(entry, self.config, now.date())
            except (ArithmeticError, AttributeError, TypeError, ValueError) as exc:
                verdict = f"its catalogue entry cannot be read: {exc}"
            if isinstance(verdict, ModelCard):
                cards.append(verdict)
            elif is_candidate(entry["id"], self.config):
                excluded.append((entry["id"], verdict))
        ranked = rank(cards)

        def fit(current: list[Seat]) -> list[Seat]:
            last = self.ledger.last_midterms()
            sitting_out = {swap.unseated for swap in last.swaps} if last else set()
            return apportion(ranked, merit_order(current, self.ledger.scores()), self.config.max_seats, sitting_out)

        seats = self.ledger.update_seats(fit)
        return Roster(tuple(seats), {card.model_id: card for card in ranked}, tuple(sorted(excluded)), fetched_at,
                      (warning,) if warning else ())

    def hold_midterms(self, now: datetime, *, again: bool = False) -> Midterms | None:
        """Hold this quarter's midterms. None if they were already held and ``again`` is not set."""
        quarter = Quarter.of(now)

        def vote(seats: list[Seat], scores: dict[str, Score]) -> tuple[list[Seat], list[Swap]]:
            last, senate = self.ledger.last_midterms(), self.ledger.last_senate()
            if last and last.quarter != str(quarter):  # those who lost a seat then have sat out their term
                seats = [replace(seat, status="bench") if seat.status == "unseated" else seat for seat in seats]
            newcomers = {seat.model_id for seat in seats} - senate if senate else ()
            return elect(seats, scores, self.config.midterm_seats, newcomers)

        return self.ledger.hold_midterms(vote, quarter, now, again=again)
