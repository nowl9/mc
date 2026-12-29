"""The whip: finds the senators, seats one per family, counts the quorum, keeps the bench, and paces their calls.

The roster comes from the live catalogues of OpenRouter, NVIDIA and Vercel, cached in the ledger. A model may sit if it
costs nothing there, if Vercel's free credit covers it, or if it is on the micro-budget list and paid seats are allowed,
and if it can hold a plain text conversation. Frontier labs, aliases of other models, routers and specialist models
(embedding, reranking, audio, moderation, tool calling) may not. Who comes first is up to the scout's rankings.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from functools import partial
from typing import Any, Callable, Collection, Iterable, Mapping, Protocol, Sequence

from .config import HOSTS, ConstitutionConfig, Quarter, SenateError
from .ledger import OPENROUTER, Ledger, Midterms, Score, Seat, Swap, stamp
from .scout import TITLES, Get, Scout, Standing, key, read
from .threads import side_by_side

SPECIALIST_WORDS = frozenset(
    "embed embedding embeddings rerank reranker audio speech voice tts stt asr whisper music image video ocr "
    "guard safeguard shield safety moderation moderator translate translation mt mt2 toolcall extract summarize "
    "schematron vision".split())
HEAVY_WORDS = frozenset("ultra max pro large opus huge xl".split())
LIGHT_WORDS = frozenset("mini nano lite small tiny flash lightning air fast turbo instant micro edge".split())
HEAVY_BILLIONS, LIGHT_BILLIONS = 200, 15

# What the package reads from a catalogue entry. The rest (descriptions, benchmarks) is not cached.
CATALOGUE_FIELDS = ("id", "name", "created", "context_length", "architecture", "pricing", "top_provider",
                    "supported_parameters", "alias_target", "expiration_date", "endpoints", "overloaded", "unlisted")
CHAT_ENDPOINT = "/api/v1/chat/completions"
ROUNDING = 1e-9  # 0.56 * 25 must count as 14, but is a little more in floating point
CLEARLY_BETTER = 0.01  # how much higher the scout's score of a lab's other model must be, to take over the lab's seat
FREE, CREDIT, PAID = range(3)
UNLISTED = "neither OpenRouter nor Arena lists it, so it may be made for something else than answering questions"

# Keys of notes in the ledger
UNREAD = "unread ranking "  # and its name: when it could not be read
SEATED_HOSTS = "hosts in the latest session"  # whose models were on the roster


class WhipError(SenateError):
    """No senate can be seated."""


class CalledOff(BaseException):
    """The user has stopped what this was for. It is no Exception, or it would pass for the failure of one model, and
    another one would be asked: Claude's key instead of its login, the next leader, a stand-in from the bench."""


class Errand:
    """What calls are made for, such as a session. The user can call it off until its result goes on record. A part of
    it can be an errand of its own, which ends with ``whole``, or before."""

    def __init__(self, whole: Errand | None = None) -> None:
        self.whole = whole
        self._called_off = threading.Event()
        self._settled = False
        self._lock = threading.Lock()
        self.forget: Callable[[], None] = lambda: None  # takes what is on record already away again

    @property
    def called_off(self) -> bool:
        return self._called_off.is_set() or self.whole is not None and self.whole.called_off

    def check(self) -> None:
        if self.called_off:
            raise CalledOff

    def settle(self) -> None:
        """Right before the result goes on record. From here on, it is too late to call the errand off."""
        with self._lock:
            self.check()
            self._settled = True

    def call_off(self) -> bool:
        """Whether it was not too late. ``providers.call_off`` also ends the commands that work on it."""
        with self._lock:
            if not self._settled:
                self._called_off.set()
        return self.called_off

    def pause(self, seconds: float) -> None:
        self._called_off.wait(seconds)


NOBODYS = Errand()  # what nobody can stop from here
ERRAND: ContextVar[Errand] = ContextVar("errand", default=NOBODYS)  # the one that this thread is on


def pause(seconds: float) -> None:
    """Sleep, but not on after the errand was called off."""
    ERRAND.get().pause(seconds)


def series(names: Iterable[str]) -> str:
    *most, last = names
    return f"{', '.join(most)} and {last}" if most else last


def host_of(model_id: str) -> str:
    """The host behind the ``@`` of a model's id. OpenRouter's models have none."""
    return model_id.partition("@")[2] or OPENROUTER


@dataclass(frozen=True)
class ModelCard:
    """A model that may sit in the senate."""

    model_id: str  # as in the host's catalogue, with @nvidia or @vercel behind it if it is not OpenRouter's
    org: str
    name: str
    created: int
    context_length: int
    prompt_price: float = 0.0  # US dollars per million tokens, as is the next one
    completion_price: float = 0.0
    max_output: int | None = None
    parameters: frozenset[str] = frozenset()
    overloaded: bool = False  # as its host itself says
    standing: Standing = field(default=Standing(), compare=False)

    @property
    def host(self) -> str:
        return host_of(self.model_id)

    @property
    def wire_id(self) -> str:
        """The model's id in a request to its host."""
        return self.model_id.partition("@")[0]

    @property
    def price(self) -> float:
        """What a million tokens cost, if half of them are input and half are output."""
        return (self.prompt_price + self.completion_price) / 2

    @property
    def cost(self) -> int:
        """FREE, CREDIT for a model that draws on Vercel's free credit, or PAID."""
        return FREE if not self.price else CREDIT if self.host == "vercel" else PAID

    @property
    def strength(self) -> tuple[int, int, int]:
        """Orders models that the rankings place alike, or do not know: by weight class, then by age, then by context.
        The weight class is read from the model's name and size."""
        slug = self.wire_id.split("/", 1)[1].split(":")[0].lower()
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
    rankings: Mapping[str, datetime] = field(default_factory=dict)  # the rankings that count, and when they were read

    def by_status(self, status: str) -> list[Seat]:
        return [seat for seat in self.seats if seat.status == status]

    @property
    def active(self) -> list[Seat]:
        return self.by_status("active")

    @property
    def bench(self) -> list[Seat]:
        return self.by_status("bench")


def quorum(share: float, seats: int) -> int:
    """How many of these seats have to take part before the floor may pass a bill."""
    return math.ceil(share * seats - ROUNDING)


class Host(Protocol):
    """What the whip needs to know about a host."""

    name: str
    title: str
    KEY: str

    def missing(self) -> str: ...
    def models(self) -> list[dict[str, Any]]: ...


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
    if entry.get("unlisted"):
        return UNLISTED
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
        max_output=(entry.get("top_provider") or {}).get("max_completion_tokens"),
        overloaded=bool(entry.get("overloaded")))
    if card.host == "vercel" and rates and card.price > config.vercel_max_cost_per_1m_tokens + ROUNDING:
        return f"its price (${card.price:.2f} per 1M tokens) would use up Vercel's credit too fast"
    if card.host != OPENROUTER:
        return card if rates else "its price varies or is unknown"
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


def rank(cards: Iterable[ModelCard], hosts: Sequence[str] = HOSTS) -> list[ModelCard]:
    """The whip's order: every family's flagship before any family's second model, overloaded models after the others,
    and paid models last. Otherwise the scout's score decides, then strength. A family's flagship is a free model, if it
    has one: it saves the credit."""
    def quality(card: ModelCard) -> tuple:
        weight, created, context = card.strength
        return -round(card.standing.score, 6), -weight, -created, hosts.index(card.host), -context, card.model_id

    place: dict[str, int] = {}
    seen: dict[str, int] = defaultdict(int)
    ordered = sorted(cards, key=lambda card: (card.cost == PAID, card.overloaded, card.cost, quality(card)))
    for card in ordered:
        place[card.model_id] = seen[card.org]
        seen[card.org] += 1
    return sorted(ordered, key=lambda card: (place[card.model_id], card.cost == PAID, card.overloaded, quality(card)))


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
    does not outrank those who do the work, and then to the one higher on the whip's list. A recusal counts like a
    ballot, because nobody may hold it against a senator."""
    def standing(seat: Seat) -> tuple[int, int, int]:
        score = scores.get(seat.model_id, Score(seat.model_id))
        return -score.score, -score.ballots_cast - score.recusals, seat.priority

    return sorted(seats, key=standing)


def succeed(seats: Sequence[Seat], scores: Mapping[str, Score],
            standings: Mapping[str, Standing]) -> tuple[list[Seat], list[Swap]]:
    """A lab's seat passes to its flagship of today, if that is another model and the rankings place it clearly higher.
    The old one goes to the bench."""
    roster = {seat.model_id: seat for seat in seats}
    swaps = []
    for senator in [seat for seat in seats if seat.status == "active"]:
        flagship = min((seat for seat in seats if seat.org == senator.org and seat.status != "unseated"),
                       key=lambda seat: seat.priority)
        if standings[flagship.model_id].score > standings[senator.model_id].score + CLEARLY_BETTER:
            roster[senator.model_id] = replace(senator, status="bench")
            roster[flagship.model_id] = replace(flagship, status="active")
            swaps.append(Swap(senator.model_id, scores.get(senator.model_id, Score(senator.model_id)).score,
                              flagship.model_id, "succession", str(standings[flagship.model_id])))
    return list(roster.values()), swaps


def elect(seats: Sequence[Seat], scores: Mapping[str, Score], count: int, newcomers: Collection[str] = (),
          standings: Mapping[str, Standing] | None = None) -> tuple[list[Seat], list[Swap]]:
    """Midterms: the ``count`` senators with the least merit give way to the bench, in the bench's order.

    One seat per family still holds, so a senator keeps its seat if no bench model could legally take it. A weaker
    model of its own lab only takes it if its merit is below zero. The ``newcomers`` keep their seats too: they have not
    sat in a session yet, so there is nothing to judge them by. And as long as one of them has less merit than another
    senator, that one is not among those with the least.
    """
    def merit(seat: Seat) -> int:
        return scores.get(seat.model_id, Score(seat.model_id)).score

    roster = {seat.model_id: seat for seat in seats}
    swaps = []
    active = [seat for seat in roster.values() if seat.status == "active"]
    least = min((merit(seat) for seat in active if seat.model_id in newcomers), default=math.inf)
    judged = [seat for seat in active if seat.model_id not in newcomers]
    for loser in reversed(merit_order(judged, scores)[-count:] if count else []):
        held = {seat.org for seat in roster.values() if seat.status == "active" and seat != loser}
        bench = [seat for seat in roster.values() if seat.status == "bench" and seat.org not in held
                 and (seat.org != loser.org or seat.priority < loser.priority or merit(loser) < 0)]
        if not bench or merit(loser) > least:
            continue
        winner = min(bench, key=lambda seat: seat.priority)
        roster[loser.model_id] = replace(loser, status="unseated")
        roster[winner.model_id] = replace(winner, status="active")
        swaps.append(Swap(loser.model_id, merit(loser), winner.model_id,
                          standing=str(standings[winner.model_id]) if standings else ""))
    return list(roster.values()), swaps


class Bench:
    """The stand-ins for one session. A stand-in covers an offline or rate-limited senator for that session only: the
    seat still belongs to the senator, because free endpoints usually come back."""

    def __init__(self, roster: Roster, silent: Collection[str] = ()):
        self._waiting = sorted(roster.bench, key=lambda seat: seat.model_id in silent)
        self._doubtful = {*silent, *(card.model_id for card in roster.cards.values() if card.overloaded)}
        self._voices = {seat.model_id: seat.org for seat in roster.active}  # senator -> the family now in its seat
        self._labs = {seat.model_id: seat.org for seat in roster.seats}
        self._lock = threading.Lock()

    def _others(self, senator: Seat) -> set[str]:
        return {org for model_id, org in self._voices.items() if model_id != senator.model_id}

    def promote(self, senator: Seat, closed: Collection[str] = (), recused: Collection[str] = ()) -> Seat | None:
        """The next stand-in for this senator's seat that leaves one voice per family, or None. The same model at
        another host comes first, unless it will probably not answer there. Hosts that are ``closed`` have no
        stand-ins, and neither have the labs of those who have ``recused`` themselves: what a lab's best model may not
        answer is not for its smaller ones, nor for the same one at another host."""
        def twin(seat: Seat) -> bool:
            return key(seat.model_id) == key(senator.model_id) and seat.model_id not in self._doubtful

        with self._lock:
            taken = self._others(senator) | {self._labs[who] for who in recused if who in self._labs}
            for stand_in in sorted(self._waiting, key=twin, reverse=True):
                if stand_in.org not in taken and host_of(stand_in.model_id) not in closed:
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
    """Starts the calls to one host at least its ``spacing_seconds`` apart, across threads and, through the ledger,
    across every process that shares it. Calls may overlap; only their starts are spaced."""

    def __init__(self, ledger: Ledger, config: ConstitutionConfig, host: str = OPENROUTER, *,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = pause):
        self.ledger = ledger
        self.now = clock
        self._config = config
        self._host = host
        self._sleep = sleep

    def wait(self) -> None:
        """Sleep until this call may start, and count it. Raises WhipError if today's requests are spent, and CalledOff
        if the user stops the errand. Then its slot is free again, or the next question would have to wait for it."""
        errand, spacing = ERRAND.get(), self._config.spacing(self._host)
        while True:
            errand.check()
            delay = self.ledger.book_slot(self.now(), spacing, self._host) - self.now()
            if delay > 0:
                self._sleep(delay)
            if errand.called_off:
                self.ledger.return_slot(spacing, self._host)
            elif not self._paused():  # a pause can begin while a call is waiting for its slot
                break
        if self._host == OPENROUTER and not self.ledger.count_request(self.now(),
                                                                      self._config.openrouter_daily_requests):
            raise WhipError(f"today's {self._config.openrouter_daily_requests} OpenRouter requests are spent; "
                            "the count restarts at 00:00 UTC")

    def requests_today(self) -> int:
        """How many calls went to OpenRouter today."""
        return self.ledger.requests_on(datetime.fromtimestamp(self.now(), timezone.utc))

    def hold(self, until: float) -> None:
        """Start nothing before ``until``, in any process: the account has used up its requests for this minute."""
        self.ledger.hold_requests(min(until, self.now() + 60), self._host)

    def _paused(self) -> bool:
        """Whether a pause is on. The last second does not matter, because clocks are not exact. What seems to last
        longer than a minute is no pause: the clock was set back."""
        return 1 < self.ledger.held_until(self._host) - self.now() <= 60


class Whip:
    """``router`` is OpenRouter, whose public catalogue tells what kind of model the other hosts' models are, even if
    the user has no key for it. ``get`` fetches the scout's rankings."""

    def __init__(self, config: ConstitutionConfig, ledger: Ledger, router: Host, hosts: Mapping[str, Host],
                 get: Get | None = None):
        self.config = config
        self.ledger = ledger
        self._router = router
        self._hosts = hosts
        self._get = get

    # ---- the rankings

    def scout(self, now: datetime) -> list[str]:
        """Read the rankings that count. One that cannot be read stays as it was, date and all. Returns the warnings."""
        def look(source: str) -> list[str] | Exception:
            try:
                return read(source, self._get)
            except Exception as exc:
                return exc

        wanted = [source for source, weight in self.config.ranking_weights.items() if weight and self._get]
        if not wanted:
            return []
        found = dict(zip(wanted, side_by_side([partial(look, source) for source in wanted]), strict=True))
        known, warnings = self.ledger.rankings(), []
        for source, result in found.items():
            if isinstance(result, Exception):
                self.ledger.take_note(UNREAD + source, stamp(now))
                last = f"the one of {known[source][1]:%Y-%m-%d} counts" if source in known else "it does not count"
                warnings.append(f"The ranking of {TITLES[source]} cannot be read, so {last}: {result}")
            else:
                if self.ledger.note(UNREAD + source):
                    self.ledger.take_note(UNREAD + source, "")
                    for host in self._hosts:  # its models were judged without this ranking
                        self.ledger.expire_models(host)
                self.ledger.cache_ranking(source, result, now)
        return warnings

    def _rankings_missing(self, now: datetime) -> bool:
        """Whether there is a ranking to read. One that could not be read is worth another try a day later, but at every
        look as long as nobody has sat: whoever founds the senate stays until the midterms."""
        known, patience = self.ledger.rankings(), timedelta(days=1 if self.ledger.has_sat() else 0)

        def missing(source: str) -> bool:
            failed_at = self.ledger.note(UNREAD + source)
            return now - datetime.fromisoformat(failed_at) >= patience if failed_at else source not in known

        return any(missing(source) for source, weight in self.config.ranking_weights.items() if weight and self._get)

    # ---- the catalogues

    def catalogue(self, host: Host, now: datetime, fetch: Callable[[], Iterable[Mapping[str, Any]]], *,
                  refresh: bool = False) -> tuple[list[dict[str, Any]], datetime, str]:
        """A host's model list, its age and a warning. A list past its cache time is still used if the host is down."""
        stale = self._stale(host, now)  # first, because another thread can store the list between the two
        models, fetched_at = self.ledger.cached_models(host.name)
        if not refresh and not stale:
            return models, fetched_at, ""
        try:
            live = [{name: entry[name] for name in CATALOGUE_FIELDS if name in entry} for entry in fetch()
                    if "/" in entry["id"]]
            if not live:
                raise WhipError("the list is empty")
        except Exception as exc:
            if not models:
                raise WhipError(f"cannot read {host.title}'s model list, and none is cached: {exc}") from exc
            return models, fetched_at, f"{host.title}'s model list is unreachable ({exc}); using the one cached " \
                                       f"{fetched_at:%Y-%m-%d %H:%M} UTC"
        self.ledger.cache_models(live, now, host.name)
        return live, now, ""

    def _stale(self, host: Host, now: datetime) -> bool:
        models, fetched_at = self.ledger.cached_models(host.name)
        return not models or self.ledger.models_outdated(host.name) or \
            now - fetched_at >= timedelta(hours=self.config.model_cache_hours)

    def convene(self, now: datetime, *, refresh: bool = False,
                progress: Callable[[str], None] = lambda message: None) -> Roster:
        """The current roster, brought up to date with the catalogues."""
        others = [host for host in self._hosts.values() if host is not self._router and not host.missing()]
        rank_anew = refresh or self._rankings_missing(now)
        if rank_anew or any(self._stale(host, now) for host in (self._router, *others)):
            progress("The whip looks up which models can be had, and how they rank")
        warnings = self.scout(now) if rank_anew else []
        weights = self.config.ranking_weights
        rankings = {source: found for source, found in self.ledger.rankings().items() if weights.get(source)}
        scout = Scout({source: names for source, (names, _) in rankings.items()}, weights)
        public, fetched_at, warning = self.catalogue(self._router, now, self._router.models, refresh=refresh)
        warnings += [warning] if warning else []
        entries = list(public) if self._router.name in self._hosts and not (others and self._router.missing()) else []
        described = {key(entry["id"]): entry for entry in reversed(public) if not entry["id"].startswith("~")}

        def describe(model_id: str) -> Mapping[str, Any] | None:
            """What OpenRouter's catalogue says about this model. None if neither it nor Arena knows it as a general
            model: then it is probably made for something else."""
            return described.get(key(model_id)) or ({} if scout.knows(model_id) else None)

        def offers(host: Host) -> tuple[list[dict[str, Any]], str]:
            try:
                found, _, warning = self.catalogue(host, now, lambda: host.models(describe), refresh=refresh)
                return found, warning
            except WhipError as exc:
                return [], str(exc)

        present = {self._router.name} if entries and not self._router.missing() else set()  # whose models can be called
        if others:
            for host, (found, warning) in zip(others, side_by_side([partial(offers, host) for host in others]),
                                              strict=True):
                entries += found
                warnings += [warning] if warning else []
                present |= {host.name} if found else set()

        cards, excluded = [], []
        for entry in entries:
            try:
                verdict = screen(entry, self.config, now.date())
            except (ArithmeticError, AttributeError, TypeError, ValueError) as exc:
                verdict = f"its catalogue entry cannot be read: {exc}"
            if isinstance(verdict, ModelCard):
                cards.append(replace(verdict, standing=scout.standing(verdict.model_id)))
            elif verdict == UNLISTED or is_candidate(entry["id"], self.config):
                excluded.append((entry["id"], verdict))
        ranked = rank(cards, self.config.hosts)
        known = self.known_hosts()

        def fit(current: list[Seat]) -> list[Seat]:
            last, scores = self.ledger.last_midterms(), self.ledger.scores()
            sitting_out = {swap.unseated for swap in last.swaps if swap.why == "merit"} if last else set()
            # A host is new until it has taken part in a session, or was at least there when one was held
            old = known | {*self.ledger.note(SEATED_HOSTS).split()} & {host_of(seat.model_id) for seat in current}
            if not self.ledger.has_sat():  # so nobody has a seat to lose, and today's best found the senate
                current = []
            elif present - old:  # a new host's models are in the running too, so only merit protects a seat
                due = {bill["author"] for bill in self.ledger.pending_bills()}  # a point, unless there is a veto
                current = [seat for seat in current if seat.model_id in due
                           or seat.model_id in scores and scores[seat.model_id].score > 0]
            return apportion(ranked, merit_order(current, scores), self.config.max_seats, sitting_out)

        if absent := self.absent():
            seats = fit(self.ledger.seats())  # for this process alone. The next one may have all keys
            warnings.append(absent)
        else:
            seats = self.ledger.update_seats(fit)
        return Roster(tuple(seats), {card.model_id: card for card in ranked}, tuple(sorted(excluded)), fetched_at,
                      tuple(warnings), {source: read_at for source, (_, read_at) in rankings.items()})

    def known_hosts(self) -> set[str]:
        """The hosts that have taken part in a session: one of their models has filed a bill or voted."""
        return {*map(host_of, self.ledger.have_answered())}

    def absent(self) -> str:
        """What to tell the user if senators of a host hold seats, but this process does not have the host's key. Their
        seats are theirs all the same, because another program may have it. Empty if every key is there. A host that has
        never taken part is not missed, because its key has perhaps never worked."""
        seated = {host_of(seat.model_id) for seat in self.ledger.seats() if seat.status == "active"}
        away = [host for host in self._hosts.values() if host.name in seated & self.known_hosts() and host.missing()]
        if not away or not self.ledger.has_sat():
            return ""
        return (f"{series(host.title for host in away)} {'holds' if len(away) == 1 else 'hold'} seats in this senate, "
                f"but {series(host.KEY for host in away)} cannot be used here. Others sit in for now, and the midterms "
                "wait. To give up a host for good, take it out of the rule hosts.")

    def hold_midterms(self, now: datetime, *, again: bool = False, signs: bool = False,
                      progress: Callable[[str], None] = lambda message: None) -> tuple[Midterms | None, Roster]:
        """Hold this quarter's midterms, for which the scout looks up the best models that can be had now. None if they
        were already held and ``again`` is not set. The roster is the one before, with the scout's warnings. ``signs``
        says that they come with a question whose ruling will sign what is on the desk, so that counts already."""
        if absent := self.absent():
            raise WhipError(absent)
        quarter = Quarter.of(now)
        due = again or not self.ledger.held_in(quarter)
        roster = self.convene(now, refresh=due, progress=progress)
        if not due:
            return None, roster
        standings = {model_id: card.standing for model_id, card in roster.cards.items()}

        def vote(seats: list[Seat], scores: dict[str, Score]) -> tuple[list[Seat], list[Swap]]:
            last, have_sat = self.ledger.last_midterms(), self.ledger.have_sat()
            if last and last.quarter != str(quarter):  # those who lost a seat then have sat out their term
                seats = [replace(seat, status="bench") if seat.status == "unseated" else seat for seat in seats]
            newcomers = {seat.model_id for seat in seats} - have_sat if have_sat else ()
            for bill in self.ledger.pending_bills() if signs else ():
                score = scores.get(bill["author"], Score(bill["author"]))
                scores = {**scores, bill["author"]: replace(score, score=score.score + 1)}
            seats, swaps = elect(seats, scores, self.config.midterm_seats, newcomers, standings)
            if self.config.midterm_successions:
                seats, successions = succeed(seats, scores, standings)
                swaps += successions
            return seats, swaps

        return self.ledger.hold_midterms(vote, quarter, now, again=again), roster
