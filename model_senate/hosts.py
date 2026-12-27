"""More hosts for the senators, next to OpenRouter.

* NVIDIA, with ``NVIDIA_API_KEY``: free, but only for testing and evaluation.
* Vercel, with ``AI_GATEWAY_API_KEY``: $5 of free credit a month, under a hard cap. Before a call is made, the most that
  it can cost is booked in the ledger, and a call that could take the last 31 days over the cap is not made.

Both offer other labs' models than OpenRouter does for free. ``describe`` tells whether a model is a general one: it
returns the entry of the same model in OpenRouter's catalogue, or None. The model is then ``unlisted`` and may not sit.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .config import VERCEL_CREDIT, ConstitutionConfig
from .ledger import OPENROUTER, SPENDING_DAYS, Ledger
from .providers import Host, OpenRouter, ProviderError, one_line, send
from .whip import ModelCard, Pacer, dearest_rates

Describe = Callable[[str], Mapping[str, Any] | None]

TEXT = {"input_modalities": ["text"], "output_modalities": ["text"]}
FREE = {"prompt": "0", "completion": "0"}


def slug(model_id: str) -> str:
    return model_id.partition("/")[2].partition(":")[0]


class Nvidia(Host):
    """NVIDIA's trial API. Its catalogue tells which models have a free endpoint, and what their endpoints accept. The
    free endpoints of popular models are often overloaded and then stay silent, so the replies are streamed: a model
    that has not begun after two minutes will not."""

    name, title, API = "nvidia", "NVIDIA", "https://integrate.api.nvidia.com/v1"
    KEY, KEYS_AT = "NVIDIA_API_KEY", "https://build.nvidia.com/settings/api-keys"
    CATALOGUE, SHELF = "https://api.ngc.nvidia.com/v2", "qc69jvmznzxy"
    SILENCE = 120.0

    def __init__(self, *args: Any, **options: Any):
        super().__init__(*args, **options)
        self._struck: dict[int, set[str]] = {}  # HTTP status -> the models that got it in this session

    def models(self, describe: Describe) -> list[dict[str, Any]]:
        listed = {self._plain(model["id"]): model["id"] for model in self._fetch(f"{self.API}/models")["data"]}
        query = urllib.parse.urlencode({"q": json.dumps({"query": f"orgName:{self.SHELF}", "page": 0,
                                                         "pageSize": 1000})})
        found = self._fetch(f"{self.CATALOGUE}/search/catalog/resources/ENDPOINT?{query}")
        shelf = next(group["resources"] for group in found["results"] if group["groupValue"] == "ENDPOINT")
        offers = []
        for resource in shelf:
            labels = {label["key"]: label["unresolvedValues"] for label in resource["labels"]}
            model_id = listed.get(self._plain(f"{(labels.get('publisher') or [''])[0]}/{resource['name']}"))
            if not model_id or "nim_type_preview" not in labels.get("general", ()):  # it has no free endpoint
                continue
            offers.append((model_id, resource["name"], describe(model_id)))
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda offer: self._entry(*offer), offers))

    @staticmethod
    def _plain(model_id: str) -> str:
        """The API's ``kimi-k3.1-pro`` is ``kimi-k3_1-pro`` in the catalogue, and ``glm-5.3-flash`` is
        ``glm-5-3-flash``."""
        return re.sub(r"[._]", "-", model_id.lower())

    def _entry(self, model_id: str, name: str, twin: Mapping[str, Any] | None) -> dict[str, Any]:
        if twin is None:
            return {"id": f"{model_id}@{self.name}", "unlisted": True}
        try:
            spec = self._fetch(f"{self.CATALOGUE}/endpoints/{self.SHELF}/{urllib.parse.quote(name)}/spec")
            about, interface = (json.loads(part) if isinstance(part, str) else part or {}
                                for part in (spec.get("attributes"), spec.get("openAPISpec")))
            accepted = self._properties(interface)
        except (LookupError, OSError, ProviderError, TypeError, ValueError):  # it can be called without this, too
            about, accepted = {}, {}
        limits = [accepted.get("max_tokens") or {}, *((accepted.get("max_tokens") or {}).get("anyOf") or ())]
        efforts = (accepted.get("reasoning_effort") or {}).get("enum") or ()
        return {
            "id": f"{model_id}@{self.name}", "name": twin.get("name") or model_id, "created": twin.get("created") or 0,
            "context_length": (about.get("specifications") or {}).get("contextLength") or twin.get("context_length"),
            "architecture": TEXT, "pricing": FREE, "overloaded": bool(about.get("showUnavailableBanner")),
            "supported_parameters": ["max_tokens", *accepted, *(f"reasoning_effort={effort}" for effort in efforts)],
            "top_provider": {"max_completion_tokens": next((limit["maximum"] for limit in limits if "maximum" in limit),
                                                           None)}}

    @staticmethod
    def _properties(interface: Mapping[str, Any]) -> Mapping[str, Any]:
        """The parameters of the chat call in an OpenAPI description."""
        path = next((path for path in interface.get("paths") or {} if path.endswith("/chat/completions")), None)
        if path is None:
            return {}
        node = interface["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]
        for _ in range(8):
            if "$ref" not in node:
                break
            place, node = node["$ref"].removeprefix("#/").split("/"), interface
            for part in place:
                node = node[part]
        return node.get("properties") or {}

    def _payload(self, card: ModelCard, system: str, user: str, json_reply: bool) -> dict[str, Any]:
        payload = super()._payload(card, system, user, json_reply)
        payload["stream"] = True
        effort = self._config.senator_reasoning_effort
        if f"reasoning_effort={effort}" in card.parameters:
            payload["reasoning_effort"] = effort
        return payload

    def open(self, calls: int) -> str:
        self._struck.clear()
        return super().open(calls)

    def _chat(self, card: ModelCard, payload: Mapping[str, Any]) -> str:
        """These two refusals can be meant for one model only, but not if a second model gets the same."""
        try:
            return super()._chat(card, payload)
        except ProviderError as exc:
            if exc.status in (403, 429):
                struck = self._struck.setdefault(exc.status, set())
                struck.add(card.model_id)
                if len(struck) > 1:
                    enough = ProviderError("account", "NVIDIA refused two models, so it gets no more calls in this "
                                                      f"session: {exc}")
                    enough.status = exc.status
                    raise enough from exc
            raise

    def _parse(self, raw: bytes) -> Any:
        """Put a streamed reply together again. An error can also arrive in the middle of it."""
        if not re.match(rb"\s*(data|event|id)?:", raw):
            return super()._parse(raw)
        text, finish = [], "error"  # as long as it does not say how it ended
        for line in raw.decode("utf-8", "replace").split("\n"):
            data = line.strip().removeprefix("data:").strip()
            if not line.startswith("data:") or data == "[DONE]":
                continue
            chunk = json.loads(data)
            if chunk.get("error"):
                return chunk
            for choice in chunk.get("choices") or ():
                text.append((choice.get("delta") or {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
        return {"choices": [{"message": {"content": "".join(text)}, "finish_reason": finish}]}

    def _failure(self, status: int, body: Mapping[str, Any] | None, raw: bytes) -> ProviderError:
        body = body or {}
        error = body.get("error")
        text = self._say((error.get("message") if isinstance(error, dict) else error) or body.get("detail")
                         or body.get("title") or raw.decode("utf-8", "replace") or f"HTTP {status}")
        code = str(error.get("code")) if isinstance(error, dict) else ""
        if status < 400 and code in ("400", "413", "422"):  # it was refused after the stream had begun
            status = int(code)
        if status in (401, 403):
            return ProviderError("account" if status == 401 else "gone", f"NVIDIA rejected {self.KEY}: {text}. A new "
                                 "key can still need the phone check at https://build.nvidia.com, and a key expires "
                                 "after six months")
        if status == 402:
            return ProviderError("account", f"NVIDIA's free credits are used up: {text}")
        if status in (404, 410):
            return ProviderError("gone", text)
        if status in (400, 413, 422) and "degraded" not in text.lower():
            return ProviderError("refused", text)
        return ProviderError("busy", text)


@dataclass(frozen=True)
class Offer:
    """Who may take the calls to a model at Vercel, and what they can charge in US dollars, all together."""

    providers: tuple[str, ...]
    prompt: float  # for a token, as is the next one
    completion: float
    call: float
    private: bool  # whether all of them promise not to train on prompts


class Vercel(Host):
    """Vercel's AI Gateway on its free credit, which covers some of its models. The gateway passes a call on to one of
    several providers at different prices, so it is told which ones may take it."""

    name, title, API = "vercel", "Vercel", "https://ai-gateway.vercel.sh/v1"
    KEY, KEYS_AT = "AI_GATEWAY_API_KEY", "https://vercel.com/dashboard/ai-gateway/api-keys"
    SHOP = "https://vercel.com/ai-gateway/models"  # the only place that tells which models the free credit covers
    COVERED = re.compile(r'"copyString":"([^"]+)"(?:(?!"copyString").)*?"availableToFreeTier":(true|false)', re.DOTALL)
    PROVIDERS = 2  # how many of a model's providers may take a call: one can be down
    CRUMBS = 0.02  # US dollars that may be too little for a single call
    LAG = 600  # seconds after which Vercel's own count holds every call that has ended

    # Notes in the ledger
    SPENT = "vercel refused at"  # when Vercel last said that the credit is used up
    BOUGHT = "vercel key with bought credit"  # the fingerprint of the key whose account has held more than the free one
    METER = "vercel's own count"  # the key's fingerprint, the time, the figure, and whether it holds the senate's calls

    def __init__(self, *args: Any, **options: Any):
        super().__init__(*args, **options)
        self._offers: dict[str, Offer] = {}
        self._limit = self._config.vercel_cap_dollars

    # ---- the catalogue

    def models(self, describe: Describe) -> list[dict[str, Any]]:
        page = self._fetch(self.SHOP, {"RSC": "1", "Accept": "*/*"}, as_json=False)
        flags = {model_id: covered == "true" for model_id, covered in self.COVERED.findall(page)}
        if len(flags) < 100 or len(set(flags.values())) < 2:
            raise ValueError("the page about the free credit has another format than expected")
        return [self._entry(model, describe(model["id"])) for model in self._fetch(f"{self.API}/models")["data"]
                if flags.get(model["id"]) and model.get("type") == "language" and model.get("kind") != "router"
                and not model.get("deprecated_at")
                and not model["id"].startswith("perplexity/")]  # it searches the web in every call, for a further fee

    def _entry(self, model: Mapping[str, Any], twin: Mapping[str, Any] | None) -> dict[str, Any]:
        if twin is None:
            return {"id": f"{model['id']}@{self.name}", "unlisted": True}
        name, lab = twin.get("name"), (twin.get("name") or "").rpartition(": ")[0]
        if lab and model.get("name") and slug(twin.get("id") or "") != slug(model["id"]):  # the twin is another version
            name = f"{lab}: {model['name']}"
        prices = model.get("pricing") or {}
        efforts = [effort for option in model.get("reasoning_options") or () for effort in option.get("values") or ()]
        return {
            "id": f"{model['id']}@{self.name}", "name": name or model.get("name") or model["id"],
            "created": model.get("released") or 0, "context_length": model.get("context_window"),
            "architecture": {f"{way}_modalities": (model.get("modalities") or {}).get(way)
                             for way in ("input", "output")},
            "pricing": {"prompt": prices.get("input"), "completion": prices.get("output"), "overrides": [
                *({"prompt": tier["cost"]} for tier in prices.get("input_tiers") or ()),
                *({"completion": tier["cost"]} for tier in prices.get("output_tiers") or ())]},
            "supported_parameters": [*(model.get("supported_parameters") or ()),
                                     *(f"reasoning_effort={effort}" for effort in efforts)],
            "top_provider": {"max_completion_tokens": model.get("max_tokens")}}

    # ---- the money

    def _spent(self) -> float:
        return self._pacer.ledger.spent(self.name, self._pacer.now())

    def _balance(self) -> float | None:
        """What the account holds in US dollars, or None if Vercel does not say. A wrong key fails here, and so does an
        account that has ever held more than the free credit. Whoever buys credit gets none for free any more, so what
        is left there is bought, however little it is."""
        ledger, balance = self._pacer.ledger, None
        mark = hashlib.sha256(self._key.encode()).hexdigest()[:16]
        try:
            credit = self._request("GET", "/credits")
            balance = float(credit["balance"])
            self._read_meter(mark, float(credit["total_used"]))
        except ProviderError as exc:
            if exc.kind == "account":
                raise
        except (KeyError, TypeError, ValueError):
            pass
        if balance is not None and balance > VERCEL_CREDIT:
            ledger.take_note(self.BOUGHT, mark)
        if ledger.note(self.BOUGHT) == mark and not self._config.allow_bought_credit:
            raise ProviderError("account", f"the Vercel account has held more than ${VERCEL_CREDIT:g}, which the free "
                                           "credit never is. So these calls would cost bought credit. Use the key of "
                                           "an account without it, or allow it by the rule allow_bought_credit")
        return balance

    def _read_meter(self, mark: str, used: float) -> None:
        """Vercel also says what the account has used in all. That settles the calls whose cost has remained unknown,
        such as those that failed. The latest calls have to wait, because Vercel may count them a little later."""
        if not math.isfinite(used):
            return
        ledger, now = self._pacer.ledger, self._pacer.now()
        key, since, before, counts = json.loads(ledger.note(self.METER) or '["", 0, 0, false]')
        if key != mark or used < before:  # another key can be another account's, with a figure of its own
            ledger.take_note(self.METER, json.dumps([mark, now, used, False]))
            return
        ended = now - self._config.senator_timeout_seconds - self.LAG
        counts, done = ledger.correct(self.name, since, ended, used - before, counts)
        ledger.take_note(self.METER, json.dumps([mark, now, used, counts] if done else [mark, since, before, counts]))

    def _present_key(self) -> float:
        """How far the spending of the last ``SPENDING_DAYS`` days may go now."""
        cap, balance, spent = self._config.vercel_cap_dollars, self._balance(), self._spent()
        if spent >= cap:
            raise ProviderError("account", self._capped(cap))
        if balance is None:
            return cap
        if balance > self.CRUMBS:
            return min(cap, spent + balance)
        if self._pacer.now() - float(self._pacer.ledger.note(self.SPENT) or 0) < 24 * 3600:
            # The credit of a new month may only appear after a call, so one is made each day in spite of the balance.
            raise ProviderError("account", f"Vercel's free credit is used up: the balance is ${balance:.2f}")
        return cap

    def open(self, calls: int) -> str:
        super().open(calls)
        self._offers.clear()
        self._limit = self._present_key()
        return ""

    def usage(self) -> str:
        return f"${self._spent():.2f} of ${self._config.vercel_cap_dollars:.2f} used in {SPENDING_DAYS} days"

    def _capped(self, limit: float) -> str:
        if limit < self._config.vercel_cap_dollars:
            return "Vercel's free credit is nearly used up"
        return (f"the hard cap of ${limit:.2f} for {SPENDING_DAYS} days is reached: ${self._spent():.2f} are "
                "spent or reserved")

    @staticmethod
    def _dearest(prices: Mapping[str, Any]) -> tuple[float, float, float] | None:
        """US dollars for a prompt token, a completion token and a call, each at its dearest: for the longest prompt, at
        the busiest hour. None if one of them is unknown."""
        try:
            rates = dearest_rates({**prices, "request": 0, "overrides": [
                *({"prompt": tier["cost"]} for tier in prices.get("prompt_tiers") or ()),
                *({"prompt": tier["cost"]} for tier in prices.get("input_cache_write_tiers") or ()),
                {"prompt": prices.get("input_cache_write") or 0},
                *({"completion": tier["cost"]} for tier in prices.get("completion_tiers") or ()),
                {"completion": prices.get("internal_reasoning") or 0}]})
            fee, peak = (float(amount) for amount in (prices.get("request") or 0, (
                prices.get("peak_pricing") or {}).get("multiplier") or 1))
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if not rates or not 0 <= fee < math.inf or not 0 < peak < math.inf:
            return None
        return rates[0] * max(peak, 1) / 1e6, rates[1] * max(peak, 1) / 1e6, fee

    def _offer(self, card: ModelCard) -> Offer:
        """The cheapest providers of a model. Read once in every session, because prices change."""
        if card.wire_id not in self._offers:
            try:
                providers = self._fetch(f"{self.API}/models/{card.wire_id}/endpoints")["data"]["endpoints"]
            except (LookupError, OSError, ProviderError, TypeError, ValueError) as exc:
                raise ProviderError("gone" if getattr(exc, "kind", "") == "gone" else "down",
                                    f"Vercel's price list cannot be read: {one_line(exc)}") from exc
            found = sorted((not provider.get("has_no_training"), sum(prices[:2]), provider["provider_name"], prices)
                           for provider in providers if not provider.get("status")  # which is 0 as long as it is up
                           for prices in [self._dearest(provider.get("pricing") or {})] if prices)
            if not found:
                raise ProviderError("gone", "Vercel names no provider and no price for it")
            # Those that do not train on prompts come first, and then the cheapest.
            chosen = [offer for offer in found if offer[0] == found[0][0]][:self.PROVIDERS]
            _, _, names, prices = zip(*chosen, strict=True)
            # If one fails and the other takes over, both may charge.
            self._offers[card.wire_id] = Offer(names, *map(sum, zip(*prices, strict=True)), private=not found[0][0])
        return self._offers[card.wire_id]

    def _payload(self, card: ModelCard, system: str, user: str, json_reply: bool) -> dict[str, Any]:
        payload = super()._payload(card, system, user, json_reply)
        effort = self._config.senator_reasoning_effort
        if f"reasoning_effort={effort}" in card.parameters:
            payload["reasoning"] = {"effort": effort}
        offer = self._offer(card)
        payload["providerOptions"] = {"gateway": {"only": [*offer.providers], "sort": "cost",
                                                  **({"disallowPromptTraining": True} if offer.private else {})}}
        return payload

    def _chat(self, card: ModelCard, payload: Mapping[str, Any]) -> str:
        """Book the most that the call can cost, make it, and then book what it did cost. If that remains unknown, as
        after a broken connection, the first booking stays until Vercel's own count corrects it."""
        offer, ledger = self._offer(card), self._pacer.ledger
        size = 100 + sum(20 + len(message["content"].encode()) for message in payload["messages"])  # a token has at
        most = size * offer.prompt + payload["max_tokens"] * offer.completion + offer.call  # least one byte
        reservation = ledger.reserve(self.name, card.model_id, most, self._pacer.now(), self._limit)
        if reservation is None:  # other calls may cost less, or give back most of what is reserved for them
            raise ProviderError("capped", f"{self._capped(self._limit)}, and this call could cost ${most:.3f}")
        try:
            body = self._request("POST", "/chat/completions", payload, seconds=self._config.senator_timeout_seconds)
        except ProviderError as exc:
            # Refused, or not even sent to its end, so no provider has done anything.
            if 400 <= exc.status < 500 or isinstance(exc.__cause__, urllib.error.URLError):
                ledger.settle(reservation, 0.0)
            raise
        cost = self._cost(body)
        if cost is not None:
            ledger.settle(reservation, cost)
            if cost > most * 1.01:
                raise ProviderError("account", f"Vercel charged ${cost:.4f} for a call that could cost ${most:.4f} at "
                                               "most by its own price list. No more calls are made in this session. "
                                               "See https://vercel.com/dashboard/ai-gateway")
        return self._answer(body, payload)

    @staticmethod
    def _cost(body: Mapping[str, Any]) -> float | None:
        """What a call cost in all, in US dollars."""
        try:
            gateway = body["choices"][0]["message"]["provider_metadata"]["gateway"]
        except (IndexError, KeyError, TypeError):
            gateway = {}
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        for cost in (gateway.get("gatewayCost"), gateway.get("cost"), usage.get("cost")):
            try:
                dollars = float(cost)
            except (TypeError, ValueError):
                continue
            if 0 <= dollars < math.inf:
                return dollars
        return None

    def _failure(self, status: int, body: Mapping[str, Any] | None, raw: bytes) -> ProviderError:
        body = body or {}
        error = body.get("error")
        inner = error if isinstance(error, dict) else body
        text = self._say((inner.get("message") if isinstance(error, dict) else error) or f"HTTP {status}")
        kind = str(inner.get("type") or "")
        if kind == "customer_verification_required":
            return ProviderError("account", f"Vercel gives its credit only to accounts with a payment card: {text}")
        if status == 402:
            self._pacer.ledger.take_note(self.SPENT, repr(self._pacer.now()))
            return ProviderError("account", f"Vercel's free credit is used up: {text}")
        if status == 404:
            return ProviderError("gone", text)
        if status == 429 or status == 403 and (kind == "no_providers_available" or "free tier" in text.lower()):
            # This model, and often for an hour only. Vercel's own text advises to buy credit, which ends the free one.
            return ProviderError("busy", f"Vercel does not serve it to this account at the moment (HTTP {status})")
        if status in (401, 403):
            return ProviderError("account", f"Vercel rejected {self.KEY}: {text}")
        if status in (400, 413, 422):
            return ProviderError("refused", text)
        return ProviderError("down" if status >= 500 else "busy", text)


CLASSES: Mapping[str, type[Host]] = {host.name: host for host in (OpenRouter, Nvidia, Vercel)}


class Floor:
    """The senators' line to the outside: all hosts of the constitution together. ``keys`` holds their API keys by the
    names of the environment variables."""

    def __init__(self, config: ConstitutionConfig, ledger: Ledger, keys: Mapping[str, str],
                 send: Callable[..., tuple[Any, ...]] = send, **timing: Any):
        def client(name: str) -> Host:
            host = CLASSES[name]
            return host(config, Pacer(ledger, config, name, **timing), keys.get(host.KEY, ""), send=send)

        self.hosts = {name: client(name) for name in config.hosts}
        self.router = self.hosts.get(OPENROUTER) or client(OPENROUTER)  # its public catalogue is needed in any case

    def missing(self) -> str:
        """Why there can be no session. Empty if at least one host can be used."""
        reasons = [host.missing() for host in self.hosts.values()]
        return "" if "" in reasons else ". Or: ".join(reasons)

    def open(self, calls: Mapping[str, int]) -> tuple[dict[str, str], list[str]]:
        """Get these hosts ready for a session that will make so many calls to each. Returns the ones that cannot be
        used, with the reasons, and the warnings of the others."""
        def ready(name: str) -> str | ProviderError:
            try:
                return self.hosts[name].open(calls[name])
            except ProviderError as exc:
                if exc.status not in (0, 429):  # what is used up for today, or for this month, comes back by itself
                    self.hosts[name].closed = exc
                return exc

        if not calls:
            return {}, []
        with ThreadPoolExecutor(len(calls)) as pool:
            answers = dict(zip(calls, pool.map(ready, calls), strict=True))
        return ({name: str(answer) for name, answer in answers.items() if isinstance(answer, ProviderError)},
                [answer for answer in answers.values() if isinstance(answer, str) and answer])

    def complete(self, card: ModelCard, system: str, user: str, *, json_reply: bool = False) -> str:
        return self.hosts[card.host].complete(card, system, user, json_reply=json_reply)

    def readiness(self, ask: bool = False) -> dict[str, str]:
        """How each host stands, for people. With ``ask``, the hosts are asked whether they take the keys."""
        def stands(host: Host) -> str:
            return host.missing() or host.refusal(ask) or ", ".join(filter(None, ("ready", host.usage())))

        with ThreadPoolExecutor(len(self.hosts)) as pool:
            return dict(zip((host.title for host in self.hosts.values()), pool.map(stands, self.hosts.values()),
                            strict=True))
