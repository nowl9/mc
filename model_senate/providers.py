"""The senate's lines to its models.

* The senators: OpenRouter, with ``OPENROUTER_API_KEY``.
* ChatGPT: ``codex exec``, with the ChatGPT login of the Codex CLI.
* Gemini: ``agy -p``, with the Google login of the Antigravity CLI, or ``google.colab.ai`` inside Colab.
* Claude: ``claude -p``, with the Claude login of Claude Code, or the Anthropic SDK, with ``ANTHROPIC_API_KEY``.

Whatever goes wrong here leaves as a ProviderError, so that one model's failure costs its seat and not the session.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import http.client
import importlib.util
import inspect
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from functools import partial, wraps
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence, TypeVar

from .config import ConstitutionConfig, SenateError
from .whip import ERRAND, Errand, ModelCard, Pacer

T = TypeVar("T")

# How hard the leaders think: framing and writing up are routine, a Court case is not.
ROUTINE_EFFORT, COURT_EFFORT = "medium", "high"


class ProviderError(SenateError):
    """A model gave no usable answer. ``kind`` says what could help:

    * ``busy``: congestion or an outage of this model. Another one may answer, or this one later.
    * ``down``: its host cannot be reached, or is out of order. Its other models will probably not answer either.
    * ``capped``: the call was not made, because it could take the costs over a cap. A cheaper model may still fit.
    * ``timeout``: no answer in time.
    * ``silent``: not a sign of life for minutes, though there would still be time.
    * ``gone``: the endpoint was withdrawn, or the account's privacy settings exclude it.
    * ``refused``: the model or its host will not take this request.
    * ``recused``: safeguards do not allow this question, or would have another model answer it.
    * ``unusable``: the reply was empty or cut off.
    * ``account``: nothing on this account will work until the user acts, or until tomorrow.

    ``resume_at`` (seconds since the epoch) is set when the whole account has to pause.
    """

    status = 0  # the HTTP status, if a host has answered with an error

    def __init__(self, kind: str, message: str, *, resume_at: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.resume_at = resume_at


@dataclass(frozen=True)
class Reply:
    """A leader's answer, and the exact model that wrote it."""

    text: str
    model: str
    note: str = ""  # what the user should know about this answer, such as that the usual model did not write it


CONTROL_CODES = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # all but the tab and the line feed


def clean(text: str) -> str:
    """Text that every later step can take. A reply can hold half an emoji, a null byte or codes that a terminal
    obeys, and SQLite, a command line or the user's screen would choke on them."""
    text = text.encode("utf-8", "replace").decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return CONTROL_CODES.sub(" ", text).strip()


def one_line(text: Any, limit: int = 300) -> str:
    text = " ".join(clean(str(text)).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


# How hosts and commands say that safeguards have stopped a request
SAFEGUARDS = re.compile(r"\bflagged\b|\bsafeguards?\b|\bmoderation\b|content safety|content[ _-](filter|(\w+ )?polic)|"
                        r"(usage|safety|misalignment|cyber|bio)[ _]polic|for safety reasons", re.IGNORECASE)


def flagged(why: Any = None) -> ProviderError:
    """The model's safeguards have stopped the question. ``why`` is a category such as "cyber", or a message."""
    why = one_line(why or "")
    why = why.replace("_", " ") if why.isidentifier() else why
    return ProviderError("recused", "its safeguards flagged this question" + (f": {why}" if why else ""))


def failed(told: str) -> ProviderError:
    """A leader gave no answer, for the reason that its command or its API has ``told``."""
    return flagged(told) if SAFEGUARDS.search(told) else ProviderError("busy", told)


def misfit(name: str, key: str) -> str:
    """What is wrong with a key that no HTTP header can carry. It must not get as far as a header, because the
    libraries that refuse it quote it in their error."""
    if re.fullmatch("[!-~]*", key):
        return ""
    return f"{name} holds a space, a line break or another character that no key has. Copy it again"


def contained(complete: Callable[..., T]) -> Callable[..., T]:
    """Let only ProviderErrors out of a model's call, so that a surprise costs one voice and not the session. The text
    of the surprise is not repeated, because it could quote a key."""
    @wraps(complete)
    def call(*args: Any, **kwargs: Any) -> T:
        try:
            return complete(*args, **kwargs)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("busy", f"an unexpected {type(exc).__name__}") from exc

    return call


def within(seconds: float, work: Callable[[], T]) -> T:
    """Run ``work`` under a wall-clock limit. The timeouts of HTTP libraries only limit the silence between two reads,
    and OpenRouter breaks the silence with whitespace for as long as a model is thinking."""
    done: queue.SimpleQueue[tuple[T | None, Exception | None]] = queue.SimpleQueue()

    def run() -> None:
        try:
            done.put((work(), None))
        except Exception as exc:
            done.put((None, exc))

    threading.Thread(target=run, daemon=True).start()
    try:
        result, error = done.get(timeout=seconds)
    except queue.Empty:
        raise ProviderError("timeout", f"no answer within {seconds:g} s") from None
    if error is not None:
        raise error
    return result


# -------------------------------------------------------------------- the hosts of the senators


def send(method: str, url: str, headers: Mapping[str, str], body: bytes | None,
         timeout: float) -> tuple[int, bytes, Mapping[str, str]]:
    """One HTTP request. Returns the status, the body and the headers of the reply, whatever the status is."""
    request = urllib.request.Request(url, data=body, method=method, headers={
        "Content-Type": "application/json", "User-Agent": "model-senate"})
    for name, value in headers.items():
        request.add_unredirected_header(name, value)  # or the key would follow a redirect to any other host
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read(), exc.headers


def fetch(url: str) -> bytes:
    """A public document."""
    status, body, *_ = within(60, lambda: send("GET", url, {}, None, 30))
    if status != 200:
        raise OSError(f"HTTP {status}")
    return body


def without_thoughts(reply: str) -> str:
    """Take out the model's reasoning, which some hosts leave at the head of the reply. If it never ends, there is no
    answer. The opening tag can be missing, because it was part of the prompt: then a closing tag ends the reasoning
    if a new line, the first word of the answer or nothing at all comes next. Otherwise a sentence mentions it."""
    thoughts, tag, answer = reply.partition("</think>")
    if thoughts.lstrip().startswith("<think>") or (
            tag and "<think>" not in thoughts and re.match(r"\s*(\n|$)|[\w#*{]", answer)):
        return answer
    return reply


class Host:
    """A host that runs models behind OpenAI's chat format. Every model call waits for its slot with the pacer first,
    so none can break the rate limit."""

    name = ""  # in the constitution and behind the @ of a model's id
    title = ""
    API = ""
    SILENCE = float("inf")  # seconds after which a reply that has not even begun is given up
    KEY, KEYS_AT = "", ""  # the environment variable with the key, and where to create one
    OPTIONAL = ("response_format", "reasoning_effort")  # what a request can do without

    def __init__(self, config: ConstitutionConfig, pacer: Pacer, api_key: str,
                 send: Callable[..., tuple[int, bytes]] = send):
        self._config = config
        self._pacer = pacer
        self._key = api_key.strip()
        self._send = send
        self.closed: ProviderError | None = None  # why this session makes no more calls

    def missing(self) -> str:
        if not self._key:
            return f"{self.KEY} is not set. Create a key at {self.KEYS_AT}"
        return misfit(self.KEY, self._key)

    def refusal(self, ask: bool = True) -> str:
        """Why the host cannot be used now, as far as it says so without a model call, or has said so in the latest
        session. Empty if it may work. Without ``ask``, no request is made."""
        try:
            if ask:
                self._present_key()
        except ProviderError as exc:
            if exc.kind == "account":
                return str(exc)
        closed = self.closed
        return str(closed) if closed and closed.status != 429 else ""  # too many calls do not matter for long

    def _present_key(self) -> Any:
        """Make a request that costs nothing and fails with a wrong key, if the host has one. Raises a ProviderError of
        the kind "account" if no call can be made now."""

    def models(self, describe: Callable[[str], Mapping[str, Any] | None]) -> list[dict[str, Any]]:
        """What the host offers, as entries in the form of OpenRouter's catalogue."""
        raise NotImplementedError

    def _fetch(self, url: str, headers: Mapping[str, str] | None = None, *, as_json: bool = True) -> Any:
        """A public document of this host. The key is not needed, so it is not sent."""
        status, body, *_ = within(60, lambda: self._send("GET", url, headers or {}, None, 60))
        if status != 200:
            raise ProviderError("gone" if status in (404, 410) else "down",
                                f"HTTP {status} from {url.partition('?')[0]}")
        return json.loads(body) if as_json else body.decode()

    def open(self, calls: int) -> str:
        """Get ready for a session that will make this many calls. Raises a ProviderError if none can be made, and
        returns a warning if they may not all be possible."""
        self.closed = None
        return ""

    def usage(self) -> str:
        """What has been used up, for people."""
        return ""

    @contained
    def complete(self, card: ModelCard, system: str, user: str, *, json_reply: bool = False) -> str:
        payload = self._payload(card, system, user, json_reply and "response_format" in card.parameters)
        for last_try in (False, True):
            try:
                self._pacer.wait()
            except SenateError as exc:  # today's requests are spent, or the ledger cannot count them
                raise ProviderError("account", str(exc)) from exc
            if self.closed:  # since this call began to wait
                raise self.closed
            try:
                return self._chat(card, payload)
            except ProviderError as exc:
                if exc.kind == "account":
                    self.closed = exc
                if exc.resume_at is not None:
                    self._pacer.hold(exc.resume_at)  # after the last try too, because it holds for every call
                elif exc.kind == "refused" and payload.keys() & self.OPTIONAL:
                    for name in self.OPTIONAL:  # a host can reject what its catalogue lists, such as JSON mode
                        payload.pop(name, None)  # NVIDIA then blames its safety screening, too
                elif exc.kind == "refused" and SAFEGUARDS.search(str(exc)):
                    raise ProviderError("recused", f"the safeguards of its host flagged this question: {exc}") from exc
                else:
                    raise
                if last_try:
                    raise
        raise AssertionError("unreachable")

    def _payload(self, card: ModelCard, system: str, user: str, json_reply: bool) -> dict[str, Any]:
        limit = self._config.senator_max_tokens
        return {"model": card.wire_id,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": min(limit, card.max_output or limit),
                **({"response_format": {"type": "json_object"}} if json_reply else {})}

    def _chat(self, card: ModelCard, payload: Mapping[str, Any]) -> str:
        return self._answer(self._request("POST", "/chat/completions", payload,
                                          seconds=self._config.senator_timeout_seconds), payload)

    def _answer(self, body: Mapping[str, Any], payload: Mapping[str, Any]) -> str:
        try:
            return self._read(body, payload)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ProviderError("busy", f"{self.title}'s reply holds no answer") from exc

    def _read(self, body: Mapping[str, Any], payload: Mapping[str, Any]) -> str:
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text") or "" for part in content)
        finish = str(choice.get("finish_reason")).replace("-", "_")
        if finish == "content_filter":  # what came before that is not the whole answer
            declined = one_line(choice["message"].get("refusal") or "", 200)
            raise ProviderError("recused", f"\u201c{declined}\u201d" if declined else
                                "the safeguards of its host stopped the answer")
        if finish == "length":
            raise ProviderError("unusable", f"the reply was cut off at {payload['max_tokens']} tokens")
        text = without_thoughts(content).strip()
        if finish == "error" or not text:
            raise ProviderError("unusable", "the reply was empty" if not text else "the reply broke off")
        return text

    def _request(self, method: str, path: str, payload: Mapping[str, Any] | None = None, *, key: bool = True,
                 seconds: float = 30.0) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._key}"} if key else {}
        data = json.dumps(payload).encode() if payload is not None else None
        patience = min(seconds, self.SILENCE)
        try:
            status, raw, *_ = within(seconds, partial(self._send, method, self.API + path, headers, data, patience))
        except TimeoutError:
            raise ProviderError("silent" if patience < seconds else "timeout",
                                f"no answer within {patience:g} s") from None
        except (OSError, http.client.HTTPException) as exc:
            hint = (". On a Mac, double-click Install Certificates.command in Python's folder in Applications"
                    if "CERTIFICATE_VERIFY_FAILED" in str(exc) else "")
            raise ProviderError("down", f"{self.title} cannot be reached: {one_line(exc)}{hint}") from exc
        try:
            body = self._parse(raw)
        except (ValueError, RecursionError):
            body = None
        # The status proves nothing: a host that has accepted a call answers 200, and a failure arrives in the body.
        if isinstance(body, dict) and status < 400 and not body.get("error"):
            return body
        if isinstance(body, dict) or 400 <= status < 500:
            failure = self._failure(status, body if isinstance(body, dict) else None, raw)
        else:
            failure = ProviderError("down" if status >= 500 else "busy",
                                    f"{self.title} answered with HTTP {status} and no JSON object")
        failure.status = status if status >= 400 else 0
        raise failure

    def _parse(self, raw: bytes) -> Any:
        return json.loads(raw)

    def _failure(self, status: int, body: Mapping[str, Any] | None, raw: bytes) -> ProviderError:
        """What a failed request means for the senate. Without a JSON object in the reply, ``body`` is None."""
        raise NotImplementedError

    def _say(self, text: Any) -> str:
        """A host's message, on one line and without the key."""
        return one_line(str(text).replace(self._key, "[key]") if self._key else text)


class OpenRouter(Host):
    name, title, API = "openrouter", "OpenRouter", "https://openrouter.ai/api/v1"
    KEY, KEYS_AT = "OPENROUTER_API_KEY", "https://openrouter.ai/settings/keys"
    CHARGED = "openrouter charged for a free model at "  # the key of a note in the ledger: the time, and what to say

    def models(self, describe: Any = None) -> list[dict[str, Any]]:
        """The public catalogue. It needs no key, so it gets none."""
        return self._request("GET", "/models", key=False)["data"]

    def requests_left(self) -> int | None:
        """How many free requests OpenRouter will still take today, or None if it does not say. Every session begins
        with this call, so that an invalid key fails before anything has been spent."""
        try:
            return int(self._request("GET", "/key")["data"]["free_model_daily_requests"]["remaining"])
        except ProviderError as exc:
            if exc.kind == "account":
                raise
        except (KeyError, TypeError, ValueError):
            pass
        return None

    def _present_key(self) -> int:
        """How many requests are left for today."""
        charged_at, _, why = self._pacer.ledger.note(self.CHARGED).partition(" ")
        if why and self._pacer.now() - float(charged_at) < 3600:  # or every question would be charged once more
            raise ProviderError("account", why)
        granted, left = self.requests_left(), self._config.openrouter_daily_requests - self._pacer.requests_today()
        if granted is not None:
            left = min(left, granted)
        if left <= 0:
            raise ProviderError("account", "today's OpenRouter requests are used up. The count restarts at 00:00 UTC")
        return left

    def open(self, calls: int) -> str:
        super().open(calls)
        left = self._present_key()
        if left < calls:
            return f"Only {left} OpenRouter requests are left for today, and a session needs at least {calls}."
        return ""

    def usage(self) -> str:
        return f"{self._pacer.requests_today()} requests today"

    def _payload(self, card: ModelCard, system: str, user: str, json_reply: bool) -> dict[str, Any]:
        payload = super()._payload(card, system, user, json_reply)
        # The settings of an account can add a web search to every request, and that costs money on free models too.
        payload["plugins"] = [{"id": "web", "enabled": False}]
        if "reasoning" in card.parameters:
            payload["reasoning"] = {"effort": self._config.senator_reasoning_effort, "exclude": True}
        if not card.model_id.endswith(":free"):
            payload["provider"] = self._price_cap(card)
        return payload

    def _price_cap(self, card: ModelCard) -> dict[str, Any]:
        """The last check before money is spent: a paid model must be on the user's list, and OpenRouter must not
        route the call to a host that charges more than the whip saw."""
        if not self._config.allow_micro_budget_seats or card.model_id not in self._config.micro_budget_models:
            raise ProviderError("refused", f"{card.model_id} costs money and is not an approved micro-budget seat")
        return {"max_price": {"prompt": round(card.prompt_price * 1.01, 6),
                              "completion": round(card.completion_price * 1.01, 6)}}

    def _chat(self, card: ModelCard, payload: Mapping[str, Any]) -> str:
        try:
            return super()._chat(card, payload)
        except ProviderError as exc:
            if exc.kind == "account" and "provider" in payload:  # an empty balance stops the paid seats only
                raise ProviderError("refused", str(exc)) from exc
            raise

    def _read(self, body: Mapping[str, Any], payload: Mapping[str, Any]) -> str:
        choice = body["choices"][0]
        if choice.get("error"):
            raise self._failure(200, choice, b"")
        cost = (body.get("usage") or {}).get("cost")
        if payload["model"].endswith(":free") and isinstance(cost, (int, float)) and cost > 0:
            why = (f"OpenRouter charged ${cost:g} for {payload['model']}, which is listed as free. The senate makes no "
                   "more calls to OpenRouter for an hour. See https://openrouter.ai/activity and "
                   "https://openrouter.ai/settings/plugins")
            with contextlib.suppress(SenateError):  # without the note, this session ends all the same
                self._pacer.ledger.take_note(self.CHARGED, f"{self._pacer.now()!r} {why}")
            raise ProviderError("account", why)
        return super()._read(body, payload)

    def _failure(self, status: int, body: Mapping[str, Any] | None, raw: bytes) -> ProviderError:
        """What an OpenRouter error means for the senate. Only its message is kept: the rest can name the account."""
        if body is None:
            return ProviderError("busy", f"OpenRouter answered with HTTP {status} and no JSON object")
        error = body.get("error")
        error = error if isinstance(error, dict) else {"message": error}
        meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        code = error["code"] if isinstance(error.get("code"), int) else status
        limit = str(meta.get("limit_source") or "")
        text = self._say(error.get("message") or f"HTTP {code}")
        if meta.get("provider_name"):
            text += f" ({one_line(meta['provider_name'], 40)})"

        if code in (401, 402) and not limit and (meta.get("provider_name") or meta.get("provider_code")):
            return ProviderError("busy", f"the model's host rejected the call: {text}")  # so the account is fine
        if meta.get("error_type") in ("content_policy_violation", "refusal") or code == 403 and meta.get("reasons"):
            return ProviderError("recused", f"the safeguards of its host flagged this question: {text}")
        if code == 403 and not meta.get("provider_name") and re.match("(request )?blocked", text, re.IGNORECASE):
            return ProviderError("account", f"a guardrail of your OpenRouter account stops this question: {text}")
        if code == 401:
            return ProviderError("account", f"OpenRouter rejected OPENROUTER_API_KEY: {text}")
        if code == 402 and limit != "openrouter_in_flight_budget":
            return ProviderError("account", f"OpenRouter wants payment: {text}")
        if code == 429 and (limit == "openrouter_free_tier_daily" or "per-day" in text):
            return ProviderError("account", f"OpenRouter's free requests for today are used up: {text}")
        if code == 429 and (limit == "openrouter_free_tier_per_minute" or "per-min" in text):
            try:
                resume_at = int(meta["headers"]["X-RateLimit-Reset"]) / 1000 + 1  # it comes in milliseconds
            except (KeyError, TypeError, ValueError):
                resume_at = float("inf")  # the pacer caps the pause
            return ProviderError("busy", f"the account's requests for this minute are used up: {text}",
                                 resume_at=resume_at)
        if code == 404:
            if meta.get("ineligibility_reasons") or re.search("data policy|privacy|guardrail", text, re.IGNORECASE):
                text += ". Your settings at https://openrouter.ai/settings/privacy exclude this model"
            return ProviderError("gone", text)
        if code in (400, 403, 413, 422):
            return ProviderError("refused", text)
        return ProviderError("busy", text)


# -------------------------------------------------------------------- the leaders' command-line tools

# The commands get these variables and no others. A stray CODEX_API_KEY would silently replace the ChatGPT login with
# paid API access, and no model should be able to read this process's keys.
PASSED_ON = frozenset(
    "PATH HOME USER LOGNAME SHELL LANG LC_ALL LC_CTYPE TZ TMPDIR HTTPS_PROXY HTTP_PROXY ALL_PROXY NO_PROXY "
    "https_proxy http_proxy all_proxy no_proxy SSL_CERT_FILE SSL_CERT_DIR NODE_EXTRA_CA_CERTS DBUS_SESSION_BUS_ADDRESS "
    "XDG_RUNTIME_DIR XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME XDG_STATE_HOME CODEX_HOME "
    "CODEX_CA_CERTIFICATE".split())

GRACE_SECONDS = 5  # how long a command that is told to end may take over it
_running: dict[subprocess.Popen, Errand] = {}  # with what they are for
_rooms: set[str] = set()
_door = threading.RLock()  # guards the next name, so that no command slips in after stop_all; a signal can re-enter it
_closed = False


def stop(process: subprocess.Popen) -> None:
    """End a command and everything it started."""
    with contextlib.suppress(OSError):  # the group is gone
        os.killpg(process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=GRACE_SECONDS)
        os.killpg(process.pid, signal.SIGKILL)


def call_off(errand: Errand) -> None:
    """End the commands that work on this errand, unless it is too late for that. The page waits for this, so it returns
    at once: some commands take a while to end."""
    if errand.call_off():
        for process, owner in list(_running.items()):
            if errand in (owner, owner.whole):
                threading.Thread(target=stop, args=(process,), daemon=True).start()


@atexit.register
def stop_all() -> None:
    """End every command, clear up after it, and start no more: this process is about to exit."""
    global _closed
    with contextlib.suppress(ValueError):  # this is not the main thread
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not cut this short
    with _door:
        _closed = True
    for process in list(_running):
        stop(process)
    for room in list(_rooms):
        shutil.rmtree(room, ignore_errors=True)


def die_with_children(*also: signal.Signals) -> None:
    """Take the commands along when this process is told to end. They run in sessions of their own, so the signal does
    not reach them, and Python would exit without the ``atexit`` handlers. ``also`` names further signals to obey."""
    def end(number: int, frame: Any) -> None:
        stop_all()
        os._exit(128 + number)

    for number in (signal.SIGTERM, signal.SIGHUP, *also):
        if signal.getsignal(number) is not signal.SIG_IGN:  # nohup asks to outlive the terminal
            signal.signal(number, end)


@contextlib.contextmanager
def empty_room() -> Iterator[str]:
    """A folder of its own for a command to start in. It is gone afterwards, even if a signal ends this process."""
    with tempfile.TemporaryDirectory(prefix="senate-") as room:
        _rooms.add(room)
        try:
            yield room
        finally:
            _rooms.discard(room)


def run(argv: Sequence[str], *, seconds: float, stdin: str = "", cwd: str = "/",
        extra: Mapping[str, str] | None = None) -> tuple[int, str, str]:
    """Run a command and return its exit code, output and errors. ``extra`` holds environment variables for it alone.

    It runs in a session of its own, without a terminal, so it cannot stop to ask for a login. It never sees this
    process's stdin, which belongs to the MCP client when the senate runs as an MCP server.
    """
    environment = {**{name: value for name, value in os.environ.items() if name in PASSED_ON}, **(extra or {})}
    errand = ERRAND.get()  # not in the threads below, which have none
    errand.check()

    def start() -> subprocess.Popen:
        with _door:
            if _closed:
                raise ProviderError("account", "the senate is shutting down")
            try:
                process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           cwd=cwd, env=environment, start_new_session=True, encoding="utf-8",
                                           errors="replace")
            except OSError as exc:
                raise ProviderError("account", f"cannot start {argv[0]}: {exc.strerror}") from exc
            except ValueError as exc:  # an argument that holds a null byte or half an emoji
                raise ProviderError("refused", f"cannot pass this prompt to {argv[0]}: {one_line(exc)}") from exc
            _running[process] = errand
            return process

    # Python handles signals in the main thread. Because the start has a thread of its own, a signal that tells this
    # process to end has to wait at the door until the command is on the list.
    with within(seconds, start) as process:
        try:
            if errand.called_off:  # before the command was on the list
                stop(process)
            output, errors = process.communicate(stdin, timeout=seconds)
        except subprocess.TimeoutExpired:
            raise ProviderError("timeout", f"no answer within {seconds:g} s") from None
        finally:
            stop(process)  # if it has ended by itself, then what it left behind, such as an MCP server that agy started
            _running.pop(process, None)
            errand.check()  # a command that the user has ended has not failed
    return process.returncode, output, errors


class Leader:
    """What the leaders have in common."""

    SEARCHES = False  # whether ``complete`` can also ``search`` the web

    def missing(self) -> str:
        raise NotImplementedError

    def readiness(self) -> str:
        """For people: "ready", perhaps with what they should know, or else what is missing."""
        return self.missing() or "ready"

    def on_plan(self) -> Leader | None:
        """The same leader for what no ruling needs, which must never be billed. None if it could only be billed."""
        return self


UNSEARCHED = "it has found nothing on the web, so its notes would be from memory"


def locate(command: str) -> str | None:
    """Where this command is, also in the folder where its maker's installer puts it: a terminal that was open before
    does not look there yet, and an app can start the senate with a short PATH."""
    installed = Path.home() / ".local/bin" / command
    return shutil.which(command) or (str(installed) if installed.is_file() else None)


def typed(command: str) -> str:
    """The command as the user can type it. Claude's installer only says how to add its folder to the PATH, so on a Mac
    no terminal knows "claude" after it, not even a new one."""
    return command if shutil.which(command) or not locate(command) else f"~/.local/bin/{command}"


# -------------------------------------------------------------------- ChatGPT


class ChatGPT(Leader):
    """ChatGPT on the user's ChatGPT plan, through the Codex CLI.

    Codex is a coding agent. Its read-only sandbox stops it from writing, but not from reading files or browsing, and
    the prompt holds text by other models. So its tools are switched off, and it starts in an empty directory.
    """

    SWITCHED_OFF = ("shell_tool", "view_image", "image_generation", "apps", "plugins", "remote_plugin", "goals",
                    "hooks", "multi_agent", "sleep_tool", "tool_suggest", "browser_use", "computer_use",
                    "unbounded_connection_retries")
    SEARCHES = True
    INSTALL = "curl -fsSL https://chatgpt.com/codex/install.sh | sh"  # without Node.js, which few people have
    UNNAMED = "Codex's default model"
    REROUTED = re.compile(r"model rerouted: \S+ -> (\S+)")  # what Codex says if OpenAI has another model answer
    # If OpenAI's filter stops an answer, Codex has the model write a harmless one. Often only its log tells of that.
    LOG = {"RUST_LOG": "error,opentelemetry_sdk=off,opentelemetry_otlp=off,codex_core::responses_retry=warn"}
    # Without the first switch the model can read any file, and without the second a dead network never returns.
    ESSENTIAL = frozenset({"shell_tool", "unbounded_connection_retries"})
    SETTINGS = ('approval_policy="never"', "agents.enabled=false",
                "tools.experimental_request_user_input.enabled=false", "project_doc_max_bytes=0",
                "skills.bundled.enabled=false", "skills.include_instructions=false",
                "include_permissions_instructions=false", "include_apps_instructions=false",
                "include_collaboration_mode_instructions=false", "include_environment_context=false")

    def __init__(self, config: ConstitutionConfig):
        self._name = config.chatgpt_command
        self._model = config.chatgpt_model
        self._seconds = config.leader_timeout_seconds
        self._turn = threading.Lock()  # two calls at once can spoil the stored login while refreshing it

    @property
    def _command(self) -> str:
        return locate(self._name) or self._name

    def missing(self) -> str:
        if not locate(self._name):
            return f"the Codex CLI ({self._name}) is not installed. Get it with: {self.INSTALL}"
        try:
            code, output, errors = run([self._command, "login", "status"], seconds=30)
        except ProviderError as exc:
            return f"the Codex CLI does not work: {exc}"
        if code or "Logged in using ChatGPT" not in output + errors:  # it can also hold an API key, which costs money
            return f"the Codex CLI has no ChatGPT login. Log in with: {typed(self._name)} login"
        return ""

    def model(self, *, court: bool = False) -> str:
        """The model that it will probably answer with. The same goes for the other leaders."""
        return self._model or self._default_model() or self.UNNAMED

    @contained
    def complete(self, system: str, user: str, *, court: bool = False, search: bool = False) -> Reply:
        prompt, effort = f"{system}\n\n{user}", COURT_EFFORT if court else ROUTINE_EFFORT
        with self._turn:
            model = self._model or self._default_model()
            try:
                return Reply(self._exec(prompt, effort, model, search), model or self.UNNAMED)
            except ProviderError as exc:
                if exc.kind == "recused" or self._model or not model or "model" not in str(exc).lower():
                    raise
                return Reply(self._exec(prompt, effort, "", search), self.UNNAMED)  # the list offers more than the plan

    def _default_model(self) -> str:
        """The model that Codex would choose, by its own list. Codex does not say which model answers, so the only way
        to know is to ask for one by its name. Empty if the list cannot be read: then Codex chooses."""
        try:
            _, output, _ = run([self._command, "debug", "models"], seconds=30)
            offered = [model for model in json.loads(output)["models"] if model["visibility"] == "list"]
            return min(offered, key=lambda model: model["priority"])["slug"]
        except (ProviderError, KeyError, TypeError, ValueError):
            return ""

    def _exec(self, prompt: str, effort: str, model: str, search: bool) -> str:
        """With ``search``, it can open the pages that OpenAI's index knows, but no address that a page makes up: that
        could carry the question away. Its other tools stay off."""
        with empty_room() as room:
            settings = (*self.SETTINGS, f'web_search="{"indexed" if search else "disabled"}"',
                        f'model_reasoning_effort="{effort}"', *self._login_store())
            argv = [self._command, "exec", "--sandbox", "read-only", "--ephemeral", "--skip-git-repo-check",
                    "--ignore-user-config", "--ignore-rules", "--json", "--color", "never", "--cd", room,
                    *(["--model", model] if model else []), *self._switches(),
                    *(part for setting in settings for part in ("-c", setting)), "-"]
            code, output, errors = run(argv, seconds=self._seconds, stdin=prompt, cwd=room, extra=self.LOG)
        answer, failure, other, searched = self._read(output)
        if 'error_kind="content_filter"' in errors:
            raise flagged("content_filter")
        if other:
            raise ProviderError("recused", f"OpenAI's safeguards would have {other} answer this question instead. See "
                                           "https://chatgpt.com/cyber")
        if code:
            raise failed(one_line(failure or errors.strip().rpartition("\n")[2] or f"exit code {code}"))
        if not answer.strip():
            raise ProviderError("unusable", "the reply was empty")
        if search and not searched:
            raise ProviderError("unusable", UNSEARCHED)
        return answer.strip()

    def _switches(self) -> list[str]:
        """The features to switch off. Their names change between versions, and an unknown name stops Codex."""
        _, output, _ = run([self._command, "features", "list"], seconds=30)
        known = {line.split()[0] for line in output.splitlines() if line.strip()}
        if not known >= self.ESSENTIAL:
            raise ProviderError("account", "this version of the Codex CLI cannot be locked down. Update it with: "
                                           f"{self.INSTALL}")
        return [part for name in self.SWITCHED_OFF if name in known for part in ("--disable", name)]

    @staticmethod
    def _login_store() -> list[str]:
        """``--ignore-user-config`` also drops the setting that says the login is in the system's keyring."""
        file = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex", "config.toml")
        try:
            store = tomllib.loads(file.read_text(encoding="utf-8")).get("cli_auth_credentials_store")
        except (OSError, ValueError):
            return []
        return [f'cli_auth_credentials_store="{store}"'] if store in ("keyring", "auto") else []

    @classmethod
    def _read(cls, output: str) -> tuple[str, str, str, bool]:
        """From Codex's event stream: the answer, the last error, the model that OpenAI has put in the place of the one
        that was asked, and whether a search has come to its end. Codex does not say if it has failed."""
        finals, newest, failure, other, searched = [], "", "", "", False
        for line in output.split("\n"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                newest = item.get("text") or ""
                if item.get("phase") == "final_answer":  # some models send the answer in parts
                    finals.append(newest)
            elif event.get("type") == "item.completed" and item.get("type") == "web_search":
                searched = True
            elif item.get("type") == "error":
                found = cls.REROUTED.search(str(item.get("message")))
                other = found[1] if found else other
            elif event.get("type") in ("error", "turn.failed"):  # the first also for a retry that later succeeds
                failure = str((event.get("error") or event).get("message") or failure)
                if "content_filter" in failure:  # what comes next is a harmless substitute
                    raise flagged("content_filter")
        return "\n\n".join(finals) or newest, failure, other, searched


# -------------------------------------------------------------------- Gemini


class Gemini(Leader):
    """Gemini on the user's Google AI plan: the Antigravity CLI, or ``google.colab.ai`` in a Colab notebook.

    ``agy -p`` is an agent as well, and by default it may edit files and run commands. It gets an agent file without
    tools, and rules that deny every action even if the user's own settings allow it.
    """

    AGENT = ("---\nname: senate\ndescription: Answers in text.\ntools: []\nexcludeDefaultComponents: true\n"
             "inheritMcp: false\nsubagent: false\nmainAgent: true\n---\n\n")
    SETTINGS = {
        "modelProvider": "",  # the Google login, never a paid API key
        "useG1Credits": False,  # stop when the plan's quota is spent
        "agentMode": "",
        "toolPermission": "strict",
        "allowNonWorkspaceAccess": False,
        "permissions": {"deny": [f"{action}(*)" for action in (
            "read_file", "write_file", "command", "unsandboxed", "read_url", "execute_url", "mcp")]},
    }
    ARGUMENT_LIMIT = 128 * 1024  # bytes that Linux accepts in one argument
    PROMPT_LIMIT = 180_000  # agy cuts a prompt off, without a word, at about 192,000 bytes

    def __init__(self, config: ConstitutionConfig):
        self._name = config.gemini_command
        self._model = config.gemini_model
        self._colab_model = config.gemini_colab_model
        self._seconds = config.leader_timeout_seconds

    @staticmethod
    def _in_colab() -> bool:
        return "MODEL_PROXY_HOST" in os.environ  # google.colab.ai cannot work without it

    def missing(self) -> str:
        return "" if self._in_colab() else self._command_missing()

    def readiness(self) -> str:
        small = self._in_colab() and self._command_missing()
        return "ready, with the smaller model that comes with Colab" if small else super().readiness()

    def model(self, *, court: bool = False) -> str:
        return self._colabs_own()[0] if self._in_colab() and self._command_missing() else self._model

    def _colabs_own(self) -> tuple[str, dict[str, str]]:
        """The Gemini that comes with Colab: its name, and what to ask for to get it."""
        from google.colab import ai
        usual = inspect.signature(ai.generate_text).parameters.get("model_name")
        name = self._colab_model or (usual.default if usual else "default model")
        return name.removeprefix("google/"), {"model_name": self._colab_model} if self._colab_model else {}

    @property
    def _command(self) -> str:
        return locate(self._name) or self._name

    def _command_missing(self) -> str:
        if not locate(self._name):
            return (f"the Antigravity CLI ({self._name}) is not installed. Get it from "
                    "https://antigravity.google/docs/cli/install")
        try:
            _, output, errors = run([self._command, "login", "--status"], seconds=30)
        except ProviderError as exc:
            return f"the Antigravity CLI does not work: {exc}"
        if "not signed in" in output + errors:  # versions before 1.5.28 do not know the question
            return f"the Antigravity CLI is not signed in. Sign in with: {typed(self._name)} login"
        return ""

    @contained
    def complete(self, system: str, user: str, *, court: bool = False) -> Reply:
        try:
            return Reply(self._antigravity(system, user), self._model)
        except ProviderError as exc:
            if exc.kind == "recused" or not self._in_colab():  # Colab's own model is a smaller one
                raise
            try:
                text, model = self._colab(system, user)
            except ProviderError as second:
                raise ProviderError(second.kind, f"agy: {exc}; google.colab.ai: {second}") from second
            return Reply(text, model, f"Gemini answers with Colab's own {model} and not with {self._model}, because "
                                      f"agy gave no answer: {exc}. If it is only signed out, open Colab's Terminal and "
                                      "run: agy login --no-browser")

    def _antigravity(self, system: str, user: str) -> str:
        size = len(user.encode("utf-8", "replace"))
        if size > self.PROMPT_LIMIT:
            raise ProviderError("refused", f"the prompt has {size} bytes, and agy reads {self.PROMPT_LIMIT} at most")
        as_argument = size < self.ARGUMENT_LIMIT
        with empty_room() as room:
            agent, log = Path(room, ".agents/agents/senate.md"), Path(room, "agy.log")
            agent.parent.mkdir(parents=True)
            agent.write_text(self.AGENT + system, encoding="utf-8")
            argv = [self._command, "--agent", "senate", "--model", self._model, "--output-format", "json", "--sandbox",
                    "--disable-slash-commands", "--settings", json.dumps(self.SETTINGS), "--print-timeout",
                    f"{self._seconds:.0f}s", "--log-file", str(log), *(["-p", user] if as_argument else [])]
            code, output, errors = run(argv, seconds=self._seconds + 15, stdin="" if as_argument else user, cwd=room)
            # agy retries a spent quota until the time is up. Only its log says so.
            causes = re.findall(r"failed \((Error \d+, Message: [^,\n]+)",
                                log.read_text(encoding="utf-8", errors="replace") if log.exists() else "")
        try:
            reply = dict(json.loads(output))
        except (TypeError, ValueError):
            reply = {}
        text = str(reply.get("response") or "").strip()
        if code or reply.get("status") != "SUCCESS":
            error = str(reply.get("error") or "")  # if this names the filters, agy has got over what its log names
            told = one_line(causes[-1] if causes and not SAFEGUARDS.search(error) else
                            error or errors.strip() or f"exit code {code}")
            raise flagged() if SAFEGUARDS.search(told) else ProviderError("busy", told)  # agy does not say why
        if not text:  # this is how agy reports a tool call that was denied
            raise ProviderError("unusable", "the reply was empty")
        return text

    def _colab(self, system: str, user: str) -> tuple[str, str]:
        def work() -> tuple[str | None, str]:
            from google.colab import ai
            name, choice = self._colabs_own()
            return ai.generate_text(f"{system}\n\n{user}", **choice), name

        try:
            text, model = within(self._seconds, work)
        except ProviderError:
            raise
        except Exception as exc:
            hint = "" if "MODEL_PROXY_API_KEY" in os.environ else \
                " (first run google.colab.ai.list_models() in a notebook cell, so that this process gets the token)"
            raise ProviderError("busy", one_line(exc) + hint) from exc
        if not text or not text.strip():
            raise ProviderError("unusable", "the reply was empty")
        return text.strip(), model


# -------------------------------------------------------------------- Claude


class ClaudeCode(Leader):
    """Claude on the user's Claude plan: the ``claude`` command of Claude Code, which is an agent like the other two.

    It gets no tools, and none of the user's settings, memory, hooks, skills or MCP servers. No variable is passed on
    that would replace the plan by an account that is billed for every token.
    """

    SEARCHES = True
    TOKEN = "CLAUDE_CODE_OAUTH_TOKEN"  # from "claude setup-token", for machines without a browser
    SWITCHES = {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",  # or "@path" in a text would send that file along
        "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",  # no smaller model may answer instead, as with the next one
        "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK": "1",
        "CLAUDE_CODE_DISABLE_ULTRATHINK": "1",  # or that word in a text would change the effort
        "CLAUDE_CODE_MAX_RETRIES": "2",  # ten can take minutes
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false"}

    def __init__(self, config: ConstitutionConfig):
        self._config = config

    def _extra(self) -> dict[str, str]:
        return {**self.SWITCHES, **{name: os.environ[name] for name in ("CLAUDE_CONFIG_DIR", self.TOKEN)
                                    if os.environ.get(name)}}

    def missing(self) -> str:
        command = locate(self._config.claude_command)
        if not command:
            return "Claude Code (claude) is not installed. Get it with: curl -fsSL https://claude.ai/install.sh | bash"
        try:
            _, output, _ = run([command, "auth", "status"], seconds=60, extra=self._extra())
            login = dict(json.loads(output))
        except ProviderError as exc:
            return f"Claude Code does not work: {exc}"
        except (TypeError, ValueError):
            login = {}
        way = login.get("authMethod")
        if login.get("loggedIn") and (way == "claude.ai" and login.get("subscriptionType")
                                      or way == "oauth_token" and os.environ.get(self.TOKEN)):
            return ""
        return ("Claude Code is signed in with an account that is billed for every token, not with a Claude plan"
                if login.get("loggedIn") else "Claude Code is not signed in") + (
                    f". Sign in with: {typed(self._config.claude_command)} auth login")

    def model(self, *, court: bool = False) -> str:
        return self._config.claude_court_model if court else self._config.claude_model

    @contained
    def complete(self, system: str, user: str, *, court: bool = False, search: bool = False) -> Reply:
        """With ``search``, it can search the web, which shows it what the pages say, but it opens none of them."""
        model = self.model(court=court)
        with empty_room() as room:
            rules, desk = Path(room, "system.txt"), Path(room, "desk")
            rules.write_text(system, encoding="utf-8")
            desk.mkdir()
            argv = [locate(self._config.claude_command) or self._config.claude_command, "-p", "--model", model,
                    "--effort", COURT_EFFORT if court else ROUTINE_EFFORT, "--system-prompt-file", str(rules),
                    *(["--tools", "WebSearch", "--allowedTools", "WebSearch"] if search else ["--tools", ""]),
                    "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
                    "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
            # A text that begins with "/clear" would be taken for a command in spite of the switch, but not after a line
            # break.
            code, output, errors = run(argv, seconds=self._config.leader_timeout_seconds, stdin=f"\n{user}",
                                       cwd=str(desk), extra={**self._extra(), "TMPDIR": room,
                                                             "CLAUDE_CODE_TMPDIR": room})
        start, result, limits, author, declined = self._read(output)
        if start.get("apiKeySource", "none") != "none":
            raise ProviderError("account", "Claude Code used an API key instead of the plan, so its answer is not used")
        # After a first stop, Claude Code asks again and has the model leave out what was flagged ("safety_stops").
        if declined or result.get("stop_reason") == "refusal" or result.get("safety_stops"):
            raise flagged(declined.get("api_refusal_category"))
        text = str(result.get("result") or "").strip()
        if code or result.get("is_error") or not result:
            status = result.get("api_error_status")
            known = result.get("api_error") in ("no_credential", "usage_limit_reached") or status in (401, 403)
            told = one_line(text or errors.strip().rpartition("\n")[2] or f"exit code {code}")
            if status == 401:  # "claude auth status" does not notice that a login has expired
                name = typed(self._config.claude_command)
                told += (f". Make a new {self.TOKEN} with: {name} setup-token" if os.environ.get(self.TOKEN) else
                         f". Sign in again with: {name} auth login")
            raise ProviderError("account", told) if known else failed(told)
        if not author or not text:
            raise ProviderError("unusable", "the reply was empty")
        if search and not self._found(output):
            raise ProviderError("unusable", UNSEARCHED)
        notes = [f"Claude answers with {author} and not with {model}."] if model not in author else []
        if limits.get("isUsingOverage"):
            notes.append("The limit of your Claude plan is reached, so usage credits pay for Claude's answers.")
        return Reply(text, author, " ".join(notes))

    @staticmethod
    def _found(output: str) -> bool:
        """Whether a search, its only tool, has brought an address. One that was denied or has failed leaves its call
        there, too, with an error in the place of the result, or a result that only says "Web search error". The first
        line of a result repeats the query, which can hold an address, too."""
        for line in output.split("\n"):
            with contextlib.suppress(AttributeError, KeyError, TypeError, ValueError):  # it is no message with parts
                if any(part["type"] == "tool_result" and not part.get("is_error")
                       and "://" in str(part["content"]).replace("\\n", "\n").split("\n", 1)[-1]
                       for part in json.loads(line)["message"]["content"]):
                    return True
        return False

    @staticmethod
    def _read(output: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, dict[str, Any]]:
        """From Claude Code's event stream: the start, the result, the plan's limits, the model that answered, and the
        event that says that safeguards have stopped it, whether another model has answered then or not."""
        start, result, limits, author, declined = {}, {}, {}, "", {}
        for line in output.split("\n"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                start = event
            elif kind == "system" and str(event.get("subtype")).startswith("model_refusal"):
                declined = event
            elif kind == "rate_limit_event":
                limits = event.get("rate_limit_info") or {}
            elif kind == "assistant":
                named = (event.get("message") or {}).get("model")
                author = named if named and named != "<synthetic>" else author  # which stands for an error text
            elif kind == "result":
                result = event
        return start, result, limits, author, declined


class ClaudeAPI(Leader):
    """Claude through the Anthropic API. The key's account is billed for every token.

    The API offers to have a smaller model answer a question that Claude's safeguards stop (``fallbacks``). The senate
    does not ask for that: Claude recuses itself instead.
    """

    API = "https://api.anthropic.com"

    def __init__(self, config: ConstitutionConfig, api_key: str):
        self._config = config
        self._key = api_key.strip()

    model = ClaudeCode.model

    def on_plan(self) -> None:
        return None

    def missing(self) -> str:
        if not self._key:
            return "ANTHROPIC_API_KEY is not set"
        if importlib.util.find_spec("anthropic") is None:
            return "the Anthropic SDK is not installed. Get it with: pip install anthropic"
        return misfit("ANTHROPIC_API_KEY", self._key)

    @contained
    def complete(self, system: str, user: str, *, court: bool = False) -> Reply:
        import anthropic

        seconds = self._config.leader_timeout_seconds
        os.environ.pop("ANTHROPIC_CUSTOM_HEADERS", None)  # a gateway's headers, which the SDK would send along

        async def ask() -> Any:
            # The key goes to this address only, not to the one in ANTHROPIC_BASE_URL or to where a redirect leads.
            http = anthropic.DefaultAsyncHttpxClient(follow_redirects=False)
            async with (anthropic.AsyncAnthropic(api_key=self._key, base_url=self.API, http_client=http) as client,
                        asyncio.timeout(seconds),
                        client.messages.stream(
                            model=self.model(court=court),
                            max_tokens=self._config.leader_max_tokens,
                            thinking={"type": "adaptive"},
                            output_config={"effort": COURT_EFFORT if court else ROUTINE_EFFORT},
                            system=system,
                            messages=[{"role": "user", "content": user}]) as stream):
                return await stream.get_final_message()

        try:  # in a thread of its own, because in a notebook this one already runs an event loop
            message = within(seconds + 15, lambda: asyncio.run(ask()))
        except ProviderError:
            raise
        except TimeoutError:
            raise ProviderError("timeout", f"no answer within {seconds:g} s") from None
        except Exception as exc:  # not only anthropic.APIError: errors of its HTTP library come through as they are
            raise failed(one_line(str(exc).replace(self._key, "[key]"))) from exc
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            raise flagged(details.get("category") if isinstance(details, dict) else getattr(details, "category", None))
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        if message.stop_reason not in ("end_turn", "stop_sequence") or not text:
            raise ProviderError("unusable", f"the reply is not complete (stop reason: {message.stop_reason})")
        return Reply(text, message.model)


class Claude(Leader):
    """Claude by the constitution's route: on the user's plan, through the API, or on the plan as long as it answers."""

    def __init__(self, config: ConstitutionConfig, api_key: str):
        routes = {"login": ClaudeCode(config), "api": ClaudeAPI(config, api_key)}
        self._routes = [routes[config.claude_route]] if config.claude_route in routes else [*routes.values()]
        self.model = self._routes[0].model

    def missing(self) -> str:
        reasons = [route.missing() for route in self._routes]
        return "" if "" in reasons else ". Or: ".join(reasons)

    def readiness(self) -> str:
        reasons = [route.missing() for route in self._routes]
        if "" not in reasons:
            return ". Or: ".join(reasons)
        billed = isinstance(self._routes[reasons.index("")], ClaudeAPI)
        return "ready, through ANTHROPIC_API_KEY, which is billed" if billed else "ready"

    def on_plan(self) -> Leader | None:
        return next(filter(None, (route.on_plan() for route in self._routes)), None)

    def complete(self, system: str, user: str, *, court: bool = False) -> Reply:
        why, failure = "", None  # why the login gave no answer, and what to raise if the key gives none either
        for route in self._routes:
            if missing := route.missing():
                why = why or missing
                continue
            try:
                reply = route.complete(system, user, court=court)
            except ProviderError as exc:
                if exc.kind == "recused":  # it is the same model on every route
                    raise
                failure = ProviderError(exc.kind, f"{why}. With ANTHROPIC_API_KEY: {exc}") if why else exc
                why = why or str(exc)
                continue
            return replace(reply, note="Claude answers through ANTHROPIC_API_KEY, which is billed, because the login "
                                       f"gave no answer: {why}") if why else reply
        raise failure or ProviderError("account", self.missing())
