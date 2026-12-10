"""Reviewer backends and ``flock`` serialization.

* ``Reviewer_Alpha``: ``google.colab.ai`` when running inside Colab, else the Antigravity CLI in
  headless mode (``agy -p``). ``agy -p`` drops its stdout when stdout is not a terminal, so it runs
  under a pseudo-terminal and the captured text is cleaned of ANSI sequences and carriage returns.
* ``Reviewer_Beta``: ``codex exec`` in a read-only sandbox, ephemeral, prompt on stdin, final message
  constrained by ``--output-schema`` and written with ``-o``.
* ``Reviewer_Gamma`` (escalation only): the Anthropic SDK, streaming, structured JSON output, with
  server-side model fallbacks enabled.

Alpha and Beta run in parallel threads and never see each other's prompt or output. Each provider
call holds an exclusive ``flock(2)`` lock on ``provider-<name>.lock`` so concurrent council runs do
not drive the same CLI at once; the runner also holds a non-blocking global ``council.lock``. These
are the same locks the ``flock(1)`` utility takes, so shell jobs can serialize against the council.
"""

from __future__ import annotations

import errno
import fcntl
import os
import pty
import re
import select
import shutil
import signal
import struct
import subprocess
import tempfile
import termios
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .prompts import ReviewPrompt
from .stage0_gates import assert_no_secrets

DEFAULT_GAMMA_MODEL = "claude-opus-5-5"
SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"
ARG_PROMPT_LIMIT = 100_000  # bytes; Linux caps one argv string at 128 KiB (MAX_ARG_STRLEN)
AGY_PROMPT_FILE = "REVIEW_PROMPT.md"
AGY_FILE_INSTRUCTION = (
    f"Read the file ./{AGY_PROMPT_FILE} in the current directory. It holds your complete instructions and "
    "the evidence packet. Follow it exactly and reply with only the single JSON object it asks for."
)


class ProviderError(RuntimeError):
    """A provider call failed (non-zero exit, timeout, refusal, API error...)."""


class ProviderUnavailable(ProviderError):
    """The backend cannot run in this environment."""


class LockBusy(RuntimeError):
    """A non-blocking (or timed) flock could not be acquired."""


# --------------------------------------------------------------------------- flock


class FlockLock:
    """Exclusive advisory lock via ``flock(2)``; interoperates with ``flock(1)`` on the same file."""

    def __init__(self, path: Path | str, *, blocking: bool = True, timeout_s: float | None = None,
                 poll_s: float = 0.05):
        self.path = Path(path)
        self.blocking = blocking
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self._fd: int | None = None
        self.waited_s = 0.0

    def acquire(self) -> "FlockLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        t0 = time.monotonic()
        try:
            if self.blocking and self.timeout_s is None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                            raise
                        if not self.blocking or time.monotonic() - t0 >= (self.timeout_s or 0):
                            raise LockBusy(f"lock busy: {self.path}") from None
                        time.sleep(self.poll_s)
        except BaseException:
            os.close(fd)
            raise
        self.waited_s = time.monotonic() - t0
        os.ftruncate(fd, 0)
        os.write(fd, f"pid={os.getpid()} acquired={time.time():.3f}\n".encode())
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def __enter__(self) -> "FlockLock":
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


# --------------------------------------------------------------------------- helpers

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][A-Za-z0-9]|\x1b[=>]")


def clean_terminal_text(text: str) -> str:
    """Strip ANSI/OSC sequences and resolve carriage-return overwrites from pty output."""
    text = _ANSI.sub("", text).replace("\r\n", "\n")
    lines = []
    for line in text.split("\n"):
        if "\r" in line:
            parts = [p for p in line.split("\r") if p.strip()]
            line = parts[-1] if parts else ""
        lines.append(re.sub(r".\x08", "", line))
    return "\n".join(lines)


def run_in_pty(cmd: list[str], *, cwd: str | Path, env: dict[str, str], timeout_s: float,
               cols: int = 1000, rows: int = 50) -> tuple[int, str]:
    """Run ``cmd`` with stdout/stderr attached to a pseudo-terminal; return (exit code, cleaned text)."""
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=slave, stderr=slave,
                                close_fds=True, start_new_session=True)
    except BaseException:
        os.close(master)
        os.close(slave)
        raise
    os.close(slave)
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise ProviderError(f"{Path(cmd[0]).name} timed out after {timeout_s:.0f}s")
            ready, _, _ = select.select([master], [], [], min(remaining, 0.2))
            if ready:
                try:
                    data = os.read(master, 65536)
                except OSError as exc:
                    if exc.errno == errno.EIO:  # every writer closed the terminal
                        break
                    raise
                if not data:
                    break
                chunks.append(data)
            elif proc.poll() is not None:
                ready, _, _ = select.select([master], [], [], 0)
                if not ready:
                    break
        proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    finally:
        os.close(master)
    return proc.returncode, clean_terminal_text(b"".join(chunks).decode("utf-8", errors="replace"))


def _call_with_timeout(fn: Callable[[], Any], timeout_s: float, label: str) -> Any:
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    t = threading.Thread(target=target, name=f"council-{label}", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise ProviderError(f"{label} timed out after {timeout_s:.0f}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _tail(text: str, n: int = 6) -> str:
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    return " | ".join(lines[-n:])[:600]


# --------------------------------------------------------------------------- backends


@dataclass
class Reply:
    text: str
    meta: dict = field(default_factory=dict)


class Backend:
    name = "backend"
    model: str | None = None

    def available(self) -> tuple[bool, str]:
        return True, ""

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name} ({self.model})" if self.model else self.name


class ColabAIBackend(Backend):
    """``google.colab.ai``: Colab's built-in model access (no API key; Colab runtimes only)."""

    name = "google.colab.ai"

    def __init__(self, model_name: str | None = None):
        self.model = model_name

    @staticmethod
    def _module() -> Any:
        try:
            from google.colab import ai  # type: ignore[import-not-found]
        except Exception as exc:  # ImportError outside Colab, or an older runtime without .ai
            raise ProviderUnavailable(f"google.colab.ai is not available here ({type(exc).__name__})") from exc
        return ai

    def available(self) -> tuple[bool, str]:
        try:
            self._module()
        except ProviderUnavailable as exc:
            return False, str(exc)
        return True, ""

    def list_models(self) -> list[str]:
        return list(self._module().list_models())

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        ai = self._module()
        kwargs = {"model_name": self.model} if self.model else {}
        text = _call_with_timeout(lambda: ai.generate_text(prompt.combined(), **kwargs), timeout_s, self.name)
        return Reply(text if isinstance(text, str) else str(text), {"transport": "python"})


class AgyBackend(Backend):
    """Antigravity CLI in headless print mode (``agy -p``), run under a pty."""

    name = "agy"

    def __init__(self, executable: str = "agy", *, model: str | None = None, extra_args: tuple[str, ...] = (),
                 output_format: str | None = None, transport: str = "auto", use_pty: bool = True):
        if transport not in ("auto", "arg", "file"):
            raise ValueError("transport must be auto|arg|file")
        self.executable = executable
        self.model = model  # informational: pass model flags through extra_args
        self.extra_args = tuple(extra_args)
        self.output_format = output_format
        self.transport = transport
        self.use_pty = use_pty

    def available(self) -> tuple[bool, str]:
        return (True, "") if shutil.which(self.executable) else (False, f"{self.executable!r} not found on PATH")

    def command(self, prompt_text: str, workdir: Path) -> tuple[list[str], str]:
        transport = self.transport
        if transport == "auto":
            transport = "arg" if len(prompt_text.encode("utf-8")) <= ARG_PROMPT_LIMIT else "file"
        if transport == "arg":
            payload = prompt_text
        else:
            (workdir / AGY_PROMPT_FILE).write_text(prompt_text, encoding="utf-8")
            payload = AGY_FILE_INSTRUCTION
        exe = shutil.which(self.executable) or self.executable
        cmd = [exe, "-p", payload]
        if self.output_format:
            cmd += ["--output-format", self.output_format]
        return cmd + list(self.extra_args), transport

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        ok, why = self.available()
        if not ok:
            raise ProviderUnavailable(why)
        env = dict(os.environ, NO_COLOR="1", TERM="dumb", COLUMNS="1000")
        with tempfile.TemporaryDirectory(prefix="council-agy-") as wd:
            cmd, transport = self.command(prompt.combined(), Path(wd))
            if self.use_pty:
                code, out = run_in_pty(cmd, cwd=wd, env=env, timeout_s=timeout_s)
            else:
                try:
                    proc = subprocess.run(cmd, cwd=wd, env=env, capture_output=True, text=True, timeout=timeout_s,
                                          stdin=subprocess.DEVNULL)
                except subprocess.TimeoutExpired as exc:
                    raise ProviderError(f"agy timed out after {timeout_s:.0f}s") from exc
                code, out = proc.returncode, clean_terminal_text(proc.stdout + proc.stderr)
        if code != 0:
            raise ProviderError(f"agy exited with status {code}: {_tail(out)}")
        if not out.strip():
            raise ProviderError("agy produced no output")
        return Reply(out, {"transport": f"pty+{transport}" if self.use_pty else transport, "exit_code": code})


class CodexBackend(Backend):
    """``codex exec``: read-only sandbox, ephemeral session, schema-constrained final message."""

    name = "codex"

    def __init__(self, executable: str = "codex", *, model: str | None = None, reasoning_effort: str | None = "high",
                 extra_args: tuple[str, ...] = ()):
        self.executable = executable
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.extra_args = tuple(extra_args)

    def available(self) -> tuple[bool, str]:
        return (True, "") if shutil.which(self.executable) else (False, f"{self.executable!r} not found on PATH")

    def command(self, schema_path: Path, last_message_path: Path) -> list[str]:
        exe = shutil.which(self.executable) or self.executable
        cmd = [exe, "exec", "--ephemeral", "--sandbox", "read-only", "--skip-git-repo-check",
               "--output-schema", str(schema_path), "-o", str(last_message_path)]
        if self.model:
            cmd += ["-m", self.model]
        if self.reasoning_effort:
            cmd += ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
        return cmd + list(self.extra_args) + ["-"]  # "-": read the prompt from stdin

    @staticmethod
    def env(base: dict[str, str] | None = None) -> dict[str, str]:
        """Child environment. `codex exec` sends CODEX_API_KEY and ignores OPENAI_API_KEY (checked with
        codex-cli 0.175.0), so an OPENAI_API_KEY is copied into CODEX_API_KEY when that is unset."""
        env = dict(os.environ if base is None else base, NO_COLOR="1")
        if not env.get("CODEX_API_KEY") and env.get("OPENAI_API_KEY"):
            env["CODEX_API_KEY"] = env["OPENAI_API_KEY"]
        return env

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        import json

        ok, why = self.available()
        if not ok:
            raise ProviderUnavailable(why)
        with tempfile.TemporaryDirectory(prefix="council-codex-") as tmp:
            io_dir, work = Path(tmp) / "io", Path(tmp) / "work"
            io_dir.mkdir()
            work.mkdir()  # empty working directory: nothing for the agent to browse
            schema_path, last = io_dir / "schema.json", io_dir / "last_message.json"
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            cmd = self.command(schema_path, last)
            try:
                proc = subprocess.run(cmd, input=prompt.combined(), capture_output=True, text=True, cwd=work,
                                      timeout=timeout_s, env=self.env())
            except subprocess.TimeoutExpired as exc:
                raise ProviderError(f"codex exec timed out after {timeout_s:.0f}s") from exc
            if proc.returncode != 0:
                output = proc.stderr or proc.stdout
                hint = (" (no credentials reached the API: set CODEX_API_KEY or OPENAI_API_KEY, or run `codex login`)"
                        if "Missing bearer or basic authentication" in output else "")
                raise ProviderError(f"codex exec exited with status {proc.returncode}: {_tail(output)}{hint}")
            text = last.read_text(encoding="utf-8") if last.exists() else ""
            source = "output-last-message"
            if not text.strip():
                text, source = proc.stdout, "stdout"
        if not text.strip():
            raise ProviderError("codex exec produced no final message")
        return Reply(text, {"transport": "stdin", "source": source, "exit_code": proc.returncode})


class AnthropicBackend(Backend):
    """Claude via the Anthropic SDK: streaming, structured JSON output, server-side fallbacks."""

    name = "anthropic"

    def __init__(self, model: str = DEFAULT_GAMMA_MODEL, *, effort: str = "high", max_tokens: int = 32_000,
                 client: Any = None, timeout_s: float = 1800.0, fallbacks: bool = True, structured: bool = True):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client
        self.timeout_s = timeout_s
        self.fallbacks = fallbacks
        self.structured = structured

    def available(self) -> tuple[bool, str]:
        if self.client is not None:
            return True, ""
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "the anthropic SDK is not installed"
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            return False, "ANTHROPIC_API_KEY is not set"
        return True, ""

    def request_kwargs(self, prompt: ReviewPrompt, schema: dict) -> dict:
        output_config: dict[str, Any] = {"effort": self.effort}
        if self.structured:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": prompt.user}],
            "output_config": output_config,
        }
        if self.fallbacks:
            kwargs["betas"] = [SERVER_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        import anthropic

        client = self.client or anthropic.Anthropic(timeout=min(self.timeout_s, timeout_s), max_retries=2)
        kwargs = self.request_kwargs(prompt, schema)

        def call() -> Any:
            with client.beta.messages.stream(**kwargs) as stream:
                return stream.get_final_message()

        try:
            msg = _call_with_timeout(call, timeout_s, self.name)
        except anthropic.BadRequestError as exc:
            raise ProviderError(f"Anthropic API rejected the request (400): {exc.message}") from exc
        except anthropic.AuthenticationError as exc:
            raise ProviderError("Anthropic API authentication failed (401): check ANTHROPIC_API_KEY") from exc
        except anthropic.PermissionDeniedError as exc:
            raise ProviderError(f"Anthropic API permission denied (403): {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise ProviderError(f"Anthropic API: model or endpoint not found (404): {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("Anthropic API rate limit (429) persisted after SDK retries") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APITimeoutError as exc:
            raise ProviderError("Anthropic API request timed out") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"could not reach the Anthropic API: {exc}") from exc
        if msg.stop_reason == "refusal":
            category = getattr(getattr(msg, "stop_details", None), "category", None)
            raise ProviderError("the model declined to produce the review (stop_reason=refusal"
                                f"{', category=' + category if category else ''}"
                                f"{', after server-side fallbacks' if self.fallbacks else ''})")
        if msg.stop_reason == "max_tokens":
            raise ProviderError(f"review truncated at max_tokens={self.max_tokens}")
        return Reply(*self._read_message(msg))

    def _read_message(self, msg: Any) -> tuple[str, dict]:
        """Text of the model that served the turn, plus provenance.

        With server-side fallbacks, ``content`` can hold a declined model's partial output, then a
        ``fallback`` block, then the substitute model's output: only text after the last ``fallback``
        block is the review. A ``fallback_message`` entry in ``usage.iterations`` marks a turn that a
        fallback model served (also when no preceding model ran, in which case there is no block).
        """
        blocks = list(getattr(msg, "content", None) or [])
        cut = max((i for i, b in enumerate(blocks) if getattr(b, "type", None) == "fallback"), default=-1)
        text = "".join(getattr(b, "text", "") for b in blocks[cut + 1:] if getattr(b, "type", None) == "text")
        hops = [{"from": getattr(getattr(b, "from_", None), "model", None),
                 "to": getattr(getattr(b, "to", None), "model", None),
                 "category": getattr(getattr(b, "trigger", None), "category", None)}
                for b in blocks if getattr(b, "type", None) == "fallback"]
        usage = getattr(msg, "usage", None)
        served_by = next((getattr(it, "model", None) for it in (getattr(usage, "iterations", None) or [])
                          if getattr(it, "type", None) == "fallback_message"), None)
        meta = {
            "transport": "sdk-stream",
            "requested_model": self.model,
            "served_model": served_by or getattr(msg, "model", None),
            "fallback_used": bool(served_by or hops),
            "fallback_hops": hops,
            "stop_reason": msg.stop_reason,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "fallbacks": "default" if self.fallbacks else None,
        }
        return text, meta


class StubBackend(Backend):
    """Deterministic offline backend for dry runs and tests: ``responder(prompt) -> text``."""

    def __init__(self, name: str, responder: Callable[[ReviewPrompt], str], *, model: str = "stub",
                 delay_s: float = 0.0):
        self.name = name
        self.model = model
        self.responder = responder
        self.delay_s = delay_s

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        if self.delay_s:
            time.sleep(self.delay_s)
        return Reply(self.responder(prompt), {"transport": "in-process", "stub": True})


class ReplayBackend(Backend):
    """Re-adjudicate a saved raw provider output without spending tokens."""

    def __init__(self, path: Path | str, *, name: str = "replay"):
        self.path = Path(path)
        self.name = name
        self.model = None

    def available(self) -> tuple[bool, str]:
        return (True, "") if self.path.is_file() else (False, f"replay file not found: {self.path}")

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        return Reply(self.path.read_text(encoding="utf-8"), {"transport": "replay", "path": str(self.path)})


def make_alpha_backend(kind: str = "auto", *, model: str | None = None, agy_executable: str = "agy") -> Backend:
    """Alpha prefers ``google.colab.ai`` (inside Colab) and falls back to ``agy -p``."""
    if kind not in ("auto", "colab", "agy"):
        raise ValueError("alpha backend must be auto|colab|agy")
    if kind in ("auto", "colab"):
        colab = ColabAIBackend(model)
        if kind == "colab" or colab.available()[0]:
            return colab
    return AgyBackend(agy_executable, model=model)


# --------------------------------------------------------------------------- invocation


@dataclass
class CallResult:
    reviewer_id: str
    backend: str
    model: str | None
    ok: bool
    text: str
    error: str | None
    elapsed_s: float
    lock_wait_s: float
    prompt_sha256: str
    meta: dict = field(default_factory=dict)

    def to_dict(self, include_text: bool = False) -> dict:
        d = asdict(self)
        if not include_text:
            d["text_chars"] = len(d.pop("text") or "")
        return d


def _lock_name(backend: Backend) -> str:
    return "provider-" + re.sub(r"[^A-Za-z0-9_.-]+", "_", backend.name) + ".lock"


def invoke(backend: Backend, prompt: ReviewPrompt, *, reviewer_id: str, schema: dict, timeout_s: float,
           lock_dir: Path | None = None, lock_timeout_s: float | None = None) -> CallResult:
    """One provider call under its provider lock. Secrets in the prompt raise PermissionError (not caught)."""
    assert_no_secrets(prompt.combined(), f"prompt for {reviewer_id}")
    t0 = time.monotonic()
    lock = FlockLock(lock_dir / _lock_name(backend), timeout_s=lock_timeout_s) if lock_dir else nullcontext()
    try:
        with lock:
            waited = getattr(lock, "waited_s", 0.0)
            t1 = time.monotonic()
            ok, why = backend.available()
            if not ok:
                raise ProviderUnavailable(why)
            reply = backend.complete(prompt, schema=schema, timeout_s=timeout_s)
            return CallResult(reviewer_id, backend.name, backend.model, True, reply.text, None,
                              time.monotonic() - t1, waited, prompt.sha256(), reply.meta)
    except PermissionError:
        raise
    except LockBusy as exc:
        err = f"{exc} (waited {lock_timeout_s}s)"
    except ProviderError as exc:
        err = str(exc)
    except Exception as exc:  # a backend bug must not crash the council: record it, fail closed
        err = f"{type(exc).__name__}: {exc}"
    return CallResult(reviewer_id, backend.name, backend.model, False, "", err, time.monotonic() - t0, 0.0,
                      prompt.sha256(), {})


def run_parallel(calls: dict[str, tuple[Backend, ReviewPrompt]], *, schema: dict | Callable[[str], dict],
                 timeout_s: float, lock_dir: Path | None, lock_timeout_s: float | None = None) -> dict[str, CallResult]:
    """Blind parallel reviews: one thread per reviewer, each with only its own prompt (and own schema when
    ``schema`` is a callable such as :func:`council.schemas.provider_schema`, called with the reviewer id)."""
    for rid, (_, prompt) in calls.items():  # refuse before anything is sent
        assert_no_secrets(prompt.combined(), f"prompt for {rid}")
    with ThreadPoolExecutor(max_workers=max(1, len(calls)), thread_name_prefix="council-review") as pool:
        futures = {
            rid: pool.submit(invoke, backend, prompt, reviewer_id=rid, schema=schema(rid) if callable(schema) else schema,
                             timeout_s=timeout_s, lock_dir=lock_dir, lock_timeout_s=lock_timeout_s)
            for rid, (backend, prompt) in calls.items()
        }
        return {rid: fut.result() for rid, fut in futures.items()}
