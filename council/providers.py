"""Reviewer and judge backends, with ``flock`` serialization (COUNCIL_SPEC section 1).

* ``Reviewer_Alpha``: ``from google.colab import ai; ai.generate_text(...)`` inside Colab; outside
  Colab it falls back automatically to the headless Antigravity CLI (``agy -p``). ``agy -p`` drops its
  stdout when stdout is not a terminal, so it runs under a pseudo-terminal and the captured text is
  cleaned of ANSI sequences and carriage returns.
* ``Reviewer_Beta``: ``codex exec --sandbox read-only --ephemeral --output-schema council/schema.json -``
  with the prompt piped on stdin, in an empty working directory, signed in with the ChatGPT Plus OAuth
  login (``codex login``; ``CODEX_API_KEY`` only when no login is stored, or with ``auth="api-key"``).
  codex's read-only sandbox stops the agent's commands from writing or reaching the network; it does
  not stop them from reading: the agent can read any file the account can. The sealed hold-out stays
  out of the prompts because Stage 0 guards every byte that is sent; keep the hold-out unreadable to the
  account that runs codex (or run the council under a separate user) where that matters.
* Every reviewer CLI starts from an allow-listed environment (:func:`child_env`): what it needs to run
  and reach its API, plus its own credential. ``ANTHROPIC_API_KEY``, the vault passphrase and every
  other token stay behind, and codex is told to pass only its ``core`` variables to the commands it runs.
* Escalation judge / synthesizer: the official ``anthropic`` SDK. The key comes from
  ``google.colab.userdata.get('ANTHROPIC_API_KEY')``, falling back to ``os.environ``. The model is
  ``claude-sonnet-4-6`` for routine disagreements and ``claude-opus-4-6`` whenever the gate is
  ``prestate-freeze`` or ``live-deploy``. Streaming, adaptive thinking, and the synthesis JSON Schema
  enforced through ``output_config.format``.

Alpha and Beta run in parallel threads and never see each other's prompt or output. Each provider
call holds an exclusive ``flock(2)`` lock on ``provider-<name>.lock`` in one directory per machine user
(:func:`provider_lock_dir`: ``$COUNCIL_LOCK_DIR``, else ``$XDG_RUNTIME_DIR/pm-maker-council/locks``,
else ``~/.cache/pm-maker-council/locks``), so concurrent council runs, on any bundle and any run root,
queue instead of driving the same subscription at once (429 protection). A call that outlives its
timeout keeps its lock until it has really stopped: codex runs in its own process group, killed whole;
an in-process call (``google.colab.ai``, the Anthropic stream) hands the lock to its worker thread. The
runner's non-blocking ``council.lock`` guards one run root (its ledger). These are the locks the
``flock(1)`` utility takes, so shell jobs can join in.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import pty
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from . import envguard
from .jail import describe_child
from .proc import confined, kill_group, run_group
from .prompts import ReviewPrompt
from .schemas import SCHEMA_PATH

SYNTH_MODEL_ROUTINE = "claude-sonnet-4-6"
SYNTH_MODEL_CRITICAL = "claude-opus-4-6"
SYNTH_MODELS = {"routine": SYNTH_MODEL_ROUTINE, "prestate-freeze": SYNTH_MODEL_CRITICAL,
                "live-deploy": SYNTH_MODEL_CRITICAL}
ARG_PROMPT_LIMIT = 100_000  # bytes; Linux caps one argv string at 128 KiB (MAX_ARG_STRLEN)
AGY_PROMPT_FILE = "REVIEW_PROMPT.md"
AGY_FILE_INSTRUCTION = (
    f"Read the file ./{AGY_PROMPT_FILE} in the current directory. It holds your complete instructions and "
    "the evidence packet. Follow it exactly and reply with only the single JSON object it asks for."
)


def synth_model_for(gate: str) -> str:
    """``claude-sonnet-4-6`` for routine disagreements; ``claude-opus-4-6`` is forced for the critical gates."""
    try:
        return SYNTH_MODELS[gate]
    except KeyError:
        raise ValueError(f"unknown gate {gate!r}") from None


class ProviderError(RuntimeError):
    """A provider call failed (non-zero exit, timeout, refusal, API error...). ``meta`` holds what is known of a
    reply that came back but cannot be used (the served model and stop reason of a refused or truncated one), and
    of how a reviewer CLI that failed after it started was started (:func:`_confinement_meta`)."""

    def __init__(self, message: str, meta: dict | None = None):
        super().__init__(message)
        self.meta = dict(meta or {})


class ProviderUnavailable(ProviderError):
    """The backend cannot run in this environment."""


class ProviderTimeout(ProviderError):
    """The call outlived its timeout. ``worker`` is the thread still running it (in-process backends): the
    provider lock is handed to it and released only when it ends."""

    def __init__(self, message: str, worker: threading.Thread | None = None):
        super().__init__(message)
        self.worker = worker


# --------------------------------------------------------------------------- child environment

# What a reviewer CLI inherits: enough to run, find its own config and reach its API through a proxy.
CHILD_ENV_BASE: tuple[str, ...] = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR", "TMP", "TEMP",
    "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "no_proxy", "all_proxy",
)
CHILD_ENV_PREFIXES: tuple[str, ...] = ("LC_",)
# Each provider's own configuration and credentials, and nobody else's.
PROVIDER_ENV: dict[str, tuple[str, ...]] = {
    "codex": ("CODEX_HOME", "CODEX_API_KEY"),
    "agy": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_CLOUD_LOCATION", "GOOGLE_GENAI_USE_VERTEXAI"),
}
# Never handed to a reviewer CLI, even when named in COUNCIL_<PROVIDER>_ENV: the judge's key, the vault's and
# Colab's google.colab.ai token (Reviewer_Alpha's, used inside the council process only).
NEVER_INHERITED: frozenset[str] = frozenset({"ANTHROPIC_API_KEY", "COUNCIL_VAULT_PASSPHRASE", "MODEL_PROXY_API_KEY"})


# How the reviewer CLIs start (council.proc.confined): no CAP_SYS_PTRACE; no_new_privs, which lets a process
# without CAP_SYS_ADMIN enter a Landlock domain and keeps a setuid program from handing CAP_SYS_PTRACE back (the
# Codex CLI's own sandbox, a bundled bubblewrap in a user namespace, needs no setuid); and on Landlock ABI 6+ a
# signal scope, which leaves mount(2) to the CLIs' own sandboxes.
CLI_CONFINEMENT: dict[str, Any] = {"landlock": "scope", "no_new_privs": True}


def _keys_given(env: dict[str, str]) -> list[str]:
    """The names in :data:`NEVER_INHERITED` whose value a reviewer CLI started with ``env`` gets all the same:
    its own key has the same value (one key for the judge and a reviewer CLI). Worked out from ``env`` as the
    launcher does (:func:`council.envguard.split_given`), but before the CLI starts, so it holds on every platform
    and for a call that then fails."""
    return sorted(set(envguard.split_given(env)[1]) & NEVER_INHERITED)


def _confinement_meta(st: dict, handed: list[str]) -> dict[str, Any]:
    """A call's record of how its CLI started, kept whether the call returned a reply or failed after the CLI
    started: the launcher's status, the ways to the council's keys it left open
    (:func:`council.envguard.keys_within_reach`; names and pids only) and, under ``council_keys_given``,
    ``handed`` (:func:`_keys_given`)."""
    meta: dict[str, Any] = {"confinement": describe_child(st)}
    reach = envguard.keys_within_reach(st)
    if reach:
        meta["keys_within_reach"] = reach
    if handed:
        meta["council_keys_given"] = list(handed)
    return meta


def child_env(provider: str, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for a reviewer CLI: :data:`CHILD_ENV_BASE`, the locale's ``LC_*``, the provider's own
    variables (:data:`PROVIDER_ENV`) and any names listed in ``COUNCIL_<PROVIDER>_ENV`` (comma-separated). Other
    providers' credentials, ``ANTHROPIC_API_KEY``, the vault passphrase and every other variable stay behind, and
    so does a variable of any other name that holds one of their keys of :data:`council.envguard.SECRET_MIN_LEN` or
    more characters (an alias listed in ``COUNCIL_<PROVIDER>_ENV``, :func:`council.envguard.key_values`; a listed
    copy of a shorter key cannot be told from a setting, so it goes); the provider's own variables always go,
    whatever else holds the same key (one gateway key for both CLIs). ``LC_*`` is for locale settings: one named
    like a credential, or holding the value of any key the council holds, stays behind (ssh's ``SendEnv LC_*``
    is a common way to forward a token, ``LC_GITHUB_TOKEN``)."""
    src = os.environ if base is None else base
    extra = [n.strip() for n in src.get(f"COUNCIL_{provider.upper()}_ENV", "").split(",") if n.strip()]
    others = {n for p, names in PROVIDER_ENV.items() if p != provider for n in names} - set(CHILD_ENV_BASE)
    allowed = set(CHILD_ENV_BASE) | set(PROVIDER_ENV.get(provider, ())) | (set(extra) - others)
    own = set(PROVIDER_ENV.get(provider, ()))
    barred = envguard.key_values(envguard.held_secrets(
        {n: v for n, v in src.items() if n in NEVER_INHERITED or n in others}))
    held = {v for v in envguard.held_secrets(src).values() if v}    # at any length: no locale is a key's value

    def locale(k: str, v: str) -> bool:
        return k.startswith(CHILD_ENV_PREFIXES) and not envguard.is_credential_name(k) and v not in held
    return {k: v for k, v in src.items()
            if (k in allowed or locale(k, v)) and k not in NEVER_INHERITED and (k in own or v not in barred)}


def provider_lock_dir(environ: dict[str, str] | None = None) -> Path:
    """One lock directory per machine user, whatever the run root: ``$COUNCIL_LOCK_DIR``, else
    ``$XDG_RUNTIME_DIR/pm-maker-council/locks``, else ``~/.cache/pm-maker-council/locks``."""
    env = os.environ if environ is None else environ
    if env.get("COUNCIL_LOCK_DIR"):
        return Path(env["COUNCIL_LOCK_DIR"]).expanduser()
    if env.get("XDG_RUNTIME_DIR"):
        return Path(env["XDG_RUNTIME_DIR"]) / "pm-maker-council" / "locks"
    return Path.home() / ".cache" / "pm-maker-council" / "locks"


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
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")    # C0 except tab and newline, DEL, C1
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")              # valid in a JSON escape, unencodable as UTF-8


def strip_control(text: str) -> str:
    """Remove ANSI/OSC escape sequences and every other control character except tab and newline, so text a
    model or a bundle supplied cannot drive the terminal (cursor moves, clipboard writes, hidden lines)."""
    return _LONE_SURROGATE.sub("\ufffd", _CONTROL.sub("", _ANSI.sub("", text)))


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
               cols: int = 1000, rows: int = 50, label: str | None = None,
               pass_fds: tuple[int, ...] = (),
               on_start: Callable[[subprocess.Popen], None] | None = None) -> tuple[int, str]:
    """Run ``cmd`` with stdout/stderr attached to a pseudo-terminal; return (exit code, cleaned text).

    Like :func:`council.proc.run_group`, the child gets a session of its own whose process group is killed on
    timeout, even after the child closed the terminal, and after it exits (helpers it left behind); ``on_start``
    gets the child as soon as it exists."""
    label = label or Path(cmd[0]).name
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=slave, stderr=slave,
                                close_fds=True, start_new_session=True, pass_fds=pass_fds)
    except BaseException:
        os.close(master)
        os.close(slave)
        raise
    os.close(slave)
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout_s

    def timed_out() -> ProviderError:
        kill_group(proc)
        proc.wait()
        return ProviderError(f"{label} timed out after {timeout_s:.0f}s")

    try:
        if on_start is not None:
            on_start(proc)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise timed_out()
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
        try:                                # every writer closed the terminal; the child may still be running
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise timed_out() from None
    except BaseException:
        kill_group(proc)
        proc.wait()
        raise
    finally:
        os.close(master)
    kill_group(proc)                        # leftovers the child started and did not wait for
    return proc.returncode, clean_terminal_text(b"".join(chunks).decode("utf-8", errors="replace"))


@contextlib.contextmanager
def _scratch_dir(prefix: str) -> Iterator[str]:
    """A private directory for one CLI call (:class:`tempfile.TemporaryDirectory`), removed after it. What cannot
    be removed (a helper the CLI left writing there, a file it made immutable, a tree too deep to walk) stays
    behind: it must cost neither the call's reply or record nor the run."""
    scratch = tempfile.TemporaryDirectory(prefix=prefix)
    try:
        yield scratch.name
    finally:
        try:
            scratch.cleanup()
        except Exception:               # noqa: BLE001 - an OSError, or RecursionError from a deep tree
            try:
                shutil.rmtree(scratch.name, ignore_errors=True)    # as much as can go
            except Exception:           # noqa: BLE001
                pass


def _read_last_message(path: Path, limit: int) -> str:
    """The message a CLI left at ``path`` (codex's ``-o``), "" when it left none: a regular file, read without
    following a link or waiting on a pipe, at most ``limit`` bytes; bytes that are not UTF-8 are replaced. Raises
    OSError for anything else: a directory, a FIFO, a link, a socket, a file it made unreadable or larger than
    ``limit``."""
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        return ""
    if stat.S_ISDIR(before.st_mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR))
    if not stat.S_ISREG(before.st_mode):
        raise OSError(errno.EINVAL, "not a regular file")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        now = os.fstat(fd)
        if not stat.S_ISREG(now.st_mode) or (now.st_dev, now.st_ino) != (before.st_dev, before.st_ino):
            raise OSError(errno.EINVAL, "not a regular file")      # replaced after it was looked at
        data = bytearray()
        while len(data) <= limit:
            chunk = os.read(fd, limit + 1 - len(data))
            if not chunk:
                break
            data += chunk
    finally:
        os.close(fd)
    if len(data) > limit:
        raise OSError(errno.EFBIG, f"larger than {limit} bytes")
    return data.decode("utf-8", "replace")


def _call_with_timeout(fn: Callable[[], Any], timeout_s: float, label: str,
                       on_timeout: Callable[[], None] | None = None) -> Any:
    """Run ``fn`` in a worker thread. On timeout, ``on_timeout`` gets a chance to abort it (close a stream) and
    :class:`ProviderTimeout` carries the worker, so :func:`invoke` keeps the provider lock until it ends."""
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
        if on_timeout is not None:
            try:
                on_timeout()
            except Exception:
                pass
        raise ProviderTimeout(f"{label} timed out after {timeout_s:.0f}s", worker=t)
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


# google.colab.ai's own name for its model-proxy token. colabtools reads it from os.environ and, when it is absent,
# from google.colab.userdata, which answers only inside the notebook kernel: a `python -m council` child started
# from the notebook needs it in its environment (council_env() reads it in the kernel and passes it in COUNCIL_ENV).
COLAB_AI_TOKEN = "MODEL_PROXY_API_KEY"


def _in_notebook_kernel() -> bool:
    """True inside an IPython kernel, where google.colab.userdata (and so google.colab.ai's token lookup) answers."""
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return False
    try:
        shell = ipython.get_ipython()
    except Exception:
        return False
    return shell is not None and getattr(shell, "kernel", None) is not None


class ColabAIBackend(Backend):
    """``google.colab.ai``: Colab's built-in model access (no API key of yours; Colab runtimes only)."""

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

    def importable(self) -> tuple[bool, str]:
        try:
            self._module()
        except ProviderUnavailable as exc:
            return False, str(exc)
        return True, ""

    @staticmethod
    def token_reachable(env: dict[str, str] | None = None) -> bool:
        """In ``env`` when given (the environment a council process will get), else in this process's environment
        or, inside the notebook kernel, through google.colab.userdata."""
        if (env if env is not None else os.environ).get(COLAB_AI_TOKEN):
            return True
        return env is None and _in_notebook_kernel()

    def available(self, env: dict[str, str] | None = None) -> tuple[bool, str]:
        ok, why = self.importable()
        if not ok:
            return False, why
        if self.token_reachable(env):
            return True, ""
        return False, (f"google.colab.ai imports, but its token is out of reach: it reads {COLAB_AI_TOKEN} from the "
                       "environment, or from google.colab.userdata inside the notebook kernel only. Start the "
                       "council with COUNCIL_ENV from council_env(), which reads it in the kernel")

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
        envguard.guard_process()        # the keys are out of this process's environment block before agy starts
        env = dict(child_env("agy"), NO_COLOR="1", TERM="dumb", COLUMNS="1000")
        handed = _keys_given(env)
        with _scratch_dir("council-agy-") as wd:
            inner, transport = self.command(prompt.combined(), Path(wd))
            with confined(inner, given=env, **CLI_CONFINEMENT) as (cmd, confinement, fds):
                started: list[subprocess.Popen] = []     # the launcher, once it exists
                try:
                    if self.use_pty:
                        code, out = run_in_pty(cmd, cwd=wd, env=env, timeout_s=timeout_s, label="agy",
                                               pass_fds=fds, on_start=started.append)
                    else:
                        try:    # UTF-8 whatever the locale; bytes that are not UTF-8 are replaced, as on a terminal
                            proc = run_group(cmd, cwd=wd, env=env, timeout=timeout_s, pass_fds=fds,
                                             encoding="utf-8", errors="replace", on_start=started.append)
                        except subprocess.TimeoutExpired as exc:
                            raise ProviderError(f"agy timed out after {timeout_s:.0f}s") from exc
                        code, out = proc.returncode, clean_terminal_text(proc.stdout + proc.stderr)
                except ProviderError as exc:        # it started: keep how
                    exc.meta.update(_confinement_meta(confinement(), handed))
                    raise
                except Exception as exc:            # whatever else went wrong once it was launched
                    if not started:                 # it never started (no pty, no fork): no launch to record
                        raise
                    raise ProviderError(f"agy failed: {type(exc).__name__}: {exc}",
                                        _confinement_meta(confinement(), handed)) from exc
                meta = _confinement_meta(confinement(), handed)
        if code != 0:
            raise ProviderError(f"agy exited with status {code}: {_tail(out)}", meta)
        if not out.strip():
            raise ProviderError("agy produced no output", meta)
        return Reply(out, {"transport": f"pty+{transport}" if self.use_pty else transport, "exit_code": code,
                           **meta})


class CodexBackend(Backend):
    """``codex exec --sandbox read-only --ephemeral --output-schema council/schema.json -`` (prompt on stdin)."""

    name = "codex"

    AUTH_MODES = ("auto", "chatgpt", "api-key")

    def __init__(self, executable: str = "codex", *, model: str | None = None, reasoning_effort: str | None = "high",
                 schema_path: Path | str = SCHEMA_PATH, extra_args: tuple[str, ...] = (), auth: str | None = None,
                 max_output: int = 1_000_000):
        auth = auth or os.environ.get("COUNCIL_CODEX_AUTH") or "auto"
        if auth not in self.AUTH_MODES:
            raise ValueError(f"codex auth must be one of {', '.join(self.AUTH_MODES)} (got {auth!r})")
        self.executable = executable
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.schema_path = Path(schema_path)
        self.extra_args = tuple(extra_args)
        self.auth = auth
        self.max_output = max_output

    @staticmethod
    def codex_home(env: dict[str, str] | None = None) -> Path:
        env = os.environ if env is None else env
        return Path(env["CODEX_HOME"]).expanduser() if env.get("CODEX_HOME") else Path.home() / ".codex"

    def auth_mode(self, env: dict[str, str] | None = None) -> str:
        """``chatgpt`` (the stored ``codex login``: the spec's Plus OAuth), ``api-key`` (``CODEX_API_KEY``) or
        ``none``. With ``auto`` a stored login wins: CODEX_API_KEY would otherwise override it in ``codex exec``.
        OPENAI_API_KEY is never used: ``codex exec`` ignores it, and copying it over would switch a ChatGPT
        subscription to per-token billing without anyone asking."""
        env = os.environ if env is None else env
        if self.auth == "chatgpt" or (self.auth == "auto" and (self.codex_home(env) / "auth.json").is_file()):
            return "chatgpt"
        if self.auth == "api-key" or env.get("CODEX_API_KEY"):
            return "api-key"
        return "none"

    def available(self) -> tuple[bool, str]:
        if not self.schema_path.is_file():
            return False, f"output schema not found: {self.schema_path}"
        if self.auth == "api-key" and not os.environ.get("CODEX_API_KEY"):
            return False, "codex auth api-key: CODEX_API_KEY is not set"
        return (True, "") if shutil.which(self.executable) else (False, f"{self.executable!r} not found on PATH")

    def command(self, last_message_path: Path) -> list[str]:
        exe = shutil.which(self.executable) or self.executable
        cmd = [exe, "exec", "--sandbox", "read-only", "--ephemeral", "--output-schema", str(self.schema_path),
               "--skip-git-repo-check", "--color", "never", "-o", str(last_message_path)]
        if self.model:
            cmd += ["-m", self.model]
        if self.reasoning_effort:
            cmd += ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
        # the agent's shell commands get only codex's core variables (HOME, PATH, ...), never a credential
        cmd += ["-c", 'shell_environment_policy.inherit="core"']
        return cmd + list(self.extra_args) + ["-"]  # "-": read the prompt from stdin

    def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        """The child environment: :func:`child_env` for codex, without CODEX_API_KEY when the stored ChatGPT
        login is the credential (codex exec would let the key override the login)."""
        env = dict(child_env("codex", base), NO_COLOR="1")
        if self.auth_mode(os.environ if base is None else base) == "chatgpt":
            env.pop("CODEX_API_KEY", None)
        return env

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        ok, why = self.available()
        if not ok:
            raise ProviderUnavailable(why)
        with _scratch_dir("council-codex-") as tmp:
            io_dir, work = Path(tmp) / "io", Path(tmp) / "work"
            io_dir.mkdir()
            work.mkdir()  # empty working directory: nothing for the agent to browse
            last = io_dir / "last_message.json"
            cmd = self.command(last)
            mode = self.auth_mode()
            envguard.guard_process()    # the keys are out of this process's environment block before codex starts
            env = self.env()
            handed = _keys_given(env)
            with confined(cmd, given=env, **CLI_CONFINEMENT) as (full, confinement, fds):
                started: list[subprocess.Popen] = []     # the launcher, once it exists
                try:  # its own process group: a timeout kills the npm launcher AND the native binary
                    proc = run_group(full, input=prompt.combined(), timeout=timeout_s, cwd=work, env=env,
                                     max_output=self.max_output, pass_fds=fds, on_start=started.append)
                except subprocess.TimeoutExpired as exc:
                    raise ProviderError(f"codex exec timed out after {timeout_s:.0f}s",
                                        {"auth": mode, **_confinement_meta(confinement(), handed)}) from exc
                except Exception as exc:    # whatever else went wrong once it was launched
                    if not started:         # it never started (no fork, no such file): no launch to record
                        raise
                    raise ProviderError(f"codex exec failed: {type(exc).__name__}: {exc}",
                                        {"auth": mode, **_confinement_meta(confinement(), handed)}) from exc
                meta = {"auth": mode, **_confinement_meta(confinement(), handed)}
            if proc.returncode != 0:
                output = proc.stderr or proc.stdout
                hint = (" (no credentials reached the API: run `codex login` for the ChatGPT Plus sign-in, or set "
                        "CODEX_API_KEY when no login is stored)" if "Missing bearer or basic authentication" in output
                        else "")
                raise ProviderError(f"codex exec exited with status {proc.returncode}: {_tail(output)}{hint}", meta)
            try:        # what the CLI left there, read as a regular file up to the cap (as its output is capped)
                text = _read_last_message(last, self.max_output)
            except OSError as exc:              # a directory, a pipe, a link, a file it made unreadable or too large
                raise ProviderError(f"codex exec's last message could not be read: {type(exc).__name__}: {exc}",
                                    meta) from exc
            source = "output-last-message"
            if not text.strip():
                text, source = proc.stdout, "stdout"
        if not text.strip():
            raise ProviderError("codex exec produced no final message", meta)
        return Reply(text, {"transport": "stdin", "source": source, "exit_code": proc.returncode, "auth": mode,
                            "command": " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)), **meta})


def resolve_anthropic_key(environ: dict[str, str] | None = None) -> tuple[str | None, str]:
    """``google.colab.userdata.get('ANTHROPIC_API_KEY')`` first, then ``os.environ``. Returns (key, source)."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        try:
            key = userdata.get("ANTHROPIC_API_KEY")
        except Exception:  # SecretNotFoundError / NotebookAccessError: fall back to the environment
            key = None
        if key:
            return key, "google.colab.userdata"
    except Exception:  # not running inside Colab
        pass
    key = (environ if environ is not None else os.environ).get("ANTHROPIC_API_KEY")
    return (key, "os.environ") if key else (None, "none")


class AnthropicSynthesizer(Backend):
    """Escalation judge on the Anthropic Messages API: streaming, adaptive thinking, JSON-schema output."""

    name = "anthropic"

    def __init__(self, model: str = SYNTH_MODEL_ROUTINE, *, effort: str = "high", max_tokens: int = 64_000,
                 client: Any = None, api_key: str | None = None, timeout_s: float = 1800.0):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.key_source = "injected client" if client is not None else None

    @classmethod
    def for_gate(cls, gate: str, **kwargs: Any) -> "AnthropicSynthesizer":
        return cls(synth_model_for(gate), **kwargs)

    def _key(self) -> str | None:
        if self.api_key:
            self.key_source = self.key_source or "argument"
            return self.api_key
        key, source = resolve_anthropic_key()
        self.key_source = source
        return key

    def available(self) -> tuple[bool, str]:
        if self.client is not None:
            return True, ""
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "the anthropic SDK is not installed (pip install anthropic)"
        if not self._key():
            return False, ("ANTHROPIC_API_KEY not found in Colab secrets (google.colab.userdata) or the "
                           "environment")
        return True, ""

    def request_kwargs(self, prompt: ReviewPrompt, schema: dict) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": prompt.user}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        }

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        import anthropic

        client = self.client or anthropic.Anthropic(api_key=self._key(), timeout=min(self.timeout_s, timeout_s),
                                                    max_retries=2)
        kwargs = self.request_kwargs(prompt, schema)
        live: dict[str, Any] = {}

        def call() -> Any:
            with client.messages.stream(**kwargs) as stream:
                live["stream"] = stream
                return stream.get_final_message()

        def abort() -> None:          # on timeout: close the HTTP stream so the worker ends promptly
            stream = live.get("stream")
            if stream is not None:
                stream.close()

        try:
            msg = _call_with_timeout(call, timeout_s, self.name, on_timeout=abort)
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
        usage = getattr(msg, "usage", None)
        meta = {"transport": "sdk-stream", "requested_model": self.model, "served_model": getattr(msg, "model", None),
                "stop_reason": msg.stop_reason, "effort": self.effort, "key_source": self.key_source,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None)}
        if msg.stop_reason == "refusal":
            raise ProviderError("the model declined to adjudicate (stop_reason=refusal)", meta)
        if msg.stop_reason == "max_tokens":
            raise ProviderError(f"adjudication truncated at max_tokens={self.max_tokens}", meta)
        text = "".join(getattr(b, "text", "") for b in (msg.content or []) if getattr(b, "type", None) == "text")
        return Reply(text, meta)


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


PROMPT_SIDECAR = ".prompt.sha256"   # raw/<name>.txt.prompt.sha256: the sha256 of the prompt that reply answered
_SHA256_LINE = re.compile(r"\s*([0-9a-f]{64})\b")


def recorded_prompt_sha256(reply_path: Path) -> str | None:
    """The sha256 of the prompt a saved reply answered, from the sidecar the runner writes next to it."""
    side = reply_path.with_name(reply_path.name + PROMPT_SIDECAR)
    try:
        m = _SHA256_LINE.match(side.read_text(encoding="utf-8", errors="replace")[:200])
    except OSError:
        return None
    return m.group(1) if m else None


class ReplayBackend(Backend):
    """Re-adjudicate a saved raw provider output without spending tokens. The reply is tied to the prompt it
    answered (``prompt_matches``); the runner never lets a reply recorded for another prompt, or for an unknown
    one, decide a run, and refuses replays altogether at prestate-freeze and live-deploy."""

    def __init__(self, path: Path | str, *, name: str = "replay"):
        self.path = Path(path)
        self.name = name
        self.model = None

    def available(self) -> tuple[bool, str]:
        return (True, "") if self.path.is_file() else (False, f"replay file not found: {self.path}")

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:
        recorded = recorded_prompt_sha256(self.path)
        return Reply(self.path.read_text(encoding="utf-8"), {
            "transport": "replay", "path": str(self.path), "prompt_sha256_recorded": recorded,
            "prompt_matches": None if recorded is None else recorded == prompt.sha256()})


LIVE_BACKENDS: dict[str, tuple[type[Backend], ...]] = {
    # COUNCIL_SPEC section 1: Alpha is Google (google.colab.ai, else agy -p), Beta is codex exec, the judge Anthropic
    "Reviewer_Alpha": (ColabAIBackend, AgyBackend),
    "Reviewer_Beta": (CodexBackend,),
    "Synthesizer": (AnthropicSynthesizer,),
}


def is_live(role: str, backend: Backend | None) -> bool:
    """Whether ``backend`` is the real provider COUNCIL_SPEC names for ``role`` (not a stub, replay or other)."""
    return backend is not None and type(backend) in LIVE_BACKENDS.get(role, ())


def make_alpha_backend(kind: str = "auto", *, model: str | None = None, agy_executable: str = "agy") -> Backend:
    """Alpha prefers ``google.colab.ai`` (inside Colab) and falls back to ``agy -p``. In a Colab process that cannot
    reach google.colab.ai's token, ``auto`` takes agy only if agy is installed; otherwise it keeps google.colab.ai,
    whose readiness check then names the missing token instead of a missing agy."""
    if kind not in ("auto", "colab", "agy"):
        raise ValueError("alpha backend must be auto|colab|agy")
    if kind in ("auto", "colab"):
        colab = ColabAIBackend(model)
        if kind == "colab":
            return colab
        if colab.importable()[0]:
            agy = AgyBackend(agy_executable, model=model)
            return colab if colab.token_reachable() or not agy.available()[0] else agy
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


OutboundCheck = Callable[[str, str], list[str]]


def _refuse_if_flagged(text: str, label: str, outbound_check: OutboundCheck | None) -> None:
    if outbound_check is not None:
        findings = outbound_check(text, label)
        if findings:
            raise PermissionError(f"refusing to send {label}: " + "; ".join(findings[:5]))


def invoke(backend: Backend, prompt: ReviewPrompt, *, reviewer_id: str, schema: dict, timeout_s: float,
           lock_dir: Path | None = None, lock_timeout_s: float | None = None,
           outbound_check: OutboundCheck | None = None) -> CallResult:
    """One provider call under its provider ``flock``. A flagged prompt raises PermissionError (never sent).

    ``meta["attempted"]`` says whether the prompt was handed to the backend (the SDK client or the CLI): false when
    the lock or the backend's own availability check stopped the call first (no key, CLI not installed), so nothing
    left this process. A call handed over that then failed (no connection, refused, timed out) counts as attempted:
    whether any of it reached the provider is not known here. A reply that came back unusable (refused, truncated)
    keeps what its backend recorded of it (:attr:`ProviderError.meta`: the served model, the stop reason)."""
    _refuse_if_flagged(prompt.combined(), f"prompt for {reviewer_id}", outbound_check)
    t0 = time.monotonic()
    lock = FlockLock(lock_dir / _lock_name(backend), timeout_s=lock_timeout_s) if lock_dir else None
    handed_off = attempted = False
    meta: dict = {}
    try:
        if lock is not None:
            lock.acquire()
        waited = lock.waited_s if lock is not None else 0.0
        t1 = time.monotonic()
        ok, why = backend.available()
        if not ok:
            raise ProviderUnavailable(why)
        attempted = True
        try:
            reply = backend.complete(prompt, schema=schema, timeout_s=timeout_s)
        except ProviderTimeout as exc:
            if lock is not None and exc.worker is not None and exc.worker.is_alive():
                _release_when_done(lock, exc.worker)    # the call is still running: so is its claim on the lock
                handed_off = True
            raise
        return CallResult(reviewer_id, backend.name, backend.model, True, reply.text, None,
                          time.monotonic() - t1, waited, prompt.sha256(), {**reply.meta, "attempted": True})
    except PermissionError:
        raise
    except LockBusy as exc:
        err = f"{exc} (waited {lock_timeout_s}s)"
    except ProviderError as exc:
        err = str(exc) + (" (still running: its provider lock is held until it ends)" if handed_off else "")
        meta = dict(exc.meta)
    except Exception as exc:  # a backend bug must not crash the council: record it, fail closed
        err = f"{type(exc).__name__}: {exc}"
    finally:
        if lock is not None and not handed_off:
            lock.release()
    return CallResult(reviewer_id, backend.name, backend.model, False, "", err, time.monotonic() - t0, 0.0,
                      prompt.sha256(), {**meta, "attempted": attempted})


def _release_when_done(lock: FlockLock, worker: threading.Thread) -> None:
    def wait_then_release() -> None:
        worker.join()
        lock.release()

    threading.Thread(target=wait_then_release, name="council-lock-handoff", daemon=True).start()


def run_parallel(calls: dict[str, tuple[Backend, ReviewPrompt]], *, schema: dict, timeout_s: float,
                 lock_dir: Path | None, lock_timeout_s: float | None = None,
                 outbound_check: OutboundCheck | None = None) -> dict[str, CallResult]:
    """Blind parallel reviews: one thread per reviewer, each with only its own prompt."""
    for rid, (_, prompt) in calls.items():  # refuse before anything is sent
        _refuse_if_flagged(prompt.combined(), f"prompt for {rid}", outbound_check)
    with ThreadPoolExecutor(max_workers=max(1, len(calls)), thread_name_prefix="council-review") as pool:
        futures = {
            rid: pool.submit(invoke, backend, prompt, reviewer_id=rid, schema=schema, timeout_s=timeout_s,
                             lock_dir=lock_dir, lock_timeout_s=lock_timeout_s, outbound_check=outbound_check)
            for rid, (backend, prompt) in calls.items()
        }
        return {rid: fut.result() for rid, fut in futures.items()}
