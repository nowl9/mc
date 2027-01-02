"""Colab / VPS bootstrap and the encrypted OAuth vault (COUNCIL_SPEC section 1).

In a notebook cell::

    from council.colab_bootstrap import bootstrap, council_env, mount_drive, unpack_oauth_vault, pack_oauth_vault
    bootstrap()                  # install missing deps; report secrets (never exported) and tools
    env, _ = council_env()       # the secrets and google.colab.ai's token, for the `python -m council` process
    mount_drive()                # /content/drive
    unpack_oauth_vault()         # restore ~/.codex and ~/.gemini from Drive (if a vault exists)
    ...                          # codex login / agy login once, if needed
    pack_oauth_vault()           # save the refreshed OAuth state back to Drive, encrypted

The vault is ``~/.codex`` and ``~/.gemini`` packed into a ``.tar.gz`` and
encrypted symmetrically: Fernet (AES-128-CBC + HMAC-SHA256) under a key
derived with scrypt from a passphrase read from Colab ``userdata``
(``COUNCIL_VAULT_PASSPHRASE``, falling back to the environment), or
``gpg --symmetric`` (AES-256) as the alternative. It is written atomically with
mode 0600 to ``/content/drive/MyDrive/pm-maker-council/oauth-vault.tar.gz.enc``
by default; a path under ``/content/drive`` is refused while Drive is not
mounted there (it would be the VM's disk). Bulky non-OAuth state (``sessions``,
``log``, ``logs``, ``tmp``, ``cache``, ``history.jsonl``) is left out and
listed. Packing strictly REFUSES ``.pem``, ``.key`` and ``.env`` files,
other private-key containers and credential stores (Stage 0's file-name rule,
backup copies such as ``app.env.bak`` or ``id_ed25519.old`` included), any
path through a trading venue or wallet directory, and trading credentials by
content: every byte of every packed file is scanned, as UTF-8 and as
UTF-16/32 (NULs dropped), and compressed files or archives, which cannot be
scanned, are refused. By default the pack aborts and names them;
``skip_refused=True`` leaves them out instead, but a vault over 200 MiB always
aborts the pack, and the archive passes unpacking's checks before it replaces
the old vault. Symlinks, devices and FIFOs are
never archived. Unpacking tries only the method the vault was packed with
(Fernet unless you say gpg), accepts a gpg vault only if gpg decrypted it with
the passphrase and verified its integrity (a plaintext packet is refused),
accepts only regular files and directories under ``.codex/`` and ``.gemini/``,
re-applies the refusal rules to every member's path and content before
anything is written, never follows a symlink at any level, and restores files
0600 and directories 0700. Secret values are never printed.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import importlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator

from . import envguard      # standard library only: importable before the requirements are installed

# import name -> pip requirement: the floors the council was tested against, identical to pyproject.toml's
# dependencies (a test keeps the two in step). pytest is needed at run time: Stage 0 runs the baseline suite.
REQUIREMENTS: dict[str, str] = {
    "duckdb": "duckdb>=2.0",
    "numpy": "numpy>=1.26",
    "pydantic": "pydantic>=2.7",
    "jsonschema": "jsonschema>=4.21",
    "anthropic": "anthropic>=2.19",
    "cryptography": "cryptography>=42",
    "pytest": "pytest>=8.0",
}
# Colab secrets the council process needs. google.colab.userdata answers only inside the notebook kernel, and the
# notebook runs the council as a child process (`python -m council`), so the kernel reads them (council_env) and
# hands them to that child through a pipe (council.envguard.handover): they never enter its environment block,
# which /proc/<pid>/environ would show its own children. Nothing is exported to the kernel's own os.environ.
# Inside the council, ANTHROPIC_API_KEY reaches only the judge (the reviewer CLIs get an allow-listed environment
# without it) and CODEX_API_KEY only codex exec; the baseline tests get neither. OPENAI_API_KEY is not read:
# codex exec ignores it. MODEL_PROXY_API_KEY is Colab's own token for google.colab.ai (Reviewer_Alpha), not a
# secret you add: colabtools reads it from os.environ, or else from userdata, which a child process cannot reach,
# so the kernel reads it here and google.colab.ai inside the council finds it in os.environ. No reviewer CLI or
# test gets it in its environment, and none can read the council's memory or environment block (envguard, jail).
COUNCIL_SECRET_NAMES = ("ANTHROPIC_API_KEY", "CODEX_API_KEY", "MODEL_PROXY_API_KEY")
CODEX_NPM_PACKAGE = "@openai/codex"

VAULT_DIRS = (".codex", ".gemini")
VAULT_PASSPHRASE_SECRET = "COUNCIL_VAULT_PASSPHRASE"
# A copy of a key under another name counts as the key from this length on (envguard.key_values): a shorter
# passphrase copied into another variable would reach children unrecognized. Saving a vault takes this many
# characters; opening one takes the passphrase it was saved under (the minimum was 12 characters before).
VAULT_MIN_PASSPHRASE = envguard.SECRET_MIN_LEN
DRIVE_MOUNT = Path("/content/drive")
DEFAULT_VAULT_PATH = DRIVE_MOUNT / "MyDrive" / "pm-maker-council" / "oauth-vault.tar.gz.enc"
DEFAULT_EXCLUDES = ("sessions", "log", "logs", "tmp", "cache", "history.jsonl")  # bulky, not OAuth state
# The sign-in state the vault exists to carry: Codex's ChatGPT sign-in, the Gemini CLI's OAuth credentials and its
# signed-in account. An exclude may leave out a whole tool (.codex, .gemini), never these files on their own.
SIGN_IN_FILES = ("auth.json", "oauth_creds.json", "google_accounts.json")
VAULT_FILE_MAX = 50 * 1024 * 1024
VAULT_TOTAL_MAX = 200 * 1024 * 1024
MAGIC = b"PMCOUNCIL-VAULT\x01"        # 16 bytes; then log2(n), r, p, 16-byte salt, Fernet token
SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P = 15, 8, 1


# =========================================================================== environment


def in_colab() -> bool:
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def missing_requirements(requirements: dict[str, str] | None = None) -> list[str]:
    """Requirements that are absent or older than the minimum."""
    out = []
    for req in (requirements or REQUIREMENTS).values():
        dist, _, minimum = req.partition(">=")
        try:
            have = md.version(dist)
        except md.PackageNotFoundError:
            out.append(req)
            continue
        if minimum and _version_tuple(have) < _version_tuple(minimum):
            out.append(req)
    return out


INSTALL_TIMEOUT_S = 1800    # pip, npm and the device-code sign-in: then the command and its helpers are killed


def _refused_after_secrets(what: str) -> str | None:
    """Why an installer must not start: this kernel has read the council's secrets (:func:`council_env`), and an
    installer runs code fetched from the network next to them. None when it has not."""
    if not _SECRETS_READ:
        return None
    return (f"not starting {what}: this kernel has already read the council's secrets (council_env()), and an "
            "installer runs code from the network. Restart the runtime (Runtime > Restart session) and run the "
            "bootstrap cell again: it installs before it reads any secret")


def pip_install(requirements: list[str], *, quiet: bool = True) -> int:
    if not requirements:
        return 0
    refused = _refused_after_secrets("pip install")
    if refused:
        print(refused, flush=True)
        return 1
    cmd = [sys.executable, "-m", "pip", "install", *(["-q"] if quiet else []), *requirements]
    return run_confined(cmd, capture=False, timeout=INSTALL_TIMEOUT_S)[0]   # no key, no ptrace access to the kernel


def colab_secret(name: str) -> str | None:
    """``google.colab.userdata.get(name)``, then ``os.environ``. Never logged."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        try:
            value = userdata.get(name)
        except Exception:  # SecretNotFoundError / NotebookAccessError / TimeoutException
            value = None
        if value:
            return value
    except Exception:  # not in Colab
        pass
    return os.environ.get(name) or None


def read_colab_secrets(names: tuple[str, ...] = COUNCIL_SECRET_NAMES) -> tuple[dict[str, str], dict[str, str]]:
    """Read Colab secrets in this process (it must be the notebook kernel). Returns (values, status), status
    being name -> 'loaded' | 'absent (...)'. Nothing is printed or exported."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return {}, {n: "absent (not in Colab)" for n in names}
    values: dict[str, str] = {}
    status: dict[str, str] = {}
    for n in names:
        try:
            value = userdata.get(n)
        except Exception as exc:          # SecretNotFoundError, NotebookAccessError, or not in the kernel
            status[n] = f"absent ({type(exc).__name__})"
            continue
        if value:
            values[n], status[n] = value, "loaded"
        else:
            status[n] = "absent (empty)"
    return values, status


_SECRETS_READ = False       # council_env() has read Colab secrets into this process


def council_env(names: tuple[str, ...] = COUNCIL_SECRET_NAMES,
                base: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """The environment for a ``python -m council`` child started from the notebook: ``base`` (default
    ``os.environ``) plus the named Colab secrets, read here in the kernel, where ``google.colab.userdata`` answers.
    COUNCIL_SPEC section 1 reads the key from ``userdata`` with ``os.environ`` as the fallback, so a Colab secret
    replaces a value ``base`` already holds, and ``base`` keeps a name only where the secret is absent. Returns
    (env, status); ``os.environ`` itself is not changed. Before the first secret is read, this kernel is made
    non-dumpable (Linux): a child without CAP_SYS_PTRACE can then not open its memory, Landlock or not."""
    global _SECRETS_READ
    env = dict(os.environ if base is None else base)
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError, AttributeError):
            envguard._set_nondumpable()
    values, status = read_colab_secrets(tuple(names))
    if values:
        _SECRETS_READ = True        # this process now holds them in memory (run_confined warns of a child's reach)
    out: dict[str, str] = {}
    for n in names:
        if n in values:
            out[n] = "loaded" if not env.get(n) else (
                "loaded (the environment held a different value; the Colab secret wins)" if env[n] != values[n]
                else "loaded")
            env[n] = values[n]
        else:
            out[n] = "already set (os.environ fallback)" if env.get(n) else status.get(n, "absent")
    return env, out


def tool_status(env: dict[str, str] | None = None) -> dict[str, Any]:
    """What this machine offers. ``env``: the environment the council will run with (default ``os.environ``);
    in the notebook, ``COUNCIL_ENV``. Only names and states are reported, never a secret's value."""
    from .duckdb_sandbox import DuckDBSandbox
    from .providers import AnthropicSynthesizer, CodexBackend, ColabAIBackend, provider_lock_dir, resolve_anthropic_key

    env = dict(os.environ) if env is None else env
    colab_ok, colab_why = ColabAIBackend().available(env)     # as the council process will see it
    synth = AnthropicSynthesizer(api_key=resolve_anthropic_key(env)[0])
    synth_ok, synth_why = synth.available()
    _, key_source = resolve_anthropic_key(env)
    codex_path = shutil.which("codex")
    try:
        auth = CodexBackend(auth=env.get("COUNCIL_CODEX_AUTH") or "auto").auth_mode(env)
    except ValueError as exc:
        auth = f"invalid ({exc})"
    hint = " (sign in with `codex login --device-auth`, or set CODEX_API_KEY)" if auth == "none" else ""
    return {
        "google.colab.ai": "available" if colab_ok else colab_why,
        "agy": shutil.which("agy") or "not on PATH",
        "codex": f"{codex_path} | auth {auth}{hint}" if codex_path else "not on PATH",
        "provider locks": str(provider_lock_dir(env)),
        "anthropic": f"ready (key from {key_source})" if synth_ok else synth_why,
        "gpg": shutil.which("gpg") or "not on PATH (Fernet vault still works)",
        "flock": shutil.which("flock") or "not on PATH (fcntl locks still work)",
        "sandbox jail": DuckDBSandbox.jail_status(),
        "process guard": envguard.describe(envguard.STATUS),
        "suite launcher": _child_confinement("suite"),
        "CLI launcher": _child_confinement("cli"),
    }


def _child_confinement(kind: str = "suite") -> str:
    """How the baseline suite (``kind='suite'``) or the reviewer CLIs (``'cli'``) would start here: the launcher,
    run once on this Python with the settings they use."""
    from .jail import describe_child
    from .proc import confined, run_group
    from .providers import CLI_CONFINEMENT
    from .stage0_gates import SUITE_CONFINEMENT

    config = CLI_CONFINEMENT if kind == "cli" else SUITE_CONFINEMENT
    env = envguard.without_credentials()
    try:
        with confined([sys.executable, "-I", "-S", "-c", "pass"], given=env, **config) as (cmd, st, fds):
            run_group(cmd, timeout=30, pass_fds=fds, env=env)
            return describe_child(st())
    except (OSError, subprocess.SubprocessError) as exc:
        return f"launcher failed: {exc}"


EXIT_TIMEOUT = 124          # timeout(1)'s exit code: the command ran out of time and its group was killed


def run_confined(cmd: list[str], *, capture: bool = True, timeout: float | None = None,
                 stream: bool = False) -> tuple[int, str, str]:
    """Run an installer or a sign-in from the notebook kernel, which may hold ``COUNCIL_ENV``: confined the way the
    council starts the reviewer CLIs (no CAP_SYS_PTRACE, no_new_privs, a Landlock domain where the kernel has
    one) and with no credential in its environment. With ``stream``, its output goes to stdout line by line (a
    device code to enter, say); with ``capture`` (and no ``stream``), it is returned; otherwise it goes where this
    process's goes.

    The command runs in a session of its own. When it exits, or ``timeout`` seconds after it started, its whole
    process group is killed; a timeout gives exit code 124. While it runs this kernel is the subreaper of what it
    starts (Linux), so a helper that left the group (``setsid``) is handed to this kernel when its parent dies; it
    and every process below it are then killed and reaped too, a whole tree at a time. That sweep is best effort
    and bounded (five seconds): a process another service starts for the command (cron, a daemon it talks to) is
    no descendant of it and is not found, and a tree that keeps forking faster than it is killed can outlast the
    bound. The council's keys do not rest on it: this kernel is not dumpable once it has read them
    (:func:`council_env`), so a process without CAP_SYS_PTRACE cannot open its memory. Returns (exit code, output,
    how it started). If the child could open this kernel's memory while the council's secrets are in it, a warning
    is printed, also when the call is interrupted."""
    from .jail import describe_child
    from .proc import confined, kill_group

    piped = stream or capture
    env = envguard.without_credentials()
    lines: list[str] = []
    timed_out = False
    st: dict | None = None
    try:
        with confined(cmd, landlock="any", no_new_privs=True, given=env) as (full, status, fds), \
                _subreaper() as sweep:
            proc = subprocess.Popen(full, env=env, pass_fds=fds, stdout=subprocess.PIPE if piped else None,
                                    stderr=subprocess.STDOUT if piped else None, start_new_session=True)
            since = _start_ticks(proc.pid)
            reader = None
            if piped:
                reader = threading.Thread(target=_read_lines, args=(proc.stdout, lines, stream), daemon=True)
                reader.start()
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code, timed_out = EXIT_TIMEOUT, True
            finally:
                kill_group(proc)           # helpers it left behind, or the whole group on a timeout or an error
                proc.wait()
                sweep(since)               # and those that left the group
                if reader is not None:
                    reader.join(timeout=5)     # a helper outside this kernel's reach may still hold the pipe
                st = status()
            started = describe_child(st)
    finally:
        warning = _reach_warning(st) if st is not None else ""
        if warning:
            print(warning, flush=True)
    if timed_out:
        lines.append(f"\n[run_confined: no exit after {timeout:g} s; its process group was killed]\n")
    return code, "".join(lines), started


def _proc_stat(pid: int) -> tuple[str, int, int] | None:
    """(state, parent pid, start time in clock ticks after boot) of a process, from /proc/<pid>/stat."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            rest = fh.read().rsplit(b")", 1)[1].split()
        return rest[0].decode("ascii", "replace"), int(rest[1]), int(rest[19])
    except (OSError, IndexError, ValueError):
        return None


def _start_ticks(pid: int) -> int:
    got = _proc_stat(pid)
    return got[2] if got else 0


def _no_new_privs(pid: int | str) -> bool | None:
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("NoNewPrivs:"):
                    return line.split()[1] == "1"
    except (OSError, IndexError):
        pass
    return None


def _prctl(option: int, arg) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    return libc.prctl(ctypes.c_int(option), arg, ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0))


def _process_table() -> dict[int, tuple[int, int]]:
    """Every process's (parent pid, start time in clock ticks after boot), from one pass over /proc."""
    table: dict[int, tuple[int, int]] = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            got = _proc_stat(int(name))
            if got:
                table[int(name)] = (got[1], got[2])
    return table


def _tree(table: dict[int, tuple[int, int]], roots: Iterable[int]) -> dict[int, int]:
    """``roots`` and every process below them in ``table``: pid -> start time. A process joins a tree only by
    being forked in it, or handed to a subreaper in it by an orphaned descendant, so nothing else is ever below;
    either way it started no earlier than its parent. /proc is not read atomically, so a parent pid read before its
    process died and the pid went to a new one is not taken for the new process's: a child that started before
    its supposed parent is not below it."""
    below: dict[int, list[int]] = {}
    for pid, (ppid, _) in table.items():
        below.setdefault(ppid, []).append(pid)
    found: dict[int, int] = {}
    todo = [r for r in roots if r in table]
    while todo:
        pid = todo.pop()
        if pid not in found:
            found[pid] = table[pid][1]
            todo.extend(c for c in below.get(pid, ()) if table[c][1] >= found[pid])
    return found


def _kill_if_same(pid: int, start: int) -> None:
    """SIGKILL ``pid`` if it is still the process that started at ``start``. Where the kernel has pidfds, one pins
    the process while it is checked, so a pid reused meanwhile is never hit."""
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    except (AttributeError, OSError):
        fd = None
    try:
        if (_proc_stat(pid) or ("", 0, -1))[2] != start:
            return
        if fd is not None:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        if fd is not None:
            os.close(fd)


@contextlib.contextmanager
def _subreaper():
    """Make this process the subreaper of its descendants for the duration (Linux): a process that leaves its
    parent's group and outlives the parent is then handed to this process instead of init, where it can be found.
    Yields ``sweep(since)``, which kills and reaps such processes and every process below them: children of this
    process that were not its children before (the same pid with the same start time), started at or after
    ``since`` (clock ticks after boot: the command's start; a tick is 10 ms, too coarse to tell alone) and, unless
    this process has it too, with no_new_privs (which the launcher sets, and every descendant inherits). Each pass
    reads /proc once and kills whole trees, so a deep chain takes one pass, not one per level; passes repeat until
    none is found three times running (killed processes are handed over as their parents die), within
    ``wait_s``. The previous setting is restored."""
    if not sys.platform.startswith("linux"):
        yield lambda since: []
        return
    me = os.getpid()
    prev = ctypes.c_int(0)
    try:
        if _prctl(37, ctypes.byref(prev)) != 0:              # PR_GET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "PR_GET_CHILD_SUBREAPER")
        if _prctl(36, ctypes.c_ulong(1)) != 0:               # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
    except (OSError, AttributeError):
        yield lambda since: []
        return
    marked = not _no_new_privs(me)                            # children of the command carry no_new_privs
    before = {(pid, _start_ticks(pid)) for pid in _children(me)}    # this process's own: never the command's

    def sweep(since: int, wait_s: float = 5.0) -> list[int]:
        reaped: list[int] = []
        doomed: dict[int, int] = {}                 # killed, not yet reaped: pid -> start time
        end = time.monotonic() + wait_s
        quiet = 0
        while (quiet < 3 or doomed) and time.monotonic() < end:
            table = _process_table()
            strays = []
            for pid, (ppid, _) in table.items():
                if ppid == me and pid not in doomed:
                    start = _start_ticks(pid)
                    if (pid, start) not in before and start >= since and (not marked or _no_new_privs(pid)):
                        strays.append(pid)
            fresh = {p: s for p, s in _tree(table, strays).items() if p not in doomed}
            for pid, start in fresh.items():
                _kill_if_same(pid, start)
            doomed.update(fresh)
            quiet = 0 if fresh else quiet + 1       # the killed group's members are still being handed over
            for pid, start in list(doomed.items()):    # each is handed to this process as its parent dies
                try:
                    if os.waitpid(pid, os.WNOHANG)[0] == pid:
                        reaped.append(pid)
                        del doomed[pid]
                except ChildProcessError:
                    if (_proc_stat(pid) or ("", 0, -1))[2] != start:     # gone: its own parent reaped it first
                        del doomed[pid]
            if not fresh:
                time.sleep(0.02)
        return reaped

    try:
        yield sweep
    finally:
        with contextlib.suppress(OSError, AttributeError):
            _prctl(36, ctypes.c_ulong(prev.value))


def _children(pid: int) -> list[int]:
    """The processes whose parent is ``pid`` (/proc)."""
    out = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            got = _proc_stat(int(name))
            if got and got[1] == pid:
                out.append(int(name))
    return out


def _read_lines(pipe, lines: list[str], echo: bool) -> None:
    with pipe:
        for raw in iter(pipe.readline, b""):
            line = raw.decode("utf-8", errors="replace")
            if echo:
                print(line, end="", flush=True)
            lines.append(line)


def _reach_warning(st: dict) -> str:
    """A warning when a child could open this process's memory while it holds the council's secrets."""
    if not (_SECRETS_READ or envguard.held_secrets()):
        return ""
    me = next((r for r in st.get("reach") or () if isinstance(r, dict) and r.get("pid") == os.getpid()), {})
    if not me.get("mem"):
        return ""
    return ("WARNING: the child could open this kernel's memory, which holds the council's secrets (COUNCIL_ENV): "
            "this host gives it no Landlock domain and it keeps this kernel's capabilities. Restart the runtime and "
            "run the installers and the sign-in before council_env(), or run them on a host with Landlock")


def install_codex_cli(*, force: bool = False) -> str:
    """``npm install -g @openai/codex``, confined (:func:`run_confined`): npm and the package's install scripts get
    no key and no ptrace access to the kernel. Then sign in with :func:`codex_login`. When codex is already on PATH
    nothing runs unless ``force``: a re-run of ``bootstrap`` after ``council_env()`` starts no installer."""
    if not force and shutil.which("codex"):
        return "already installed (force=True reinstalls)"
    refused = _refused_after_secrets("npm install")
    if refused:
        return refused
    npm = shutil.which("npm")
    if not npm:
        return "npm not found: install Node.js first"
    code, out, _ = run_confined([npm, "install", "-g", CODEX_NPM_PACKAGE], timeout=INSTALL_TIMEOUT_S)
    return "installed" if code == 0 else f"npm failed: {out.strip()[-300:]}"


def codex_login() -> int:
    """``codex login --device-auth``: Reviewer_Beta's ChatGPT sign-in, confined (:func:`run_confined`). Open the
    printed URL and enter the code; the sign-in lands in ~/.codex. Returns codex's exit code."""
    codex = shutil.which("codex")
    if not codex:
        print("codex is not on PATH: run bootstrap(install_codex=True) first")
        return 127
    print("$ codex login --device-auth", flush=True)
    code, _, started = run_confined([codex, "login", "--device-auth"], stream=True, timeout=INSTALL_TIMEOUT_S)
    print(f"[exit {code}] (started {started})")
    return code


def mount_drive(mountpoint: Path | str = DRIVE_MOUNT) -> Path:
    """Mount Google Drive (Colab only). Returns the mount point."""
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount(str(mountpoint))
    return Path(mountpoint)


def bootstrap(*, install_missing: bool = True, load_secrets: bool = True, install_codex: bool = False,
              quiet: bool = False) -> dict[str, Any]:
    colab = in_colab()
    missing = missing_requirements()
    installed = None
    if missing and install_missing:
        installed = pip_install(missing) == 0
        importlib.invalidate_caches()
        missing = missing_requirements()
    codex = install_codex_cli() if install_codex else None     # before any secret is read into this kernel
    # which secrets exist, and what the council would do with them; nothing is exported or returned
    env, secrets_status = council_env() if load_secrets else (dict(os.environ), {})
    status = {"in_colab": colab, "python": sys.version.split()[0], "missing_requirements": missing,
              "pip_install_ok": installed, "secrets": secrets_status, "codex_install": codex,
              "tools": tool_status(env)}
    del env
    if not quiet:
        print(f"council bootstrap | Colab: {'yes' if colab else 'no'} | Python {status['python']}")
        print(f"  requirements: {'all present' if not missing else 'MISSING ' + ', '.join(missing)}")
        for name, st in secrets_status.items():
            print(f"  secret {name:<18} {st}" + (" (passed to the council process only: council_env())"
                                                  if st.startswith("loaded") else ""))
        if codex:
            print(f"  codex CLI install: {codex}")
        for tool, st in status["tools"].items():
            print(f"  {tool:<16} {st}")
        alpha = ("google.colab.ai" if status["tools"]["google.colab.ai"] == "available"
                 else "agy -p" if shutil.which("agy") else "UNAVAILABLE")
        print(f"  Reviewer_Alpha: {alpha} | Reviewer_Beta: codex exec "
              f"({'on PATH' if shutil.which('codex') else 'NOT on PATH'})")
    return status


# =========================================================================== OAuth vault: policy


class VaultError(RuntimeError):
    pass


class VaultRefused(VaultError):
    """Packing would include refused files (keys, dotenv files, trading credentials, links)."""

    def __init__(self, refused: list[str]):
        super().__init__("refusing to archive: " + "; ".join(refused[:20])
                         + (f" (+{len(refused) - 20} more)" if len(refused) > 20 else "")
                         + ". Remove them, or pass skip_refused=True (CLI: --skip-refused) to leave them out.")
        self.refused = refused


class VaultUsageError(VaultError):
    """An exclude the vault cannot honour as given: a path, an empty name, or a sign-in file."""


class VaultTooLarge(VaultError):
    """The vault would be larger than unpacking accepts; skip_refused cannot help, leaving files out can."""

    def __init__(self, total: int, largest: list[tuple[str, int]] = (), unmatched: list[str] = (),
                 links: list[str] = ()):
        biggest = ", ".join(f"{rel} ({_human(n)})" for rel, n in largest)
        super().__init__(f"refusing to archive: {_too_large(total)}."
                         + (f" Largest entries: {biggest}." if biggest else "")
                         + " Leave bulky files or directories out by name (an entry's own name, matched at any "
                         "depth, or a whole vault directory such as .gemini): pack_oauth_vault(exclude="
                         "DEFAULT_EXCLUDES + (...)) or, on the command line, `vault pack --exclude NAME`."
                         + (f" These excludes matched nothing{unlooked(links)}: {', '.join(unmatched)}."
                            if unmatched else ""))
        self.total = total
        self.largest = list(largest)
        self.unmatched = list(unmatched)
        self.links = list(links)


def unlooked(links: list[str]) -> str:
    """What follows "matched nothing" when the vault left out links to directories: it never looks inside one, so
    a name there is not found."""
    return f" (the vault does not look inside links: {', '.join(links)})" if links else ""


def _human(n: int) -> str:
    for unit in ("bytes", "KiB", "MiB"):
        if n < 1024 or unit == "MiB":
            return f"{n} bytes" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} MiB"  # pragma: no cover


def check_excludes(exclude: tuple[str, ...], dirs: tuple[str, ...] = VAULT_DIRS) -> None:
    """Raise VaultUsageError for an exclude the vault cannot honour. Names are matched against each entry's own name
    under the vault directories, or against a vault directory itself, so a path would match nothing; and the
    sign-in files are what the vault is for."""
    where = ", ".join(f"~/{d}" for d in dirs)
    for name in exclude:
        if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\0" in name:
            raise VaultUsageError(
                f"exclude {name!r}: give the name of a file or directory, not a path. It is matched against the "
                f"name of every entry under {where} (e.g. antigravity), or names a whole vault directory "
                f"({', '.join(dirs)})")
        if name in SIGN_IN_FILES:
            raise VaultUsageError(
                f"exclude {name!r}: that is a sign-in file ({', '.join(SIGN_IN_FILES)}), which the vault exists to "
                f"carry; to leave a whole tool out, exclude its directory ({', '.join(dirs)})")


# File names: Stage 0's credential-file rule (dotenv files, credential stores, SSH identities, key containers, and
# backup copies of any of them: stage0_gates.secret_filename), plus SSH public keys, which have no place here.
_PUBLIC_KEY_NAME = re.compile(r"(?i)(^|/)id_(rsa|dsa|ecdsa|ed25519)(_sk)?\.pub$")
# Paths: a component naming a trading venue or wallet refuses everything under it (.codex/kalshi/config.toml), and a
# trading word followed anywhere later in the path by a credential word refuses the file (.codex/trading/auth.json,
# .gemini/polymarket-creds.json).
_VENUE_COMPONENT = re.compile(r"(?i)kalshi|polymarket|(?<![a-z])clob(?![a-z])|wallet|metamask")
_TRADING_PATH = re.compile(
    r"(?is)(kalshi|polymarket|poly|pm[_\-]?us|clob|exchange|broker|trading|wallet).*"
    r"(key|secret|cred|token|auth|passphrase|mnemonic|seed)")
# Content that refuses a file. OAuth tokens never take the 0x + 64-hex shape of hex_secret_assignment, so wallet
# material under any name (WALLET_SECRET, MY_SEED, POLYMARKET_PRIVATE_KEY in an MCP env block) is caught.
_TRADING_CONTENT_PATTERNS = ("private_key_block", "kalshi_api_key_id", "kalshi_access_header", "exchange_account_id",
                             "evm_wallet_address", "evm_private_key", "hex_secret_assignment", "mnemonic_phrase",
                             "clob_credentials")
# Compressed data and archives cannot be content-scanned, so they are refused rather than packed unread.
_UNSCANNABLE_MAGIC = {b"\x1f\x8b": "gzip", b"PK\x03\x04": "zip", b"PK\x05\x06": "zip", b"PK\x07\x08": "zip",
                      b"BZh": "bzip2", b"\xfd7zXZ\x00": "xz", b"(\xb5/\xfd": "zstd", b"7z\xbc\xaf\x27\x1c": "7z",
                      b"Rar!\x1a\x07": "rar", b"\x04\x22\x4d\x18": "lz4", MAGIC: "council vault"}
SCAN_CHUNK = 4 * 1024 * 1024
SCAN_OVERLAP = 64 * 1024          # far longer than any pattern's match, so a secret across a chunk edge is still seen


def scan_texts(data: bytes) -> Iterator[str]:
    """The text views of ``data`` the content rules run on, chunk by chunk (SCAN_CHUNK bytes, each overlapping the
    previous one by SCAN_OVERLAP), so every byte of the file is read: UTF-8, BOM or not, with invalid bytes replaced
    (the decoder never swallows the ASCII after an invalid byte, so ASCII secrets inside a binary file are seen);
    and, when the chunk holds NUL bytes, the chunk without them, which turns UTF-16 and UTF-32 text in either byte
    order, BOM or not, into the ASCII it spells."""
    step = SCAN_CHUNK - SCAN_OVERLAP
    for start in range(0, max(len(data), 1), step):
        chunk = data[start: start + SCAN_CHUNK]
        yield chunk.decode("utf-8", errors="replace")
        if b"\x00" in chunk:
            yield chunk.replace(b"\x00", b"").decode("latin-1")
        if start + SCAN_CHUNK >= len(data):
            break


def content_refusal(data: bytes) -> str | None:
    """Why the bytes of a file must never enter the vault, or None."""
    for magic, kind in _UNSCANNABLE_MAGIC.items():
        if data.startswith(magic):
            return f"{kind} data cannot be scanned for credentials"
    from .stage0_gates import SECRET_PATTERNS

    patterns = [p for p in SECRET_PATTERNS if p.name in _TRADING_CONTENT_PATTERNS]
    for text in scan_texts(data):
        for pat in patterns:
            if pat.regex.search(text):
                return f"contains a trading credential ({pat.name})"
    return None


def refusal_reason(rel: str, data: bytes | None = None) -> str | None:
    """Why ``rel`` (posix, relative to home) must never enter the vault, or None. ``data``: the file's bytes, all
    of them scanned (files up to VAULT_FILE_MAX are packed)."""
    from .stage0_gates import secret_filename

    if secret_filename(rel) or _PUBLIC_KEY_NAME.search(rel):
        return "key / dotenv / credential-store filename"
    parts = PurePosixPath(rel).parts
    if any(_VENUE_COMPONENT.search(p) for p in parts) or _TRADING_PATH.search("/".join(parts[1:])):
        return "trading-credential path"
    if data is not None:
        return content_refusal(data)
    return None


@dataclass
class VaultPlan:
    home: Path
    files: list[tuple[Path, str]] = field(default_factory=list)   # (absolute path, arcname)
    dirs: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    total_bytes: int = 0
    unmatched_excludes: list[str] = field(default_factory=list)   # names given beyond the defaults that matched nothing
    # links to directories the vault left out (excluded, refused, or under a directory left out), never looked
    # inside: an unmatched name may be there (filled only when a name matched nothing)
    unlooked_links: list[str] = field(default_factory=list)
    sizes: dict[str, int] = field(default_factory=dict)            # bytes packed under each entry below a vault dir

    def largest(self, n: int = 5) -> list[tuple[str, int]]:
        return sorted(self.sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def plan_vault(home: Path | str | None = None, *, dirs: tuple[str, ...] = VAULT_DIRS,
               exclude: tuple[str, ...] = DEFAULT_EXCLUDES) -> VaultPlan:
    """Walk ~/.codex and ~/.gemini without following links; classify every entry. An exclude names an entry by its
    own name, at any depth, or a whole vault directory (VaultUsageError for a path or a sign-in file). An exclude
    whose name exists only under a directory already left out (excluded, or refused) still matched something. A
    link to a directory is never looked inside: when a name matched nothing, the links left out are named
    (``unlooked_links``), since the name may be there."""
    check_excludes(tuple(exclude), dirs)
    home = Path(home or Path.home()).expanduser()
    plan = VaultPlan(home)
    matched: set[str] = set()
    unentered: list[Path] = []     # real directories the walk does not enter: the names under them still exist
    links: list[Path] = []         # links to directories left out: never looked inside
    for top in dirs:
        root = home / top
        if not root.exists() and not root.is_symlink():
            plan.missing.append(top)
            continue
        if root.is_symlink() and root.is_dir():
            links.append(root)
        if top in exclude:
            plan.excluded.append(top)
            matched.add(top)
            if root.is_dir() and not root.is_symlink():
                unentered.append(root)
            continue
        if root.is_symlink() or not root.is_dir():
            plan.refused.append(f"{top}: top-level vault directory is a symlink or not a directory")
            continue
        plan.dirs.append(top)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            rel_dir = Path(dirpath).relative_to(home).as_posix()
            keep = []
            for d in sorted(dirnames):
                rel = f"{rel_dir}/{d}"
                below = Path(dirpath) / d
                if below.is_symlink():
                    links.append(below)
                if d in exclude:
                    plan.excluded.append(rel)
                    matched.add(d)
                    if not below.is_symlink():
                        unentered.append(below)
                elif below.is_symlink():
                    plan.refused.append(f"{rel}: symlink")
                elif why := refusal_reason(rel):
                    plan.refused.append(f"{rel}/: {why} (nothing under it is packed)")
                    unentered.append(below)
                else:
                    keep.append(d)
                    plan.dirs.append(rel)
            dirnames[:] = keep
            for name in sorted(filenames):
                p = Path(dirpath) / name
                rel = f"{rel_dir}/{name}"
                if name in exclude:
                    plan.excluded.append(rel)
                    matched.add(name)
                    continue
                st = os.lstat(p)
                if stat.S_ISLNK(st.st_mode):
                    plan.refused.append(f"{rel}: symlink")
                    continue
                if not stat.S_ISREG(st.st_mode):
                    plan.refused.append(f"{rel}: not a regular file")
                    continue
                if st.st_size > VAULT_FILE_MAX:
                    plan.refused.append(f"{rel}: larger than {VAULT_FILE_MAX // (1024 * 1024)} MiB")
                    continue
                why = refusal_reason(rel, p.read_bytes())
                if why:
                    plan.refused.append(f"{rel}: {why}")
                    continue
                plan.files.append((p, rel))
                plan.total_bytes += st.st_size
                parts = rel.split("/")
                for depth in range(2, len(parts) + 1):     # every entry below the vault directory, the file included
                    key = "/".join(parts[:depth])
                    plan.sizes[key] = plan.sizes.get(key, 0) + st.st_size
    unmatched = [n for n in dict.fromkeys(exclude) if n not in matched and n not in DEFAULT_EXCLUDES]
    if unmatched:
        plan.unmatched_excludes = _absent_below(unentered, unmatched, links)
        if plan.unmatched_excludes:
            plan.unlooked_links = sorted(p.relative_to(home).as_posix() for p in links)
    if plan.total_bytes > VAULT_TOTAL_MAX:
        plan.refused.append(_too_large(plan.total_bytes))
    return plan


def _absent_below(roots: list[Path], names: list[str], links: list[Path]) -> list[str]:
    """Those of ``names`` that no entry at any depth under ``roots`` bears; the links to directories met on the way
    are added to ``links``. Names only: links are not followed and no file is read, so a directory the vault
    refuses is listed, never opened for its contents. What cannot be looked at (a directory without search
    permission, a path longer than the system takes) is passed over, as ``os.walk`` passes over a directory it
    cannot open: these directories are left out of the vault, and a name under them stays unmatched."""
    left = list(names)
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            present = set(dirnames) | set(filenames)
            left = [n for n in left if n not in present]
            if not left:
                return []               # every name found: the links no longer matter
            links.extend(p for p in (Path(dirpath) / d for d in dirnames) if os.path.islink(p))   # never raises
    return left


def _too_large(total: int) -> str:
    return (f"vault would hold {total} bytes (> {VAULT_TOTAL_MAX}), more than unpacking accepts; skip_refused does "
            "not apply")


# =========================================================================== OAuth vault: crypto


def vault_passphrase(passphrase: str | None = None, *, packing: bool = False) -> str:
    """The vault passphrase: ``passphrase``, else the ``COUNCIL_VAULT_PASSPHRASE`` secret. Saving a vault
    (``packing``) takes :data:`VAULT_MIN_PASSPHRASE` characters or more; opening one takes the passphrase it was
    saved under, whatever its length, since decrypting checks it."""
    value = passphrase or colab_secret(VAULT_PASSPHRASE_SECRET)
    if not value:
        raise VaultError(f"no vault passphrase: add {VAULT_PASSPHRASE_SECRET} to Colab secrets (or the environment)")
    if packing and len(value) < VAULT_MIN_PASSPHRASE:
        raise VaultError(f"the vault passphrase must be at least {VAULT_MIN_PASSPHRASE} characters to save a vault "
                         "(a vault saved under a shorter one still opens with it)")
    return value


def vault_passphrase_note(passphrase: str) -> str | None:
    """What to do after opening a vault saved under a passphrase shorter than :data:`VAULT_MIN_PASSPHRASE`, as the
    former 12-character minimum allowed (None for a long enough one)."""
    if len(passphrase) >= VAULT_MIN_PASSPHRASE:
        return None
    return (f"this vault's passphrase is shorter than {VAULT_MIN_PASSPHRASE} characters: set a "
            f"{VAULT_PASSPHRASE_SECRET} of {VAULT_MIN_PASSPHRASE} or more and save the vault again (vault pack, or "
            "the notebook's last cell) to re-encrypt it")


def _fernet(passphrase: str, salt: bytes, log2n: int = SCRYPT_LOG2_N, r: int = SCRYPT_R, p: int = SCRYPT_P):
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

    key = Scrypt(salt=salt, length=32, n=2 ** log2n, r=r, p=p).derive(passphrase.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key))


def encrypt_fernet(data: bytes, passphrase: str) -> bytes:
    salt = os.urandom(16)
    token = _fernet(passphrase, salt).encrypt(data)
    return MAGIC + bytes([SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P]) + salt + token


def decrypt_fernet(blob: bytes, passphrase: str) -> bytes:
    from cryptography.fernet import InvalidToken

    if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + 19:
        raise VaultError("not a council Fernet vault")
    off = len(MAGIC)
    log2n, r, p = blob[off], blob[off + 1], blob[off + 2]
    # bounded, so a planted header cannot make scrypt take gigabytes of memory or minutes of CPU (pack writes 15, 8, 1)
    if not (10 <= log2n <= 20 and 1 <= r <= 16 and 1 <= p <= 4 and 128 * r * 2 ** log2n <= 256 * 1024 * 1024):
        raise VaultError("vault header carries implausible scrypt parameters")
    salt = blob[off + 3: off + 19]
    try:
        return _fernet(passphrase, salt, log2n, r, p).decrypt(blob[off + 19:])
    except InvalidToken:
        raise VaultError("cannot decrypt the vault: wrong passphrase or the file was modified") from None


def _gpg(args: list[str], passphrase: str, workdir: Path) -> list[str]:
    """Run gpg in a fresh, empty GNUPGHOME (no keys: only the passphrase can decrypt). Returns the keywords of its
    machine-readable status lines (``--status-fd 1``; the output always goes to a file with ``-o``)."""
    gpg = shutil.which("gpg")
    if not gpg:
        raise VaultError("gpg not found on PATH")
    home = workdir / "gnupg"
    home.mkdir(mode=0o700, exist_ok=True)
    env = envguard.without_credentials(GNUPGHOME=str(home))     # gpg reads the passphrase on fd 0, never a key
    proc = subprocess.run([gpg, "--batch", "--yes", "--quiet", "--no-tty", "--pinentry-mode", "loopback",
                           "--status-fd", "1", "--passphrase-fd", "0", *args],
                          input=(passphrase + "\n").encode("utf-8"), capture_output=True, env=env, timeout=300,
                          check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise VaultError("gpg failed: " + (err[-1] if err else f"exit {proc.returncode}"))
    return [ln.split()[1] for ln in proc.stdout.decode("utf-8", errors="replace").splitlines()
            if ln.startswith("[GNUPG:] ") and len(ln.split()) > 1]


def check_gpg_decryption(status: list[str]) -> None:
    """A gpg vault counts only if gpg decrypted it with the passphrase AND verified its integrity: ``gpg --decrypt``
    also exits 0 on an unencrypted literal-data packet (``gpg --store``), which anyone who can write the vault file
    could plant. Required: DECRYPTION_OKAY and GOODMDC (gpg reports GOODMDC for AEAD packets too), one PLAINTEXT,
    inside the decryption, and no BADMDC / DECRYPTION_FAILED."""
    if "BEGIN_DECRYPTION" not in status or "DECRYPTION_OKAY" not in status:
        raise VaultError("not an encrypted gpg vault: gpg decrypted nothing (a plaintext packet is refused)")
    if "GOODMDC" not in status or {"BADMDC", "DECRYPTION_FAILED"} & set(status):
        raise VaultError("the gpg vault has no valid integrity protection (MDC/AEAD): refused")
    if status.count("PLAINTEXT") != 1 or status.index("PLAINTEXT") < status.index("BEGIN_DECRYPTION"):
        raise VaultError("the gpg vault holds data outside its encrypted packet: refused")


def encrypt_gpg(data: bytes, passphrase: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="council-vault-") as tmp:
        work = Path(tmp)
        src, dst = work / "vault.tar.gz", work / "vault.gpg"
        src.write_bytes(data)
        os.chmod(src, 0o600)
        _gpg(["--symmetric", "--cipher-algo", "AES256", "--s2k-mode", "3", "--s2k-digest-algo", "SHA512",
              "--s2k-count", "65011712", "--compress-algo", "none", "-o", str(dst), str(src)], passphrase, work)
        return dst.read_bytes()


def decrypt_gpg(blob: bytes, passphrase: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="council-vault-") as tmp:
        work = Path(tmp)
        src, dst = work / "vault.gpg", work / "vault.tar.gz"
        src.write_bytes(blob)
        check_gpg_decryption(_gpg(["--decrypt", "-o", str(dst), str(src)], passphrase, work))
        return dst.read_bytes()


def _require_drive(path: Path) -> None:
    """COUNCIL_SPEC section 1 keeps the vault on mounted Google Drive. A path under the mount point while Drive is
    not mounted there is the VM's own disk, which a runtime reset wipes: refuse it, for packing and for reading."""
    mount = Path(DRIVE_MOUNT)
    if os.path.ismount(mount):
        return
    mounts = {mount, Path(os.path.realpath(mount))}
    # as written and with every symlink resolved (an alias such as /mydrive -> /content/drive/MyDrive); POSIX keeps
    # a leading '//', which names the same place as '/'
    for text in (os.path.abspath(path), os.path.realpath(path)):
        p = Path("/" + text.lstrip("/"))
        if any(p == m or m in p.parents for m in mounts):
            raise VaultError(f"Google Drive is not mounted at {mount}, so {path} would be on the VM's local disk, "
                             f"which does not outlive the runtime: run mount_drive() first, or pass a path outside "
                             f"{mount}")


def _atomic_write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# =========================================================================== OAuth vault: pack / unpack


def _tar_bytes(plan: VaultPlan) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for rel in plan.dirs:
            info = tarfile.TarInfo(rel)
            info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o700, int(time.time())
            tar.addfile(info)
        for path, rel in plan.files:
            data = path.read_bytes()
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.mtime = len(data), 0o600, int(os.lstat(path).st_mtime)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def pack_oauth_vault(dest: Path | str = DEFAULT_VAULT_PATH, *, home: Path | str | None = None,
                     passphrase: str | None = None, method: str = "fernet", skip_refused: bool = False,
                     dirs: tuple[str, ...] = VAULT_DIRS, exclude: tuple[str, ...] = DEFAULT_EXCLUDES) -> dict:
    """Encrypt ~/.codex and ~/.gemini to ``dest``. Raises VaultUsageError if an exclude is a path or a sign-in file
    (plan_vault), VaultRefused if a refused file is present (with ``skip_refused``, refused files are left out),
    VaultTooLarge if the vault would exceed VAULT_TOTAL_MAX (whatever ``skip_refused`` says; files and directories
    named in ``exclude`` are left out first; it names the largest entries and any exclude that matched nothing),
    and VaultError
    if ``dest`` is under /content/drive (as written or through a symlink) while Google Drive is not mounted there,
    if the archive fails the checks unpacking applies, or if ``dest`` cannot be written. The old vault is replaced
    only by one that passed."""
    if method not in ("fernet", "gpg"):
        raise VaultError("method must be fernet or gpg")
    dest = Path(dest).expanduser()
    _require_drive(dest)
    plan = plan_vault(home, dirs=dirs, exclude=exclude)
    if plan.total_bytes > VAULT_TOTAL_MAX:        # never skippable: unpacking would refuse the whole vault
        raise VaultTooLarge(plan.total_bytes, plan.largest(), plan.unmatched_excludes, plan.unlooked_links)
    if plan.refused and not skip_refused:
        raise VaultRefused(plan.refused)
    if not plan.files:
        raise VaultError("nothing to pack: no files under " + ", ".join(f"~/{d}" for d in dirs))
    pw = vault_passphrase(passphrase, packing=True)
    tar = _tar_bytes(plan)
    _tar_entries(tar, dirs)       # the checks unpacking applies: a vault it would refuse never replaces a good one
    blob = encrypt_fernet(tar, pw) if method == "fernet" else encrypt_gpg(tar, pw)
    try:
        _atomic_write(dest, blob)
    except OSError as exc:
        raise VaultError(f"cannot write the vault to {dest}: {exc.strerror or exc}") from None
    return {"dest": str(dest), "method": method, "files": len(plan.files), "bytes": plan.total_bytes,
            "encrypted_bytes": len(blob), "refused_left_out": plan.refused, "excluded": plan.excluded,
            "unmatched_excludes": plan.unmatched_excludes, "unlooked_links": plan.unlooked_links,
            "missing": plan.missing}


VAULT_METHODS = ("fernet", "gpg")


def _decrypt(blob: bytes, pw: str, method: str) -> bytes:
    """Only the method the vault was packed with is tried: a Fernet vault (the default) is never handed to gpg, so a
    file without the council header cannot reach gpg's parser unless you asked for gpg."""
    if method == "fernet":
        if not blob.startswith(MAGIC):
            raise VaultError("not a council Fernet vault (no PMCOUNCIL-VAULT header); a vault packed with "
                             "method='gpg' is opened with method='gpg' (CLI: --method gpg)")
        return decrypt_fernet(blob, pw)
    if method == "gpg":
        if blob.startswith(MAGIC):
            raise VaultError("this is a Fernet vault: open it with method='fernet'")
        return decrypt_gpg(blob, pw)
    raise VaultError(f"method must be one of {', '.join(VAULT_METHODS)}")


def _member_parts(m: tarfile.TarInfo, dirs: tuple[str, ...]) -> tuple[str, ...]:
    name = m.name
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts or not parts or parts[0] not in dirs:
        raise VaultError(f"vault member outside {'/'.join(dirs)}: {name!r}")
    if not (m.isreg() or m.isdir()):
        raise VaultError(f"vault member is not a regular file or directory: {name!r}")
    return parts


def _vault_entries(src: Path | str, passphrase: str | None, method: str, dirs: tuple[str, ...]
                   ) -> tuple[list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]], str]:
    """Decrypt a vault and check every member before anything is written: names (inside ~/.codex or ~/.gemini, no
    links or devices, no duplicates), sizes (checked as the archive is read), and the packing refusal rules on each
    member's path AND content, so a vault cannot restore what pack_oauth_vault would have refused. Returns the
    members and the passphrase that opened them."""
    src = Path(src).expanduser()
    _require_drive(src)
    if not src.is_file():
        raise VaultError(f"no vault at {src}")
    pw = vault_passphrase(passphrase)
    return _tar_entries(_decrypt(src.read_bytes(), pw, method), dirs), pw


def _tar_entries(data: bytes, dirs: tuple[str, ...]) -> list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]]:
    """The members of a vault's (decrypted) archive, each checked; raises VaultError on the first that fails."""
    entries: list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]] = []
    seen: set[tuple[str, ...]] = set()
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for m in tar:
                parts = _member_parts(m, dirs)
                if parts in seen:
                    raise VaultError(f"vault member appears twice: {m.name!r}")
                seen.add(parts)
                rel = "/".join(parts)
                payload = None
                if m.isreg():
                    if m.size > VAULT_FILE_MAX:
                        raise VaultError(f"vault member too large: {m.name!r}")
                    total += m.size
                    if total > VAULT_TOTAL_MAX:
                        raise VaultError("vault content too large")
                    fh = tar.extractfile(m)
                    payload = fh.read() if fh is not None else b""
                    if len(payload) != m.size:
                        raise VaultError(f"vault member is truncated: {m.name!r}")
                why = refusal_reason(rel, payload)
                if why:
                    raise VaultError(f"vault member refused ({why}): {m.name!r}")
                entries.append((parts, m, payload))
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise VaultError(f"the vault's archive is damaged: {exc}") from None
    return entries


def inspect_oauth_vault(src: Path | str = DEFAULT_VAULT_PATH, *, passphrase: str | None = None,
                        method: str = "fernet", dirs: tuple[str, ...] = VAULT_DIRS) -> list[dict]:
    """List what a vault would restore (names, types, sizes), after the same checks as unpacking."""
    return [{"name": "/".join(parts), "type": "dir" if m.isdir() else "file", "size": m.size}
            for parts, m, _ in _vault_entries(src, passphrase, method, dirs)[0]]


_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


def _open_dir(name: str, dir_fd: int, *, create: bool) -> int:
    """Open directory ``name`` relative to ``dir_fd`` without following a symlink (O_NOFOLLOW): a planted link at
    any level cannot redirect a restore, a mkdir or a chmod outside the vault directories."""
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=dir_fd)
        except FileExistsError:
            pass
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC, dir_fd=dir_fd)
    except OSError as exc:
        raise VaultError(f"refusing to restore through {name!r}: it is a symlink or not a directory "
                         f"({exc.strerror})") from None


def _restore(home_fd: int, parts: tuple[str, ...], payload: bytes | None, overwrite: bool) -> bool:
    """Create the directories of ``parts`` (0700) and, for a file, write it 0600; every step is relative to an
    already-open directory and refuses symlinks. Returns False when an existing file was kept."""
    opened: list[int] = []
    try:
        fd = home_fd
        for comp in parts if payload is None else parts[:-1]:
            fd = _open_dir(comp, fd, create=True)
            opened.append(fd)
        if payload is None:                                   # a directory member
            os.fchmod(fd, 0o700)
            return True
        name = parts[-1]
        try:
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                raise VaultError(f"refusing to overwrite a symlink: {'/'.join(parts)}")
            if not stat.S_ISREG(st.st_mode):
                raise VaultError(f"refusing to replace a non-file: {'/'.join(parts)}")
            if not overwrite:
                return False
            if st.st_nlink > 1:
                raise VaultError(f"refusing to overwrite a hard-linked file: {'/'.join(parts)}")
        ffd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | _O_CLOEXEC, 0o600, dir_fd=fd)
        with os.fdopen(ffd, "wb") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(payload)
        return True
    finally:
        for f in reversed(opened):
            os.close(f)


def _preflight(home: Path, entries: list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]],
               overwrite: bool) -> None:
    """Refuse, before the first write, a target tree that holds a symlink, a non-directory or (when overwriting) a
    hard-linked file where the vault would restore. The writes themselves refuse symlinks again (O_NOFOLLOW), so
    a link planted between this check and the write is refused too."""
    for parts, _m, payload in entries:
        dir_parts = parts if payload is None else parts[:-1]
        path = home
        for comp in dir_parts:
            path = path / comp
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                break
            if not stat.S_ISDIR(st.st_mode):
                raise VaultError(f"refusing to restore through {path}: it is a symlink or not a directory")
        else:
            if payload is not None:
                try:
                    st = os.lstat(home.joinpath(*parts))
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    raise VaultError(f"refusing to overwrite a symlink: {home.joinpath(*parts)}")
                if not stat.S_ISREG(st.st_mode):
                    raise VaultError(f"refusing to replace a non-file: {home.joinpath(*parts)}")
                if overwrite and st.st_nlink > 1:
                    raise VaultError(f"refusing to overwrite a hard-linked file: {home.joinpath(*parts)}")


def unpack_oauth_vault(src: Path | str = DEFAULT_VAULT_PATH, *, home: Path | str | None = None,
                       passphrase: str | None = None, overwrite: bool = False, method: str = "fernet",
                       dirs: tuple[str, ...] = VAULT_DIRS) -> dict:
    """Decrypt and restore under ``home``: files 0600, directories 0700, nothing outside ~/.codex, ~/.gemini, no
    symlink followed at any level. Every member is checked before the first one is written. ``passphrase_note``
    says to save the vault again when the passphrase that opened it is too short for a new one."""
    entries, pw = _vault_entries(src, passphrase, method, dirs)
    home = Path(home or Path.home()).expanduser()
    _preflight(home, entries, overwrite)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    restored, kept = [], []
    home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC)
    try:
        for top in sorted({parts[0] for parts, _, _ in entries}):
            os.close(_open_dir(top, home_fd, create=True))
        for parts, _m, payload in entries:
            done = _restore(home_fd, parts, payload, overwrite)
            if payload is not None:
                (restored if done else kept).append("/".join(parts))
    finally:
        os.close(home_fd)
    return {"src": str(Path(src).expanduser()), "home": str(home), "restored": restored, "kept_existing": kept,
            "passphrase_note": vault_passphrase_note(pw)}


def vault_cli(args: argparse.Namespace) -> int:
    try:
        if args.vault_cmd == "pack":
            rep = pack_oauth_vault(args.dest or DEFAULT_VAULT_PATH, method=args.method, skip_refused=args.skip_refused,
                                   exclude=DEFAULT_EXCLUDES + tuple(args.exclude or ()))
            print(f"packed {rep['files']} file(s), {rep['bytes']} bytes -> {rep['dest']} ({rep['method']}, "
                  f"{rep['encrypted_bytes']} bytes encrypted)")
            for r in rep["refused_left_out"]:
                print(f"  left out (refused): {r}")
            for r in rep["excluded"]:
                why = "default exclude, not OAuth state" if Path(r).name in DEFAULT_EXCLUDES else "--exclude"
                print(f"  left out ({why}): {r}")
            for name in rep["unmatched_excludes"]:
                print(f"  --exclude {name}: matched nothing under {', '.join(f'~/{d}' for d in VAULT_DIRS)}"
                      + unlooked(rep["unlooked_links"]))
            return 0
        if args.vault_cmd == "unpack":
            rep = unpack_oauth_vault(args.src or DEFAULT_VAULT_PATH, home=args.home, overwrite=args.overwrite,
                                     method=args.method)
            print(f"restored {len(rep['restored'])} file(s) under {rep['home']}"
                  + (f"; kept {len(rep['kept_existing'])} existing (use --overwrite)" if rep["kept_existing"] else ""))
            if rep["passphrase_note"]:
                print(f"  note: {rep['passphrase_note']}")
            return 0
        if args.vault_cmd == "inspect":
            for m in inspect_oauth_vault(args.src or DEFAULT_VAULT_PATH, method=args.method):
                print(f"  {m['type']:<4} {m['size']:>9}  {m['name']}")
            note = vault_passphrase_note(vault_passphrase())
            if note:
                print(f"  note: {note}")
            return 0
    except VaultUsageError as exc:
        print(f"vault: {exc}", file=sys.stderr)
        return 64
    except VaultError as exc:
        print(f"vault: {exc}", file=sys.stderr)
        return 1
    return 64


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m council.colab_bootstrap")
    ap.add_argument("--no-install", action="store_true", help="only report missing requirements")
    ap.add_argument("--install-codex", action="store_true", help=f"npm install -g {CODEX_NPM_PACKAGE}")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    st = bootstrap(install_missing=not args.no_install, install_codex=args.install_codex, quiet=args.json)
    if args.json:
        print(json.dumps(st, indent=1, default=str))
    return 0 if not st["missing_requirements"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
