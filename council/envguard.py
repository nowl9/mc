"""Keep the council's credentials out of reach of the processes it starts.

The council starts programs it does not control: the project's own test suite (Stage 0's ``baseline_pytest``)
and the reviewer CLIs. Their environments are allow-listed (:func:`council.stage0_gates.baseline_env`,
:func:`council.providers.child_env`), but on Linux a child can read ``/proc/<parent pid>/environ``: the
environment its parent was *started* with, whatever the parent removed later. On the kernels we measured,
root can read it even without ``CAP_SYS_PTRACE``. So the keys must not be in that block at all:

* :func:`handover` is for a caller that starts the council (the notebook's ``council(...)`` helper): the keys
  travel in a pipe named by ``COUNCIL_CREDENTIALS_FD`` and never enter the council's environment block.
* :func:`guard_process` runs first in ``python -m council`` and ``pm-council``, and again before Stage 0 or a
  reviewer CLI starts a child. It reads the pipe into ``os.environ``, which lives in heap memory that
  ``/proc/<pid>/environ`` does not show. It zeroes, in place, the values of credential-named variables, and of
  variables of any name that hold a key's value, left in the process's own environment block (a terminal
  ``export``), after moving the live copies to the heap. Then it marks the process non-dumpable
  (``PR_SET_DUMPABLE`` 0): a process of the same user without ``CAP_SYS_PTRACE`` can then not open its memory.
  A root child that keeps ``CAP_SYS_ADMIN`` or ``CAP_PERFMON`` still opens its ``environ`` and ``maps``, which
  is why the block itself must hold no key.

The children start through :mod:`council.jail`'s launcher (:func:`council.proc.confined`), without
``CAP_SYS_PTRACE`` and in a Landlock domain of their own where the kernel has one. On Colab, where everything
runs as root, that is what keeps them out of the council's memory and the notebook kernel's.

What this does not cover: a root child keeps its other capabilities, and ``CAP_SYS_ADMIN``, ``CAP_BPF`` or
``CAP_SYS_MODULE`` reach any memory through the kernel. A suite you do not trust needs a VM of its own. The
notebook kernel's own environment is the one Colab started it with. The OAuth state on disk (``~/.codex``,
``~/.gemini``) is readable by every process of the user. This module uses only the standard library.
"""

from __future__ import annotations

import ctypes
import ipaddress
import json
import os
import re
import stat
import struct
import sys
from typing import AbstractSet, Mapping
from urllib.parse import urlsplit

__all__ = ["CREDENTIAL_NAMES", "CREDENTIAL_NAME", "FD_VAR", "SECRET_MIN_LEN", "STATUS", "ancestors", "describe",
           "exposed_names", "guard_process", "handover", "held_secrets", "is_credential_name", "is_secret",
           "key_holders", "key_values", "keys_within_reach", "scrub_environ_block", "split_given",
           "without_credentials"]

# The council's own credentials (the judge's key, the reviewers' keys, Colab's google.colab.ai token, the vault
# passphrase), keys at any length. Any other variable named like a credential is kept from children all the
# same, and is a key from SECRET_MIN_LEN characters on: OPENAI_API_KEY among them, which the council never uses
# (codex exec reads CODEX_API_KEY), so a short placeholder in it (OPENAI_API_KEY=EMPTY) is no key.
CREDENTIAL_NAMES: tuple[str, ...] = (
    "ANTHROPIC_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS",
    "COUNCIL_VAULT_PASSPHRASE", "MODEL_PROXY_API_KEY",
)
CREDENTIAL_NAME = re.compile(r"API_?KEY|ACCESS_?KEY|TOKEN|SECRET|PASSW(?:OR)?D|PASSPHRASE|PRIVATE_?KEY|CREDENTIAL|"
                             r"AUTH", re.I)
# Names that say they hold a key: never a setting or a file's path, however the value looks.
_KEY_WORD = re.compile(r"API_?KEY|ACCESS_?KEY|TOKEN|SECRET|PASSW(?:OR)?D|PASSPHRASE|PRIVATE_?KEY|AUTHORI[SZ]ATION",
                       re.I)
# Named like credentials (AUTH), but settings: author and committer names, an agent's socket, an X authority file.
_SETTING_NAME = re.compile(r"(?:^|_)(?:AUTHOR|COMMITTER)(?:_|$)|(?:^|_)AUTH_SOCK$|^XAUTHORITY$", re.I)
# Names that say they hold a file's or directory's path (``*_TOKEN_FILE``, systemd's ``CREDENTIALS_DIRECTORY``,
# Google's ``GOOGLE_APPLICATION_CREDENTIALS``).
_PATH_NAME = re.compile(r"(?:_FILE|_PATH|_DIR|_DIRECTORY)$|^GOOGLE_APPLICATION_CREDENTIALS$", re.I)
_PATH_SHAPE = re.compile(r"(?:~|\.{1,2})?/|~$|[A-Za-z]:[\\/]")
_RELATIVE_FILE = re.compile(r"[\w. -]+(?:[/\\][\w. -]+)*\.[A-Za-z0-9]{1,8}")
_HOST = re.compile(r"(?=.{4,253}$)(?:(?!-)[A-Za-z0-9-]{1,63}(?<!-)\.)+[A-Za-z]{2,63}\.?")
SECRET_MIN_LEN = 16                 # shorter values of other credential-named variables are flags and settings
FD_VAR = "COUNCIL_CREDENTIALS_FD"
_MAGIC = b"PMCOUNCIL-KEYS\x01"
_MAX_PAYLOAD = 60 * 1024            # fits a Linux pipe's default 64 KiB buffer, so the writer never blocks
_MAX_BLOCK = 8 * 1024 * 1024

STATUS: dict | None = None          # what guard_process did in this process (names only, never values)


def is_credential_name(name: str) -> bool:
    return name != FD_VAR and (name in CREDENTIAL_NAMES or bool(CREDENTIAL_NAME.search(name)))


def _existing_path(value: str) -> bool:
    path = os.path.expanduser(value) if value.startswith("~") else value
    return os.path.isabs(path) and os.path.lexists(path)


def _names_a_place(value: str) -> bool:
    """A host name (``tenant.eu.auth0.com``) or a web address with no user, query, fragment or path
    (``http://localhost:3000``): where a service is, not how to get in."""
    if _HOST.fullmatch(value):
        return True
    try:
        url = urlsplit(value)
        host, _ = url.hostname, url.port                 # .port raises ValueError for a malformed one
    except ValueError:
        return False
    if not (url.scheme in ("http", "https") and host and url.username is None and url.password is None
            and not url.query and not url.fragment and url.path in ("", "/")):
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return host == "localhost" or bool(_HOST.fullmatch(host))


def is_secret(name: str, value: str) -> bool:
    """Whether ``name=value`` is a key worth keeping from a child: one of :data:`CREDENTIAL_NAMES` with a value, or
    another credential-named variable with a value of at least :data:`SECRET_MIN_LEN` characters.

    Not keys: a shorter value under any name but :data:`CREDENTIAL_NAMES` (short flags and settings,
    ``USE_AUTH_EPHEM=1``, ``COUNCIL_CODEX_AUTH=chatgpt``, and short passwords too: a 10-character ``PGPASSWORD`` is
    not counted); a value shaped like a path in a variable named for one (``*_TOKEN_FILE``, ``*_PATH``, ``*_DIR``,
    ``GOOGLE_APPLICATION_CREDENTIALS``), whether or not the file exists; and, in a variable whose name says only
    AUTH or CREDENTIAL, author names, sockets and X authority files (``GIT_AUTHOR_NAME``, ``SSH_AUTH_SOCK``,
    ``XAUTHORITY``), a host name or a bare web address (``NEXTAUTH_URL=http://localhost:3000``) and an existing
    file's path. A name that says it holds a key (TOKEN, SECRET, PASSWORD, PASSPHRASE, API_KEY, ACCESS_KEY,
    PRIVATE_KEY, AUTHORIZATION) gets only the first two of those exemptions. Children are kept from every
    credential-named variable all the same (:func:`without_credentials`); this decides only what counts as a key
    within a child's reach."""
    if not value or not is_credential_name(name):
        return False
    if _PATH_NAME.search(name):
        if _PATH_SHAPE.match(value) or _RELATIVE_FILE.fullmatch(value):
            return False
    elif not _KEY_WORD.search(name):
        if _SETTING_NAME.search(name) or _names_a_place(value) or _existing_path(value):
            return False
    return name in CREDENTIAL_NAMES or len(value) >= SECRET_MIN_LEN


def held_secrets(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The keys in ``env`` (default ``os.environ``, which holds this process's keys in heap memory): the variables
    :func:`is_secret` accepts. For this process's own use only; never write the values anywhere."""
    src = os.environ if env is None else env
    return {n: v for n, v in src.items() if is_secret(n, v)}


def key_values(secrets: Mapping[str, str]) -> set[str]:
    """The values of ``secrets`` long enough (:data:`SECRET_MIN_LEN`) to count wherever they appear: a variable
    of any name that holds one holds that key (``export ANTHROPIC_KEY=...`` beside ``ANTHROPIC_API_KEY``)."""
    return {v for v in secrets.values() if len(v) >= SECRET_MIN_LEN}


# git's configuration in the environment: GIT_CONFIG_COUNT entries, each a GIT_CONFIG_KEY_<n> and its
# GIT_CONFIG_VALUE_<n>. git refuses to start ("missing config value") when an entry the count names is gone.
_GIT_CONFIG_ENTRY = re.compile(r"GIT_CONFIG_(?:COUNT|KEY_\d+|VALUE_\d+)\Z")


def is_key_copy(name: str, value: str, copies: AbstractSet[str]) -> bool:
    """Whether ``name=value`` holds one of ``copies`` (:func:`key_values`) under a name that is not one of git's
    configuration entries (``GIT_CONFIG_COUNT``, ``GIT_CONFIG_KEY_<n>``, ``GIT_CONFIG_VALUE_<n>``). Those are git's
    to read, and they stay whole where git runs: git refuses to start when an entry ``GIT_CONFIG_COUNT`` names is
    gone. Another name that starts ``GIT_CONFIG_`` is no configuration of git's."""
    return value in copies and not _GIT_CONFIG_ENTRY.match(name)


def _whole_git_config(kept: dict[str, str], src: Mapping[str, str]) -> dict[str, str]:
    """``kept``, what a filter left of ``src``, without git's configuration entries (``GIT_CONFIG_COUNT``,
    ``GIT_CONFIG_KEY_<n>``, ``GIT_CONFIG_VALUE_<n>``) if it left out any of them: git starts without that
    configuration, never with part of it."""
    if any(_GIT_CONFIG_ENTRY.match(k) and k not in kept for k in src):
        return {k: v for k, v in kept.items() if not _GIT_CONFIG_ENTRY.match(k)}
    return kept


def split_given(given: Mapping[str, str] | None, secrets: Mapping[str, str] | None = None
                ) -> tuple[dict[str, str], list[str]]:
    """The keys this process holds (``secrets``, default :func:`held_secrets`) that a child started with the
    environment ``given`` does not get, and the names of those it gets: the same name with the same value, a value
    of at least :data:`SECRET_MIN_LEN` characters under any name, or, at any length, the value of another of these
    keys that the child gets under that key's own name (one gateway key in both reviewer CLIs' variables). A key the
    child is handed on purpose (the suite's ``COUNCIL_PYTEST_ENV``, a reviewer CLI's own key) is no secret from it,
    wherever else it could read it."""
    secrets = held_secrets() if secrets is None else secrets
    given = given or {}
    long_given = key_values(given)
    handed = {v for n, v in secrets.items() if v and given.get(n) == v}      # keys it gets under their own names
    kept: dict[str, str] = {}
    got: list[str] = []
    for n, v in secrets.items():
        if given.get(n) == v or v in long_given or v in handed:
            got.append(n)
        else:
            kept[n] = v
    return kept, sorted(got)


def without_credentials(env: Mapping[str, str] | None = None, **extra: str) -> dict[str, str]:
    """``env`` (default ``os.environ``) without credential-named variables, variables of any name that hold one of
    its keys' values (:func:`key_values`) or a hand-over's fd, plus ``extra``: the environment for a child that
    needs no key (gpg, git, an installer, a launcher probe). A key's copy in git's configuration
    (``GIT_CONFIG_VALUE_<n>``) takes the rest of that configuration with it, so git still starts."""
    src = os.environ if env is None else env
    values = key_values(held_secrets(src))
    out = _whole_git_config({k: v for k, v in src.items()
                             if k != FD_VAR and not is_credential_name(k) and v not in values}, src)
    out.update(extra)
    return out


# --------------------------------------------------------------------------- hand-over through a pipe


def handover(env: Mapping[str, str]) -> tuple[dict[str, str], int | None]:
    """Split ``env`` for a council process about to be started: returns ``(env without its credentials, fd)``.

    The credentials are written to a pipe whose read end ``fd`` the caller passes to the child
    (``subprocess.Popen(..., env=env, pass_fds=(fd,))``) and then closes; a variable of another name that holds
    one of their values (:func:`key_values`) is left out of ``env``, and with a copy in git's configuration
    (``GIT_CONFIG_VALUE_<n>``) so is the rest of that configuration, so git still starts. :func:`guard_process`
    in the child reads them back into ``os.environ``. When there is nothing to hand over, or the payload would not
    fit the pipe, ``env`` comes back whole and ``fd`` is None; the child's :func:`guard_process` then scrubs its
    environment block instead."""
    creds = {k: v for k, v in env.items() if is_credential_name(k)}
    if not creds or os.name != "posix":
        return dict(env), None
    aliases = key_values(held_secrets(creds))        # ANTHROPIC_KEY beside ANTHROPIC_API_KEY: the council needs one
    body = json.dumps(creds).encode("utf-8")
    data = _MAGIC + struct.pack(">I", len(body)) + body
    if len(data) > _MAX_PAYLOAD:
        return dict(env), None
    r, w = os.pipe()
    try:
        os.set_blocking(w, False)
        view = memoryview(data)
        while view:
            view = view[os.write(w, view):]
    except OSError:                 # BlockingIOError: a pipe smaller than the payload
        os.close(r)
        return dict(env), None
    finally:
        os.close(w)
    clean = _whole_git_config({k: v for k, v in env.items() if k not in creds and v not in aliases}, env)
    clean[FD_VAR] = str(r)
    return clean, r


def _read_exact(fd: int, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = os.read(fd, n - len(out))
        if not chunk:
            break
        out += chunk
    return bytes(out)


def _restore(fd_text: str) -> tuple[list[str], str | None]:
    """Read the pipe :func:`handover` wrote into ``os.environ``. Returns (names restored, error).

    The read never waits: :func:`handover` closes its end before the council starts, so the whole payload is
    already in the pipe. A pipe that still has a writer and no data (a stale variable) is not a hand-over."""
    try:
        fd = int(fd_text)
    except ValueError:
        return [], f"{FD_VAR} is not a file descriptor number"
    if fd < 3:
        return [], f"{FD_VAR}={fd} names a standard stream; ignored"
    if fd > 2**31 - 1:
        return [], f"{FD_VAR} is not a file descriptor number"
    try:
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return [], f"{FD_VAR} does not name a pipe; ignored"
    except OSError as exc:
        return [], f"{FD_VAR}: {exc.strerror}"
    try:
        os.set_blocking(fd, False)
        head = _read_exact(fd, len(_MAGIC) + 4)
        if len(head) != len(_MAGIC) + 4 or not head.startswith(_MAGIC):
            return [], f"{FD_VAR}: not a council hand-over"
        (size,) = struct.unpack(">I", head[len(_MAGIC):])
        if size > _MAX_PAYLOAD:
            return [], f"{FD_VAR}: hand-over too large"
        body = _read_exact(fd, size)
    except BlockingIOError:
        return [], f"{FD_VAR}: the pipe is still open for writing and holds no complete hand-over"
    except OSError as exc:
        return [], f"{FD_VAR}: {exc.strerror}"
    finally:
        os.close(fd)
    try:
        values = json.loads(body.decode("utf-8")) if len(body) == size else None
    except (ValueError, RecursionError):
        values = None
    if not isinstance(values, dict):
        return [], f"{FD_VAR}: the hand-over is truncated or malformed"
    names = []
    for k, v in values.items():
        if (isinstance(k, str) and isinstance(v, str) and k and is_credential_name(k)
                and "=" not in k and "\0" not in k + v):
            os.environ[k] = v
            names.append(k)
    return sorted(names), None


# --------------------------------------------------------------------------- the environment block


def _environ_block() -> tuple[int, bytes]:
    """The address and bytes of this process's environment block, as ``/proc/self/environ`` shows them."""
    with open("/proc/self/stat", "rb") as fh:
        raw = fh.read()
    fields = raw[raw.rindex(b")") + 2:].split()      # fields[0] is field 3 (state); env_start is field 50
    start, end = int(fields[47]), int(fields[48])
    if not 0 < end - start <= _MAX_BLOCK:
        raise ValueError("the environment block's bounds are implausible")
    with open("/proc/self/environ", "rb") as fh:
        seen = fh.read()
    live = ctypes.string_at(start, end - start)
    if live != seen:
        raise ValueError("the environment block in memory differs from /proc/self/environ")
    return start, live


def _environ_pointers() -> list[int] | None:
    """The addresses libc's ``environ`` array points to, or None when it cannot be read."""
    try:
        base = ctypes.c_void_p.in_dll(ctypes.CDLL(None), "environ").value
    except (OSError, ValueError, AttributeError):
        return None
    if not base:
        return []
    arr = ctypes.cast(base, ctypes.POINTER(ctypes.c_void_p))
    out = []
    for i in range(1_000_000):
        p = arr[i]
        if not p:
            return out
        out.append(p)
    return None


def scrub_environ_block() -> list[str]:
    """Zero, in this process's environment block, the values of credential-named variables and of variables of any
    name that hold one of this process's keys (:func:`key_values`); return their names.

    Each live copy moves to the heap first (``os.putenv``, which gives libc's ``environ`` a fresh string), so
    ``os.environ``, ``getenv`` and children started with the inherited environment keep the value; only the
    bytes ``/proc/<pid>/environ`` shows are cleared. An entry libc still points into is left alone. Linux only;
    raises OSError or ValueError when the block cannot be found or read."""
    start, live = _environ_block()
    values = {os.fsencode(v) for v in key_values(held_secrets())}
    targets: list[tuple[str, int, int, int]] = []     # name, entry offset, value offset, value length
    off = 0
    for raw in live.split(b"\0"):
        name, eq, value = raw.partition(b"=")
        if eq and value and (is_credential_name(os.fsdecode(name)) or value in values):
            targets.append((os.fsdecode(name), off, off + len(name) + 1, len(value)))
        off += len(raw) + 1
    if not targets:
        return []
    for name, *_ in targets:
        if name in os.environ:
            os.putenv(name, os.environ[name])        # libc's entry now points to a heap copy
    pointers = _environ_pointers()
    done = []
    for name, eoff, voff, vlen in targets:
        if pointers is not None and any(start + eoff <= p < start + voff + vlen for p in pointers):
            continue                                  # still in use: never clear a string libc hands out
        ctypes.memset(start + voff, 0, vlen)
        done.append(name)
    return sorted(set(done))


def exposed_names() -> list[str]:
    """Keys (:func:`is_secret`), and variables of any name that hold one of this process's keys
    (:func:`key_values`), that still have a value in this process's environment block, the one any process allowed
    to read ``/proc/<pid>/environ`` sees. Names only; [] where there is no ``/proc``."""
    try:
        with open("/proc/self/environ", "rb") as fh:
            data = fh.read()
    except OSError:
        return []
    values = {os.fsencode(v) for v in key_values(held_secrets())}
    out = set()
    for raw in data.split(b"\0"):
        name, eq, value = raw.partition(b"=")
        if eq and value and (value in values or is_secret(os.fsdecode(name), os.fsdecode(value))):
            out.add(os.fsdecode(name))
    return sorted(out)


def _set_nondumpable() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(ctypes.c_int(4), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0),
                  ctypes.c_ulong(0)) != 0:                      # PR_SET_DUMPABLE
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


# --------------------------------------------------------------------------- the guard


def guard_process() -> dict:
    """Run once per process, before any child starts; later calls return the first call's status.

    Reads a :func:`handover` pipe into ``os.environ``, zeroes credential values left in the environment block and
    marks the process non-dumpable (Linux). Never raises: the returned :data:`STATUS` names what holds."""
    global STATUS
    if STATUS is not None:
        return STATUS
    st: dict = {"restored": [], "scrubbed": [], "dumpable": None, "exposed": [], "errors": []}
    fd_text = os.environ.pop(FD_VAR, None)
    if fd_text is not None:
        try:
            st["restored"], err = _restore(fd_text)
        except Exception as exc:                            # noqa: BLE001 - never raises, by contract
            err = f"{FD_VAR}: {type(exc).__name__}"
        if err:
            st["errors"].append(err)
    if sys.platform.startswith("linux"):
        try:
            st["scrubbed"] = scrub_environ_block()
        except (OSError, ValueError, IndexError) as exc:
            st["errors"].append(f"environment block not scrubbed: {exc}")
        try:
            _set_nondumpable()
            st["dumpable"] = False
        except (OSError, AttributeError) as exc:
            st["errors"].append(f"PR_SET_DUMPABLE: {exc}")
        st["exposed"] = exposed_names()
    STATUS = st
    return st


# --------------------------------------------------------------------------- who else holds the keys


def _proc_name(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip() or "?"
    except OSError:
        return "?"


def ancestors(limit: int = 64) -> list[tuple[int, str]]:
    """``(pid, name)`` of the processes above this one, its parent first, as far as ``/proc`` shows them (Linux;
    [] elsewhere). The chain ends at pid 1 or where this process's PID namespace ends."""
    out: list[tuple[int, str]] = []
    pid = os.getpid()
    for _ in range(limit):
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as fh:
                m = re.search(r"^PPid:\s*(\d+)", fh.read(), re.M)
        except OSError:
            break
        ppid = int(m.group(1)) if m else 0
        if ppid <= 0:
            break
        out.append((ppid, _proc_name(ppid)))
        pid = ppid
    return out


def _read_proc(pid: int, what: str) -> bytes:
    try:
        with open(f"/proc/{pid}/{what}", "rb") as fh:
            return fh.read(_MAX_BLOCK)
    except OSError:
        return b""


def _block_names_holding(block: bytes, secrets: Mapping[str, str]) -> list[str]:
    """Names in an environment block (``NAME=value`` entries separated by NULs) that hold one of ``secrets``: the
    same name with the same value, or a variable of any name whose value, at least :data:`SECRET_MIN_LEN` long,
    equals one of them (``ANTHROPIC_KEY`` copied into ``ANTHROPIC_API_KEY``). A shorter value counts only under its
    own name: matching it by value alone would name every ``1`` and ``true``."""
    by_value: dict[bytes, set[str]] = {}
    for n, v in secrets.items():
        by_value.setdefault(os.fsencode(v), set()).add(n)
    names = set()
    for raw in block.split(b"\0"):
        bname, eq, value = raw.partition(b"=")
        if not eq or value not in by_value:
            continue
        name = os.fsdecode(bname)
        if name in by_value[value] or len(value) >= SECRET_MIN_LEN:
            names.add(name)
    return sorted(names)


def _cmdline_names_holding(cmdline: bytes, secrets: Mapping[str, str]) -> list[str]:
    """Names of ``secrets`` whose value a command line (arguments separated by NULs) holds: as a whole argument,
    after an ``=`` (``env NAME=value``, ``--key=value``) or, for a value at least :data:`SECRET_MIN_LEN` long,
    anywhere in one (``bash -c 'NAME=value python ...'``)."""
    args = [a for a in cmdline.split(b"\0") if a]
    names = set()
    for n, v in secrets.items():
        b = os.fsencode(v)
        if any(a == b or a.endswith(b"=" + b) or (len(b) >= SECRET_MIN_LEN and b in a) for a in args):
            names.add(n)
    return sorted(names)


def key_holders(chain: list[tuple[int, str]] | None = None, secrets: Mapping[str, str] | None = None
                ) -> list[dict]:
    """The processes above this one (``chain``, default :func:`ancestors`) that hold the keys this process holds
    (``secrets``, default :func:`held_secrets`), as far as it can tell (Linux), parent first. The parent handed
    them over or started this process with them, so it holds them. An ancestor whose environment block or command
    line holds one holds it, and so does that ancestor's parent, which passed it on. Each entry: ``pid``,
    ``name``, ``why``, ``environ`` (the names its environment block holds them under) and ``cmdline`` (the keys its
    command line holds). Names only, never a value."""
    if not sys.platform.startswith("linux"):
        return []
    secrets = held_secrets() if secrets is None else secrets
    if not secrets:
        return []
    chain = ancestors() if chain is None else chain
    found: dict[int, dict] = {}

    def add(i: int, why: str, environ: list[str] | tuple = (), cmdline: list[str] | tuple = ()) -> None:
        pid, name = chain[i]
        entry = found.setdefault(pid, {"pid": pid, "name": name, "why": why, "environ": [], "cmdline": []})
        entry["environ"] = sorted(set(entry["environ"]) | set(environ))
        entry["cmdline"] = sorted(set(entry["cmdline"]) | set(cmdline))

    if chain:
        add(0, "handed the keys over" if (STATUS or {}).get("restored") else "started the council with the keys")
    for i, (pid, _) in enumerate(chain):
        environ = _block_names_holding(_read_proc(pid, "environ"), secrets)
        cmdline = _cmdline_names_holding(_read_proc(pid, "cmdline"), secrets)
        if environ or cmdline:
            add(i, "holds them in its environment block" if environ else "has them on its command line",
                environ, cmdline)
            if i + 1 < len(chain):
                add(i + 1, "passed them on")
    return [found[pid] for pid, _ in chain if pid in found]


def keys_within_reach(child: dict | None) -> list[str]:
    """How a process this one started could read the keys this process holds (:func:`held_secrets`; Linux), given
    its launcher's status (:func:`council.proc.confined`, floored by :func:`council.jail.expected_child`). Names
    and pids only.

    Which keys count was decided as the child started (the status's ``keys``, :func:`council.proc.confined`):
    what a child does to the files and variables it can reach cannot change it afterwards. Keys the child was
    given on purpose (the status's ``given``, :func:`split_given`) do not count.

    The ways: this process's environment block (a value scrubbing left); this process's memory, which the child
    could open, or which no Landlock domain keeps it from while it may hold or regain CAP_SYS_PTRACE or this
    process is dumpable; the memory, environment block and command line of the processes above that hold the keys
    (:func:`key_holders`, as the status's ``holders`` recorded them when the child started), as far as the launcher
    could open them; the memory of any other process above that the launcher could open, which the keys may have
    passed through; and a key shorter than :data:`SECRET_MIN_LEN` characters, since a copy of it under another
    name cannot be told from a setting, so none is scrubbed from this process's environment block or reported in
    another's (a reviewer CLI is still kept from an ``LC_*`` copy that ``COUNCIL_<PROVIDER>_ENV`` does not list,
    :func:`council.providers.child_env`, and the suite gets one), unless the child was given the same value as
    another key (one gateway key for both reviewer CLIs). [] when none is known, and off Linux."""
    if not sys.platform.startswith("linux"):
        return []
    st = guard_process()
    child = child or {}
    given = {n for n in child.get("given") or () if isinstance(n, str)}
    given_values = {os.environ[n] for n in given if os.environ.get(n)}
    out = [f"environment block (/proc/<pid>/environ): {n}" for n in st["exposed"]
           if n not in given and os.environ.get(n) not in given_values]
    keys = child.get("keys")
    names = [n for n in keys if isinstance(n, str)] if isinstance(keys, list) else sorted(held_secrets())
    if not names:
        return out
    out += [f"{n}: shorter than {SECRET_MIN_LEN} characters, so a copy of it under another name (an LC_* variable "
            "ssh forwards, one a shell exports) cannot be told from a setting: a copy is not scrubbed from this "
            "process's environment block or reported in those of the processes above it"
            for n in names if n not in given and os.environ.get(n) not in given_values
            and 0 < len(os.environ.get(n) or "") < SECRET_MIN_LEN]
    held = len(names)
    domain = bool(child.get("landlock"))
    ptrace = child.get("ptrace")
    reach = {r.get("pid"): r for r in child.get("reach") or () if isinstance(r, dict)}
    mine = f"({held} key(s) in memory)"
    if child.get("tampered"):
        out.append("status pipe: something besides the launcher wrote to it, so a child reached this process's "
                   "file descriptors, which takes the same access as its memory")
    if (reach.get(os.getpid()) or {}).get("mem"):
        out.append(f"memory (/proc/<pid>/mem): the child could open it {mine}")
    elif not domain:
        if ptrace not in ("dropped", "not in the bounding set", "not held"):
            out.append(f"memory (/proc/<pid>/mem): the child may hold CAP_SYS_PTRACE and is in no Landlock domain "
                       f"{mine}")
        elif ptrace == "not held" and not child.get("no_new_privs"):
            out.append("memory (/proc/<pid>/mem): the child is in no Landlock domain and without no_new_privs, so "
                       f"a setuid program can give it CAP_SYS_PTRACE {mine}")
        elif st.get("dumpable") is not False:
            out.append(f"memory (/proc/<pid>/mem): this process is dumpable and the child is in no Landlock domain "
                       f"{mine}")
    holders = child.get("holders")
    if not isinstance(holders, list):
        holders = key_holders(secrets={n: os.environ[n] for n in names if os.environ.get(n)})
    chain = child.get("chain")
    if not isinstance(chain, list):
        chain = ancestors()
    listed = set()
    for h in holders:
        listed.add(h["pid"])
        who = f"{h['name']} (pid {h['pid']}), which {h['why']}"
        got = reach.get(h["pid"])
        if h.get("cmdline") and (got or {}).get("cmdline") is not False:   # any process may read a command line
            out.append(f"command line of {who}: {', '.join(h['cmdline'])}")
        if got is None:
            if not domain:
                out.append(f"memory of {who}: not checked, and the child is in no Landlock domain")
            continue
        if got.get("mem"):
            out.append(f"memory of {who}: the child could open it")
        if got.get("environ") and h.get("environ"):
            out.append(f"environment block of {who}: {', '.join(h['environ'])}")
    for pid, name in (tuple(c) for c in chain if isinstance(c, (list, tuple)) and len(c) == 2):
        if pid not in listed and (reach.get(pid) or {}).get("mem"):
            out.append(f"memory of {name} (pid {pid}), above the council: the child could open it, and the keys "
                       "may have passed through it")
    return out


def describe(st: dict | None) -> str:
    if st is None:
        return "not run in this process (it runs as the council starts: python -m council, pm-council)"
    parts = []
    if st.get("restored"):
        parts.append(f"{len(st['restored'])} credential(s) received through a pipe")
    if st.get("scrubbed"):
        parts.append(f"{len(st['scrubbed'])} credential value(s) cleared from the environment block")
    if st.get("exposed"):
        parts.append(f"credential value(s) still in the environment block: {', '.join(st['exposed'])}")
    elif st.get("dumpable") is not None:
        parts.append("environment block holds no credential value")
    if st.get("dumpable") is False:
        parts.append("not dumpable")
    if st.get("errors"):
        parts.append("; ".join(st["errors"]))
    return ", ".join(parts) or "nothing to guard on this platform"
