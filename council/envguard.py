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
  ``/proc/<pid>/environ`` does not show. It zeroes, in place, the values of credential-named variables left in
  the process's own environment block (a terminal ``export``), after moving the live copies to the heap. Then
  it marks the process non-dumpable (``PR_SET_DUMPABLE`` 0): a process of the same user without
  ``CAP_SYS_PTRACE`` can then read neither its memory nor its ``/proc`` entries.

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
import json
import os
import re
import stat
import struct
import sys
from typing import Mapping

__all__ = ["CREDENTIAL_NAMES", "CREDENTIAL_NAME", "FD_VAR", "STATUS", "describe", "exposed_names",
           "guard_process", "handover", "is_credential_name", "keys_within_reach", "scrub_environ_block"]

# The council's own credentials (the judge's key, the reviewers' keys, Colab's google.colab.ai token, the vault
# passphrase); any other variable named like a credential is treated the same way.
CREDENTIAL_NAMES: tuple[str, ...] = (
    "ANTHROPIC_API_KEY", "CODEX_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS", "COUNCIL_VAULT_PASSPHRASE", "MODEL_PROXY_API_KEY",
)
CREDENTIAL_NAME = re.compile(r"API_?KEY|ACCESS_?KEY|TOKEN|SECRET|PASSW(?:OR)?D|PASSPHRASE|PRIVATE_?KEY|CREDENTIAL|"
                             r"AUTH", re.I)
FD_VAR = "COUNCIL_CREDENTIALS_FD"
_MAGIC = b"PMCOUNCIL-KEYS\x01"
_MAX_PAYLOAD = 60 * 1024            # fits a Linux pipe's default 64 KiB buffer, so the writer never blocks
_MAX_BLOCK = 8 * 1024 * 1024

STATUS: dict | None = None          # what guard_process did in this process (names only, never values)


def is_credential_name(name: str) -> bool:
    return name != FD_VAR and (name in CREDENTIAL_NAMES or bool(CREDENTIAL_NAME.search(name)))


# --------------------------------------------------------------------------- hand-over through a pipe


def handover(env: Mapping[str, str]) -> tuple[dict[str, str], int | None]:
    """Split ``env`` for a council process about to be started: returns ``(env without its credentials, fd)``.

    The credentials are written to a pipe whose read end ``fd`` the caller passes to the child
    (``subprocess.Popen(..., env=env, pass_fds=(fd,))``) and then closes. :func:`guard_process` in the child
    reads them back into ``os.environ``. When there is nothing to hand over, or the payload would not fit the
    pipe, ``env`` comes back whole and ``fd`` is None; the child's :func:`guard_process` then scrubs its
    environment block instead."""
    creds = {k: v for k, v in env.items() if is_credential_name(k)}
    if not creds or os.name != "posix":
        return dict(env), None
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
    clean = {k: v for k, v in env.items() if k not in creds}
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
    """Read the pipe :func:`handover` wrote into ``os.environ``. Returns (names restored, error)."""
    try:
        fd = int(fd_text)
    except ValueError:
        return [], f"{FD_VAR} is not a file descriptor number"
    if fd < 3:
        return [], f"{FD_VAR}={fd} names a standard stream; ignored"
    try:
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return [], f"{FD_VAR} does not name a pipe; ignored"
    except OSError as exc:
        return [], f"{FD_VAR}: {exc.strerror}"
    try:
        head = _read_exact(fd, len(_MAGIC) + 4)
        if len(head) != len(_MAGIC) + 4 or not head.startswith(_MAGIC):
            return [], f"{FD_VAR}: not a council hand-over"
        (size,) = struct.unpack(">I", head[len(_MAGIC):])
        if size > _MAX_PAYLOAD:
            return [], f"{FD_VAR}: hand-over too large"
        body = _read_exact(fd, size)
    except OSError as exc:
        return [], f"{FD_VAR}: {exc.strerror}"
    finally:
        os.close(fd)
    try:
        values = json.loads(body.decode("utf-8")) if len(body) == size else None
    except ValueError:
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
    """Zero, in this process's environment block, the values of credential-named variables; return their names.

    Each live copy moves to the heap first (``os.putenv``, which gives libc's ``environ`` a fresh string), so
    ``os.environ``, ``getenv`` and children started with the inherited environment keep the value; only the
    bytes ``/proc/<pid>/environ`` shows are cleared. An entry libc still points into is left alone. Linux only;
    raises OSError or ValueError when the block cannot be found or read."""
    start, live = _environ_block()
    targets: list[tuple[str, int, int, int]] = []     # name, entry offset, value offset, value length
    off = 0
    for raw in live.split(b"\0"):
        name, eq, value = raw.partition(b"=")
        if eq and value and is_credential_name(os.fsdecode(name)):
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
    """Credential-named variables that still have a value in this process's environment block, the one any
    process allowed to read ``/proc/<pid>/environ`` sees. Names only; [] where there is no ``/proc``."""
    try:
        with open("/proc/self/environ", "rb") as fh:
            data = fh.read()
    except OSError:
        return []
    out = set()
    for raw in data.split(b"\0"):
        name, eq, value = raw.partition(b"=")
        if eq and value and is_credential_name(os.fsdecode(name)):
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
        st["restored"], err = _restore(fd_text)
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


def keys_within_reach(child: dict | None) -> list[str]:
    """How a process this one started could read this process's credentials (Linux), given the status its
    launcher reported (:func:`council.jail.confine_child`): from the environment block, or from memory, which a
    child holding CAP_SYS_PTRACE, or one of the same user while this process is dumpable, may read unless a
    Landlock domain keeps it out. [] when no way is known, and off Linux, where there is no ``/proc``."""
    if not sys.platform.startswith("linux"):
        return []
    st = guard_process()
    out = [f"environment block (/proc/<pid>/environ): {n}" for n in st["exposed"]]
    held = sum(1 for n, v in os.environ.items() if v and is_credential_name(n))
    child = child or {}
    if held and not child.get("landlock"):
        if child.get("ptrace") not in ("dropped", "not held"):
            out.append(f"memory (/proc/<pid>/mem): the child may hold CAP_SYS_PTRACE and is in no Landlock domain "
                       f"({held} credential(s) in memory)")
        elif st.get("dumpable") is not False:
            out.append(f"memory (/proc/<pid>/mem): this process is dumpable and the child is in no Landlock domain "
                       f"({held} credential(s) in memory)")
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
