"""Child processes that cannot outlive the council.

``subprocess.run(..., timeout=...)`` kills only the direct child. A test suite that starts a helper, or an npm
launcher (``codex``) that starts the native binary, leaves grandchildren running: they keep calling the provider
after the council gave up (and released its provider lock), or keep reading files after Stage 0 stopped watching.
:func:`run_group` starts the child in a new session and kills the whole process group on timeout and after the
child exits. A grandchild that starts its own session escapes the group; nothing short of a container stops that.

:func:`confined` starts a child through :mod:`council.jail`'s launcher, which keeps it out of other processes'
memory: no ``CAP_SYS_PTRACE``, ``no_new_privs`` where asked for and, where the kernel has Landlock, a domain of
its own.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence


@contextlib.contextmanager
def confined(cmd: Sequence[str], *, landlock: str = "scope", no_new_privs: bool = False,
             given: Mapping[str, str] | None = None
             ) -> Iterator[tuple[list[str], Callable[[], dict], tuple[int, ...]]]:
    """Yield ``(command, status, pass_fds)``: ``command`` runs ``cmd`` through ``python -I -S council/jail.py
    --confine``, which drops CAP_SYS_PTRACE, sets no_new_privs if ``no_new_privs`` and enters a Landlock domain
    (:func:`council.jail.confine_child`), probes which of this process's and its ancestors' memory, environment
    blocks and command lines it can open, then execs ``cmd`` with the same environment and process. Start
    ``command`` with ``pass_fds=pass_fds``: the launcher writes its report to that pipe and closes it before
    ``cmd`` starts, so ``cmd`` cannot rewrite it. Call ``status()`` once the child has ended: the report, held to
    what this process can grant (:func:`council.jail.floor_status`), with this process's own record, taken as the
    child started, of the keys it held then (``keys``, names only) less those ``given`` (the environment the
    child is started with) hands the child anyway (``given``, :func:`council.envguard.split_given`), of the chain
    of processes above it (``chain``) and of those that held the keys (``holders``,
    :func:`council.envguard.key_holders`). A holder that exits while the child runs still counts, and nothing the
    child does to files or variables changes which keys count. Off Linux, or with no launcher file, ``command`` is
    ``cmd`` itself and ``status()`` says so, with ``keys`` and ``given`` all the same."""
    from . import envguard, jail

    launcher = Path(jail.__file__)
    if not sys.platform.startswith("linux") or not sys.executable or not launcher.is_file():
        kept, handed = envguard.split_given(given)
        yield list(cmd), lambda: {"errors": ["children are not confined on this platform"], "keys": sorted(kept),
                                  "given": handed}, ()
        return
    expected = jail.expected_child(landlock=landlock, no_new_privs=no_new_privs)
    chain = envguard.ancestors()
    keys, gets = envguard.split_given(given)
    holders = envguard.key_holders(chain=chain, secrets=keys)
    probe = [os.getpid(), *(pid for pid, _ in chain)]
    r, w = os.pipe()
    open_ends = {"w": w, "r": r}
    seen: list[dict] = []

    def close(end: str) -> None:
        fd = open_ends.pop(end, None)
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)

    def status() -> dict:
        if seen:
            return seen[0]
        close("w")                         # the launcher closed its copy before exec: what is left ends in EOF
        data = b""
        if "r" in open_ends:
            os.set_blocking(open_ends["r"], False)
            try:
                while len(data) < 1 << 20:
                    chunk = os.read(open_ends["r"], 65536)
                    if not chunk:
                        break
                    data += chunk
            except OSError:                # BlockingIOError: a process outside the group still holds the pipe
                pass
        line, _, rest = data.partition(b"\n")
        try:
            st = json.loads(line) if line.strip() else None
        except ValueError:
            st = None
        if not isinstance(st, dict):
            st = {"errors": ["the launcher reported nothing (it did not run)"]}
        st = jail.floor_status(st, expected)
        st["chain"] = [[pid, name] for pid, name in chain]      # this process's records, never the launcher's
        st["keys"] = sorted(keys)
        st["given"] = gets
        st["holders"] = holders
        if rest.strip():                   # only a process that reached this one's file descriptors could
            st["errors"].append("something besides the launcher wrote to its status pipe")
            st["tampered"] = True
        seen.append(st)
        return st

    cfg = json.dumps({"landlock": landlock, "no_new_privs": bool(no_new_privs), "status_fd": w, "probe": probe})
    try:
        yield [sys.executable, "-I", "-S", str(launcher), "--confine", cfg, "--", *cmd], status, (w,)
    finally:
        close("w")
        close("r")


def kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL every process in ``proc``'s process group (its pid, as started with ``start_new_session``)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_group(cmd: Sequence[str], *, input: str | bytes | None = None, timeout: float | None = None,
              text: bool = True, max_output: int | None = None,
              on_start: Callable[[subprocess.Popen], None] | None = None,
              **kwargs: Any) -> subprocess.CompletedProcess:
    """Like ``subprocess.run(cmd, input=..., capture_output=True, timeout=...)``, in a new session whose process
    group is killed on timeout (re-raising ``TimeoutExpired``), on any other error and after a normal exit.

    With ``max_output``, each stream keeps only its last ``max_output`` bytes however much the child writes, and
    text is decoded with ``errors="replace"`` (a child cannot crash the caller with bytes that are not UTF-8);
    ``truncated`` on the result counts the bytes dropped. ``on_start`` gets the child as soon as it exists, so a
    caller can tell a failure to start it (no fork, no such file) from one after."""
    if max_output is not None:
        return _run_capped(list(cmd), input, timeout, text, max_output, kwargs, on_start)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text, start_new_session=True,
                            **kwargs)
    try:
        if on_start is not None:
            on_start(proc)
        out, err = proc.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(proc)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # a helper that left the group still holds the pipes
            pass
        raise
    except BaseException:
        kill_group(proc)
        proc.wait()
        raise
    kill_group(proc)  # leftovers the child started and did not wait for
    return subprocess.CompletedProcess(list(cmd), proc.returncode, out, err)


class _Tail:
    """The last ``cap`` bytes of a stream."""

    def __init__(self, cap: int):
        self.cap, self.parts, self.size, self.dropped = cap, collections.deque(), 0, 0

    def add(self, chunk: bytes) -> None:
        self.parts.append(chunk)
        self.size += len(chunk)
        while len(self.parts) > 1 and self.size - len(self.parts[0]) >= self.cap:
            old = self.parts.popleft()
            self.size -= len(old)
            self.dropped += len(old)

    def value(self) -> bytes:
        data = b"".join(self.parts)
        if len(data) > self.cap:
            self.dropped += len(data) - self.cap
            data = data[-self.cap:]
            self.parts, self.size = collections.deque([data]), len(data)
        return data


def _drain(pipe: Any, tail: _Tail) -> None:
    try:
        while True:
            chunk = pipe.read1(65536)
            if not chunk:
                break
            tail.add(chunk)
    except (OSError, ValueError):
        pass


def _feed(pipe: Any, data: bytes) -> None:
    try:
        pipe.write(data)
    except (OSError, ValueError):  # the child exited or closed stdin early
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def _run_capped(cmd: list[str], input: str | bytes | None, timeout: float | None, text: bool, cap: int,
                kwargs: dict, on_start: Callable[[subprocess.Popen], None] | None) -> subprocess.CompletedProcess:
    encoding = kwargs.pop("encoding", None) or "utf-8"
    errors = kwargs.pop("errors", None) or "replace"
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, **kwargs)
    tails = (_Tail(cap), _Tail(cap))
    threads = [threading.Thread(target=_drain, args=(pipe, tail), daemon=True, name="council-pipe")
               for pipe, tail in zip((proc.stdout, proc.stderr), tails, strict=True)]
    if input is not None:
        data = input.encode(encoding) if isinstance(input, str) else input
        threads.append(threading.Thread(target=_feed, args=(proc.stdin, data), daemon=True, name="council-pipe"))
    for t in threads:
        t.start()

    def collected() -> tuple[Any, Any, int]:
        for t in threads:
            t.join(5)  # a reader stays blocked only if something outside the group still holds the pipe
        raw = [tail.value() for tail in tails]
        out = [r.decode(encoding, errors) for r in raw] if text else raw
        return out[0], out[1], sum(tail.dropped for tail in tails)

    try:
        if on_start is not None:
            on_start(proc)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(proc)
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
        out, err, _ = collected()
        raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err) from None
    except BaseException:
        kill_group(proc)
        proc.wait()
        raise
    kill_group(proc)
    out, err, dropped = collected()
    done = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    done.truncated = dropped
    return done
