"""Child processes that cannot outlive the council.

``subprocess.run(..., timeout=...)`` kills only the direct child. A test suite that starts a helper, or an npm
launcher (``codex``) that starts the native binary, leaves grandchildren running: they keep calling the provider
after the council gave up (and released its provider lock), or keep reading files after Stage 0 stopped watching.
:func:`run_group` starts the child in a new session and kills the whole process group on timeout and after the
child exits. A grandchild that starts its own session escapes the group; nothing short of a container stops that.
"""

from __future__ import annotations

import collections
import os
import signal
import subprocess
import threading
from typing import Any, Sequence


def kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL every process in ``proc``'s process group (its pid, as started with ``start_new_session``)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_group(cmd: Sequence[str], *, input: str | bytes | None = None, timeout: float | None = None,
              text: bool = True, max_output: int | None = None, **kwargs: Any) -> subprocess.CompletedProcess:
    """Like ``subprocess.run(cmd, input=..., capture_output=True, timeout=...)``, in a new session whose process
    group is killed on timeout (re-raising ``TimeoutExpired``), on any other error and after a normal exit.

    With ``max_output``, each stream keeps only its last ``max_output`` bytes however much the child writes, and
    text is decoded with ``errors="replace"`` (a child cannot crash the caller with bytes that are not UTF-8);
    ``truncated`` on the result counts the bytes dropped."""
    if max_output is not None:
        return _run_capped(list(cmd), input, timeout, text, max_output, kwargs)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text, start_new_session=True,
                            **kwargs)
    try:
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
                kwargs: dict) -> subprocess.CompletedProcess:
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
