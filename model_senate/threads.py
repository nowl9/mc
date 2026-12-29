"""Work side by side, in threads that hold up nobody: neither the end of the program nor Ctrl-C."""

from __future__ import annotations

import queue
import threading
from contextvars import copy_context
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def in_thread(work: Callable[[], None]) -> None:
    """Do this in a daemon thread that is on the same errand as this one."""
    threading.Thread(target=copy_context().run, args=(work,), daemon=True).start()


def side_by_side(jobs: Sequence[Callable[[], T]], workers: int = 64) -> list[T]:
    """Run the jobs at the same time and return their results in order. Unlike those of an executor, the threads are
    daemons, and the first error is raised at once, so nobody ever has to wait for a slow host."""
    waiting, finished = queue.SimpleQueue(), queue.SimpleQueue()
    for job in enumerate(jobs):
        waiting.put(job)

    def work() -> None:
        while True:
            try:
                index, job = waiting.get_nowait()
            except queue.Empty:
                return
            try:
                finished.put((index, job(), None))
            except BaseException as exc:
                finished.put((index, None, exc))
                return

    for _ in range(min(workers, len(jobs))):
        in_thread(work)
    results: dict[int, T] = {}
    for _ in jobs:
        index, result, error = finished.get()
        if error is not None:
            raise error
        results[index] = result
    return [results[index] for index in range(len(jobs))]
