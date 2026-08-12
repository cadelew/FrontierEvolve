"""Memory containment via RSS polling.

Exists because RLIMIT_AS/RLIMIT_DATA are not enforceable on Darwin (see
frontier/sandbox/rlimits.py) — there is no kernel-level memory cap on the
target platform, only this userspace poll-and-kill. It is necessarily a
race (the process can transiently exceed the limit between polls) and is
not a substitute for a real memory cgroup on platforms that have one; this
module exists specifically to give macOS development a working equivalent.

Only the single watched pid's RSS is read, not a process-tree sum — the
Seatbelt profile denies process-fork, so under normal operation there are
no children to sum. If a candidate found a way to spawn one anyway, that's
a sandbox escape more serious than an uncounted child's memory, and the
adversarial test suite (frontier's test suite, not this module) is what's
responsible for catching that.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import signal

import psutil


@dataclasses.dataclass(frozen=True, slots=True)
class MemoryLimitExceeded(Exception):
    pid: int
    rss_bytes: int
    limit_bytes: int

    def __str__(self) -> str:
        return f"pid {self.pid} exceeded memory limit: {self.rss_bytes} > {self.limit_bytes} bytes"


def kill_process_group(pid: int) -> None:
    """Kill the whole process group `pid` belongs to, not just `pid` — a
    process launched with start_new_session=True is its own group leader,
    so this reaches anything it managed to spawn despite the fork denial
    (e.g. via a not-yet-understood profile gap) rather than leaving an
    orphan running past its budget."""
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # already gone — fine, that's the goal state


async def watch_memory(pid: int, limit_bytes: int, *, poll_interval_s: float = 0.05) -> None:
    """Poll `pid`'s RSS until it exits or exceeds `limit_bytes`.

    Returns normally if the process exits on its own (whether or not that
    exit was due to memory pressure the OS enforced by other means, e.g.
    Darwin's own jetsam killer beating this watchdog to it). Raises
    MemoryLimitExceeded — after killing the process group — if this
    watchdog is the one that catches the overrun.

    Intended to run as one arm of `asyncio.wait(..., return_when=
    FIRST_COMPLETED)` alongside the coroutine awaiting normal process exit;
    the caller (frontier.eval.local) is responsible for canceling this task
    once the process has exited through either path.
    """
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return  # exited before we ever got to look

    while True:
        try:
            processes = [proc, *proc.children(recursive=True)]
            rss = sum(item.memory_info().rss for item in processes if item.is_running())
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return

        if rss > limit_bytes:
            kill_process_group(pid)
            raise MemoryLimitExceeded(pid=pid, rss_bytes=rss, limit_bytes=limit_bytes)

        await asyncio.sleep(poll_interval_s)
