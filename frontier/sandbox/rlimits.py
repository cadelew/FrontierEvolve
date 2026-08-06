"""POSIX resource limits, self-applied by the driver process at startup.

Self-applied (the driver calls `apply_rlimits()` as the first thing it does)
rather than via `subprocess.Popen(preexec_fn=...)`, which runs arbitrary
Python between fork() and exec() — a documented deadlock risk when the
parent is multi-threaded or running an asyncio event loop with other tasks
holding locks at fork time. Self-application avoids that entirely.

Memory is deliberately NOT handled here. RLIMIT_AS and RLIMIT_DATA were
tested empirically on the Darwin target and both raise EINVAL for any
value below RLIM_INFINITY — the kernel does not enforce them on this
platform. Memory containment is instead the job of the watchdog
(frontier.sandbox.watchdog), which polls RSS from outside the sandboxed
process and kills it on overrun.
"""

from __future__ import annotations

import contextlib
import resource


def apply_rlimits(*, cpu_seconds: float) -> None:
    """Best-effort: every limit here is wrapped so an unsupported one on a
    given platform degrades to "not enforced by this layer" rather than
    crashing the driver before it can even run the candidate. Callers must
    not treat this function as a complete containment story on its own —
    it is one layer among several; see frontier/sandbox/__init__.py.
    """
    # Round up so a task that legitimately needs the full wall-clock
    # timeout isn't killed a fraction of a second early by CPU-accounting
    # jitter between "wall clock" and "CPU time" (they're not the same
    # clock, but for CPU-bound candidates they track closely).
    cpu_limit = max(1, int(cpu_seconds) + 1)
    _try_setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))

    # No core dumps: a crashing candidate (e.g. a segfaulting native
    # extension) shouldn't litter the scratch dir with multi-GB core files.
    _try_setrlimit(resource.RLIMIT_CORE, (0, 0))


def _try_setrlimit(which: int, limits: tuple[int, int]) -> None:
    # Failure means the limit is unsupported on this platform, or the value
    # exceeds a hard ceiling already in place. Not fatal — other layers remain.
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(which, limits)
