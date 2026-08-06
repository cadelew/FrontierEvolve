"""Worker pools and the measurement gate.

The controller is evaluator-bound by design, so the numbers that matter are
utilization ones: how much of the evaluator's capacity was busy, and whether
its queue ever ran dry while the sampler was still producing. `PoolStats`
exists to make those reportable rather than asserted by feel.

`WorkerPool` owns no scheduling policy. The controller decides what to run;
the pool only bounds how many run at once and accounts for the time.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
from collections.abc import AsyncIterator, Coroutine
from typing import Any


@dataclasses.dataclass
class PoolStats:
    limit: int
    admitted: int = 0
    completed: int = 0
    failed: int = 0
    busy_slot_seconds: float = 0.0
    wall_seconds: float = 0.0
    samples: int = 0
    queue_nonempty_samples: int = 0
    max_in_flight: int = 0

    @property
    def capacity_slot_seconds(self) -> float:
        return self.limit * self.wall_seconds

    @property
    def idle_fraction(self) -> float:
        """Fraction of this pool's capacity that went unused.

        The milestone's target is < 0.20 for the evaluator. Reported rather
        than merely asserted, because the number is only interpretable next
        to the queue-occupancy figure below: an idle evaluator with an empty
        queue means the sampler is the constraint, which is a different
        problem from an idle evaluator with work waiting.
        """
        capacity = self.capacity_slot_seconds
        if capacity <= 0:
            return 0.0
        return max(0.0, 1.0 - self.busy_slot_seconds / capacity)

    @property
    def queue_nonempty_fraction(self) -> float:
        """How often work was waiting. This is the honest reading of "the
        evaluator is the saturated pool" -- see the controller's docstring."""
        if self.samples == 0:
            return 0.0
        return self.queue_nonempty_samples / self.samples


class WorkerPool:
    """A bounded set of asyncio tasks with utilization accounting."""

    def __init__(self, name: str, limit: int) -> None:
        if limit < 1:
            raise ValueError(f"pool {name!r}: limit must be >= 1")
        self.name = name
        self.limit = limit
        self.stats = PoolStats(limit=limit)
        self._started: dict[asyncio.Task[Any], float] = {}

    @property
    def in_flight(self) -> int:
        return len(self._started)

    @property
    def free_slots(self) -> int:
        return self.limit - self.in_flight

    def spawn(self, coro: Coroutine[Any, Any, Any], *, meta: Any = None) -> asyncio.Task[Any]:
        if self.free_slots <= 0:
            raise RuntimeError(f"pool {self.name!r} is full; the caller must check free_slots")
        task = asyncio.ensure_future(coro)
        task.frontier_meta = meta  # type: ignore[attr-defined]
        task.frontier_pool = self  # type: ignore[attr-defined]
        self._started[task] = time.monotonic()
        self.stats.admitted += 1
        self.stats.max_in_flight = max(self.stats.max_in_flight, self.in_flight)
        return task

    def owns(self, task: asyncio.Task[Any]) -> bool:
        return task in self._started

    def reap(self, task: asyncio.Task[Any], *, failed: bool = False) -> None:
        started = self._started.pop(task, None)
        if started is not None:
            self.stats.busy_slot_seconds += time.monotonic() - started
        if failed:
            self.stats.failed += 1
        else:
            self.stats.completed += 1

    def sample(self, *, queue_depth: int, elapsed: float) -> None:
        self.stats.wall_seconds = elapsed
        self.stats.samples += 1
        if queue_depth > 0:
            self.stats.queue_nonempty_samples += 1


class MeasurementGate:
    """Shared/exclusive gate over the evaluator.

    Throughput evaluations are shared readers; a measurement evaluation is an
    exclusive writer, because a wall-clock number taken while three siblings
    compete for the same cores is not a number to be trusted.

    Three details keep this from deadlocking, and they are easy to get wrong:

    1. Acquire *inside* the worker, immediately before the subprocess spawn.
       A worker holding the shared side never asks for the exclusive side and
       vice versa, so no lock cycle can exist.
    2. The pool's admission limit must exceed `shared_limit` -- see the
       controller, which sizes it at P+2. Otherwise a worker parked waiting
       for the exclusive gate consumes the last admission slot and throughput
       refill wedges behind it.
    3. Writer preference. Without it a steady stream of throughput work starves
       the measurement stage indefinitely, since there is always another reader
       arriving before the readers drain to zero.
    """

    def __init__(self, shared_limit: int) -> None:
        if shared_limit < 1:
            raise ValueError("shared_limit must be >= 1")
        self.shared_limit = shared_limit
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0
        self._cond = asyncio.Condition()

    @property
    def active_readers(self) -> int:
        return self._readers

    @property
    def writer_active(self) -> bool:
        return self._writer

    @contextlib.asynccontextmanager
    async def shared(self) -> AsyncIterator[None]:
        async with self._cond:
            await self._cond.wait_for(
                lambda: not self._writer and self._writers_waiting == 0 and self._readers < self.shared_limit
            )
            self._readers += 1
        try:
            yield
        finally:
            async with self._cond:
                self._readers -= 1
                self._cond.notify_all()

    @contextlib.asynccontextmanager
    async def exclusive(self) -> AsyncIterator[None]:
        async with self._cond:
            self._writers_waiting += 1
            try:
                await self._cond.wait_for(lambda: not self._writer and self._readers == 0)
            finally:
                self._writers_waiting -= 1
            self._writer = True
        try:
            yield
        finally:
            async with self._cond:
                self._writer = False
                self._cond.notify_all()
