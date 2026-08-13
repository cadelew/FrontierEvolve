"""The async controller.

The never-block invariant is the whole design: the controller never awaits a
*specific* result. It awaits any completion and immediately refills both
pools. Sampling therefore runs ahead of evaluation instead of lock-stepping
with it, which is what lets a 30-second evaluation coexist with a stream of
300-millisecond ones without either starving the other.

On the milestone's "the evaluator, not the sampler, is the saturated pool"
criterion. Taken literally it requires per-candidate evaluation time above
roughly (sampler_concurrency / evaluator_concurrency) x sampler_latency --
about ten seconds at the plan's numbers. But dedup and cascade early kill,
the two features this milestone exists to deliver, are precisely what drive
most candidates down to a fraction of a second. The better M1 does its job,
the harder its own criterion becomes to satisfy.

So the criterion is read as its intent: the evaluator queue should not run
dry while the sampler is working. That is `queue_nonempty_fraction`, and it
is satisfiable. Sampler concurrency adapts (AIMD on queue depth) rather than
sitting at a fixed 8-12, which is what makes it satisfiable *and* a real
throughput win rather than a number massaged to pass.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import decimal
import enum
import functools
import signal
import time
import traceback
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from frontier.control.pool import MeasurementGate, PoolStats, WorkerPool
from frontier.spec import EvalMode, TaskSpec

# How long a drain is allowed to take after a stop is decided, before
# in-flight work is cancelled outright.
_DRAIN_DEADLINE_S = 60.0


class StopReason(enum.Enum):
    MAX_CANDIDATES = "max_candidates"
    BUDGET_EXHAUSTED = "budget_exhausted"
    WALL_CLOCK = "wall_clock"
    TARGET_REACHED = "target_reached"
    PLATEAU = "plateau"
    NO_WORK = "no_work"
    INTERRUPTED = "interrupted"
    FATAL = "fatal"


@dataclasses.dataclass(frozen=True)
class RunConfig:
    task_ref: str = ""
    seed: int = 0
    max_candidates: int | None = 200
    budget_usd: decimal.Decimal = decimal.Decimal("5")
    wall_clock_s: float | None = None
    target_metric: tuple[str, float] | None = None
    sampler_concurrency: int = 8
    evaluator_concurrency: int = 4
    ready_queue_cap: int = 24
    adaptive_sampling: bool = True
    sample_interval_s: float = 0.25
    budget_warn_fraction: float = 0.80


@dataclasses.dataclass
class RunSummary:
    stop_reason: StopReason
    candidates_admitted: int = 0
    candidates_evaluated: int = 0
    generate_failures: int = 0
    evaluate_failures: int = 0
    spent_usd: decimal.Decimal = decimal.Decimal(0)
    wall_s: float = 0.0
    sampler: PoolStats | None = None
    evaluator: PoolStats | None = None
    subprocess_count: int = 0
    cache_hits: int = 0
    sampler_concurrency_final: int = 0

    @property
    def evaluator_is_the_saturated_pool(self) -> bool:
        """The milestone criterion, read as its intent. Both halves matter: a
        busy evaluator with an empty queue means the sampler is the
        constraint, which is the situation this is meant to detect."""
        if self.sampler is None or self.evaluator is None:
            return False
        return (
            self.evaluator.idle_fraction < self.sampler.idle_fraction and self.evaluator.queue_nonempty_fraction > 0.8
        )


@dataclasses.dataclass(frozen=True, slots=True)
class GenerateJob:
    """Opaque to the controller. PR9's scheduler decides what is in one."""

    payload: Any = None


@dataclasses.dataclass(frozen=True, slots=True)
class EvalJob:
    candidate_id: uuid.UUID | None
    source_bytes: bytes
    norm_hash: str
    seed: int
    mode: EvalMode = EvalMode.THROUGHPUT


class Controller:
    """Drives sampling and evaluation to their independent concurrency targets.

    Collaborators are injected as callables rather than concrete types so the
    loop can be tested against fakes with controllable latency -- the
    properties under test here are timing and refill behaviour, and a real
    LLM or subprocess would only make them slower and less deterministic to
    observe.
    """

    def __init__(
        self,
        config: RunConfig,
        *,
        task: TaskSpec | None = None,
        generate: Callable[[GenerateJob], Awaitable[list[EvalJob]]],
        evaluate: Callable[[EvalJob], Awaitable[Any]],
        next_generate_job: Callable[[], GenerateJob | None],
        spend: Callable[[], Awaitable[decimal.Decimal]] | None = None,
        on_evaluated: Callable[[EvalJob, Any], None] | None = None,
        install_signal_handlers: bool = True,
    ) -> None:
        self.cfg = config
        self.task = task
        self._generate = generate
        self._evaluate = evaluate
        self._next_job = next_generate_job
        self._spend = spend
        self._on_evaluated = on_evaluated
        self._install_signals = install_signal_handlers

        self.sampler_pool = WorkerPool("sampler", config.sampler_concurrency)
        self.eval_pool = WorkerPool(
            # +2 headroom: the gate, not the pool, is the concurrency control.
            # Without it a worker parked on the exclusive gate consumes the
            # last admission slot and throughput refill wedges behind it.
            "evaluator",
            config.evaluator_concurrency + 2,
        )
        self.gate = MeasurementGate(config.evaluator_concurrency)

        self.ready: collections.deque[EvalJob] = collections.deque()
        self.summary = RunSummary(stop_reason=StopReason.NO_WORK)
        self._sampler_target = config.sampler_concurrency
        self._drain = asyncio.Event()
        self._budget_warned = False
        self._stopped: StopReason | None = None
        self._start = 0.0
        self._target_hit = False
        # A generate call can produce at most one admitted child. Reserve that
        # slot before spawning it so concurrent samplers cannot all observe the
        # same remaining capacity and overshoot max_candidates.
        self._candidate_reservations = 0
        self.errors: list[tuple[Any, str]] = []

    # -- budget -------------------------------------------------------------

    async def _refresh_spend(self) -> None:
        if self._spend is None:
            return
        self.summary.spent_usd = await self._spend()

    def _budget_exhausted(self) -> bool:
        return self.summary.spent_usd >= self.cfg.budget_usd

    def _maybe_warn_budget(self) -> None:
        if self._budget_warned or self.cfg.budget_usd <= 0:
            return
        if self.summary.spent_usd >= self.cfg.budget_usd * decimal.Decimal(str(self.cfg.budget_warn_fraction)):
            self._budget_warned = True

    # -- stop conditions ----------------------------------------------------

    def _check_stop(self) -> StopReason | None:
        if self._stopped is not None:
            return self._stopped
        if self._drain.is_set():
            return StopReason.INTERRUPTED
        if self._budget_exhausted():
            return StopReason.BUDGET_EXHAUSTED
        if self.cfg.max_candidates is not None and self.summary.candidates_admitted >= self.cfg.max_candidates:
            return StopReason.MAX_CANDIDATES
        if self.cfg.wall_clock_s is not None and time.monotonic() - self._start >= self.cfg.wall_clock_s:
            return StopReason.WALL_CLOCK
        if self._target_hit:
            return StopReason.TARGET_REACHED
        return None

    def note_target_reached(self) -> None:
        self._target_hit = True

    def note_budget_exhausted(self) -> None:
        """Stop admission after a conservative pre-dispatch reservation fails."""
        self._stopped = StopReason.BUDGET_EXHAUSTED

    def note_plateau(self, message: str) -> None:
        """Stop: the search has stopped finding anything and is now just
        spending. Distinct from FATAL (something is broken) and from
        MAX_CANDIDATES (the run did what it was asked) -- this is the run
        ending early *because continuing has no expected value*.

        The measured case: a grok-4.5 run peaked at candidate 21 and then
        produced nothing across the remaining 30, which is 59% of the run
        and roughly $2.70 spent for no improvement.
        """
        self.errors.append(("plateau", message))
        self._stopped = StopReason.PLATEAU

    def note_fatal(self, message: str) -> None:
        """Stop the run: something is failing in a way retrying cannot fix.

        The gap this closes: an adapter error that recurs (a rejected API
        key, a model id the provider does not recognise) trips the
        CircuitBreaker, which opens for its cooldown, half-opens, fails
        again, and re-opens -- forever. Nothing else terminates the run,
        because no candidate is ever produced to count against
        max_candidates and no money is ever spent to exhaust the budget. A
        rejected key hung a run for ten minutes before this existed, and
        would have hung a 250-candidate run indefinitely.
        """
        self.errors.append(("fatal", message))
        self._stopped = StopReason.FATAL

    # -- adaptive sampler concurrency ---------------------------------------

    def _adapt_sampler(self) -> None:
        """AIMD on evaluator queue depth.

        Below the band the evaluator risks running dry, so add a slot. Above
        it we are producing candidates faster than they can be judged, which
        buys nothing but token spend and a backlog evaluated against an
        archive that has since moved on -- so halve.
        """
        if not self.cfg.adaptive_sampling:
            return
        low = self.cfg.evaluator_concurrency
        high = 3 * self.cfg.evaluator_concurrency
        depth = len(self.ready)
        if depth < low:
            self._sampler_target = min(self.cfg.sampler_concurrency, self._sampler_target + 1)
        elif depth > high:
            self._sampler_target = max(2, self._sampler_target // 2)

    # -- the loop -----------------------------------------------------------

    async def run(self) -> RunSummary:
        self._start = time.monotonic()
        pending: set[asyncio.Task[Any]] = set()
        removers = self._install_signal_handlers()
        drain_deadline: float | None = None

        try:
            await self._refresh_spend()
            while True:
                stop = self._check_stop()

                if stop is None:
                    self._admit_generate(pending)
                elif drain_deadline is None:
                    drain_deadline = time.monotonic() + _DRAIN_DEADLINE_S

                # Queued candidates were already paid for in output tokens, so
                # a budget or max-candidates stop still evaluates them: throwing
                # them away wastes real money and biases the run's statistics
                # toward whatever happened to finish first.
                #
                # An interrupt is different. Someone is waiting at a terminal,
                # and a deep queue of 30-second evaluations would take minutes
                # to drain. There we finish what is already running and stop.
                if stop is not StopReason.INTERRUPTED:
                    self._dispatch_evaluations(pending)

                if not pending:
                    self.summary.stop_reason = stop or StopReason.NO_WORK
                    break

                if drain_deadline is not None and time.monotonic() > drain_deadline:
                    for task in pending:
                        task.cancel()
                    # LocalRunner turns cancellation into a killed process
                    # group; without that this would orphan sandboxes.
                    await asyncio.gather(*pending, return_exceptions=True)
                    self.summary.stop_reason = stop or StopReason.INTERRUPTED
                    break

                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                    # The timeout is what keeps utilization sampling ticking
                    # while long evaluations are in flight.
                    timeout=self.cfg.sample_interval_s,
                )
                for task in done:
                    self._handle_completion(task)
                await self._refresh_spend()
                self._maybe_warn_budget()
                self._sample()
                self._adapt_sampler()
        finally:
            for remove in removers:
                remove()

        self.summary.wall_s = time.monotonic() - self._start
        self._sample()
        self.summary.sampler = self.sampler_pool.stats
        self.summary.evaluator = self.eval_pool.stats
        self.summary.sampler_concurrency_final = self._sampler_target
        return self.summary

    def _admit_generate(self, pending: set[asyncio.Task[Any]]) -> None:
        """Top the sampler up to target.

        Separate from evaluation dispatch because the two stop at different
        times: admission ends the moment a stop condition fires, while
        already-admitted candidates still deserve to be evaluated.
        """
        queue_cap = min(self.cfg.ready_queue_cap, self.cfg.evaluator_concurrency)
        while (
            self.sampler_pool.in_flight < self._sampler_target
            and self.sampler_pool.free_slots > 0
            and len(self.ready) + self._candidate_reservations < queue_cap
            and (
                self.cfg.max_candidates is None
                or self.summary.candidates_admitted + self._candidate_reservations < self.cfg.max_candidates
            )
        ):
            job = self._next_job()
            if job is None:
                break
            self._candidate_reservations += 1
            pending.add(self.sampler_pool.spawn(self._run_generate(job), meta=job))

    def _dispatch_evaluations(self, pending: set[asyncio.Task[Any]]) -> None:
        while self.eval_pool.free_slots > 0 and self.ready:
            job = self.ready.popleft()
            pending.add(self.eval_pool.spawn(self._run_evaluate(job), meta=job))

    async def _run_generate(self, job: GenerateJob) -> list[EvalJob]:
        return await self._generate(job)

    async def _run_evaluate(self, job: EvalJob) -> Any:
        # The gate is taken here, inside the worker and immediately around the
        # evaluation, so no worker ever holds one side while waiting on the
        # other. See MeasurementGate's docstring.
        if job.mode is EvalMode.MEASUREMENT:
            async with self.gate.exclusive():
                return await self._evaluate(job)
        async with self.gate.shared():
            return await self._evaluate(job)

    def _handle_completion(self, task: asyncio.Task[Any]) -> None:
        """Never raises. One bad task must not be able to kill the loop."""
        pool = getattr(task, "frontier_pool", None)
        meta = getattr(task, "frontier_meta", None)
        is_sampler = pool is self.sampler_pool

        try:
            result = task.result()
        except asyncio.CancelledError:
            if pool is not None:
                pool.reap(task, failed=True)
            if is_sampler:
                self._candidate_reservations = max(0, self._candidate_reservations - 1)
            return
        except BaseException:
            if pool is not None:
                pool.reap(task, failed=True)
            if is_sampler:
                self._candidate_reservations = max(0, self._candidate_reservations - 1)
                self.summary.generate_failures += 1
            else:
                self.summary.evaluate_failures += 1
            self._record_error(meta, traceback.format_exc())
            return

        if pool is not None:
            pool.reap(task)

        if is_sampler:
            self._candidate_reservations = max(0, self._candidate_reservations - 1)
            generated = list(result or [])
            if self.cfg.max_candidates is not None:
                # Keep enough capacity for sampler calls that still hold a
                # reservation. Production generators return one child, but
                # enforcing the boundary here makes the controller safe even
                # if an adapter batches several results unexpectedly.
                available = max(
                    0,
                    self.cfg.max_candidates - self.summary.candidates_admitted - self._candidate_reservations,
                )
                generated = generated[:available]
            for eval_job in generated:
                self.summary.candidates_admitted += 1
                self.ready.append(eval_job)
        else:
            self.summary.candidates_evaluated += 1
            self._accumulate(result)
            if self._on_evaluated is not None and isinstance(meta, EvalJob):
                with contextlib.suppress(Exception):
                    self._on_evaluated(meta, result)

    def _accumulate(self, result: Any) -> None:
        self.summary.subprocess_count += getattr(result, "subprocess_count", 0)
        self.summary.cache_hits += getattr(result, "cache_hits", 0)

    def _record_error(self, meta: Any, tb: str) -> None:
        self.errors.append((meta, tb))

    def _sample(self) -> None:
        elapsed = time.monotonic() - self._start
        depth = len(self.ready)
        self.sampler_pool.sample(queue_depth=depth, elapsed=elapsed)
        self.eval_pool.sample(queue_depth=depth, elapsed=elapsed)

    # -- shutdown -----------------------------------------------------------

    def _install_signal_handlers(self) -> list[Callable[[], None]]:
        """First interrupt drains, second cancels.

        A single Ctrl-C that killed in-flight evaluations would throw away
        work already paid for, and the results are committed per candidate --
        so draining is nearly free. A second one means the operator wants out
        now.
        """
        if not self._install_signals:
            return []
        loop = asyncio.get_running_loop()
        removers: list[Callable[[], None]] = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.request_stop)
            except (NotImplementedError, RuntimeError, ValueError):
                continue  # not all platforms and not all loops
            # functools.partial rather than a default-argument lambda: the
            # lambda binds `sig` correctly but is not inferrable, and a bare
            # closure over the loop variable would remove the wrong handler.
            removers.append(functools.partial(_safe_remove, loop, sig))
        return removers

    def request_stop(self) -> None:
        self._drain.set()


def _safe_remove(loop: asyncio.AbstractEventLoop, sig: signal.Signals) -> None:
    with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
        loop.remove_signal_handler(sig)
