"""Controller and pool behaviour.

Deterministic: no network, no subprocesses. The properties under test are
timing and refill ones, and a real LLM or sandbox would only make them slower
and noisier to observe -- `test_cascade.py` and the sandbox suite already
prove those pieces work.
"""

import asyncio
import decimal
import time
import uuid

import pytest

from frontier.control.loop import Controller, EvalJob, GenerateJob, RunConfig, StopReason
from frontier.control.pool import MeasurementGate, WorkerPool
from frontier.spec import EvalMode

pytestmark = pytest.mark.timeout(60)


class Harness:
    """Scripted generate/evaluate with controllable latency, recording the
    concurrency it actually saw."""

    def __init__(self, *, gen_latency=0.01, eval_latency=0.01, per_job_latency=None, jobs=None, batch=1):
        self.gen_latency = gen_latency
        self.eval_latency = eval_latency
        self.per_job_latency = per_job_latency or {}
        self.batch = batch
        self._remaining = jobs
        self.generated = 0
        self.evaluated: list[str] = []
        self.completion_order: list[str] = []
        self.eval_intervals: list[tuple[float, float]] = []
        self.gen_in_flight = 0
        self.eval_in_flight = 0
        self.max_eval_in_flight = 0
        self.observed_eval_overlap_during_measurement = 0

    def next_job(self):
        if self._remaining is not None:
            if self._remaining <= 0:
                return None
            self._remaining -= 1
        return GenerateJob(payload=self.generated)

    async def generate(self, job):
        self.gen_in_flight += 1
        try:
            await asyncio.sleep(self.gen_latency)
            out = []
            for i in range(self.batch):
                name = f"c{self.generated}"
                self.generated += 1
                out.append(EvalJob(candidate_id=None, source_bytes=b"", norm_hash=name, seed=i))
            return out
        finally:
            self.gen_in_flight -= 1

    async def evaluate(self, job):
        self.eval_in_flight += 1
        self.max_eval_in_flight = max(self.max_eval_in_flight, self.eval_in_flight)
        started = time.monotonic()
        try:
            await asyncio.sleep(self.per_job_latency.get(job.norm_hash, self.eval_latency))
            self.evaluated.append(job.norm_hash)
            self.completion_order.append(job.norm_hash)
            return _Result()
        finally:
            self.eval_intervals.append((started, time.monotonic()))
            self.eval_in_flight -= 1


class _Result:
    subprocess_count = 1
    cache_hits = 0


def _cfg(**kw):
    base = {
        "max_candidates": 20,
        "budget_usd": decimal.Decimal("100"),
        "sampler_concurrency": 4,
        "evaluator_concurrency": 2,
        "sample_interval_s": 0.02,
        "adaptive_sampling": False,
    }
    base.update(kw)
    return RunConfig(**base)


def _controller(harness, cfg=None, **kw):
    return Controller(
        cfg or _cfg(),
        generate=harness.generate,
        evaluate=harness.evaluate,
        next_generate_job=harness.next_job,
        install_signal_handlers=False,
        **kw,
    )


# -- the never-block invariant ---------------------------------------------


async def test_a_slow_evaluation_does_not_block_the_others():
    """The invariant the whole design rests on. One evaluation 50x slower
    than the rest must not gate the ones behind it."""
    harness = Harness(eval_latency=0.01, per_job_latency={"c0": 0.5}, batch=1)
    summary = await _controller(harness, _cfg(max_candidates=10)).run()

    assert summary.stop_reason is StopReason.MAX_CANDIDATES
    assert len(harness.completion_order) >= 5
    # The slow one was admitted first and must not have finished first.
    assert harness.completion_order[0] != "c0"
    assert "c0" in harness.completion_order


async def test_speculation_is_limited_to_one_evaluator_wave():
    """The paid stale backlog never exceeds one evaluator-width wave."""
    observed = {"peak_ready": 0}
    harness = Harness(gen_latency=0.02, eval_latency=0.3, batch=1)
    controller = _controller(harness, _cfg(max_candidates=8))
    original = harness.evaluate

    async def watched(job):
        observed["peak_ready"] = max(observed["peak_ready"], len(controller.ready))
        return await original(job)

    harness.evaluate = watched
    controller._evaluate = watched
    await controller.run()
    assert observed["peak_ready"] <= controller.cfg.evaluator_concurrency


async def test_sampler_admission_respects_the_single_wave_width():
    harness = Harness(gen_latency=0.05, eval_latency=0.05)
    cfg = _cfg(max_candidates=40, sampler_concurrency=4, evaluator_concurrency=3)
    summary = await _controller(harness, cfg).run()

    assert summary.sampler.max_in_flight <= 3
    assert summary.candidates_admitted == 40
    # The evaluator pool admits P+2, but the gate holds concurrency to P.
    assert harness.max_eval_in_flight <= 3


# -- backpressure ----------------------------------------------------------


async def test_the_ready_queue_is_capped():
    """Without this the sampler generates thousands of candidates that get
    evaluated against an archive which has long since moved on."""
    harness = Harness(gen_latency=0.0, eval_latency=0.2, batch=3)
    cfg = _cfg(max_candidates=200, ready_queue_cap=6, sampler_concurrency=4, evaluator_concurrency=1)

    controller = _controller(harness, cfg)
    peak = {"depth": 0}
    original = harness.evaluate

    async def watched(job):
        peak["depth"] = max(peak["depth"], len(controller.ready))
        return await original(job)

    harness.evaluate = watched
    controller._evaluate = watched
    task = asyncio.create_task(controller.run())
    await asyncio.sleep(1.0)
    controller.request_stop()
    await task

    # A batch of 3 can overshoot the cap by at most one batch per sampler slot.
    assert peak["depth"] <= cfg.ready_queue_cap + 3 * cfg.sampler_concurrency


# -- the measurement gate --------------------------------------------------


async def test_measurement_evaluations_run_alone():
    """A wall-clock number taken while siblings compete for the same cores is
    not a number to trust."""
    harness = Harness(eval_latency=0.05)
    cfg = _cfg(max_candidates=12, evaluator_concurrency=3)
    controller = _controller(harness, cfg)

    # Sampled before delegating, so this counts *other* evaluations already
    # inside the gate -- this job has not incremented the counter yet.
    others_during_measurement = {"max": 0}
    saw_measurement = {"n": 0}
    original = harness.evaluate

    async def watched(job):
        if job.mode is EvalMode.MEASUREMENT:
            saw_measurement["n"] += 1
            others_during_measurement["max"] = max(others_during_measurement["max"], harness.eval_in_flight)
        return await original(job)

    harness.evaluate = watched
    controller._evaluate = watched

    # Interleave: mostly throughput, with a measurement job every fourth.
    counter = {"n": 0}

    async def generate(job):
        await asyncio.sleep(0.005)
        n = counter["n"]
        counter["n"] += 1
        mode = EvalMode.MEASUREMENT if n % 4 == 3 else EvalMode.THROUGHPUT
        return [EvalJob(candidate_id=None, source_bytes=b"", norm_hash=f"c{n}", seed=0, mode=mode)]

    controller._generate = generate
    await controller.run()

    assert saw_measurement["n"] >= 2, "the interleave never produced a measurement job"
    assert others_during_measurement["max"] == 0, "a measurement ran alongside other evaluations"


async def test_measurement_does_not_deadlock_the_throughput_lane():
    """The +2 pool headroom exists for exactly this: without it a worker
    parked on the exclusive gate eats the last admission slot."""
    harness = Harness(eval_latency=0.01)
    cfg = _cfg(max_candidates=55, evaluator_concurrency=2, sampler_concurrency=4)
    controller = _controller(harness, cfg)

    counter = {"n": 0}

    async def generate(job):
        n = counter["n"]
        counter["n"] += 1
        mode = EvalMode.MEASUREMENT if n % 10 == 0 else EvalMode.THROUGHPUT
        return [EvalJob(candidate_id=None, source_bytes=b"", norm_hash=f"c{n}", seed=0, mode=mode)]

    controller._generate = generate
    summary = await asyncio.wait_for(controller.run(), timeout=30)
    assert summary.stop_reason is StopReason.MAX_CANDIDATES
    assert len(harness.evaluated) >= 50


async def test_the_gate_prefers_writers_so_measurement_is_not_starved():
    gate = MeasurementGate(shared_limit=4)
    order: list[str] = []
    stop = asyncio.Event()

    async def reader(n: int):
        while not stop.is_set():
            async with gate.shared():
                await asyncio.sleep(0.005)

    async def writer():
        await asyncio.sleep(0.05)  # let a steady stream of readers build up
        async with gate.exclusive():
            order.append("writer")

    readers = [asyncio.create_task(reader(i)) for i in range(8)]
    await asyncio.wait_for(writer(), timeout=5)
    stop.set()
    await asyncio.gather(*readers)
    assert order == ["writer"], "the writer was starved by a stream of readers"


# -- budget ----------------------------------------------------------------


async def test_budget_exhaustion_stops_admission():
    spent = {"usd": decimal.Decimal("0")}

    async def spend():
        return spent["usd"]

    harness = Harness(eval_latency=0.01)
    original = harness.evaluate

    async def watched(job):
        spent["usd"] += decimal.Decimal("0.10")
        return await original(job)

    harness.evaluate = watched
    cfg = _cfg(max_candidates=1000, budget_usd=decimal.Decimal("0.50"))
    summary = await _controller(harness, cfg, spend=spend).run()

    assert summary.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert summary.spent_usd >= decimal.Decimal("0.50")
    # A hard stop, not a suggestion: nowhere near max_candidates.
    assert summary.candidates_evaluated < 100


async def test_a_zero_budget_run_does_no_work_at_all():
    """The cheapest possible protection against a runaway config."""
    harness = Harness()

    async def spend():
        return decimal.Decimal("0")

    cfg = _cfg(budget_usd=decimal.Decimal("0"))
    summary = await _controller(harness, cfg, spend=spend).run()
    assert summary.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert harness.generated == 0


# -- stop conditions and shutdown ------------------------------------------


async def test_running_out_of_work_ends_the_run():
    harness = Harness(jobs=3, batch=1)
    summary = await _controller(harness, _cfg(max_candidates=1000)).run()
    assert summary.stop_reason is StopReason.NO_WORK
    assert summary.candidates_evaluated == 3


async def test_max_candidates_counts_admissions():
    harness = Harness(batch=2)
    summary = await _controller(harness, _cfg(max_candidates=10)).run()
    assert summary.stop_reason is StopReason.MAX_CANDIDATES
    assert summary.candidates_admitted == 10


async def test_wall_clock_stop():
    harness = Harness(eval_latency=0.01)
    cfg = _cfg(max_candidates=100000, wall_clock_s=0.3)
    started = time.monotonic()
    summary = await _controller(harness, cfg).run()
    assert summary.stop_reason is StopReason.WALL_CLOCK
    assert time.monotonic() - started < 10


async def test_interrupt_drains_in_flight_work_rather_than_discarding_it():
    """In-flight evaluations finish. Someone is waiting at a terminal, so an
    interrupt deliberately does NOT also drain the queue -- see
    test_a_budget_stop_still_evaluates_what_was_already_paid_for for the case
    where it does."""
    harness = Harness(eval_latency=0.3)
    controller = _controller(harness, _cfg(max_candidates=1000))
    task = asyncio.create_task(controller.run())
    await asyncio.sleep(0.2)
    in_flight_at_stop = controller.eval_pool.in_flight
    assert in_flight_at_stop > 0, "nothing was in flight; the test proves nothing"

    controller.request_stop()
    summary = await asyncio.wait_for(task, timeout=10)

    assert summary.stop_reason is StopReason.INTERRUPTED
    assert summary.candidates_evaluated >= in_flight_at_stop


async def test_a_budget_stop_still_evaluates_what_was_already_paid_for():
    """Those candidates cost output tokens. Discarding them unevaluated wastes
    the money and biases the run's statistics toward whatever finished first."""
    spent = {"usd": decimal.Decimal("0")}

    async def spend():
        return spent["usd"]

    harness = Harness(gen_latency=0.0, eval_latency=0.02, batch=4)
    cfg = _cfg(max_candidates=1000, budget_usd=decimal.Decimal("0.30"), evaluator_concurrency=2)
    controller = _controller(harness, cfg, spend=spend)

    async def charging_generate(job):
        spent["usd"] += decimal.Decimal("0.10")
        return await harness.generate(job)

    controller._generate = charging_generate
    summary = await controller.run()

    assert summary.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert not controller.ready, "candidates were admitted, paid for, and then discarded"
    assert summary.candidates_evaluated == summary.candidates_admitted


# -- robustness ------------------------------------------------------------


async def test_one_exploding_task_does_not_kill_the_loop():
    """The controller has to survive anything a generator or evaluator can
    throw, or a single bad candidate ends the run."""
    harness = Harness(eval_latency=0.01)
    original = harness.evaluate

    async def sometimes_explodes(job):
        if job.norm_hash in {"c2", "c5"}:
            raise RuntimeError("boom")
        return await original(job)

    harness.evaluate = sometimes_explodes
    summary = await _controller(harness, _cfg(max_candidates=12)).run()

    assert summary.stop_reason is StopReason.MAX_CANDIDATES
    assert summary.evaluate_failures == 2
    # The other ten still got evaluated: a failure is isolated to its task.
    assert summary.candidates_evaluated == 10


async def test_errors_are_recorded_with_a_traceback():
    harness = Harness()

    async def explode(job):
        raise ValueError("scripted")

    controller = _controller(harness, _cfg(max_candidates=4))
    controller._evaluate = explode
    await controller.run()

    assert controller.errors, "a failing evaluation left no record"
    _meta, tb = controller.errors[0]
    assert "ValueError" in tb and "scripted" in tb


async def test_each_controller_gets_its_own_error_list():
    """Guards against the errors list being a shared class attribute."""
    a = _controller(Harness(), _cfg(max_candidates=1))
    b = _controller(Harness(), _cfg(max_candidates=1))
    a.errors.append((None, "only a"))
    assert b.errors == []


# -- utilization accounting ------------------------------------------------


async def test_utilization_is_reported_for_both_pools():
    harness = Harness(gen_latency=0.02, eval_latency=0.05)
    summary = await _controller(harness, _cfg(max_candidates=30)).run()

    assert summary.sampler is not None and summary.evaluator is not None
    for stats in (summary.sampler, summary.evaluator):
        assert 0.0 <= stats.idle_fraction <= 1.0
        assert 0.0 <= stats.queue_nonempty_fraction <= 1.0
        assert stats.wall_seconds > 0


async def test_an_evaluator_bound_workload_reads_as_evaluator_bound():
    """Slow evaluations, fast sampling: the queue should stay occupied and the
    evaluator should be the busier pool."""
    harness = Harness(gen_latency=0.001, eval_latency=0.2, batch=2)
    cfg = _cfg(max_candidates=40, sampler_concurrency=4, evaluator_concurrency=2)
    summary = await _controller(harness, cfg).run()

    assert summary.evaluator.idle_fraction < summary.sampler.idle_fraction
    assert summary.evaluator.queue_nonempty_fraction > 0.8
    assert summary.evaluator_is_the_saturated_pool


async def test_a_sampler_bound_workload_is_not_misreported_as_evaluator_bound():
    """The negative case. If this passed too, the metric would be measuring
    nothing."""
    harness = Harness(gen_latency=0.3, eval_latency=0.001, batch=1)
    cfg = _cfg(max_candidates=12, sampler_concurrency=2, evaluator_concurrency=4)
    summary = await _controller(harness, cfg).run()

    assert not summary.evaluator_is_the_saturated_pool


# -- adaptive sampler concurrency ------------------------------------------


async def test_sampler_concurrency_backs_off_when_the_queue_is_deep():
    """Generating faster than the evaluator can judge buys nothing but token
    spend and a backlog scored against a stale archive."""
    harness = Harness(gen_latency=0.001, eval_latency=0.05, batch=4)
    cfg = _cfg(
        max_candidates=500, sampler_concurrency=8, evaluator_concurrency=1, ready_queue_cap=40, adaptive_sampling=True
    )
    controller = _controller(harness, cfg)
    task = asyncio.create_task(controller.run())
    await asyncio.sleep(0.6)
    controller.request_stop()
    summary = await asyncio.wait_for(task, timeout=30)

    assert summary.sampler_concurrency_final < cfg.sampler_concurrency


async def test_sampler_concurrency_climbs_when_the_evaluator_is_starved():
    harness = Harness(gen_latency=0.05, eval_latency=0.001, batch=1)
    cfg = _cfg(max_candidates=60, sampler_concurrency=8, evaluator_concurrency=4, adaptive_sampling=True)
    controller = _controller(harness, cfg)
    controller._sampler_target = 2
    summary = await controller.run()
    assert summary.sampler_concurrency_final > 2


# -- pool primitives -------------------------------------------------------


def test_a_pool_refuses_to_oversubscribe():
    pool = WorkerPool("p", 1)

    async def _main():
        async def noop():
            await asyncio.sleep(0)

        first = pool.spawn(noop())
        overflow = noop()
        try:
            with pytest.raises(RuntimeError):
                pool.spawn(overflow)
        finally:
            overflow.close()  # never scheduled; closing avoids a warning
        await first

    asyncio.run(_main())


def test_a_pool_needs_at_least_one_slot():
    with pytest.raises(ValueError):
        WorkerPool("p", 0)


async def test_idle_fraction_is_zero_for_a_fully_busy_pool():
    pool = WorkerPool("p", 2)
    pool.stats.busy_slot_seconds = 20.0
    pool.sample(queue_depth=1, elapsed=10.0)
    assert pool.stats.idle_fraction == 0.0


async def test_a_measurement_job_and_a_throughput_job_cannot_overlap():
    gate = MeasurementGate(shared_limit=4)
    log: list[str] = []

    async def shared_worker():
        async with gate.shared():
            log.append("s+")
            await asyncio.sleep(0.05)
            log.append("s-")

    async def exclusive_worker():
        async with gate.exclusive():
            log.append("x+")
            assert gate.active_readers == 0
            await asyncio.sleep(0.05)
            log.append("x-")

    await asyncio.gather(shared_worker(), exclusive_worker(), shared_worker())
    # However they interleave, no reader may be inside while the writer is.
    depth = 0
    for entry in log:
        if entry == "x+":
            assert depth == 0
        depth += 1 if entry == "s+" else (-1 if entry == "s-" else 0)


def test_eval_job_carries_its_mode():
    job = EvalJob(candidate_id=uuid.uuid4(), source_bytes=b"", norm_hash="ast1:x", seed=0)
    assert job.mode is EvalMode.THROUGHPUT
