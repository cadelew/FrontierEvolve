"""Cascade and memoization -- mechanism M1.

Most of these use a FakeRunner that counts spawns, because the property under
test is almost always "how much work did this avoid", which a real subprocess
would only make slower to observe. The tests that do spawn real sandboxes are
marked `sandbox` and prove the cache composes with the actual runner.
"""

import dataclasses
import decimal
import pathlib
import uuid

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.eval.cascade import Cascade, MemoStore, SourceMaterializer
from frontier.eval.key import HARNESS_VERSION
from frontier.eval.local import LocalRunner
from frontier.graph import queries as q
from frontier.normalize import NORMALIZER_VERSION, program_hashes
from frontier.spec import EvalMode, StageSpec
from frontier.types import EvalResult, EvalStatus, FailureKind, Metric

pytestmark = [pytest.mark.db, pytest.mark.timeout(120)]

_TASK_DIR = pathlib.Path(__file__).parent.parent / "bench" / "tasks" / "circle_packing"
GOOD_SOURCE = (_TASK_DIR / "candidates" / "grid.py").read_bytes()
BAD_SOURCE = (_TASK_DIR / "candidates" / "overlapping.py").read_bytes()


class FakeRunner:
    """Counts spawns and returns scripted results per stage."""

    def __init__(self, *, per_stage=None, default=None):
        self.per_stage = per_stage or {}
        self.default = default
        self.calls: list[tuple[str, str]] = []

    async def evaluate(self, *, candidate_path, evaluator_path, stage, shard_id, seed, evaluator_version):
        self.calls.append((stage.name, shard_id))
        maker = self.per_stage.get(stage.name, self.default)
        if maker is None:
            return EvalResult(
                status=EvalStatus.OK,
                stage=stage.name,
                duration_s=0.01,
                metrics=(Metric(name="total_radius", mean=2.0),),
                machine_class="fake",
                evaluator_version=evaluator_version,
            )
        return maker(stage, shard_id)

    @property
    def spawns(self) -> int:
        return len(self.calls)


def _fail(kind: FailureKind, signature: str = "nope"):
    def _maker(stage, shard_id):
        return EvalResult(
            status=EvalStatus.FAILED,
            stage=stage.name,
            duration_s=0.01,
            failure_kind=kind,
            failure_signature=signature,
            machine_class="fake",
            evaluator_version="2",
        )

    return _maker


async def _make_run(graph) -> uuid.UUID:
    async with graph.tx() as cx:
        return await q.insert_run(
            cx,
            task_name=SPEC.name,
            config={},
            runtime_image="local:test",
            machine_class="fake",
            harness_version=HARNESS_VERSION,
            normalizer_version=NORMALIZER_VERSION,
            cache_namespace="",
            seed=0,
            budget_usd=decimal.Decimal("1"),
        )


@pytest.fixture
async def cascade_factory(graph, tmp_path):
    run_id = await _make_run(graph)

    def _make(runner, *, task=SPEC, stages=None, cache_namespace="", retry_infra=1):
        memo = MemoStore(graph, run_id=run_id, task=task, machine_class="fake", cache_namespace=cache_namespace)
        return Cascade(
            task=task,
            runner=runner,
            memo=memo,
            materializer=SourceMaterializer(tmp_path / "materialized"),
            stages=stages,
            retry_infra=retry_infra,
        )

    _make.run_id = run_id
    return _make


def _hashes(source: bytes) -> str:
    return program_hashes(source)[1]


# -- early kill ------------------------------------------------------------


async def test_a_clean_candidate_runs_every_stage_and_shard(cascade_factory):
    runner = FakeRunner()
    cascade = cascade_factory(runner)
    result = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=_hashes(GOOD_SOURCE), seed=0)

    assert result.ok
    assert result.reached == "s3_holdout"
    # Stage 3 declares two shards; both must run.
    assert runner.calls == [
        ("s0_import", "tiny"),
        ("s1_smoke", "n10"),
        ("s2_full", "n26"),
        ("s3_holdout", "holdout_a"),
        ("s3_holdout", "holdout_b"),
    ]


async def test_failure_at_stage_zero_costs_one_spawn(cascade_factory):
    """The whole point of the cascade. A candidate that does not import must
    never reach the expensive stages."""
    runner = FakeRunner(per_stage={"s0_import": _fail(FailureKind.NO_PARSE)})
    cascade = cascade_factory(runner)
    result = await cascade.evaluate(source_bytes=BAD_SOURCE, norm_hash=_hashes(BAD_SOURCE), seed=0)

    assert not result.ok
    assert result.reached == "s0_import"
    assert result.terminal_failure.failure_kind is FailureKind.NO_PARSE
    assert runner.spawns == 1


async def test_a_stage_stops_at_its_first_failing_shard(cascade_factory):
    """Stage 3's second shard is never reached if the first one fails: a
    candidate that only holds up on one held-out instance has not verified."""
    runner = FakeRunner(per_stage={"s3_holdout": _fail(FailureKind.CONSTRAINT_VIOLATION)})
    cascade = cascade_factory(runner)
    result = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=_hashes(GOOD_SOURCE), seed=0)

    assert not result.ok
    assert ("s3_holdout", "holdout_a") in runner.calls
    assert ("s3_holdout", "holdout_b") not in runner.calls


async def test_the_caller_can_restrict_which_stages_run(cascade_factory):
    """Stage 3 is frontier-only. Which candidates deserve it is a scheduler
    decision, so the cascade takes the restriction rather than inventing it."""
    runner = FakeRunner()
    cascade = cascade_factory(runner, stages=("s0_import", "s1_smoke", "s2_full"))
    result = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=_hashes(GOOD_SOURCE), seed=0)

    assert result.ok
    assert result.reached == "s2_full"
    assert not any(stage == "s3_holdout" for stage, _ in runner.calls)


# -- memoization -----------------------------------------------------------


async def test_an_identical_program_costs_nothing_the_second_time(cascade_factory):
    """Mechanism M1, stated plainly."""
    runner = FakeRunner()
    cascade = cascade_factory(runner)
    norm = _hashes(GOOD_SOURCE)

    first = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert first.subprocess_count == 5
    assert first.cache_hits == 0

    second = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert second.ok
    assert second.subprocess_count == 0
    assert second.cache_hits == 5
    assert runner.spawns == 5  # unchanged


async def test_dedup_survives_a_comment_only_edit(cascade_factory):
    """The case byte-hashing would miss, and the reason normalization exists."""
    runner = FakeRunner()
    cascade = cascade_factory(runner)
    commented = GOOD_SOURCE + b"\n# a thought the model had\n"

    await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=_hashes(GOOD_SOURCE), seed=0)
    spawns_after_first = runner.spawns
    result = await cascade.evaluate(source_bytes=commented, norm_hash=_hashes(commented), seed=0)

    assert result.cache_hits == 5
    assert runner.spawns == spawns_after_first


async def test_a_previously_fatal_program_short_circuits_without_spawning(cascade_factory):
    """Cross-stage reuse on the failure path: re-proposing a program that
    already died at stage 0 costs one cache lookup, not one subprocess."""
    runner = FakeRunner(per_stage={"s0_import": _fail(FailureKind.NO_PARSE)})
    cascade = cascade_factory(runner)
    norm = _hashes(BAD_SOURCE)

    await cascade.evaluate(source_bytes=BAD_SOURCE, norm_hash=norm, seed=0)
    second = await cascade.evaluate(source_bytes=BAD_SOURCE, norm_hash=norm, seed=0)

    assert not second.ok
    assert second.subprocess_count == 0
    assert second.cache_hits == 1
    assert second.terminal_failure.failure_kind is FailureKind.NO_PARSE


async def test_partial_reuse_when_only_the_deep_stage_is_new(cascade_factory):
    """A program evaluated to stage 2 and then promoted to stage 3 replays
    the first three stages from cache and spawns only for the new one."""
    runner = FakeRunner()
    shallow = cascade_factory(runner, stages=("s0_import", "s1_smoke", "s2_full"))
    norm = _hashes(GOOD_SOURCE)
    await shallow.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert runner.spawns == 3

    full = cascade_factory(runner)
    result = await full.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert result.ok
    assert result.cache_hits == 3  # the stages already seen
    assert result.subprocess_count == 2  # the two held-out shards


async def test_stage_zero_is_shared_across_shards_and_seeds(cascade_factory):
    """s0_import declares independence from both, so a different seed reuses
    its result -- the cheapest and highest-frequency hit in the system."""
    runner = FakeRunner()
    cascade = cascade_factory(runner)
    norm = _hashes(GOOD_SOURCE)

    await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    runner.calls.clear()
    await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=99)

    stages_rerun = {stage for stage, _ in runner.calls}
    assert "s0_import" not in stages_rerun, "seed-independent stage was re-run"
    assert "s2_full" in stages_rerun, "seed-dependent stage was wrongly reused"


async def test_a_cache_namespace_forces_a_cold_run(cascade_factory):
    """Ablation arms must not warm-start from each other, or the comparison
    is meaningless."""
    runner = FakeRunner()
    norm = _hashes(GOOD_SOURCE)
    await cascade_factory(runner).evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    runner.calls.clear()

    arm_b = cascade_factory(runner, cache_namespace="arm-b")
    result = await arm_b.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert result.cache_hits == 0
    assert result.subprocess_count == 5


async def test_a_nondeterministic_task_never_reads_the_memo(cascade_factory):
    """Keying on seed is not enough: an evaluator that reads the clock differs
    at the same seed. Refusing to read is the only safe policy -- but writes
    continue, as an audit trail."""
    runner = FakeRunner()
    task = dataclasses.replace(SPEC, deterministic=False)
    cascade = cascade_factory(runner, task=task, stages=("s0_import",))
    norm = _hashes(GOOD_SOURCE)

    await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    second = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)

    assert second.cache_hits == 0
    assert second.subprocess_count == 1
    assert runner.spawns == 2


async def test_changing_repeats_does_not_reuse_a_thinner_measurement(cascade_factory):
    """A mean merged from 3 samples is not the number a repeats=5 stage
    promised. The protection is at the key: stage_spec_hash covers `repeats`,
    so the two stages cannot address each other's rows at all.

    Asserted at the cascade level rather than only on the key, because the
    key-level guarantee is only useful if the cascade actually routes through
    it -- and asserted in both directions, since a guard that fires one way
    and silently not the other is the shape of a real bug.
    """
    from bench.tasks.sleep_probe.task import SPEC as PROBE

    def merged(n: int):
        return lambda stage, shard: EvalResult(
            status=EvalStatus.OK,
            stage=stage.name,
            duration_s=0.1,
            metrics=(Metric(name="slept_s", mean=0.05, variance=0.0, n=n),),
            machine_class="fake",
            evaluator_version="1",
        )

    def task_with(repeats: int):
        return dataclasses.replace(PROBE, stages=(dataclasses.replace(PROBE.stage("timed"), repeats=repeats),))

    runner = FakeRunner(default=merged(3))
    await cascade_factory(runner, task=task_with(3)).evaluate(source_bytes=b"x=1\n", norm_hash="ast1:probe", seed=0)
    assert runner.spawns == 1

    deeper = await cascade_factory(runner, task=task_with(5)).evaluate(
        source_bytes=b"x=1\n", norm_hash="ast1:probe", seed=0
    )
    assert deeper.cache_hits == 0, "a 3-sample merge was served to a stage asking for 5"

    # The reverse is also a miss. Reusing a deeper merge for a shallower ask
    # would be sound on the mean alone, but the CV rejection threshold is
    # applied per repeat count, so the results are not interchangeable.
    shallower = await cascade_factory(runner, task=task_with(3)).evaluate(
        source_bytes=b"x=1\n", norm_hash="ast1:probe", seed=0
    )
    assert shallower.cache_hits == 1, "the original 3-sample row should still be addressable"


# -- infra failures --------------------------------------------------------


async def test_infra_failures_retry(cascade_factory):
    attempts = {"n": 0}

    def flaky(stage, shard_id):
        attempts["n"] += 1
        kind = FailureKind.INFRA_ERROR if attempts["n"] == 1 else None
        if kind:
            return EvalResult(
                status=EvalStatus.FAILED,
                stage=stage.name,
                duration_s=0.01,
                failure_kind=kind,
                failure_signature="transient",
                machine_class="fake",
                evaluator_version="2",
            )
        return EvalResult(
            status=EvalStatus.OK,
            stage=stage.name,
            duration_s=0.01,
            metrics=(Metric(name="total_radius", mean=2.0),),
            machine_class="fake",
            evaluator_version="2",
        )

    cascade = cascade_factory(FakeRunner(per_stage={"s0_import": flaky}), stages=("s0_import",))
    result = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=_hashes(GOOD_SOURCE), seed=0)

    assert result.ok, "a retryable infra blip should not fail the candidate"
    assert result.subprocess_count == 2


async def test_an_infra_failure_is_never_memoized(cascade_factory, graph):
    """It says nothing about the program. Memoizing one would keep serving
    the consequences of a flake long after the flake was gone."""
    runner = FakeRunner(per_stage={"s0_import": _fail(FailureKind.INFRA_ERROR, "disk full")})
    cascade = cascade_factory(runner, stages=("s0_import",), retry_infra=0)
    norm = _hashes(GOOD_SOURCE)

    first = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert first.is_infra_failure

    async with graph.tx() as cx:
        row = await (await cx.execute("SELECT count(*) AS n FROM evaluation")).fetchone()
    assert row["n"] == 0

    second = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert second.subprocess_count == 1, "an infra failure was served from cache"


async def test_infra_failure_is_distinguishable_from_a_candidate_failure(cascade_factory):
    """A flaky worker that scored candidates would silently penalize good
    ones, so the caller has to be able to tell the two apart."""
    infra = cascade_factory(
        FakeRunner(per_stage={"s0_import": _fail(FailureKind.INFRA_ERROR)}), stages=("s0_import",), retry_infra=0
    )
    candidate = cascade_factory(FakeRunner(per_stage={"s0_import": _fail(FailureKind.NO_PARSE)}), stages=("s0_import",))
    norm = _hashes(GOOD_SOURCE)

    assert (await infra.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)).is_infra_failure
    assert not (
        await candidate.evaluate(source_bytes=BAD_SOURCE, norm_hash=_hashes(BAD_SOURCE), seed=0)
    ).is_infra_failure


# -- graph side effects ----------------------------------------------------


async def test_a_memo_hit_links_to_the_existing_evaluation(cascade_factory, graph):
    """Both candidates point at one evaluation row. A duplicate row would
    credit the same evaluation twice once M3's strategy table exists."""
    runner = FakeRunner()
    cascade = cascade_factory(runner, stages=("s0_import",))
    run_id = cascade_factory.run_id
    norm = _hashes(GOOD_SOURCE)

    async with graph.tx() as cx:
        first = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        second = await q.insert_candidate(
            cx, run_id=run_id, generation=1, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )

    await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0, candidate_id=first)
    await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0, candidate_id=second)

    async with graph.tx() as cx:
        evals = await (await cx.execute("SELECT id, hit_count FROM evaluation")).fetchall()
        edges = await (await cx.execute("SELECT src_id FROM edge WHERE kind = 'evaluated_by' ORDER BY id")).fetchall()

    assert len(evals) == 1, "a memo hit wrote a duplicate evaluation"
    assert evals[0]["hit_count"] == 1
    assert {e["src_id"] for e in edges} == {first, second}


# -- composition with the real runner --------------------------------------


@pytest.mark.sandbox
async def test_the_real_cascade_scores_the_published_instance(graph, tmp_path):
    """The cache composes with actual sandboxed subprocesses, not just fakes."""
    run_id = await _make_run(graph)
    memo = MemoStore(graph, run_id=run_id, task=SPEC, machine_class="local-dev")
    cascade = Cascade(
        task=SPEC,
        runner=LocalRunner(work_root=tmp_path / "work"),
        memo=memo,
        materializer=SourceMaterializer(tmp_path / "materialized"),
    )
    norm = _hashes(GOOD_SOURCE)

    first = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert first.ok, first.terminal_failure
    assert first.subprocess_count == 5
    assert 2.0 < first.metric("total_radius", stage="s2_full").mean < 2.3

    second = await cascade.evaluate(source_bytes=GOOD_SOURCE, norm_hash=norm, seed=0)
    assert second.ok
    assert second.subprocess_count == 0
    # And the cached score is the same number, not an approximation of it.
    for stage in SPEC.stage_names_in_order:
        assert second.metric("total_radius", stage=stage) == first.metric("total_radius", stage=stage)

    # Stage 3 measures a different instance, so its score is a different
    # quantity -- not a refinement of stage 2's.
    assert first.metric("total_radius", stage="s3_holdout") != first.metric("total_radius", stage="s2_full")


@pytest.mark.sandbox
async def test_a_real_failure_short_circuits_the_real_cascade(graph, tmp_path):
    run_id = await _make_run(graph)
    memo = MemoStore(graph, run_id=run_id, task=SPEC, machine_class="local-dev")
    cascade = Cascade(
        task=SPEC,
        runner=LocalRunner(work_root=tmp_path / "work"),
        memo=memo,
        materializer=SourceMaterializer(tmp_path / "materialized"),
    )
    result = await cascade.evaluate(source_bytes=BAD_SOURCE, norm_hash=_hashes(BAD_SOURCE), seed=0)

    assert not result.ok
    # Every circle sits at the same point, so even the two-circle stage-0
    # instance catches it: one spawn, and the n=26 stage is never reached.
    assert result.reached == "s0_import"
    assert result.terminal_failure.failure_kind is FailureKind.CONSTRAINT_VIOLATION
    assert result.subprocess_count == 1


# -- materializer ----------------------------------------------------------


def test_materialized_source_lives_outside_any_scratch_directory(tmp_path):
    """Scratch is the one path a candidate can write to. A program
    materialized there could be rewritten by a concurrent sibling."""
    m = SourceMaterializer(tmp_path / "materialized")
    path = m.materialize("ast1:abc", b"x = 1\n")
    assert path.read_bytes() == b"x = 1\n"
    assert "scratch" not in str(path)
    assert ":" not in path.name


def test_materializing_twice_does_not_rewrite(tmp_path):
    m = SourceMaterializer(tmp_path / "materialized")
    first = m.materialize("ast1:abc", b"x = 1\n")
    mtime = first.stat().st_mtime_ns
    again = m.materialize("ast1:abc", b"x = 1\n")
    assert again == first
    assert again.stat().st_mtime_ns == mtime


def test_stage_restriction_is_order_preserving():
    """Selecting a subset must not reorder the cascade."""
    cascade = Cascade(
        task=SPEC,
        runner=FakeRunner(),
        memo=None,
        materializer=SourceMaterializer("/tmp/unused-materializer"),
        stages=("s2_full", "s0_import"),
    )
    assert [s.name for s in cascade._selected()] == ["s0_import", "s2_full"]


def test_stage_spec_repeats_guard_is_not_bypassed():
    """MEASUREMENT stages must declare repeats >= 3; the cascade leans on that
    when deciding whether a cached merge is deep enough."""
    with pytest.raises(ValueError):
        StageSpec(name="bad", timeout_s=1.0, mode=EvalMode.MEASUREMENT, repeats=2)
