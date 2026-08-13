"""Staged, memoized evaluation. This is where mechanism M1 lands.

Two ideas, both aimed at the same scarce resource -- the evaluator:

**Early kill.** Stages run in declaration order and the cascade stops at the
first real failure. Most candidates die at stage 0 or 1 for roughly the cost
of a process spawn, so the expensive stages only ever see plausible programs.

**Memoization.** Every (program, stage, shard, seed) is looked up before it
is run. LLMs regenerate identical programs constantly, and cross-stage reuse
compounds it: a candidate that normalizes to a previously-seen program clears
stages 0-2 with zero subprocesses, and one that previously died at stage 1
short-circuits there without spawning anything at all.

Infra failures are the one case that must not do either. They are ours, not
the candidate's -- a flaky worker that scored candidates would silently
penalize good ones -- so they retry, they are never memoized, and the caller
is expected to check `is_infra_failure` before treating the cascade's verdict
as evidence about the program.
"""

from __future__ import annotations

import dataclasses
import pathlib
import time
import uuid

from frontier.eval import key as keymod
from frontier.eval.runner import Runner
from frontier.graph import queries as q
from frontier.graph.store import GraphStore
from frontier.normalize import NORMALIZER_VERSION
from frontier.spec import StageSpec, TaskSpec
from frontier.types import EvalResult, EvalStatus, FailureKind, Metric


@dataclasses.dataclass(frozen=True, slots=True)
class StageOutcome:
    stage: str
    shard_id: str
    result: EvalResult
    from_cache: bool
    cache_key: str


@dataclasses.dataclass(frozen=True, slots=True)
class CascadeResult:
    stages: tuple[StageOutcome, ...]
    reached: str | None
    ok: bool
    terminal_failure: EvalResult | None
    subprocess_count: int
    cache_hits: int
    wall_s: float

    @property
    def is_infra_failure(self) -> bool:
        """True when the cascade stopped for our reasons, not the
        candidate's. Callers must check this before scoring."""
        return self.terminal_failure is not None and self.terminal_failure.is_infra_failure

    def metric(self, name: str, *, stage: str, shard_id: str | None = None) -> Metric | None:
        """Value of `name` at a named stage.

        `stage` is required, and deliberately has no default. Stages measure
        different instances -- stage 2 is n=26, stage 3 is a held-out size --
        so "the deepest stage's value" is not a more convenient answer, it is
        a different quantity. Letting a caller omit the stage is how a stage-1
        score ends up ranked against a stage-3 one, which is the cross-stage
        comparability error the plan calls out.

        With several shards and no `shard_id`, returns the first, which is the
        order the shards were declared and evaluated in.
        """
        for outcome in self.stages:
            if outcome.stage != stage:
                continue
            if shard_id is not None and outcome.shard_id != shard_id:
                continue
            if outcome.result.has_metric(name):
                return outcome.result.metric(name)
        return None


class SourceMaterializer:
    """Writes candidate source somewhere the sandbox can read it.

    Deliberately outside any run's scratch directory. Scratch is the one path
    the Seatbelt profile lets a candidate write to, so a materialized program
    living there could be rewritten by a sibling evaluation running
    concurrently -- which would be a cross-candidate contamination bug of
    exactly the kind the sandbox exists to prevent.

    Keyed by norm_hash and idempotent, so a cascade that hits the memo at
    stage 0 and misses at stage 2 does not rewrite the file.
    """

    def __init__(self, root: pathlib.Path | str) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def materialize(self, norm_hash: str, source: bytes) -> pathlib.Path:
        path = self.root / f"{norm_hash.replace(':', '_')}.py"
        if not path.exists():
            # Write-then-rename: a partially written program that still parses
            # would be evaluated as though it were the candidate.
            tmp = path.with_suffix(".py.tmp")
            tmp.write_bytes(source)
            tmp.replace(path)
        return path


def _result_from_row(row: dict) -> EvalResult:
    """Rebuild an EvalResult from a memo row.

    stdout_head and stderr_head are intentionally not restored: only their
    hashes are stored, and the bytes live in the content store. A caller that
    wants the output fetches it by hash rather than carrying it through every
    cache hit.
    """
    return EvalResult(
        status=EvalStatus.OK if row["status"] == "ok" else EvalStatus.FAILED,
        stage=row["stage"],
        duration_s=row["duration_s"],
        metrics=q.metrics_from_json(row["metrics"]),
        failure_kind=FailureKind(row["failure_kind"]) if row["failure_kind"] else None,
        failure_signature=row["failure_signature"],
        exit_code=row["exit_code"],
        timed_out=row["timed_out"],
        stdout_hash=row["stdout_hash"],
        stderr_hash=row["stderr_hash"],
        machine_class=row["machine_class"],
        evaluator_version=row["evaluator_version"],
    )


class MemoStore:
    """Read-through cache over the `evaluation` table."""

    def __init__(
        self,
        graph: GraphStore,
        *,
        run_id: uuid.UUID,
        task: TaskSpec,
        machine_class: str,
        cache_namespace: str = "",
        readable: bool | None = None,
    ) -> None:
        self.graph = graph
        self.run_id = run_id
        self.task = task
        self.machine_class = machine_class
        self.cache_namespace = cache_namespace
        # None (the default) preserves the original rule: readable iff the
        # task is deterministic. Passing False overrides it regardless of
        # the task -- this is what M5's ablation config A ("no memo") needs,
        # since memo_readable is otherwise a task property, not something a
        # single run can opt out of. Writes are untouched either way: they
        # are the audit trail and the variance samples, and a run that can't
        # read them back gets no benefit from them existing.
        self.readable = keymod.memo_readable(task) if readable is None else readable

    def inputs_for(self, *, stage: StageSpec, norm_hash: str, shard_id: str, seed: int) -> keymod.CacheKeyInputs:
        return keymod.inputs_for(
            task=self.task,
            stage=stage,
            norm_hash=norm_hash,
            shard_id=shard_id,
            seed=seed,
            machine_class=self.machine_class,
            cache_namespace=self.cache_namespace,
            normalizer_version=NORMALIZER_VERSION,
        )

    async def lookup(self, cache_key: str, *, candidate_id: uuid.UUID | None) -> EvalResult | None:
        """A cached result, or None to run it.

        Returns None unconditionally for a nondeterministic task. Keying on
        seed is not enough there -- an evaluator that reads the clock differs
        at the same seed -- so refusing to read is the only safe policy.
        Writes continue, as an audit trail and as variance samples.

        There is deliberately no repeats check here. `stage_spec_hash` already
        covers `repeats`, so a stage that asks for 5 samples cannot even
        address the row a 3-sample stage wrote -- they are different keys. A
        guard here would look like it was preventing a shallow merge from
        being served and would in fact never fire, which is worse than no
        guard at all. The cost is that raising `repeats` re-measures rather
        than reusing a deeper existing merge; re-measuring is correct anyway,
        since the CV rejection threshold applies per repeat count.
        """
        if not self.readable:
            return None

        async with self.graph.tx() as cx:
            row = await q.lookup_evaluation(cx, cache_key)
            if row is None:
                return None
            await q.bump_hit(cx, row["id"])
            if candidate_id is not None:
                await q.add_edge(
                    cx,
                    run_id=self.run_id,
                    kind="evaluated_by",
                    src_type="candidate",
                    src_id=candidate_id,
                    dst_type="evaluation",
                    dst_id=row["id"],
                )
        return _result_from_row(row)

    async def record(
        self, inputs: keymod.CacheKeyInputs, result: EvalResult, *, candidate_id: uuid.UUID | None
    ) -> None:
        """Store a fresh result and link the candidate to it.

        Infra failures are never recorded: they say nothing about the program,
        and a memoized one would keep being served long after the flake that
        produced it was gone.
        """
        if result.is_infra_failure:
            return
        async with self.graph.tx() as cx:
            evaluation_id, _was_insert = await q.upsert_evaluation(
                cx, key=keymod.cache_key(inputs), inputs=inputs, run_id=self.run_id, result=result
            )
            if candidate_id is not None:
                await q.add_edge(
                    cx,
                    run_id=self.run_id,
                    kind="evaluated_by",
                    src_type="candidate",
                    src_id=candidate_id,
                    dst_type="evaluation",
                    dst_id=evaluation_id,
                )


class Cascade:
    def __init__(
        self,
        *,
        task: TaskSpec,
        runner: Runner,
        memo: MemoStore,
        materializer: SourceMaterializer,
        stages: tuple[str, ...] | None = None,
        retry_infra: int = 1,
    ) -> None:
        self.task = task
        self.runner = runner
        self.memo = memo
        self.materializer = materializer
        # Stage 3 is frontier-only, so the caller restricts the cascade rather
        # than the cascade deciding policy. Which candidates deserve held-out
        # verification is a scheduler question -- `RunHarness` under
        # `--scheduler bandit` answers it via a second Cascade instance
        # (scoring stages only here, verification stages on the other one)
        # gated by `frontier.control.sched.VerifyPolicy`; `--scheduler static`
        # still passes everything through one Cascade exactly as before.
        self.stages = stages
        self.retry_infra = retry_infra

    def _selected(self) -> tuple[StageSpec, ...]:
        if self.stages is None:
            return self.task.stages
        return tuple(s for s in self.task.stages if s.name in self.stages)

    async def evaluate(
        self,
        *,
        source_bytes: bytes,
        norm_hash: str,
        seed: int,
        candidate_id: uuid.UUID | None = None,
    ) -> CascadeResult:
        path = self.materializer.materialize(norm_hash, source_bytes)
        outcomes: list[StageOutcome] = []
        subprocess_count = 0
        cache_hits = 0
        reached: str | None = None
        start = time.monotonic()

        for stage in self._selected():
            reached = stage.name
            # Every shard of a stage must pass. Stage 3 declares two, and a
            # candidate that only holds up on one of them has not verified.
            for shard_id in stage.shard_ids:
                inputs = self.memo.inputs_for(stage=stage, norm_hash=norm_hash, shard_id=shard_id, seed=seed)
                cache_key = keymod.cache_key(inputs)

                cached = await self.memo.lookup(cache_key, candidate_id=candidate_id)
                if cached is not None:
                    cache_hits += 1
                    outcomes.append(StageOutcome(stage.name, shard_id, cached, True, cache_key))
                    result = cached
                else:
                    result, spawns = await self._run_stage(path, stage, shard_id, seed)
                    subprocess_count += spawns
                    await self.memo.record(inputs, result, candidate_id=candidate_id)
                    outcomes.append(StageOutcome(stage.name, shard_id, result, False, cache_key))

                if result.status is EvalStatus.FAILED:
                    return CascadeResult(
                        stages=tuple(outcomes),
                        reached=reached,
                        ok=False,
                        terminal_failure=result,
                        subprocess_count=subprocess_count,
                        cache_hits=cache_hits,
                        wall_s=time.monotonic() - start,
                    )

        return CascadeResult(
            stages=tuple(outcomes),
            reached=reached,
            ok=True,
            terminal_failure=None,
            subprocess_count=subprocess_count,
            cache_hits=cache_hits,
            wall_s=time.monotonic() - start,
        )

    async def _run_stage(
        self, path: pathlib.Path, stage: StageSpec, shard_id: str, seed: int
    ) -> tuple[EvalResult, int]:
        """Run one stage, retrying infra failures. Returns (result, spawns)."""
        spawns = 0
        result: EvalResult | None = None
        for _attempt in range(self.retry_infra + 1):
            spawns += 1
            result = await self.runner.evaluate(
                candidate_path=path,
                evaluator_path=self.task.evaluator_path,
                stage=stage,
                shard_id=shard_id,
                seed=seed,
                evaluator_version=self.task.evaluator_version,
            )
            if not result.is_infra_failure:
                return result, spawns
        assert result is not None
        return result, spawns
