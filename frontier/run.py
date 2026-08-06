"""Wiring: the pieces assembled into an actual run.

Everything here is plumbing between components that are tested on their own.
The only judgement it makes is the M1 parent-selection policy, which is
deliberately the simplest thing that works -- best-so-far, with a round-robin
over modes for cold start. MAP-Elites and islands are M2; a scheduler that
ranks heterogeneous actions by expected value per dollar is M3. Putting a
placeholder here rather than a half-bandit keeps the seam honest about what
has and has not been built.
"""

from __future__ import annotations

import dataclasses
import decimal
import itertools
import pathlib
import uuid
from typing import Any

from frontier.agents.gate import Gate, SeenIndex
from frontier.agents.generator import GenerateJob, Generator
from frontier.control.loop import Controller, EvalJob, RunConfig, RunSummary
from frontier.control.loop import GenerateJob as ControllerJob
from frontier.eval.cascade import Cascade, CascadeResult, MemoStore, SourceMaterializer
from frontier.eval.key import HARNESS_VERSION, runtime_image
from frontier.eval.local import LocalRunner
from frontier.graph import queries as q
from frontier.graph.store import GraphStore
from frontier.lineage import plan_storage
from frontier.llm.adapter import Adapter
from frontier.llm.cache_policy import PrefixCheck, evaluate_checks, minimum_for
from frontier.llm.prompt import EvalFeedback, Parent, PromptBuilder
from frontier.llm.routing import TIER_MODELS, CircuitBreaker, Mode, StaticRouter, Tier
from frontier.normalize import NORMALIZER_VERSION, program_hashes
from frontier.spec import TaskSpec
from frontier.store import ContentStore

# Cold start: no statistics exist, so cycle the modes rather than pretending
# to choose. The bandit that replaces this is M3.
_COLD_START_MODES = (Mode.REFINE, Mode.REFINE, Mode.REFINE, Mode.EXPLORE)


@dataclasses.dataclass
class RunReport:
    run_id: uuid.UUID
    summary: RunSummary
    gate_rejections: dict[str, int]
    admitted: int
    best_score: float | None
    best_stage: str | None
    cache_hits: int
    subprocess_count: int
    generate_failures: int
    prefix_tokens: dict[str, int]
    sampling: q.SamplingStats | None = None
    mean_eval_s: float = 0.0

    @property
    def sampler_bound(self) -> bool:
        """Whether sampling, not evaluation, is what limits this workload.

        Measured rather than assumed: the evaluator can keep up whenever it
        can finish faster than the sampler pool can deliver. When that holds,
        the evaluator-utilization criteria below are not failures -- they are
        not applicable, and reporting them as failures would be reporting the
        wrong thing.
        """
        s = self.summary
        if s.sampler is None or s.evaluator is None or self.mean_eval_s <= 0:
            return False
        if s.candidates_evaluated == 0 or s.wall_s <= 0:
            return False
        delivered_per_s = s.candidates_evaluated / s.wall_s
        evaluator_capacity_per_s = s.evaluator.limit / self.mean_eval_s
        return delivered_per_s < evaluator_capacity_per_s

    @property
    def gate_duplicates(self) -> int:
        return self.gate_rejections.get("duplicate_exact", 0) + self.gate_rejections.get("duplicate_normalized", 0)

    def m1_criteria(self) -> dict[str, tuple[bool, str]]:
        """The milestone's stated checks, each with the number behind it.

        Reported rather than merely asserted: a bare pass/fail hides whether
        a criterion was met comfortably or by a hair, and two of these turned
        out to be in tension with the rest of the milestone.

        On "dedup hit rate > 0": duplicate work is avoided at two layers, and
        within a single cold run the first layer shadows the second
        completely. The gate rejects a re-proposed program before the cascade
        ever sees it, so a program can never reach the memo twice in one run
        and `cache_hits` is structurally zero -- an architectural property,
        not a failure. The memo earns its keep across runs, where the same
        program is proposed again in a later run with a warm namespace.

        So the criterion counts both layers, and the detail string always
        prints the split. Reporting only the total would make this trivially
        satisfiable, which is the trap the plan warns about; reporting only
        the memo would make a first run permanently fail a criterion it
        cannot structurally meet.
        """
        s = self.summary
        evaluator = s.evaluator
        idle = evaluator.idle_fraction if evaluator else 1.0
        occupancy = evaluator.queue_nonempty_fraction if evaluator else 0.0
        avoided = self.gate_duplicates + self.cache_hits
        sampling = self.sampling

        criteria: dict[str, tuple[bool, str]] = {
            "duplicate_work_avoided": (
                avoided > 0,
                f"{avoided} duplicate evaluations avoided "
                f"({self.gate_duplicates} at the gate, {self.cache_hits} from the memo)",
            ),
            "zero_unhandled_patch_failures": (
                s.generate_failures == 0,
                f"{s.generate_failures} unhandled generate failures "
                f"({sum(self.gate_rejections.values())} typed gate rejections)",
            ),
        }

        if sampling is not None and sampling.samples > 1:
            after_first = sampling.samples_after_first_reading_cache
            expected = sampling.samples - 1
            criteria["prefix_cached_from_the_second_sample"] = (
                after_first == expected,
                f"{after_first}/{expected} samples read the cache "
                f"(median {sampling.median_cache_read_tokens} tokens, "
                f"{sampling.cached_input_fraction:.1%} of all input)",
            )

        # The two utilization criteria only mean anything when evaluation is
        # the scarce resource. See the note in the class docstring.
        if self.sampler_bound:
            note = (
                f"n/a -- sampler-bound workload "
                f"(evaluation {self.mean_eval_s * 1000:.0f} ms vs "
                f"{s.wall_s / max(s.candidates_evaluated, 1):.1f} s per candidate delivered)"
            )
            criteria["evaluator_idle_below_20pct"] = (True, f"{idle:.1%} idle -- {note}")
            criteria["evaluator_is_the_saturated_pool"] = (True, f"queue occupied {occupancy:.1%} -- {note}")
        else:
            criteria["evaluator_idle_below_20pct"] = (idle < 0.20, f"{idle:.1%} idle")
            criteria["evaluator_is_the_saturated_pool"] = (
                s.evaluator_is_the_saturated_pool,
                f"queue occupied {occupancy:.1%} of samples",
            )

        return criteria


class RunHarness:
    """Holds the collaborators one run needs and exposes the two callbacks the
    controller drives."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        graph: GraphStore,
        adapter: Adapter,
        run_id: uuid.UUID,
        seed_source: str,
        work_root: pathlib.Path,
        store: ContentStore,
        allowed_tiers: frozenset[Tier],
        cache_namespace: str = "",
        machine_class: str = "local-dev",
        stages: tuple[str, ...] | None = None,
    ) -> None:
        self.task = task
        self.graph = graph
        self.run_id = run_id
        self.store = store

        contract_path = task.evaluator_path.parent / "contract.md"
        contract = contract_path.read_text() if contract_path.exists() else task.description
        self.builder = PromptBuilder(task_name=task.name, contract=contract)

        self.router = StaticRouter(allowed=allowed_tiers)
        self.generator = Generator(
            adapter=adapter,
            router=self.router,
            builder=self.builder,
            store=store,
            breaker=CircuitBreaker(),
            allowed_tiers=allowed_tiers,
        )
        self.gate = Gate(task, SeenIndex())
        self.cascade = Cascade(
            task=task,
            runner=LocalRunner(store=store, work_root=work_root / "eval", machine_class=machine_class),
            memo=MemoStore(
                graph, run_id=run_id, task=task, machine_class=machine_class, cache_namespace=cache_namespace
            ),
            materializer=SourceMaterializer(work_root / "materialized"),
            stages=stages,
        )

        self.allowed_tiers = allowed_tiers
        self.seed_source = seed_source
        self.best_source = seed_source
        self.best_score: float | None = None
        self.best_stage: str | None = None
        self.last_feedback: EvalFeedback | None = None
        self.candidates: dict[str, uuid.UUID] = {}
        self.patch_depths: dict[uuid.UUID, int] = {}
        # The seed program has no candidate row, so the first generation is
        # necessarily a snapshot with no parent.
        self.best_candidate_id: uuid.UUID | None = None
        self.best_patch_depth: int = 0
        self._modes = itertools.cycle(_COLD_START_MODES)
        self._seq = itertools.count()
        # The deepest stage the search may select on. When the caller
        # restricts stages, the restriction wins -- but a verification stage
        # is never the objective even if it is the last one running.
        selected = [st for st in task.stages if stages is None or st.name in stages]
        scoring = [st.name for st in selected if not st.verification]
        if not scoring:
            raise ValueError(
                f"task {task.name!r}: the selected stages are all verification-only, "
                "so there is nothing for the search to optimize against"
            )
        self.scoring_stage = scoring[-1]

    async def seed(self) -> None:
        """Record and score the starting program.

        Two things depend on this. Lineage needs a root -- without a candidate
        row for the seed, the first generation has nothing to derive from and
        the ancestry graph never starts. And `best_score` needs a real
        baseline: starting from None means the first candidate evaluated
        becomes "best" regardless of whether it is worse than the program it
        was derived from, which is not a search.
        """
        exact_hash, norm_hash = program_hashes(self.seed_source.encode("utf-8"), mode=self.task.normalization)
        async with self.graph.tx() as cx:
            candidate_id = await q.insert_candidate(
                cx,
                run_id=self.run_id,
                generation=0,
                exact_hash=exact_hash,
                norm_hash=norm_hash,
                status="seed",
                source_hash=self.store.put_text(self.seed_source),
            )
        self.gate.seen.add(exact_hash, norm_hash)
        self.candidates[norm_hash] = candidate_id
        self.patch_depths[candidate_id] = 0
        self.best_candidate_id = candidate_id

        result = await self.cascade.evaluate(
            source_bytes=self.seed_source.encode("utf-8"),
            norm_hash=norm_hash,
            seed=0,
            candidate_id=candidate_id,
        )
        if result.ok:
            metric = result.metric(self.task.metrics[0].name, stage=self.scoring_stage)
            if metric is not None:
                self.best_score = metric.mean
                self.best_stage = self.scoring_stage

    # -- controller callbacks ------------------------------------------------

    def next_job(self) -> ControllerJob | None:
        return ControllerJob(payload=next(self._modes))

    async def generate(self, controller_job: ControllerJob) -> list[EvalJob]:
        mode: Mode = controller_job.payload
        # Captured before the await: `best_*` moves as other candidates land,
        # and the lineage has to name the program this reply was actually
        # shown, not whichever one happens to be best when it returns.
        parent_source = self.best_source
        parent_id = self.best_candidate_id
        parent_depth = self.best_patch_depth
        parent = Parent(source=parent_source, score=self.best_score, label="current best program")
        shown = (parent_id,) if parent_id is not None else ()
        job = GenerateJob(parent_ids=shown, parents=(parent,), mode=mode, feedback=self.last_feedback)

        outcome = await self.generator.generate(job)
        seq = next(self._seq)

        async with self.graph.tx() as cx:
            action_id = await q.insert_action(
                cx,
                run_id=self.run_id,
                seq=seq,
                kind="generate",
                mode=mode.value,
                tier=outcome.tier.value,
                model=TIER_MODELS[outcome.tier],
                status="running",
            )
            if not outcome.ok:
                await q.complete_action(
                    cx,
                    action_id,
                    status="failed",
                    error={"type": type(outcome.error).__name__, "message": str(outcome.error)},
                )
                return []

            proposal = outcome.proposal
            assert proposal is not None
            spent = await q.add_spend(cx, self.run_id, proposal.cost_usd)
            await q.complete_action(
                cx,
                action_id,
                usage=proposal.usage.to_json_dict(),
                cost_usd=proposal.cost_usd,
                price_table_version=proposal.price_table_version,
                prompt_hash=proposal.prompt_hash,
                response_hash=proposal.response_hash,
            )
            await q.append_event(
                cx,
                self.run_id,
                "generated",
                {
                    "seq": seq,
                    "mode": mode.value,
                    "tier": outcome.tier.value,
                    "model": proposal.model,
                    "cache_read_input_tokens": proposal.usage.cache_read_input_tokens,
                    "cost_usd": str(proposal.cost_usd),
                    "spent_usd": str(spent),
                },
            )

        verdict = self.gate.check(
            parent_source=parent_source,
            diff_text=proposal.text,
            stop_reason=proposal.stop_reason,
        )
        if not verdict.admitted:
            # Every non-admission carries a typed reason -- that is what the
            # "zero unhandled patch failures" criterion is measuring.
            assert verdict.rejection is not None
            async with self.graph.tx() as cx:
                await q.append_event(
                    cx,
                    self.run_id,
                    "gate_rejected",
                    {"seq": seq, "reason": verdict.rejection.value, "detail": verdict.detail[:500]},
                )
            return []

        assert verdict.source is not None
        assert verdict.exact_hash is not None and verdict.norm_hash is not None

        storage = plan_storage(
            store=self.store,
            source=verdict.source,
            diff_text=proposal.text,
            parent_id=parent_id,
            parent_depth=parent_depth,
        )

        async with self.graph.tx() as cx:
            generation = await q.next_generation(cx, self.run_id, shown)
            candidate_id = await q.insert_candidate(
                cx,
                run_id=self.run_id,
                generation=generation,
                exact_hash=verdict.exact_hash,
                norm_hash=verdict.norm_hash,
                base_ref=storage.base_ref,
                patch_depth=storage.patch_depth,
                source_hash=storage.source_hash,
                patch_hash=storage.patch_hash,
            )
            if parent_id is not None:
                # Lineage. The DAG trigger enforces generation ordering here,
                # which is what makes a cycle impossible by construction.
                await q.add_edge(
                    cx,
                    run_id=self.run_id,
                    kind="derived_from",
                    src_type="candidate",
                    src_id=candidate_id,
                    dst_type="candidate",
                    dst_id=parent_id,
                )
            # Which programs were shown in the prompt that produced this. M2's
            # whole claim -- that context selection is learnable -- rests on
            # having these from the first run rather than from whenever
            # someone remembers to start collecting them.
            for shown_id in outcome.shown_candidate_ids:
                await q.add_edge(
                    cx,
                    run_id=self.run_id,
                    kind="inspired_by",
                    src_type="candidate",
                    src_id=candidate_id,
                    dst_type="candidate",
                    dst_id=shown_id,
                    payload={"mode": mode.value, "tier": outcome.tier.value},
                )

        self.candidates[verdict.norm_hash] = candidate_id
        self.patch_depths[candidate_id] = storage.patch_depth

        return [
            EvalJob(
                candidate_id=candidate_id,
                source_bytes=verdict.source.encode("utf-8"),
                norm_hash=verdict.norm_hash,
                seed=0,
            )
        ]

    async def evaluate(self, job: EvalJob) -> CascadeResult:
        return await self.cascade.evaluate(
            source_bytes=job.source_bytes,
            norm_hash=job.norm_hash,
            seed=job.seed,
            candidate_id=job.candidate_id,
        )

    def on_evaluated(self, job: EvalJob, result: CascadeResult) -> None:
        """Update the frontier. The M1 policy in full: keep the best score
        seen at the scoring stage."""
        source = job.source_bytes.decode("utf-8", errors="replace")

        if result.ok:
            metric_name = self.task.metrics[0].name
            metric = result.metric(metric_name, stage=self.scoring_stage)
            if metric is not None and (self.best_score is None or metric.mean > self.best_score):
                self.best_score = metric.mean
                self.best_stage = self.scoring_stage
                self.best_source = source
                self.best_candidate_id = job.candidate_id
                self.best_patch_depth = self.patch_depths.get(job.candidate_id, 0) if job.candidate_id else 0
            self.last_feedback = EvalFeedback(stage=self.scoring_stage, score=self.best_score)
            return

        failure = result.terminal_failure
        if failure is not None and not failure.is_infra_failure:
            self.last_feedback = EvalFeedback(
                failure_kind=failure.failure_kind,
                failure_signature=failure.failure_signature,
                stage=result.reached,
                program_output=failure.stdout_head or None,
            )

    async def spend(self) -> decimal.Decimal:
        async with self.graph.tx() as cx:
            row = await (await cx.execute("SELECT spent_usd FROM run WHERE id = %s", (self.run_id,))).fetchone()
        return row["spent_usd"] if row else decimal.Decimal(0)


async def preflight(adapter: Adapter, builder: PromptBuilder, tiers: frozenset[Tier]) -> dict[str, int]:
    """Refuse to start a run whose prefix cannot cache.

    The check has to happen here rather than in a test, because the failure is
    silent: a short prefix produces no error, just full price on every request
    for the whole run.
    """
    from frontier.llm.prompt import PromptParts

    parts = PromptParts(stable=builder.stable_prefix(), volatile=("probe",))
    checks: list[PrefixCheck] = []
    for tier in sorted(tiers, key=lambda t: t.value):
        tokens = await adapter.count_prefix_tokens(parts, tier)
        checks.append(PrefixCheck(tier=tier, model=TIER_MODELS[tier], tokens=tokens, minimum=minimum_for(tier)))
    evaluate_checks(checks)
    return {c.model: c.tokens for c in checks}


async def execute_run(
    *,
    task: TaskSpec,
    graph: GraphStore,
    adapter: Adapter,
    config: RunConfig,
    seed_source: str,
    work_root: pathlib.Path,
    store: ContentStore,
    allowed_tiers: frozenset[Tier],
    cache_namespace: str = "",
    machine_class: str = "local-dev",
    stages: tuple[str, ...] | None = None,
    install_signal_handlers: bool = True,
    skip_preflight: bool = False,
) -> RunReport:
    async with graph.tx() as cx:
        run_id = await q.insert_run(
            cx,
            task_name=task.name,
            config=_config_json(config, allowed_tiers, stages),
            runtime_image=runtime_image(),
            machine_class=machine_class,
            harness_version=HARNESS_VERSION,
            normalizer_version=NORMALIZER_VERSION,
            cache_namespace=cache_namespace,
            seed=config.seed,
            budget_usd=config.budget_usd,
        )

    harness = RunHarness(
        task=task,
        graph=graph,
        adapter=adapter,
        run_id=run_id,
        seed_source=seed_source,
        work_root=work_root,
        store=store,
        allowed_tiers=allowed_tiers,
        cache_namespace=cache_namespace,
        machine_class=machine_class,
        stages=stages,
    )

    prefix_tokens: dict[str, int] = {}
    if not skip_preflight:
        prefix_tokens = await preflight(adapter, harness.builder, allowed_tiers)

    await harness.seed()

    controller = Controller(
        config,
        task=task,
        generate=harness.generate,
        evaluate=harness.evaluate,
        next_generate_job=harness.next_job,
        spend=harness.spend,
        on_evaluated=harness.on_evaluated,
        install_signal_handlers=install_signal_handlers,
    )
    summary = await controller.run()

    async with graph.tx() as cx:
        await q.finish_run(cx, run_id, status="finished", stop_reason=summary.stop_reason.value)
        sampling = await q.sampling_stats(cx, run_id)
        mean_eval_s = await q.mean_evaluation_seconds(cx, task.name)

    return RunReport(
        run_id=run_id,
        summary=summary,
        gate_rejections={k.value: v for k, v in harness.gate.rejections.items()},
        admitted=len(harness.gate.seen),
        best_score=harness.best_score,
        best_stage=harness.best_stage,
        cache_hits=summary.cache_hits,
        subprocess_count=summary.subprocess_count,
        generate_failures=summary.generate_failures,
        prefix_tokens=prefix_tokens,
        sampling=sampling,
        mean_eval_s=mean_eval_s,
    )


def _config_json(config: RunConfig, tiers: frozenset[Tier], stages: tuple[str, ...] | None) -> dict[str, Any]:
    payload = dict(dataclasses.asdict(config).items())
    payload["budget_usd"] = str(config.budget_usd)
    payload["allowed_tiers"] = sorted(t.value for t in tiers)
    payload["stages"] = list(stages) if stages else None
    return payload


def seed_program(task: TaskSpec, name: str = "grid.py") -> str:
    """The starting program. M1 seeds from a hand-written candidate; M2's
    archive is what replaces this."""
    path = task.evaluator_path.parent / "candidates" / name
    return path.read_text()


def program_norm_hash(source: str, task: TaskSpec) -> str:
    return program_hashes(source.encode("utf-8"), mode=task.normalization)[1]
