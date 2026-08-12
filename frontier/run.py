"""Wiring: the pieces assembled into an actual run.

Everything here is plumbing between components that are tested on their own.
Through M1 the only judgement it made was parent selection, and that judgement
was the simplest thing that works: best-so-far, with a round-robin over modes
for cold start. M2 replaced "best-so-far" with an archive and a pluggable
`ContextRecipe` (`frontier.context`) -- selecting *which* programs a Generator
sees became a real decision, delegated rather than hardcoded here. M3 replaces
the round-robin itself: `next_job` asks a `DiscountedUCB` (`frontier.control.sched`)
which `(mode, tier)` arm to pull, by default falling back to the old rotation
and `StaticRouter` unchanged -- the bandit is opt-in (`--scheduler bandit`),
never the only path.
"""

from __future__ import annotations

import dataclasses
import decimal
import itertools
import pathlib
import random
import uuid
from collections.abc import Callable
from typing import Any

from frontier.agents.gate import Gate, SeenIndex
from frontier.agents.generator import GenerateJob, Generator
from frontier.archive import Admission, AdmissionKind, Archive, Elite, build_grid
from frontier.context import BestOnly, CellNeighbours, ContextRecipe, Selection
from frontier.control.loop import Controller, EvalJob, RunConfig, RunSummary
from frontier.control.loop import GenerateJob as ControllerJob
from frontier.control.sched import (
    ArchiveAdmissionVerifyPolicy,
    Arm,
    CostTracker,
    DiscountedUCB,
    ScheduledPick,
    VerifyPolicy,
    reward_for,
)
from frontier.eval.cascade import Cascade, CascadeResult, MemoStore, SourceMaterializer
from frontier.eval.key import HARNESS_VERSION, runtime_image
from frontier.eval.local import LocalRunner
from frontier.graph import queries as q
from frontier.graph.store import GraphStore
from frontier.lineage import materialize, plan_storage
from frontier.llm.adapter import Adapter, RateLimited
from frontier.llm.cache_policy import PrefixCheck, evaluate_checks, minimum_for
from frontier.llm.prompt import EvalFeedback, Parent, PromptBuilder
from frontier.llm.routing import TIER_MODELS, CircuitBreaker, Mode, StaticRouter, Tier
from frontier.normalize import NORMALIZER_VERSION, program_hashes
from frontier.spec import TaskSpec
from frontier.store import ContentStore
from frontier.types import MetricDirection

# Cold start: no statistics exist, so cycle the modes rather than pretending
# to choose. The bandit that replaces this is M3 -- and until PR4 wires it
# in, this rotation *is* mode selection, which is why RECOMBINE is in it:
# it needs to actually run somewhere before there is a bandit to learn it's
# worth running. DEBUG stays out; it needs the failure-retry loop (M4).
_COLD_START_MODES = (Mode.REFINE, Mode.REFINE, Mode.EXPLORE, Mode.RECOMBINE)

# Weakest to strongest. Used by plateau escalation, which wants the most
# capable tier the run is allowed rather than the one the bandit currently
# prefers -- the bandit's preference is what produced the plateau.
_TIER_STRENGTH = (Tier.CHEAP, Tier.MID, Tier.STRONG)


def _strongest(allowed: frozenset[Tier]) -> Tier:
    return max(allowed, key=_TIER_STRENGTH.index)


def _model_name(adapter: Adapter, tier: Tier) -> str:
    """Which model this adapter would use for `tier`.

    `TIER_MODELS` is Anthropic's table, so reading it directly recorded
    `claude-haiku-4-5` on every action of an xAI run -- an attribution bug
    that survives into `strategy_stats` and any cost analysis built on it.
    Adapters that serve other providers expose `model_for`; the fakes do
    not, and fall back to the table they are pretending to be.
    """
    model_for = getattr(adapter, "model_for", None)
    return model_for(tier) if callable(model_for) else TIER_MODELS[tier]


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
    archive_size: int = 0
    archive_occupancy: float = 0.0
    recipe: str = ""
    candidates_missing_cell_or_recipe: int = 0
    inspired_by_edges: int = 0
    recipe_children: int = 0
    scheduler: str = "static"
    arm_distribution: dict[str, int] = dataclasses.field(default_factory=dict)
    archive_admission_rate: float | None = None
    explore_floor_triggers: int = 0
    diversity_floor_triggers: int = 0
    verified_count: int = 0
    verify_failures: int = 0
    unresolved_bandit_actions: int = 0
    explore_spend_fraction: float | None = None
    arms_missing_from_strategy_stats: int = 0
    spent_at_target: decimal.Decimal | None = None
    candidates_at_target: int | None = None
    best_verified_score: float | None = None
    failure_family_repeated_rate: float | None = None
    failed_evaluations: int = 0
    # Cumulative transaction-seconds divided by wall-seconds. NOT a fraction:
    # concurrent workers hold overlapping transactions, so a busy run exceeds
    # 1.0 routinely (a 40-candidate fake run measures ~2.4). Useful as a
    # relative figure across runs, not as "percent of time spent in the graph".
    graph_overhead_fraction: float | None = None
    # Plateau telemetry. `longest_plateau` is reported even when escalation is
    # disabled, so a run can show whether it stalled without having to opt
    # into doing anything about it.
    plateau_escalations: int = 0
    longest_plateau: int = 0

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

    def m2_criteria(self) -> dict[str, tuple[bool, str]]:
        """`--assert-m2`'s checks: that the archive-driven mechanism actually
        ran and is attributable, not merely that it compiled. Cheap enough to
        compute on every run (see `execute_run`) rather than gating it behind
        the flag -- the flag only decides whether it is printed and asserted.
        """
        return {
            "archive_filled_more_than_one_cell": (
                self.archive_size > 1,
                f"{self.archive_size} cells occupied ({self.archive_occupancy:.1%})",
            ),
            "every_evaluated_candidate_has_a_cell_and_recipe": (
                self.candidates_missing_cell_or_recipe == 0,
                f"{self.candidates_missing_cell_or_recipe} successfully evaluated candidates missing a cell or recipe",
            ),
            "inspired_by_exceeds_admitted_candidates": (
                self.inspired_by_edges > self.admitted,
                f"{self.inspired_by_edges} inspired_by edges vs {self.admitted} admitted candidates",
            ),
            "recipe_attribution_has_children": (
                self.recipe_children > 0,
                f"{self.recipe_children} candidates attributed back to the recipe that produced them",
            ),
        }

    def m3_criteria(self) -> dict[str, tuple[bool, str]]:
        """`--assert-m3`'s checks. The first is the milestone's own stated
        validation criterion ([docs/plan.md:498](docs/plan.md:498)): "bandit
        converges to a non-uniform arm distribution on a task with a
        known-best mode." The rest are the logging contract that makes a
        converged distribution *auditable* rather than merely observed --
        every pull resolving to a reward, the explore floor's outcome (not
        just its intervention count) holding, and `strategy_stats` actually
        covering what was pulled.

        Meaningful primarily against a task with a real reward differential
        between arms, such as PR7's `ModeBiasedAdapter` or a live run --
        `--scheduler static` or a task where no mode is genuinely better
        will correctly show 0 pulls or a non-discriminating distribution,
        the same honesty `m1_criteria`/`m2_criteria` already practice.
        """
        dist = self.arm_distribution
        total_pulls = sum(dist.values())
        if len(dist) > 1 and total_pulls > 0:
            expected_share = 1.0 / len(dist)
            max_share = max(dist.values()) / total_pulls
            non_uniform = max_share > expected_share * 1.15
            distribution_detail = f"busiest arm {max_share:.1%} of {total_pulls} pulls vs {expected_share:.1%} uniform"
        else:
            non_uniform = False
            distribution_detail = f"{total_pulls} pulls across {len(dist)} arms -- too few to judge"

        explore_detail = (
            f"{self.explore_spend_fraction:.1%}" if self.explore_spend_fraction is not None else "n/a -- no spend yet"
        )

        return {
            "arm_distribution_is_non_uniform": (non_uniform, distribution_detail),
            "every_bandit_pull_resolved_to_a_reward": (
                self.unresolved_bandit_actions == 0,
                f"{self.unresolved_bandit_actions} generate actions carry a propensity but never resolved a reward",
            ),
            "explore_floor_was_honoured": (
                self.explore_spend_fraction is None or self.explore_spend_fraction >= 0.20,
                f"explore's spend share: {explore_detail}",
            ),
            "strategy_stats_covers_every_exercised_arm": (
                self.arms_missing_from_strategy_stats == 0,
                f"{self.arms_missing_from_strategy_stats} exercised arms have no strategy_stats row",
            ),
        }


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
        recipe: ContextRecipe | None = None,
        seed: int = 0,
        scheduler: DiscountedUCB | None = None,
        verify_policy: VerifyPolicy | None = None,
        no_memo: bool = False,
        target_metric: tuple[str, float] | None = None,
        plateau_patience: int | None = None,
        plateau_stop: int | None = None,
        max_consecutive_generate_errors: int = 8,
    ) -> None:
        self.task = task
        self.graph = graph
        self.run_id = run_id
        self.store = store

        # Defaults to BestOnly, which is exactly M1's best-so-far behaviour --
        # a task or run that never opts into a recipe sees no change.
        self.recipe = recipe if recipe is not None else BestOnly()
        self._rng = random.Random(seed)

        # None (the default, "--scheduler static") reproduces M1/M2 exactly:
        # next_job cycles _COLD_START_MODES and Generator's own StaticRouter
        # picks tier from mode alone. A bandit is opt-in and never the only
        # path -- see build_scheduler.
        self.scheduler = scheduler
        self.cost_tracker = CostTracker() if scheduler is not None else None
        # Bridges generate() (where an arm is picked and its cost is known)
        # to _register_result() (where, possibly many actions later, the
        # candidate's evaluation resolves and the reward becomes knowable).
        # Keyed by candidate_id and popped on use, mirroring patch_depths/
        # generations below.
        self._arm_of: dict[uuid.UUID, Arm] = {}
        self._action_of: dict[uuid.UUID, uuid.UUID] = {}
        self._cost_of: dict[uuid.UUID, decimal.Decimal] = {}
        # R2 (the archive's admission rate may be too sparse a reward):
        # measured, not assumed. Counts every candidate that reached
        # Archive.consider (self.result.ok, in-grid, metric present)
        # against how many of those were actually admitted.
        self._archive_considerations = 0
        self._archive_admissions = 0
        # The anti-collapse floors (docs/plan.md:387): reward-per-dollar
        # structurally favours cheap micro-refinements forever, so these two
        # reservations are checked before the bandit and override it.
        # _total_actions/_diversity_actions track the diversity floor's own
        # fraction directly (spend doesn't apply to it -- it's a per-action
        # quota, not a per-dollar one); the explore floor reads its fraction
        # from cost_tracker instead, since 25% of *spend* is the plan's
        # literal unit for it.
        self._total_actions = 0
        self._diversity_actions = 0
        self.explore_floor_triggers = 0
        self.diversity_floor_triggers = 0
        # Plateau escalation. `plateau_patience` is candidates-since-the-global-
        # best-moved, not since the last admission: a stalled search goes on
        # filling cells indefinitely, so admissions are exactly the wrong thing
        # to count. None disables escalation entirely.
        self.plateau_patience = plateau_patience
        self.plateau_stop = plateau_stop
        # Two counters, deliberately. `candidates_since_best` resets only on a
        # genuinely new global best, so it measures the real stall and is what
        # the stop and `longest_plateau` read. `_since_escalation` also resets
        # when an escalation fires, so escalations pace themselves without
        # masking the stall -- previously one counter served both, and every
        # escalation silently reset it, which under-reported run 1's 21-candidate
        # flat stretch as 11 and would have stopped a plateau stop from ever
        # triggering.
        self.candidates_since_best = 0
        self._since_escalation = 0
        self.longest_plateau = 0
        self.plateau_escalations = 0
        self.on_plateau_stop: Callable[[str], None] | None = None
        # Give-up. A permanently-failing adapter (rejected key, unknown
        # model) otherwise loops forever: the CircuitBreaker keeps
        # half-opening and re-tripping, no candidate is produced to count
        # against max_candidates, and nothing is spent to exhaust the
        # budget. Reset by any success, so transient rate limiting during a
        # long run cannot accumulate into a false stop.
        self.max_consecutive_generate_errors = max_consecutive_generate_errors
        self._consecutive_generate_errors = 0
        self.on_fatal: Callable[[str], None] | None = None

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

        self.allowed_tiers = allowed_tiers
        self.seed_source = seed_source
        self.last_feedback: EvalFeedback | None = None
        self.patch_depths: dict[uuid.UUID, int] = {}
        self.generations: dict[uuid.UUID, int] = {}
        # child -> the program that was actually patched to produce it. The
        # evolutionary lineage, which `base_ref` is not: base_ref is a storage
        # link and resets to None at every snapshot interval, so a chain
        # walked through it silently ends every 20 candidates.
        self.parents: dict[uuid.UUID, uuid.UUID] = {}
        self._modes = itertools.cycle(_COLD_START_MODES)
        self._seq = itertools.count()
        # The deepest stage the search may select on. When the caller
        # restricts stages, the restriction wins -- but a verification stage
        # is never the objective even if it is the last one running.
        selected = [st for st in task.stages if stages is None or st.name in stages]
        scoring = [st.name for st in selected if not st.verification]
        verification = [st.name for st in selected if st.verification]
        if not scoring:
            raise ValueError(
                f"task {task.name!r}: the selected stages are all verification-only, "
                "so there is nothing for the search to optimize against"
            )
        self.scoring_stage = scoring[-1]
        self.verification_stages = tuple(verification)

        runner = LocalRunner(
            store=store,
            work_root=work_root / "eval",
            machine_class=machine_class,
            required_symbols=task.required_symbols,
        )
        memo = MemoStore(
            graph,
            run_id=run_id,
            task=task,
            machine_class=machine_class,
            cache_namespace=cache_namespace,
            readable=False if no_memo else None,
        )
        materializer = SourceMaterializer(work_root / "materialized")
        self.verify_policy = verify_policy if verify_policy is not None else ArchiveAdmissionVerifyPolicy()
        self.verified_count = 0
        self.verify_failures = 0

        # M5's headline metric: dollars spent before first crossing a fixed
        # score bar. `target_metric` mirrors RunConfig's own field so a
        # caller sets it once; `_total_spend` is cached from add_spend's own
        # return value in generate() rather than tracked a second time,
        # since on_evaluated (where the crossing is actually detected) is
        # synchronous and cannot query the database itself.
        self.target_metric = target_metric
        self._total_spend = decimal.Decimal(0)
        self.spent_at_target: decimal.Decimal | None = None
        self.candidates_at_target: int | None = None
        # Set by execute_run once the Controller exists (RunHarness is built
        # first). None under any caller that never wires it, e.g. seed()'s
        # own registration path, or a caller with no interest in the target.
        self.on_target_reached: Callable[[], None] | None = None
        if scheduler is not None and verification:
            # `Cascade.__init__`'s own docstring named this gap: "which
            # candidates deserve held-out verification is a scheduler
            # question, and the scheduler is M3." The main cascade now runs
            # scoring stages only -- a later-stage failure can no longer sink
            # `CascadeResult.ok` for a candidate whose score was already
            # known good, which was silently possible before this (M2's live
            # run found exactly that pattern: an 'ok' scoring evaluation and
            # a 'failed' one on the same candidate, with no cell). Gated on
            # `scheduler is not None` rather than applying unconditionally:
            # `--scheduler static` must keep reproducing M1/M2's behaviour
            # exactly, and that includes a holdout failure sinking the whole
            # result -- changing it is new M3 policy, not a retroactive fix.
            self.cascade = Cascade(
                task=task, runner=runner, memo=memo, materializer=materializer, stages=tuple(scoring)
            )
            self.verify_cascade: Cascade | None = Cascade(
                task=task, runner=runner, memo=memo, materializer=materializer, stages=tuple(verification)
            )
        else:
            self.cascade = Cascade(task=task, runner=runner, memo=memo, materializer=materializer, stages=stages)
            self.verify_cascade = None

        # build_grid reads TaskSpec.scoring_stage, which is computed over
        # *all* of a task's stages -- not the possibly-narrower `selected`
        # above. Passing a task view restricted the same way keeps the two
        # scoring-stage computations from disagreeing when a run restricts
        # stages: without this, Grid could read a descriptor's value from a
        # stage this run never runs.
        self.grid = build_grid(dataclasses.replace(task, stages=tuple(selected)))
        self.archive = Archive(self.grid, task.metric_direction(task.metrics[0].name))

    @property
    def best_score(self) -> float | None:
        best = self.archive.best()
        return best.score if best is not None else None

    @property
    def best_stage(self) -> str | None:
        """The scoring stage, once the archive holds anything -- every
        archive member's score was necessarily read from this stage, since
        that is the only stage `Grid` reads descriptor values from."""
        return self.scoring_stage if self.archive.best() is not None else None

    @property
    def archive_admission_rate(self) -> float | None:
        """`None` before anything reached `Archive.consider` -- distinct from
        0.0, which would otherwise be indistinguishable from "considered
        many, admitted none." The bandit's reward is this rate scaled by
        cost; if it stays low across a real run, R2 is confirmed and the
        reward needs a denser signal blended in (M3's own risk note)."""
        if self._archive_considerations == 0:
            return None
        return self._archive_admissions / self._archive_considerations

    async def seed(self) -> None:
        """Record and score the starting program.

        Two things depend on this. Lineage needs a root -- without a candidate
        row for the seed, the first generation has nothing to derive from and
        the ancestry graph never starts. And the archive needs a real
        baseline: an empty archive means the first candidate evaluated
        becomes "best" regardless of whether it is worse than the program it
        was derived from, which is not a search. The seed is a legitimate
        archive member in its own right, not a special case -- it goes
        through the same registration path as every later candidate.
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
        self.patch_depths[candidate_id] = 0
        self.generations[candidate_id] = 0

        result = await self.cascade.evaluate(
            source_bytes=self.seed_source.encode("utf-8"),
            norm_hash=norm_hash,
            seed=0,
            candidate_id=candidate_id,
        )
        await self._register_result(
            candidate_id=candidate_id, norm_hash=norm_hash, source=self.seed_source, result=result
        )
        # _check_target is otherwise only reached via on_evaluated, which the
        # Controller never calls for the seed -- covered here directly so a
        # target already met by the starting program is not silently missed.
        if result.ok:
            metric = result.metric(self.task.metrics[0].name, stage=self.scoring_stage)
            if metric is not None:
                self._check_target(metric.name, metric.mean)

    async def resume(self) -> None:
        """Rebuild the in-memory state `seed()` would otherwise establish,
        for a run whose process restarted. Called instead of `seed()`, never
        alongside it -- reseeding an existing run would insert a second root
        candidate the lineage never asked for.

        Two things need rebuilding, both derivable from what a run already
        persisted: the gate's dedup index (from every candidate's hashes, so
        a resumed run does not re-propose what the gate already rejected),
        and the archive (from `archive_rows` -- one query, not a candidate
        by candidate replay -- with each elite's source reconstructed
        through the same `materialize` that already round-trips lineage in
        production).

        `reclaim_expired_leases` lives here too. It is a no-op against
        `generate()`'s own action-status writes, which never set a lease --
        that machinery belongs to the queue-and-worker model `claim_ready_actions`
        exists for, not the in-process controller this harness drives.
        Called anyway so a worker pool adopting leases later gets crash
        recovery for free on resume, rather than it being added later.

        A third thing rebuilds when a scheduler is active: its bandit state,
        replayed in the order the pulls actually happened
        (`scheduler_history`, ordered by `seq`) so discounting decays exactly
        as if the process had never restarted. `CostTracker`'s running means
        are replayed alongside it, since `reward_for`'s normalization depends
        on them being primed before the run continues.
        """
        direction = self.task.metric_direction(self.task.metrics[0].name)
        async with self.graph.tx() as cx:
            await q.reclaim_expired_leases(cx, self.run_id)
            pairs = await q.candidate_hashes(cx, self.run_id)
            rows = await q.archive_rows(
                cx,
                self.run_id,
                task_name=self.task.name,
                metric=self.task.metrics[0].name,
                stage=self.scoring_stage,
                direction=direction,
            )
            for exact_hash, norm_hash in pairs:
                self.gate.seen.add(exact_hash, norm_hash)
            for row in rows:
                source = await materialize(cx, self.store, row.candidate_id)
                self.archive.consider(
                    Elite(
                        candidate_id=row.candidate_id,
                        norm_hash=row.norm_hash,
                        source=source,
                        score=row.score,
                        cell=row.cell,
                        generation=row.generation,
                        patch_depth=row.patch_depth,
                    )
                )
            if self.scheduler is not None:
                history = await q.scheduler_history(cx, self.run_id)
                for record in history:
                    arm = Arm(Mode(record.mode), Tier(record.tier))
                    if self.cost_tracker is not None:
                        self.cost_tracker.record(arm, record.cost_usd)
                    self.scheduler.update(arm, reward=record.reward)

    async def _register_result(
        self, *, candidate_id: uuid.UUID, norm_hash: str, source: str, result: CascadeResult
    ) -> bool:
        """Persist a candidate's grid cell and, if it has one, admit it to the
        archive -- then, if this candidate came from a scheduled pull, feed
        the outcome back to the bandit. Shared by `seed` and `evaluate`: the
        seed is a real archive member, but it never went through `generate`,
        so it never entered `_arm_of` and the reward step below is a no-op
        for it. Returns whether the candidate was admitted, which `evaluate`
        also needs to hand to `VerifyPolicy`.

        Lives here rather than in `on_evaluated` because `on_evaluated` is
        synchronous: the Controller calls it inline from its completion
        handler, so it cannot reach the database. `evaluate` is already async
        and already holds both the result and the candidate id.

        Restructured from M2's early-return shape so every path -- including
        "evaluation failed outright" -- still reaches the reward step below
        with `admitted=False` rather than skipping it. A candidate that fails
        is exactly the outcome the bandit most needs to see; an early return
        here would silently withhold it.
        """
        admission = Admission(AdmissionKind.REJECTED)
        if result.ok:
            cell = self.grid.cell_for(result)
            if cell is not None:
                metric = result.metric(self.task.metrics[0].name, stage=self.scoring_stage)
                if metric is not None:
                    values = self.grid.values_for(result) or {}
                    async with self.graph.tx() as cx:
                        await q.set_candidate_features(cx, candidate_id, {"cell": list(cell), "descriptors": values})

                    self._archive_considerations += 1
                    admission = self.archive.consider(
                        Elite(
                            candidate_id=candidate_id,
                            norm_hash=norm_hash,
                            source=source,
                            score=metric.mean,
                            cell=cell,
                            generation=self.generations.get(candidate_id, 0),
                            patch_depth=self.patch_depths.get(candidate_id, 0),
                        )
                    )
                    if admission:
                        self._archive_admissions += 1

        # Plateau tracking: only advancing the global best counts as progress.
        # Filling cells is useful but is exactly what a stalled search keeps
        # doing while the frontier stays put, so counting admissions here
        # would hide the stall this is meant to detect.
        if admission.kind is AdmissionKind.NEW_BEST:
            self.candidates_since_best = 0
            self._since_escalation = 0
        else:
            self.candidates_since_best += 1
            self._since_escalation += 1
            self.longest_plateau = max(self.longest_plateau, self.candidates_since_best)
            if (
                self.plateau_stop is not None
                and self.candidates_since_best >= self.plateau_stop
                and self.on_plateau_stop is not None
            ):
                self.on_plateau_stop(
                    f"{self.candidates_since_best} candidates with no new best (best {self.best_score})"
                )

        if self.scheduler is not None and candidate_id in self._arm_of:
            arm = self._arm_of.pop(candidate_id)
            action_id = self._action_of.pop(candidate_id)
            cost = self._cost_of.pop(candidate_id)
            reference = self.cost_tracker.reference() if self.cost_tracker is not None else None
            reward = reward_for(admission=admission, action_cost=cost, reference_cost=reference)
            self.scheduler.update(arm, reward=reward)
            async with self.graph.tx() as cx:
                await q.set_action_reward(cx, action_id, reward)

        return bool(admission)

    def _explore_floor_triggered(self) -> bool:
        """True when EXPLORE has taken under 25% of spend so far. Read from
        `cost_tracker` rather than a separate counter: it already accumulates
        exactly this per-arm cost data for `reward_for`'s normalization, and
        a spend-based floor needs spend, not action counts.
        """
        if self.cost_tracker is None:
            return False
        total = self.cost_tracker.total()
        if total <= 0:
            return False
        return self.cost_tracker.total_for_mode(Mode.EXPLORE) / total < decimal.Decimal("0.25")

    def _diversity_floor_triggered(self) -> bool:
        """True when under 25% of actions so far have been aimed at an
        under-filled cell, *and* the archive actually has one to aim at --
        forcing a diversity pick into a fully-occupied archive would have
        nothing to accomplish.
        """
        if not self.archive.underfilled():
            return False
        if self._total_actions == 0:
            return False
        return self._diversity_actions / self._total_actions < 0.25

    # -- controller callbacks ------------------------------------------------

    def _ancestors(self, candidate_id: uuid.UUID) -> set[uuid.UUID]:
        """Every program this one descends from, nearest first.

        Walks `self.parents`, which records the program actually patched.
        Depth-capped and cycle-guarded: the DAG cannot contain a cycle by
        construction (a child always outranks its parent by generation), but
        a bug upstream should degrade to a short walk rather than hang the
        sampler.
        """
        seen: set[uuid.UUID] = set()
        cursor = self.parents.get(candidate_id)
        while cursor is not None and cursor not in seen and len(seen) < 200:
            seen.add(cursor)
            cursor = self.parents.get(cursor)
        return seen

    def lineage_distance(self, a: uuid.UUID, b: uuid.UUID) -> float:
        """How unrelated two programs are, in [0, 1].

        Jaccard distance over ancestor sets: 0 when they share every
        ancestor, 1 when they share none. This is the graph-native answer to
        the question islands answer by partitioning the population -- and it
        measures the thing that actually collapsed. The last live run held
        eight of sixteen archive cells during its flat stretch while every
        candidate was a variation of one hex-lattice approach: cell
        coordinates describe a solution's *shape*, ancestry describes where
        its *idea* came from.

        Two programs with no recorded parent share nothing and no ancestors
        at all; they read as maximally distant, which is right -- an
        independent origin is exactly what an escalation is looking for.
        """
        # Each program counts as part of its own lineage. Without that,
        # Jaccard over strict ancestors cannot tell a parent from a cousin at
        # the same depth -- both have the identical ancestor set -- and
        # "descends directly from" stops registering as relatedness at all.
        anc_a = {a} | self._ancestors(a)
        anc_b = {b} | self._ancestors(b)
        union = anc_a | anc_b
        if not union:
            return 1.0
        return 1.0 - (len(anc_a & anc_b) / len(union))

    def _lineage_distant_selection(self) -> Selection | None:
        """The elite whose ancestry diverges earliest from the current best.

        What an escalation patches instead of the incumbent. Showing the
        model the best program and asking for something structurally
        different is self-defeating: the best program *is* the anchor. This
        hands it the furthest-removed line of attack the run has found, and
        its neighbours for context.
        """
        best = self.archive.best()
        elites = self.archive.elites()
        if best is None or len(elites) < 2:
            return None
        others = [e for e in elites if e.candidate_id != best.candidate_id]
        if not others:
            return None
        base = max(others, key=lambda e: self.lineage_distance(e.candidate_id, best.candidate_id))
        context = tuple(self.archive.neighbours(base.cell, radius=1))[:2]
        return Selection(base=base, context=context, recipe="lineage_distant")

    def _plateau_triggered(self) -> bool:
        """True when the global best has not moved for `plateau_patience`
        candidates.

        Distinct from the explore floor, which is a *static* spend
        reservation applied uniformly whether the search is racing ahead or
        completely stuck. This one responds to the search actually stalling,
        which is the only point at which paying for the strongest tier is
        clearly worth it rather than a uniform tax on every candidate.
        """
        if self.plateau_patience is None or self.scheduler is None:
            return False
        return self._since_escalation >= self.plateau_patience

    def next_job(self) -> ControllerJob | None:
        if self.scheduler is not None:
            # Checked before the explore floor: a stalled search needs the
            # stronger intervention, and escalation already forces EXPLORE,
            # so the floor would be satisfied by it anyway.
            if self._plateau_triggered():
                self.plateau_escalations += 1
                # Reset the *escalation* counter only: otherwise every
                # subsequent candidate stays over the threshold and the run
                # escalates forever instead of giving the wild swing a chance
                # to land. The stall counter keeps running, so escalating does
                # not hide the plateau from the stop or from the report.
                self._since_escalation = 0
                arm = Arm(Mode.EXPLORE, _strongest(self.allowed_tiers))
                return ControllerJob(payload=ScheduledPick(arm, 1.0, forced=True, escalated=True))
            if self._explore_floor_triggered():
                self.explore_floor_triggers += 1
                arm = self.scheduler.select_for_mode(Mode.EXPLORE)
                return ControllerJob(payload=ScheduledPick(arm, 1.0, forced=True))
            arm, propensity = self.scheduler.select(self._rng)
            return ControllerJob(payload=ScheduledPick(arm, propensity))
        return ControllerJob(payload=next(self._modes))

    async def generate(self, controller_job: ControllerJob) -> list[EvalJob]:
        payload = controller_job.payload
        escalated = False
        if isinstance(payload, ScheduledPick):
            mode, tier, propensity, explore_forced = (
                payload.arm.mode,
                payload.arm.tier,
                payload.propensity,
                payload.forced,
            )
            escalated = payload.escalated
        else:
            mode, tier, propensity, explore_forced = payload, None, None, False

        self._total_actions += 1
        diversity_forced = self.scheduler is not None and self._diversity_floor_triggered()
        if diversity_forced:
            self.diversity_floor_triggers += 1
            self._diversity_actions += 1
        # Overrides self.recipe for this one call only -- CellNeighbours is
        # already weighted toward sparse regions (frontier.context), which is
        # the existing M2 machinery the plan says to reuse here rather than
        # building a second recipe that reads Archive.underfilled() directly.
        #
        # An escalated pick widens the radius on top of that: the whole point
        # of escalating is to show the model more of the space than the
        # setting that produced the plateau did.
        if escalated:
            recipe: ContextRecipe = CellNeighbours(radius=2)
        elif diversity_forced:
            recipe = CellNeighbours()
        else:
            recipe = self.recipe

        feedback = self.last_feedback
        if escalated:
            # An escalation replaces the anchor as well as the mode. Asking
            # for a structurally different idea while showing the incumbent
            # is self-defeating -- the incumbent is what the model anchors
            # on, and two escalations in the last live run changed nothing.
            distant = self._lineage_distant_selection()
            stalled = dataclasses.replace(
                feedback if feedback is not None else EvalFeedback(),
                stalled_for=self.candidates_since_best,
                stalled_best=self.best_score,
            )
            feedback = stalled

        # Captured before the await: the archive moves as other candidates
        # land, and the lineage has to name the programs this reply was
        # actually shown, not whichever happen to be in the archive when it
        # returns.
        selection = (
            distant if escalated and distant is not None else recipe.select(self.archive, mode=mode, rng=self._rng)
        )
        if selection is not None:
            parent_source = selection.base.source
            parent_id: uuid.UUID | None = selection.base.candidate_id
            parent_depth = selection.base.patch_depth
            parents = selection.to_parents()
            shown = selection.parent_ids
            recipe_name = selection.recipe
        else:
            # The archive has nothing yet -- the seed candidate failed to
            # evaluate, or its result was missing a declared descriptor.
            # Fall back to the seed program with no context, so a run can
            # still make progress rather than stalling forever with every
            # recipe returning None.
            parent_source = self.seed_source
            parent_id = None
            parent_depth = 0
            parents = (Parent(source=parent_source, score=None, label="program to edit"),)
            shown = ()
            recipe_name = "seed_fallback"

        job = GenerateJob(parent_ids=shown, parents=parents, mode=mode, feedback=feedback, tier=tier)

        outcome = await self.generator.generate(job)
        seq = next(self._seq)
        # The arm actually pulled, not the one requested: a CircuitBreaker
        # can shed the scheduler's chosen tier to a working one, and reward
        # attribution has to credit what really happened, not the intent --
        # which is also what ends up in the action.tier column below.
        arm = Arm(mode, outcome.tier) if self.scheduler is not None else None

        async with self.graph.tx() as cx:
            action_id = await q.insert_action(
                cx,
                run_id=self.run_id,
                seq=seq,
                kind="generate",
                mode=mode.value,
                tier=outcome.tier.value,
                model=_model_name(self.generator.adapter, outcome.tier),
                status="running",
                parent_candidate_id=parent_id,
                context_recipe=recipe_name,
                propensity=propensity,
            )
            if not outcome.ok:
                await q.complete_action(
                    cx,
                    action_id,
                    status="failed",
                    error={"type": type(outcome.error).__name__, "message": str(outcome.error)},
                )
                if self.scheduler is not None and arm is not None:
                    # Nothing was billed -- an adapter error before any
                    # reply -- so there is no cost to feed the tracker, but
                    # the pull still happened and the bandit needs to know
                    # it produced nothing.
                    self.scheduler.update(arm, reward=0.0)
                    await q.set_action_reward(cx, action_id, 0.0)
                # Only non-retryable failures count toward giving up, and
                # a retryable one is *ignored* rather than resetting the
                # count. Both halves are load-bearing. Counting RateLimited
                # killed a healthy run at 18 candidates: a few slow replies
                # tripped the CircuitBreaker, and once open it answers every
                # further call with an instant 'every allowed tier is
                # circuit-broken' -- itself a RateLimited -- so the cascade
                # reached the ceiling in seconds. But *resetting* on it is
                # equally wrong: that same breaker verdict would then clear
                # the count forever, and a genuinely dead adapter (rejected
                # key) would never stop at all. Ignoring leaves real errors
                # accumulating while transient noise neither helps nor hurts;
                # only a successful generate clears the count.
                if not isinstance(outcome.error, RateLimited):
                    self._consecutive_generate_errors += 1
                if self._consecutive_generate_errors >= self.max_consecutive_generate_errors and self.on_fatal:
                    self.on_fatal(
                        f"{self._consecutive_generate_errors} consecutive generate failures, last: "
                        f"{type(outcome.error).__name__}: {outcome.error}"
                    )
                return []
            self._consecutive_generate_errors = 0

            proposal = outcome.proposal
            assert proposal is not None
            if self.scheduler is not None and arm is not None and self.cost_tracker is not None:
                # Real, billed cost -- recorded regardless of what the gate
                # decides next, since the money is spent either way.
                self.cost_tracker.record(arm, proposal.cost_usd)
            spent = await q.add_spend(cx, self.run_id, proposal.cost_usd)
            # Cached so the synchronous on_evaluated callback -- which cannot
            # reach the database itself -- can read "total spend so far"
            # without a second, duplicate running total kept only in memory.
            self._total_spend = spent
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
                    "explore_floor_forced": explore_forced,
                    "diversity_floor_forced": diversity_forced,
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
                if self.scheduler is not None and arm is not None:
                    # No candidate will ever exist for this pull -- reward it
                    # now rather than leaving it to be resolved later, since
                    # nothing downstream will ever call _register_result for it.
                    self.scheduler.update(arm, reward=0.0)
                    await q.set_action_reward(cx, action_id, 0.0)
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
            # Points the action back at what it produced -- recipe_attribution
            # walks this to find which recipe (recorded on the action, not the
            # candidate) is responsible for a given child.
            await q.link_action_candidate(cx, action_id, candidate_id)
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
            # Which programs were shown in the prompt that produced this --
            # every one `selection` named, base and context alike, since
            # `shown` (== outcome.shown_candidate_ids, set verbatim by the
            # Generator) came from `selection.parent_ids` above.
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
            if mode is Mode.RECOMBINE and selection is not None:
                # Distinct from `inspired_by`, which every mode writes for
                # every shown program: `combines` marks specifically which
                # of them this diff was asked to merge from, queryable
                # without joining back to the producing action's mode. The
                # DAG trigger enforces the same generation-strictly-increases
                # constraint it does for `derived_from`; `next_generation`
                # above was already computed over every shown id (base and
                # context alike), so that constraint already holds here too.
                for elite in selection.context:
                    await q.add_edge(
                        cx,
                        run_id=self.run_id,
                        kind="combines",
                        src_type="candidate",
                        src_id=candidate_id,
                        dst_type="candidate",
                        dst_id=elite.candidate_id,
                    )

        self.patch_depths[candidate_id] = storage.patch_depth
        self.generations[candidate_id] = generation
        if parent_id is not None:
            self.parents[candidate_id] = parent_id
        if self.scheduler is not None and arm is not None:
            # This candidate's outcome is not knowable until it evaluates --
            # possibly many actions later -- so the reward step in
            # _register_result looks these three back up by candidate_id.
            self._arm_of[candidate_id] = arm
            self._action_of[candidate_id] = action_id
            self._cost_of[candidate_id] = proposal.cost_usd

        return [
            EvalJob(
                candidate_id=candidate_id,
                source_bytes=verdict.source.encode("utf-8"),
                norm_hash=verdict.norm_hash,
                seed=0,
            )
        ]

    async def evaluate(self, job: EvalJob) -> CascadeResult:
        """Runs the scoring-only cascade (`self.cascade`, restricted to
        non-verification stages whenever `verify_cascade` exists) and
        returns *that* result -- `on_evaluated` and the Controller's own
        bookkeeping both read it, and neither should see a result that a
        held-out failure could sink for a candidate that scored fine.

        Verification, when it runs, happens after and is a side effect
        recorded only in `verified_count`/`verify_failures` -- not merged
        into the returned `CascadeResult`, which stays about scoring.
        """
        result = await self.cascade.evaluate(
            source_bytes=job.source_bytes,
            norm_hash=job.norm_hash,
            seed=job.seed,
            candidate_id=job.candidate_id,
        )
        admitted = False
        if job.candidate_id is not None:
            source = job.source_bytes.decode("utf-8", errors="replace")
            admitted = await self._register_result(
                candidate_id=job.candidate_id, norm_hash=job.norm_hash, source=source, result=result
            )

        if (
            self.verify_cascade is not None
            and job.candidate_id is not None
            and self.verify_policy.should_verify(admitted=admitted, result=result)
        ):
            # Runs inside the same evaluator-pool slot as a second
            # Cascade.evaluate call -- promoting verify to its own queued
            # action belongs with claim_ready_actions (already written,
            # still unused by this in-process controller), which needs more
            # than one worker to matter (M4/M5).
            verify_result = await self.verify_cascade.evaluate(
                source_bytes=job.source_bytes,
                norm_hash=job.norm_hash,
                seed=job.seed,
                candidate_id=job.candidate_id,
            )
            self.verified_count += 1
            if not verify_result.ok:
                self.verify_failures += 1

        return result

    def on_evaluated(self, job: EvalJob, result: CascadeResult) -> None:
        """Track feedback for the next DEBUG-mode attempt.

        Parent selection and archive admission both moved to `evaluate`,
        which is async and can reach the database; `on_evaluated` stays
        synchronous (the Controller calls it inline from its completion
        handler) and does only in-memory bookkeeping.

        The feedback is this candidate's own outcome, not the running best --
        a deliberate change from M1, where the two were the same thing because
        the only candidate ever evaluated against was the running best. Under
        a recipe that shows several programs, "the global best just improved"
        is a different fact from "the program you just tried scored X", and a
        DEBUG attempt needs the latter.
        """
        if result.ok:
            metric = result.metric(self.task.metrics[0].name, stage=self.scoring_stage)
            duration_s, timeout_s = self._scoring_stage_timing(result)
            self.last_feedback = EvalFeedback(
                stage=self.scoring_stage,
                score=metric.mean if metric else None,
                duration_s=duration_s,
                timeout_s=timeout_s,
            )
            if metric is not None:
                self._check_target(metric.name, metric.mean)
            return

        failure = result.terminal_failure
        if failure is not None and not failure.is_infra_failure:
            self.last_feedback = EvalFeedback(
                failure_kind=failure.failure_kind,
                failure_signature=failure.failure_signature,
                stage=result.reached,
                program_output=failure.stdout_head or None,
            )

    def _scoring_stage_timing(self, result: CascadeResult) -> tuple[float | None, float | None]:
        """How long the scoring stage ran, and what it was allowed.

        Read from the scoring stage specifically rather than `result.wall_s`,
        which sums the whole cascade -- the screening stages run a different
        instance under a different limit, so their time says nothing about
        whether the scored run used its budget.

        A cached outcome still carries the duration measured when it was first
        evaluated, which remains the right answer: it is how long this program
        takes, not how long we spent finding that out.
        """
        for outcome in result.stages:
            if outcome.stage != self.scoring_stage:
                continue
            try:
                timeout_s = self.task.stage(outcome.stage).timeout_s
            except KeyError:
                return None, None
            return outcome.result.duration_s, timeout_s
        return None, None

    def _check_target(self, metric_name: str, value: float) -> None:
        """M5's headline metric: dollars spent before first crossing a fixed
        score bar. Captured at the moment of crossing, not derived from final
        state afterward -- a run that later regresses past the bar still
        recorded when it got there first.

        Synchronous and DB-free by construction: `spent_at_target` reads
        `_total_spend`, cached in `generate()` from `add_spend`'s own return
        value, and `candidates_at_target` reads `len(self.gate.seen)`, both
        already in memory. `on_evaluated` cannot await a query itself.
        """
        if self.target_metric is None or self.spent_at_target is not None:
            return
        name, threshold = self.target_metric
        if name != metric_name:
            return
        direction = self.task.metric_direction(name)
        reached = value >= threshold if direction is MetricDirection.MAXIMIZE else value <= threshold
        if not reached:
            return
        self.spent_at_target = self._total_spend
        self.candidates_at_target = len(self.gate.seen)
        if self.on_target_reached is not None:
            self.on_target_reached()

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


async def _check_resumable(graph: GraphStore, run_id: uuid.UUID, *, task: TaskSpec) -> str:
    """Refuse to resume a run under conditions it was not run under.

    A resume that silently proceeded despite a changed runtime image,
    normalizer, or harness version would be a new run wearing the old one's
    name -- its candidates would be compared against a memo keyed by
    assumptions that no longer hold. Returns the cache_namespace to continue
    under, which is the resumed run's own rather than anything the caller
    passed.
    """
    async with graph.tx() as cx:
        row = await q.get_run(cx, run_id)
    if row is None:
        raise ValueError(f"no such run: {run_id}")
    if row.task_name != task.name:
        raise ValueError(f"run {run_id} was task {row.task_name!r}, not {task.name!r}")
    mismatches = {
        "runtime_image": (row.runtime_image, runtime_image()),
        "harness_version": (row.harness_version, HARNESS_VERSION),
        "normalizer_version": (row.normalizer_version, NORMALIZER_VERSION),
    }
    bad = {k: v for k, v in mismatches.items() if v[0] != v[1]}
    if bad:
        detail = ", ".join(f"{k} was {old!r}, now {new!r}" for k, (old, new) in bad.items())
        raise ValueError(f"run {run_id} cannot be resumed under different conditions: {detail}")
    return row.cache_namespace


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
    recipe: ContextRecipe | None = None,
    install_signal_handlers: bool = True,
    skip_preflight: bool = False,
    resume_run_id: uuid.UUID | None = None,
    scheduler: DiscountedUCB | None = None,
    verify_policy: VerifyPolicy | None = None,
    no_memo: bool = False,
    ablation_label: str | None = None,
    plateau_patience: int | None = None,
    plateau_stop: int | None = None,
    max_consecutive_generate_errors: int = 8,
) -> RunReport:
    recipe_name = recipe.name if recipe is not None else BestOnly.name
    scheduler_name = "bandit" if scheduler is not None else "static"

    if resume_run_id is not None:
        run_id = resume_run_id
        # The resumed run's own cache_namespace wins over whatever the caller
        # passed -- the memo's cache key is namespaced by it, and continuing
        # under a different one would silently stop deduplicating against
        # everything the run already evaluated.
        cache_namespace = await _check_resumable(graph, resume_run_id, task=task)
    else:
        async with graph.tx() as cx:
            run_id = await q.insert_run(
                cx,
                task_name=task.name,
                config=_config_json(
                    config, allowed_tiers, stages, recipe_name, scheduler_name, no_memo, ablation_label
                ),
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
        recipe=recipe,
        seed=config.seed,
        scheduler=scheduler,
        verify_policy=verify_policy,
        no_memo=no_memo,
        target_metric=config.target_metric,
        plateau_patience=plateau_patience,
        plateau_stop=plateau_stop,
        max_consecutive_generate_errors=max_consecutive_generate_errors,
    )

    prefix_tokens: dict[str, int] = {}
    if not skip_preflight:
        prefix_tokens = await preflight(adapter, harness.builder, allowed_tiers)

    if resume_run_id is not None:
        await harness.resume()
    else:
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
    # Set after construction (RunHarness exists before Controller does) --
    # the one wiring StopReason.TARGET_REACHED was missing since M1 declared
    # it. note_target_reached is a plain flag flip, so this needs no
    # database access on either side of the call.
    harness.on_target_reached = controller.note_target_reached
    harness.on_fatal = controller.note_fatal
    harness.on_plateau_stop = controller.note_plateau
    if harness.spent_at_target is not None:
        # The seed itself already met the target, checked before the
        # Controller existed to be told -- tell it now so the run doesn't
        # spend anything further chasing a bar already cleared.
        controller.note_target_reached()
    summary = await controller.run()

    metric = task.metrics[0].name
    async with graph.tx() as cx:
        await q.finish_run(cx, run_id, status="finished", stop_reason=summary.stop_reason.value)
        sampling = await q.sampling_stats(cx, run_id)
        mean_eval_s = await q.mean_evaluation_seconds(cx, task.name)
        health = await q.archive_health(cx, run_id, task_name=task.name, stage=harness.scoring_stage)
        recipe_stats = await q.recipe_attribution(
            cx,
            run_id=run_id,
            task_name=task.name,
            metric=metric,
            stage=harness.scoring_stage,
            direction=task.metric_direction(metric),
        )
        bandit = await q.bandit_health(cx, run_id)
        strategy_rows = await q.strategy_stats(
            cx,
            run_id=run_id,
            task_name=task.name,
            metric=metric,
            stage=harness.scoring_stage,
            direction=task.metric_direction(metric),
        )
        verified_score = None
        if harness.verification_stages:
            verified_score = await q.best_verified_score(
                cx,
                run_id,
                task_name=task.name,
                metric=metric,
                stage=harness.verification_stages[-1],
                direction=task.metric_direction(metric),
            )
        failure_stats = await q.failure_family_rate(cx, run_id)

    exercised_arms = set(scheduler.distribution()) if scheduler is not None else set()
    covered_arms = {(row.mode, row.tier) for row in strategy_rows}
    missing_arms = sum(1 for arm in exercised_arms if (arm.mode.value, arm.tier.value) not in covered_arms)
    graph_overhead_fraction = graph.cumulative_tx_s / summary.wall_s if summary.wall_s > 0 else None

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
        archive_size=len(harness.archive),
        archive_occupancy=harness.archive.occupancy(),
        recipe=recipe_name,
        candidates_missing_cell_or_recipe=health.candidates_missing_cell_or_recipe,
        inspired_by_edges=health.inspired_by_edges,
        recipe_children=sum(s.children for s in recipe_stats),
        scheduler=scheduler_name,
        arm_distribution=(
            {f"{arm.mode.value}/{arm.tier.value}": n for arm, n in scheduler.distribution().items()}
            if scheduler is not None
            else {}
        ),
        archive_admission_rate=harness.archive_admission_rate,
        explore_floor_triggers=harness.explore_floor_triggers,
        diversity_floor_triggers=harness.diversity_floor_triggers,
        verified_count=harness.verified_count,
        verify_failures=harness.verify_failures,
        unresolved_bandit_actions=bandit.unresolved,
        explore_spend_fraction=bandit.explore_spend_fraction,
        arms_missing_from_strategy_stats=missing_arms,
        spent_at_target=harness.spent_at_target,
        candidates_at_target=harness.candidates_at_target,
        best_verified_score=verified_score,
        failure_family_repeated_rate=failure_stats.repeated_rate,
        failed_evaluations=failure_stats.total_failed,
        graph_overhead_fraction=graph_overhead_fraction,
        plateau_escalations=harness.plateau_escalations,
        longest_plateau=harness.longest_plateau,
    )


def _config_json(
    config: RunConfig,
    tiers: frozenset[Tier],
    stages: tuple[str, ...] | None,
    recipe_name: str,
    scheduler_name: str = "static",
    no_memo: bool = False,
    ablation_label: str | None = None,
) -> dict[str, Any]:
    payload = dict(dataclasses.asdict(config).items())
    payload["budget_usd"] = str(config.budget_usd)
    payload["allowed_tiers"] = sorted(t.value for t in tiers)
    payload["stages"] = list(stages) if stages else None
    payload["recipe"] = recipe_name
    payload["scheduler"] = scheduler_name
    payload["no_memo"] = no_memo
    payload["ablation_label"] = ablation_label
    return payload


def seed_program(task: TaskSpec, name: str = "grid.py") -> str:
    """The starting program: still a hand-written candidate, still needed to
    give a run something to run at all. What M2 changed is what happens to it
    once it is evaluated -- `RunHarness.seed` registers it in the archive like
    any other candidate, rather than holding it as separate bootstrap state."""
    path = task.evaluator_path.parent / "candidates" / name
    return path.read_text()


def program_norm_hash(source: str, task: TaskSpec) -> str:
    return program_hashes(source.encode("utf-8"), mode=task.normalization)[1]
