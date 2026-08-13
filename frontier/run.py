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

import asyncio
import dataclasses
import decimal
import itertools
import pathlib
import random
import statistics
import uuid
from collections import deque
from collections.abc import Callable
from typing import Any

from frontier.agents.gate import Gate, SeenIndex
from frontier.agents.generator import GenerateJob, Generator
from frontier.agents.ideator import Ideator
from frontier.approach import Approach, ApproachCredit, deduplicate, missing_module, transformation_effect, ucb_index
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
)
from frontier.eval.cascade import Cascade, CascadeResult, MemoStore, SourceMaterializer, StageOutcome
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
from frontier.plateau import (
    PlateauPhase,
    ReviewDecision,
    ReviewDecisionError,
    SearchOverride,
    champion_approach_ids,
    clone_demoted_approach_ids,
    eligible_approaches,
    pick_diversify_approach,
    plateau_paths,
    read_decision_file,
    resolve_escape_mode,
    validate_review_decision,
    write_applied_marker,
    write_plateau_card,
)
from frontier.spec import TaskSpec
from frontier.store import ContentStore
from frontier.types import EvalResult, EvalStatus, FailureKind, Metric, MetricDirection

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


@dataclasses.dataclass(frozen=True, slots=True)
class ApproachPick:
    approach_id: uuid.UUID
    mode: Mode
    tier: Tier | None = None
    propensity: float | None = None
    secondary_approach_id: uuid.UUID | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class PlateauEscapePick:
    """Defer approach pick until generate() so re-ideation can run first."""

    override: SearchOverride


@dataclasses.dataclass(frozen=True, slots=True)
class DebugPick:
    candidate_id: uuid.UUID
    attempt: int
    approach_id: uuid.UUID | None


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
    generated_children: int = 0
    imported_roots: int = 0
    ideation_calls: int = 0
    promotion_rechecks: int = 0
    budget_reservations: int = 0
    budget_reservation_peak: decimal.Decimal = decimal.Decimal(0)
    controller_errors: tuple[str, ...] = ()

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
        plateau_policy: str = "auto",
        max_consecutive_generate_errors: int = 8,
        campaign_id: uuid.UUID | None = None,
        initial_approaches: int = 0,
        reideate_after: int | None = None,
        budget_usd: decimal.Decimal | None = None,
    ) -> None:
        self.task = task
        self.graph = graph
        self.run_id = run_id
        self.store = store
        self.work_root = work_root
        self.campaign_id = campaign_id
        self.initial_approaches = initial_approaches
        self.reideate_after = reideate_after
        self.budget_usd = budget_usd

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
        self.plateau_policy = plateau_policy if plateau_policy in {"auto", "review"} else "auto"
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
        self._plateau_phase = PlateauPhase.NORMAL
        self._plateau_seq = 0
        self._killed_approaches: set[uuid.UUID] = set()
        self._boost_quota: dict[uuid.UUID, int] = {}
        self._candidate_scores: dict[uuid.UUID, float] = {}
        self._approach_best_improvements: dict[uuid.UUID, int] = {}
        self._pending_escape: SearchOverride | None = None
        self._in_flight_generates = 0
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
        self.ideator = Ideator(adapter=adapter, router=StaticRouter(allowed=allowed_tiers), contract=contract)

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
        # Feedback belongs to the candidate that produced it. A single global
        # "last result" is incorrect under concurrency because the next base
        # may be from an unrelated lineage.
        self.feedback_by_candidate: dict[uuid.UUID, EvalFeedback] = {}
        self.approaches: dict[uuid.UUID, Approach] = {}
        self.approach_credits: dict[uuid.UUID, ApproachCredit] = {}
        self._approach_reserved: dict[uuid.UUID, int] = {}
        self._approach_of: dict[uuid.UUID, uuid.UUID] = {}
        self._approach_links_of: dict[uuid.UUID, set[uuid.UUID]] = {}
        self._approach_attempt_of: dict[uuid.UUID, uuid.UUID] = {}
        self._parent_score_of: dict[uuid.UUID, float] = {}
        self._candidate_elites: dict[uuid.UUID, Elite] = {}
        self._candidate_sources: dict[uuid.UUID, str] = {}
        self._seed_candidate_id: uuid.UUID | None = None
        self._seed_score: float | None = None
        self.import_wishlist: dict[str, int] = {}
        self.ideation_calls = 0
        self.imported_roots = 0
        self.promotion_rechecks = 0
        self._promotion_scores: dict[uuid.UUID, tuple[float, ...]] = {}
        self._budget_lock = asyncio.Lock()
        self._reserved_usd = decimal.Decimal(0)
        self.budget_reservations = 0
        self.budget_reservation_peak = decimal.Decimal(0)
        self.budget_exhausted = False
        self.on_budget_exhausted: Callable[[], None] | None = None
        self._reideation_lock = asyncio.Lock()
        self._reideation_due = False
        self._evaluated_since_reideation = 0
        self._debug_queue: deque[DebugPick] = deque()
        self._debug_scheduled: set[tuple[uuid.UUID, int]] = set()
        self._debug_attempt_of: dict[uuid.UUID, int] = {}
        self._debug_baseline_of: dict[uuid.UUID, EvalFeedback] = {}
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

    async def bootstrap_approaches(self) -> None:
        """Load campaign knowledge, then fill the initial planning population.

        Kept outside `seed()` so old programmatic callers remain code-only by
        passing `initial_approaches=0`; the CLI enables the approach population
        by default.
        """
        if self.initial_approaches <= 0:
            return
        if self.initial_approaches % 3:
            raise ValueError("initial_approaches must be a multiple of 3")

        if self.campaign_id is not None:
            async with self.graph.tx() as cx:
                inherited = await q.campaign_approaches(cx, self.campaign_id, limit=self.initial_approaches)
            for row in inherited:
                approach = dataclasses.replace(row.to_approach(), inherited=True)
                assert approach.id is not None
                self.approaches[approach.id] = approach

        calls = 0
        while len(self.approaches) < self.initial_approaches and calls < self.initial_approaches:
            calls += 1
            if not await self._ideate_batch(count=3):
                break

        async with self.graph.tx() as cx:
            self.approach_credits = await q.approach_credits(cx, tuple(self.approaches))

    async def _reserve_cost(self, cap: decimal.Decimal) -> bool:
        async with self._budget_lock:
            if self.budget_usd is not None and self._total_spend + self._reserved_usd + cap > self.budget_usd:
                self.budget_exhausted = True
                if self.on_budget_exhausted is not None:
                    self.on_budget_exhausted()
                return False
            self._reserved_usd += cap
            self.budget_reservations += 1
            self.budget_reservation_peak = max(self.budget_reservation_peak, self._reserved_usd)
            return True

    async def _release_cost(self, cap: decimal.Decimal) -> None:
        async with self._budget_lock:
            self._reserved_usd = max(decimal.Decimal(0), self._reserved_usd - cap)

    async def _ideate_batch(self, *, count: int, evidence: str | None = None) -> bool:
        tier = self.router.select(mode=Mode.IDEATE)
        cap = self.ideator.maximum_cost(existing=self.approaches.values(), evidence=evidence, count=count, tier=tier)
        if not await self._reserve_cost(cap):
            return False
        seq = next(self._seq)
        async with self.graph.tx() as cx:
            action_id = await q.insert_action(
                cx,
                run_id=self.run_id,
                seq=seq,
                kind="ideate",
                mode=Mode.IDEATE.value,
                tier=tier.value,
                model=_model_name(self.generator.adapter, tier),
                status="running",
                context_recipe="approach_population",
            )

        try:
            outcome = await self.ideator.ideate(
                existing=self.approaches.values(), evidence=evidence, count=count, tier=tier
            )
        except Exception as exc:
            await self._release_cost(cap)
            async with self.graph.tx() as cx:
                await q.complete_action(
                    cx,
                    action_id,
                    status="failed",
                    error={"type": type(exc).__name__, "message": str(exc)},
                )
            raise

        proposal = outcome.proposal
        async with self.graph.tx() as cx:
            spent = await q.add_spend(cx, self.run_id, proposal.cost_usd)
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
            for approach in deduplicate(outcome.approaches, self.approaches.values()):
                approach_id = await q.insert_approach(
                    cx,
                    run_id=self.run_id,
                    campaign_id=self.campaign_id,
                    task_name=self.task.name,
                    approach=approach,
                )
                if approach_id is None:
                    continue
                stored = dataclasses.replace(approach, id=approach_id)
                self.approaches[approach_id] = stored
                self.approach_credits[approach_id] = ApproachCredit(0, 0, 0.0)
        await self._release_cost(cap)
        self.ideation_calls += 1
        return True

    def _reideation_evidence(self) -> str:
        lines = [f"confirmed best: {self.best_score}"]
        for approach_id, approach in sorted(self.approaches.items(), key=lambda item: item[1].title):
            credit = self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0))
            lines.append(
                f"{approach.title}: attempts={credit.attempts}, pass_rate={credit.pass_rate:.3f}, "
                f"parent_relative_effect={credit.mean_effect:.6g}"
            )
        if self.import_wishlist:
            lines.append("unavailable imports: " + ", ".join(sorted(self.import_wishlist)))
        return "\n".join(lines)

    def _reideation_is_due(self) -> bool:
        """Re-read the flag after acquiring the ideation lock."""
        return self._reideation_due

    async def _maybe_reideate(self) -> None:
        if not self._reideation_due:
            return
        async with self._reideation_lock:
            if not self._reideation_is_due():
                return
            evidence = self._reideation_evidence()
            for _ in range(2):
                if not await self._ideate_batch(count=3, evidence=evidence):
                    break
            self._reideation_due = False
            self._evaluated_since_reideation = 0

    def _approach_plan_text(self, approach: Approach) -> str:
        steps = "\n".join(f"{i}. {step}" for i, step in enumerate(approach.implementation_steps, start=1))
        capabilities = ", ".join(approach.required_capabilities)
        risks = "; ".join(approach.risks)
        return (
            f"Title: {approach.title}\nHypothesis: {approach.hypothesis}\n"
            f"Mechanism: {approach.mechanism}\nImplementation steps:\n{steps}\n"
            f"Required capabilities: {capabilities}\nRisks: {risks}"
        )

    def _pick_approach(self, *, eligible: tuple[uuid.UUID, ...] | None = None) -> uuid.UUID | None:
        pool = eligible if eligible is not None else tuple(self.approaches)
        pool = tuple(aid for aid in pool if aid not in self._killed_approaches)
        if not pool:
            return None
        # Temporary boost (subject to kill + plateau demotion already applied
        # via eligible): prefer an approach that still has boost quota.
        boosted = [aid for aid, n in self._boost_quota.items() if n > 0 and aid in pool]
        if boosted:
            chosen = min(boosted, key=str)
            self._boost_quota[chosen] = self._boost_quota[chosen] - 1
            if self._boost_quota[chosen] <= 0:
                self._boost_quota.pop(chosen, None)
            self._approach_reserved[chosen] = self._approach_reserved.get(chosen, 0) + 1
            return chosen
        credits = {
            approach_id: self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0)) for approach_id in pool
        }
        effective_attempts = {
            approach_id: credit.attempts + self._approach_reserved.get(approach_id, 0)
            for approach_id, credit in credits.items()
        }
        # Every plan receives two independent implementations before UCB may
        # exploit it. Reservations prevent concurrent workers all taking the
        # same apparently-untried plan.
        under_tested = [approach_id for approach_id, n in effective_attempts.items() if n < 2]
        if under_tested:
            chosen = min(under_tested, key=lambda item: (effective_attempts[item], str(item)))
        else:
            total = sum(effective_attempts.values())
            chosen = max(credits, key=lambda item: ucb_index(credits[item], total_attempts=total))
        self._approach_reserved[chosen] = self._approach_reserved.get(chosen, 0) + 1
        return chosen

    def _release_approach(self, approach_id: uuid.UUID | None) -> None:
        if approach_id is None:
            return
        remaining = self._approach_reserved.get(approach_id, 0) - 1
        if remaining > 0:
            self._approach_reserved[approach_id] = remaining
        else:
            self._approach_reserved.pop(approach_id, None)

    def _static_mode_after_quota(self) -> Mode:
        return next(self._modes)

    def _demotion_exclusions(self) -> frozenset[uuid.UUID]:
        maximize = self.task.metric_direction(self.task.metrics[0].name) is MetricDirection.MAXIMIZE
        champions = champion_approach_ids(
            approach_of=self._approach_of,
            scores=self._candidate_scores,
            best_score=self.best_score,
            maximize=maximize,
        )
        clones = clone_demoted_approach_ids(
            approach_of=self._approach_of,
            scores=self._candidate_scores,
            best_score=self.best_score,
        )
        return champions | clones

    def _pick_recombine_secondary(self, approach_id: uuid.UUID, *, allow_killed: bool = False) -> uuid.UUID | None:
        credit = self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0))
        primary_best = self._best_for_approach(approach_id)
        primary_positive = credit.trusted and credit.mean_effect > 0 and primary_best is not None
        if not primary_positive or primary_best is None:
            return None
        positive: list[uuid.UUID] = []
        for item, stats in self.approach_credits.items():
            if item == approach_id:
                continue
            if not allow_killed and item in self._killed_approaches:
                continue
            other_best = self._best_for_approach(item)
            if (
                stats.trusted
                and stats.mean_effect > 0
                and other_best is not None
                and self.lineage_distance(primary_best.candidate_id, other_best.candidate_id) > 0
            ):
                positive.append(item)
        if not positive:
            return None
        return max(positive, key=lambda item: self.approach_credits[item].mean_effect)

    def _build_plateau_override(self) -> SearchOverride:
        excluded = self._demotion_exclusions()
        return SearchOverride(
            excluded_approaches=excluded,
            mode=Mode.RECOMBINE,  # resolved to RECOMBINE|EXPLORE after secondary
            force_reideate=True,
            reason="plateau_auto",
        )

    def _plateau_card_payload(self) -> dict[str, Any]:
        maximize = self.task.metric_direction(self.task.metrics[0].name) is MetricDirection.MAXIMIZE
        champions = champion_approach_ids(
            approach_of=self._approach_of,
            scores=self._candidate_scores,
            best_score=self.best_score,
            maximize=maximize,
        )
        rows = []
        for approach_id, approach in self.approaches.items():
            credit = self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0))
            best = self._best_for_approach(approach_id)
            clone_n = sum(
                1
                for cid, score in self._candidate_scores.items()
                if self._approach_of.get(cid) == approach_id and score == self.best_score
            )
            rows.append(
                {
                    "id": str(approach_id),
                    "title": approach.title,
                    "attempts": credit.attempts,
                    "mean_effect": credit.mean_effect,
                    "best_score": best.score if best is not None else None,
                    "clone_count": clone_n,
                    "champion": approach_id in champions,
                    "killed": approach_id in self._killed_approaches,
                }
            )
        return {
            "best_score": self.best_score,
            "candidates_since_best": self.candidates_since_best,
            "in_flight_generates": self._in_flight_generates,
            "approaches": rows,
            "wishlist": sorted(self.import_wishlist)[:20],
        }

    def _begin_plateau_event(self) -> ControllerJob | None:
        """Enter auto escape or review pause. Concurrent callers are no-ops."""
        if self._plateau_phase is not PlateauPhase.NORMAL:
            return None
        if self.plateau_policy == "review":
            self._plateau_phase = PlateauPhase.REVIEW_PENDING
            self._plateau_seq += 1
            write_plateau_card(self.work_root, self._plateau_seq, self._plateau_card_payload())
            paths = plateau_paths(self.work_root, self._plateau_seq)
            print(
                f"plateau review pending: write decision to {paths['decision']}",
                flush=True,
            )
            return None
        self._plateau_phase = PlateauPhase.ESCALATING
        self.plateau_escalations += 1
        self._since_escalation = 0
        override = self._build_plateau_override()
        if override.force_reideate:
            self._reideation_due = True
        return ControllerJob(payload=PlateauEscapePick(override=override))

    def _poll_review_decision(self) -> ControllerJob | None:
        paths = plateau_paths(self.work_root, self._plateau_seq)
        if paths["applied"].exists():
            # Already applied; wait for NORMAL (should have transitioned).
            return None
        if not paths["decision"].exists():
            return None
        try:
            decision = read_decision_file(paths["decision"])
            validate_review_decision(
                decision,
                known_approaches=frozenset(self.approaches),
                killed=frozenset(self._killed_approaches),
            )
        except ReviewDecisionError as exc:
            print(f"plateau review rejected: {exc}", flush=True)
            paths["decision"].unlink(missing_ok=True)
            return None
        write_applied_marker(paths["applied"], decision)
        return self._apply_review_decision(decision)

    def _apply_review_decision(self, decision: ReviewDecision) -> ControllerJob | None:
        if decision.action == "stop":
            self._plateau_phase = PlateauPhase.NORMAL
            if self.on_plateau_stop is not None:
                self.on_plateau_stop(
                    f"human stop after {self.candidates_since_best} candidates with no new best "
                    f"(best {self.best_score})"
                )
            return None
        if decision.action == "kill":
            assert decision.approach_id is not None
            self._killed_approaches.add(decision.approach_id)
            self._boost_quota.pop(decision.approach_id, None)
            self._plateau_phase = PlateauPhase.NORMAL
            self._since_escalation = 0
            return None
        if decision.action == "boost":
            assert decision.approach_id is not None
            self._boost_quota[decision.approach_id] = self._boost_quota.get(decision.approach_id, 0) + 2
            self._plateau_phase = PlateauPhase.NORMAL
            self._since_escalation = 0
            return None
        # continue / reideate → one auto diversify cycle
        self._plateau_phase = PlateauPhase.ESCALATING
        self.plateau_escalations += 1
        self._since_escalation = 0
        override = self._build_plateau_override()
        if decision.action == "reideate" or override.force_reideate:
            self._reideation_due = True
            override = dataclasses.replace(override, force_reideate=True, reason="plateau_review")
        return ControllerJob(payload=PlateauEscapePick(override=override))

    def _resolve_escape_pick(self, override: SearchOverride) -> ApproachPick | None:
        killed = frozenset(self._killed_approaches)
        living = eligible_approaches(
            self.approaches,
            killed=killed,
            excluded=override.excluded_approaches,
        )
        if not living:
            return None
        credits = {aid: self.approach_credits.get(aid, ApproachCredit(0, 0, 0.0)) for aid in living}
        reserved = {aid: self._approach_reserved.get(aid, 0) for aid in living}
        owns = {aid: aid in override.excluded_approaches for aid in living}
        # owns_global_best for diversify: excluded champions; for survivors
        # after only-eligible fallback, still mark true champions.
        maximize = self.task.metric_direction(self.task.metrics[0].name) is MetricDirection.MAXIMIZE
        champions = champion_approach_ids(
            approach_of=self._approach_of,
            scores=self._candidate_scores,
            best_score=self.best_score,
            maximize=maximize,
        )
        owns = {aid: aid in champions for aid in living}
        improvements = {aid: self._approach_best_improvements.get(aid, 0) for aid in living}

        def ucb_fallback(pool: list[uuid.UUID]) -> uuid.UUID:
            total = sum(credits[aid].attempts + reserved.get(aid, 0) for aid in pool)
            return max(pool, key=lambda aid: ucb_index(credits[aid], total_attempts=total))

        # Boost still applies but cannot defeat demotion: only among living.
        boosted = [aid for aid, n in self._boost_quota.items() if n > 0 and aid in living]
        approach_id: uuid.UUID | None
        if boosted:
            approach_id = min(boosted, key=str)
            self._boost_quota[approach_id] = self._boost_quota[approach_id] - 1
            if self._boost_quota[approach_id] <= 0:
                self._boost_quota.pop(approach_id, None)
        else:
            approach_id = pick_diversify_approach(
                living,
                credits=credits,
                reserved=reserved,
                owns_global_best=owns,
                best_improvements=improvements,
                ucb_fallback=ucb_fallback,
            )
        if approach_id is None:
            return None
        self._approach_reserved[approach_id] = self._approach_reserved.get(approach_id, 0) + 1
        secondary = self._pick_recombine_secondary(approach_id)
        mode = resolve_escape_mode(secondary=secondary)
        tier = self.router.select(mode=mode)
        return ApproachPick(
            approach_id=approach_id,
            secondary_approach_id=secondary if mode is Mode.RECOMBINE else None,
            mode=mode,
            tier=tier,
            propensity=None,
        )

    def _best_for_approach(self, approach_id: uuid.UUID) -> Elite | None:
        candidates = [
            self._candidate_elites[candidate_id]
            for candidate_id, owner in self._approach_of.items()
            if owner == approach_id and candidate_id in self._candidate_elites
        ]
        if not candidates:
            return None
        reverse = self.task.metric_direction(self.task.metrics[0].name) is MetricDirection.MAXIMIZE
        return sorted(candidates, key=lambda item: item.score, reverse=reverse)[0]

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
        self._seed_candidate_id = candidate_id
        self._candidate_sources[candidate_id] = self.seed_source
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
                self._seed_score = metric.mean
                duration_s, timeout_s = self._scoring_stage_timing(result)
                feedback = EvalFeedback(
                    stage=self.scoring_stage,
                    score=metric.mean,
                    duration_s=duration_s,
                    timeout_s=timeout_s,
                )
                self.feedback_by_candidate[candidate_id] = feedback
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
        are replayed alongside it because effect-per-dollar normalization
        depends on them being primed before the run continues.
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
                elite = Elite(
                    candidate_id=row.candidate_id,
                    norm_hash=row.norm_hash,
                    source=source,
                    score=row.score,
                    cell=row.cell,
                    generation=row.generation,
                    patch_depth=row.patch_depth,
                )
                self.archive.consider(elite)
                self._candidate_elites[row.candidate_id] = elite
                self._candidate_sources[row.candidate_id] = source
                self.patch_depths[row.candidate_id] = row.patch_depth
                self.generations[row.candidate_id] = row.generation
                self.feedback_by_candidate[row.candidate_id] = EvalFeedback(
                    stage=self.scoring_stage,
                    score=row.score,
                )
                links = await q.implemented_approaches(cx, row.candidate_id)
                if links:
                    self._approach_links_of[row.candidate_id] = links
            if self.scheduler is not None:
                history = await q.scheduler_history(cx, self.run_id)
                for record in history:
                    arm = Arm(Mode(record.mode), Tier(record.tier))
                    if self.cost_tracker is not None:
                        self.cost_tracker.record(arm, record.cost_usd)
                    self.scheduler.update(arm, reward=record.reward)
            approach_candidates = await q.approach_candidates_for_resume(cx, self.run_id)
            for approach_candidate in approach_candidates:
                candidate_source = self._candidate_sources.get(approach_candidate.candidate_id)
                if candidate_source is None:
                    candidate_source = await materialize(cx, self.store, approach_candidate.candidate_id)
                    self._candidate_sources[approach_candidate.candidate_id] = candidate_source
                self._approach_of[approach_candidate.candidate_id] = approach_candidate.approach_id
                self._approach_links_of[approach_candidate.candidate_id] = await q.implemented_approaches(
                    cx, approach_candidate.candidate_id
                )
                self.generations[approach_candidate.candidate_id] = approach_candidate.generation
                self.patch_depths[approach_candidate.candidate_id] = approach_candidate.patch_depth
                if approach_candidate.score is not None and approach_candidate.cell is not None:
                    self._candidate_elites[approach_candidate.candidate_id] = Elite(
                        candidate_id=approach_candidate.candidate_id,
                        norm_hash=approach_candidate.norm_hash,
                        source=candidate_source,
                        score=approach_candidate.score,
                        cell=approach_candidate.cell,
                        generation=approach_candidate.generation,
                        patch_depth=approach_candidate.patch_depth,
                    )
                    self.feedback_by_candidate[approach_candidate.candidate_id] = EvalFeedback(
                        stage=self.scoring_stage,
                        score=approach_candidate.score,
                    )
                elif approach_candidate.failure_kind is not None:
                    self.feedback_by_candidate[approach_candidate.candidate_id] = EvalFeedback(
                        failure_kind=FailureKind(approach_candidate.failure_kind),
                        failure_signature=approach_candidate.failure_signature,
                        stage=approach_candidate.failure_stage,
                    )
            spend_row = await (await cx.execute("SELECT spent_usd FROM run WHERE id = %s", (self.run_id,))).fetchone()
            if spend_row is not None:
                self._total_spend = spend_row["spent_usd"]

        if self.initial_approaches > 0:
            async with self.graph.tx() as cx:
                approach_rows = await q.approaches_for_run(cx, self.run_id)
            for approach_row in approach_rows:
                self.approaches[approach_row.id] = approach_row.to_approach()
            async with self.graph.tx() as cx:
                self.approach_credits = await q.approach_credits(cx, tuple(self.approaches))

    async def inherit_campaign_roots(self) -> None:
        """Re-evaluate up to 20 deduplicated, confirmed campaign roots."""
        if self.campaign_id is None:
            return
        metric_name = self.task.metrics[0].name
        direction = self.task.metric_direction(metric_name)
        requirements = tuple((name, len(self.task.stage(name).shard_ids)) for name in self.verification_stages)
        async with self.graph.tx() as cx:
            rows = await q.campaign_candidates(
                cx,
                self.campaign_id,
                current_run_id=self.run_id,
                task_name=self.task.name,
                metric=metric_name,
                stage=self.scoring_stage,
                direction=direction,
                promotion_repeats=self.task.promotion_repeats,
            )
            verified: list[q.CampaignCandidateRow] = []
            for row in rows:
                if not requirements or await q.candidate_passed_verification(cx, row.candidate_id, requirements):
                    verified.append(row)

            selected: list[q.CampaignCandidateRow] = []
            occupied: set[tuple[int, ...]] = set()
            for row in verified:
                if row.cell not in occupied:
                    occupied.add(row.cell)
                    selected.append(row)

            top_approaches = await q.campaign_approaches(cx, self.campaign_id, limit=4)
            wanted = {row.id for row in top_approaches}
            for row in verified:
                if row.approach_id in wanted:
                    selected.append(row)
                    wanted.discard(row.approach_id)

            deduped: list[tuple[q.CampaignCandidateRow, str]] = []
            seen = {elite.norm_hash for elite in self._candidate_elites.values()}
            for row in selected:
                if row.norm_hash in seen:
                    continue
                source = await materialize(cx, self.store, row.candidate_id)
                deduped.append((row, source))
                seen.add(row.norm_hash)
                if len(deduped) == 20:
                    break

        for inherited, source in deduped:
            exact_hash, norm_hash = program_hashes(source.encode("utf-8"), mode=self.task.normalization)
            async with self.graph.tx() as cx:
                candidate_id = await q.insert_candidate(
                    cx,
                    run_id=self.run_id,
                    generation=0,
                    exact_hash=exact_hash,
                    norm_hash=norm_hash,
                    status="inherited",
                    source_hash=self.store.put_text(source),
                )
                await q.add_edge(
                    cx,
                    run_id=self.run_id,
                    kind="inherited_from",
                    src_type="candidate",
                    src_id=candidate_id,
                    dst_type="candidate",
                    dst_id=inherited.candidate_id,
                )
                if inherited.approach_id is not None:
                    await q.add_edge(
                        cx,
                        run_id=self.run_id,
                        kind="implements",
                        src_type="candidate",
                        src_id=candidate_id,
                        dst_type="approach",
                        dst_id=inherited.approach_id,
                    )
            self.gate.seen.add(exact_hash, norm_hash)
            self._candidate_sources[candidate_id] = source
            self.patch_depths[candidate_id] = 0
            self.generations[candidate_id] = 0
            if inherited.approach_id is not None:
                self._approach_of[candidate_id] = inherited.approach_id
                self._approach_links_of[candidate_id] = {inherited.approach_id}
            job = EvalJob(
                candidate_id=candidate_id,
                source_bytes=source.encode("utf-8"),
                norm_hash=norm_hash,
                seed=0,
            )
            result = await self.evaluate(job)
            self.on_evaluated(job, result)
            self.imported_roots += 1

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
        archive_span_before = self.archive.score_span()
        child_score: float | None = None
        if result.ok:
            cell = self.grid.cell_for(result)
            if cell is not None:
                metric = result.metric(self.task.metrics[0].name, stage=self.scoring_stage)
                if metric is not None:
                    child_score = metric.mean
                    values: dict[str, Any] = dict(self.grid.values_for(result) or {})
                    values["promotion_n"] = float(metric.n)
                    values["promotion_mean"] = metric.mean
                    values["promotion_variance"] = metric.variance
                    if candidate_id in self._promotion_scores:
                        values["promotion_scores"] = list(self._promotion_scores[candidate_id])
                    async with self.graph.tx() as cx:
                        await q.set_candidate_features(cx, candidate_id, {"cell": list(cell), "descriptors": values})

                    self._archive_considerations += 1
                    elite = Elite(
                        candidate_id=candidate_id,
                        norm_hash=norm_hash,
                        source=source,
                        score=metric.mean,
                        cell=cell,
                        generation=self.generations.get(candidate_id, 0),
                        patch_depth=self.patch_depths.get(candidate_id, 0),
                    )
                    self._candidate_elites[candidate_id] = elite
                    admission = self.archive.consider(elite)
                    if admission:
                        self._archive_admissions += 1

        # Plateau tracking: only advancing the global best counts as progress.
        # Filling cells is useful but is exactly what a stalled search keeps
        # doing while the frontier stays put, so counting admissions here
        # would hide the stall this is meant to detect.
        if admission.kind is AdmissionKind.NEW_BEST:
            self.candidates_since_best = 0
            self._since_escalation = 0
            self._evaluated_since_reideation = 0
            owner = self._approach_of.get(candidate_id)
            if owner is not None:
                self._approach_best_improvements[owner] = self._approach_best_improvements.get(owner, 0) + 1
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

        if child_score is not None:
            self._candidate_scores[candidate_id] = child_score

        if candidate_id in self._approach_of:
            self._evaluated_since_reideation += 1
            if self.reideate_after is not None and self._evaluated_since_reideation >= self.reideate_after:
                self._reideation_due = True

        parent_score = self._parent_score_of.get(candidate_id)
        seed_score = self._seed_score
        if seed_score is None:
            best = self.archive.best()
            seed_score = best.score if best is not None else 1.0
        effect = (
            transformation_effect(
                parent_score=parent_score,
                child_score=child_score,
                direction=self.task.metric_direction(self.task.metrics[0].name),
                archive_span=archive_span_before,
                seed_score=seed_score,
            )
            if parent_score is not None
            else (-1.0 if child_score is None else 0.0)
        )
        approach_id = self._approach_of.get(candidate_id)
        attempt_id = self._approach_attempt_of.get(candidate_id)
        if approach_id is not None and attempt_id is not None:
            failure = result.terminal_failure
            failure_kind = failure.failure_kind.value if failure is not None and failure.failure_kind else None
            async with self.graph.tx() as cx:
                await q.finish_approach_attempt(
                    cx,
                    attempt_id,
                    child_score=child_score,
                    effect=effect,
                    evaluated_ok=result.ok,
                    failure_kind=failure_kind,
                )
            current = self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0))
            self.approach_credits[approach_id] = ApproachCredit(
                attempts=current.attempts + 1,
                successes=current.successes + (1 if result.ok else 0),
                effect_sum=current.effect_sum + effect,
            )
            self._release_approach(approach_id)

        if not result.ok:
            failure = result.terminal_failure
            module = missing_module(failure.failure_signature if failure is not None else None)
            if module:
                self.import_wishlist[module] = self.import_wishlist.get(module, 0) + 1

        if self.scheduler is not None and candidate_id in self._arm_of:
            arm = self._arm_of.pop(candidate_id)
            action_id = self._action_of.pop(candidate_id)
            cost = self._cost_of.pop(candidate_id)
            reference = self.cost_tracker.reference() if self.cost_tracker is not None else None
            reward = (
                effect * float(reference / cost) if reference is not None and cost > 0 and reference > 0 else effect
            )
            self.scheduler.update(arm, reward=reward)
            async with self.graph.tx() as cx:
                await q.set_action_reward(cx, action_id, reward)

        return bool(admission)

    def _explore_floor_triggered(self) -> bool:
        """True when EXPLORE has taken under 25% of spend so far. Read from
        `cost_tracker` rather than a separate counter: it already accumulates
        exactly this per-arm cost data for effect-per-dollar normalization, and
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
        """True when `_since_escalation` has reached `plateau_patience`.

        Works with approaches present and with static or bandit scheduling.
        Distinct from the explore floor (static spend reservation).
        """
        if self.plateau_patience is None:
            return False
        return self._since_escalation >= self.plateau_patience

    def next_job(self) -> ControllerJob | None:
        if self._debug_queue:
            pick = self._debug_queue.popleft()
            if pick.approach_id is not None:
                self._approach_reserved[pick.approach_id] = self._approach_reserved.get(pick.approach_id, 0) + 1
            return ControllerJob(payload=pick)

        if self._plateau_phase is PlateauPhase.REVIEW_PENDING:
            return self._poll_review_decision()

        if self._pending_escape is not None:
            override = self._pending_escape
            self._pending_escape = None
            return ControllerJob(payload=PlateauEscapePick(override=override))

        if self.approaches:
            if self._plateau_triggered():
                return self._begin_plateau_event()

            living = eligible_approaches(
                self.approaches,
                killed=frozenset(self._killed_approaches),
                excluded=frozenset(),
            )
            approach_id = self._pick_approach(eligible=living)
            if approach_id is None:
                return None
            credit = self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0))
            effective = credit.attempts + self._approach_reserved.get(approach_id, 0)
            if effective <= 2:
                mode = Mode.EXPLORE
                tier = self.router.select(mode=mode)
                propensity = None
            elif self.scheduler is not None:
                arm, propensity = self.scheduler.select(self._rng)
                mode, tier = arm.mode, arm.tier
            else:
                mode = self._static_mode_after_quota()
                tier = self.router.select(mode=mode)
                propensity = None
            secondary = self._pick_recombine_secondary(approach_id)
            if mode is Mode.RECOMBINE:
                mode = resolve_escape_mode(secondary=secondary)
                if mode is not Mode.RECOMBINE:
                    tier = self.router.select(mode=mode)
                    secondary = None
            return ControllerJob(
                payload=ApproachPick(
                    approach_id=approach_id,
                    secondary_approach_id=secondary if mode is Mode.RECOMBINE else None,
                    mode=mode,
                    tier=tier,
                    propensity=propensity,
                )
            )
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
        self._in_flight_generates += 1
        try:
            return await self._generate_body(controller_job)
        finally:
            self._in_flight_generates = max(0, self._in_flight_generates - 1)

    async def _generate_body(self, controller_job: ControllerJob) -> list[EvalJob]:
        await self._maybe_reideate()
        payload = controller_job.payload
        escalated = False
        approach: Approach | None = None
        approach_id: uuid.UUID | None = None
        secondary_approach_id: uuid.UUID | None = None
        debug_candidate_id: uuid.UUID | None = None
        debug_attempt: int | None = None
        if isinstance(payload, PlateauEscapePick):
            resolved = self._resolve_escape_pick(payload.override)
            self._plateau_phase = PlateauPhase.NORMAL
            self._pending_escape = None
            if resolved is None:
                return []
            payload = resolved
            escalated = True
        if isinstance(payload, ApproachPick):
            approach_id = payload.approach_id
            secondary_approach_id = payload.secondary_approach_id
            approach = self.approaches[approach_id]
            mode, tier, propensity, explore_forced = (
                payload.mode,
                payload.tier,
                payload.propensity,
                payload.mode is Mode.EXPLORE,
            )
        elif isinstance(payload, DebugPick):
            debug_candidate_id = payload.candidate_id
            debug_attempt = payload.attempt
            approach_id = payload.approach_id
            approach = self.approaches.get(approach_id) if approach_id is not None else None
            mode = Mode.DEBUG
            tier = self.router.select(mode=mode)
            propensity = None
            explore_forced = False
        elif isinstance(payload, ScheduledPick):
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

        feedback: EvalFeedback | None = None
        distant: Selection | None = None
        if escalated:
            # An escalation replaces the anchor as well as the mode. Asking
            # for a structurally different idea while showing the incumbent
            # is self-defeating -- the incumbent is what the model anchors
            # on, and two escalations in the last live run changed nothing.
            distant = self._lineage_distant_selection()

        # Captured before the await: the archive moves as other candidates
        # land, and the lineage has to name the programs this reply was
        # actually shown, not whichever happen to be in the archive when it
        # returns.
        selection = None
        if debug_candidate_id is not None:
            source = self._candidate_sources.get(debug_candidate_id)
            if source is None:
                self._release_approach(approach_id)
                return []
            prior = self._candidate_elites.get(debug_candidate_id)
            selection = Selection(
                base=Elite(
                    candidate_id=debug_candidate_id,
                    norm_hash="debug-parent",
                    source=source,
                    score=prior.score if prior is not None else 0.0,
                    cell=prior.cell if prior is not None else tuple(0 for _ in self.grid.shape),
                    generation=self.generations.get(debug_candidate_id, 0),
                    patch_depth=self.patch_depths.get(debug_candidate_id, 0),
                ),
                recipe="debug_exact_parent",
            )
        elif approach is not None:
            assert approach_id is not None
            credit = self.approach_credits.get(approach_id, ApproachCredit(0, 0, 0.0))
            if credit.attempts < 2 and self._seed_candidate_id is not None:
                seed_elite = self._candidate_elites.get(self._seed_candidate_id)
                if seed_elite is not None:
                    selection = Selection(base=seed_elite, recipe="approach_seed")
            if selection is None:
                candidates = [
                    self._candidate_elites[candidate_id]
                    for candidate_id, owner in self._approach_of.items()
                    if owner == approach_id and candidate_id in self._candidate_elites
                ]
                if candidates:
                    reverse = self.task.metric_direction(self.task.metrics[0].name) is MetricDirection.MAXIMIZE
                    base = sorted(candidates, key=lambda item: item.score, reverse=reverse)[0]
                    context: tuple[Elite, ...] = ()
                    if secondary_approach_id is not None:
                        others = [
                            self._candidate_elites[candidate_id]
                            for candidate_id, owner in self._approach_of.items()
                            if owner == secondary_approach_id and candidate_id in self._candidate_elites
                        ]
                        if others:
                            context = (sorted(others, key=lambda item: item.score, reverse=reverse)[0],)
                    selection = Selection(base=base, context=context, recipe=f"approach_{mode.value}")
        if selection is None:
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
            feedback = self.feedback_by_candidate.get(parent_id) if parent_id is not None else None
            parent_score: float | None = selection.base.score
            if debug_candidate_id is not None and debug_candidate_id not in self._candidate_elites:
                parent_score = feedback.score if feedback is not None else None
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
            parent_score = None

        if escalated:
            feedback = dataclasses.replace(
                feedback if feedback is not None else EvalFeedback(),
                stalled_for=self.candidates_since_best,
                stalled_best=self.best_score,
            )

        job = GenerateJob(
            parent_ids=shown,
            parents=parents,
            mode=mode,
            feedback=feedback,
            tier=tier,
            approach_text=self._approach_plan_text(approach) if approach is not None else None,
        )

        cap = max(self.generator.maximum_cost(job, allowed) for allowed in self.allowed_tiers)
        if not await self._reserve_cost(cap):
            self._release_approach(approach_id)
            return []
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
                await self._release_cost(cap)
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
                self._release_approach(approach_id)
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
        await self._release_cost(cap)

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
            self._release_approach(approach_id)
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

        derived_approach: Approach | None = None
        derived_approach_id: uuid.UUID | None = None
        if mode is Mode.RECOMBINE and approach_id is not None and secondary_approach_id is not None:
            primary_plan = self.approaches[approach_id]
            secondary_plan = self.approaches[secondary_approach_id]
            derived_approach = Approach(
                title=f"Derived: {primary_plan.title} + {secondary_plan.title}",
                hypothesis=("The independently positive mechanisms may retain their measured effects when combined."),
                mechanism=f"{primary_plan.mechanism} Combined with: {secondary_plan.mechanism}",
                implementation_steps=(
                    "Preserve the behavior attributable to the first implementation.",
                    "Integrate the distinct behavior attributable to the second implementation.",
                ),
                required_capabilities=tuple(
                    dict.fromkeys((*primary_plan.required_capabilities, *secondary_plan.required_capabilities))
                ),
                risks=tuple(dict.fromkeys((*primary_plan.risks, *secondary_plan.risks))),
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
                if derived_approach is not None:
                    derived_approach_id = await q.insert_approach(
                        cx,
                        run_id=self.run_id,
                        campaign_id=self.campaign_id,
                        task_name=self.task.name,
                        approach=derived_approach,
                    )
                if derived_approach_id is not None:
                    for source_approach_id in (approach_id, secondary_approach_id):
                        assert source_approach_id is not None
                        await q.add_edge(
                            cx,
                            run_id=self.run_id,
                            kind="approach_derived_from",
                            src_type="approach",
                            src_id=derived_approach_id,
                            dst_type="approach",
                            dst_id=source_approach_id,
                        )
                    await q.add_edge(
                        cx,
                        run_id=self.run_id,
                        kind="implements",
                        src_type="candidate",
                        src_id=candidate_id,
                        dst_type="approach",
                        dst_id=derived_approach_id,
                    )
            attempt_id: uuid.UUID | None = None
            if approach_id is not None:
                await q.add_edge(
                    cx,
                    run_id=self.run_id,
                    kind="implements",
                    src_type="candidate",
                    src_id=candidate_id,
                    dst_type="approach",
                    dst_id=approach_id,
                )
                if secondary_approach_id is not None:
                    await q.add_edge(
                        cx,
                        run_id=self.run_id,
                        kind="implements",
                        src_type="candidate",
                        src_id=candidate_id,
                        dst_type="approach",
                        dst_id=secondary_approach_id,
                    )
                inherited_links = self._approach_links_of.get(parent_id, set()) if parent_id is not None else set()
                for inherited_approach_id in inherited_links:
                    if inherited_approach_id in {approach_id, secondary_approach_id}:
                        continue
                    await q.add_edge(
                        cx,
                        run_id=self.run_id,
                        kind="implements",
                        src_type="candidate",
                        src_id=candidate_id,
                        dst_type="approach",
                        dst_id=inherited_approach_id,
                    )
                attempt_id = await q.create_approach_attempt(
                    cx,
                    run_id=self.run_id,
                    approach_id=approach_id,
                    action_id=action_id,
                    parent_candidate_id=parent_id,
                    parent_score=parent_score,
                    cost_usd=proposal.cost_usd,
                )
                await q.link_approach_attempt_candidate(cx, attempt_id, candidate_id)

        self.patch_depths[candidate_id] = storage.patch_depth
        self.generations[candidate_id] = generation
        self._candidate_sources[candidate_id] = verdict.source
        if derived_approach is not None and derived_approach_id is not None:
            stored_derived = dataclasses.replace(derived_approach, id=derived_approach_id)
            self.approaches[derived_approach_id] = stored_derived
            self.approach_credits[derived_approach_id] = ApproachCredit(0, 0, 0.0)
        if parent_id is not None:
            self.parents[candidate_id] = parent_id
        if parent_score is not None:
            self._parent_score_of[candidate_id] = parent_score
        if approach_id is not None:
            self._approach_of[candidate_id] = approach_id
            links = set(self._approach_links_of.get(parent_id, set())) if parent_id is not None else set()
            links.add(approach_id)
            if secondary_approach_id is not None:
                links.add(secondary_approach_id)
            if derived_approach_id is not None:
                links.add(derived_approach_id)
            self._approach_links_of[candidate_id] = links
            assert attempt_id is not None
            self._approach_attempt_of[candidate_id] = attempt_id
        if debug_candidate_id is not None and debug_attempt is not None:
            self._debug_attempt_of[candidate_id] = debug_attempt
            baseline = self.feedback_by_candidate.get(debug_candidate_id)
            if baseline is not None:
                self._debug_baseline_of[candidate_id] = baseline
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

    async def _confirm_promotion(self, job: EvalJob, result: CascadeResult) -> CascadeResult:
        """Repeat a would-be global best before it becomes selectable.

        These calls intentionally bypass the memo. A cached first sample
        cannot establish that a program produces the same answer in a fresh
        process, which is the property this gate exists to measure.
        """
        if not result.ok or self.task.promotion_repeats <= 1:
            return result
        metric_name = self.task.metrics[0].name
        first_metric = result.metric(metric_name, stage=self.scoring_stage)
        if first_metric is None:
            return result
        current = self.best_score
        direction = self.task.metric_direction(metric_name)
        better = current is None or (
            first_metric.mean > current if direction is MetricDirection.MAXIMIZE else first_metric.mean < current
        )
        if not better:
            return result

        stage = self.task.stage(self.scoring_stage)
        path = self.cascade.materializer.materialize(job.norm_hash, job.source_bytes)
        samples = [first_metric.mean]
        extra_outcomes: list[StageOutcome] = []
        extra_spawns = 0
        for sample_index in range(1, self.task.promotion_repeats):
            self.promotion_rechecks += 1
            sample, spawns = await self.cascade._run_stage(path, stage, stage.shard_ids[0], job.seed)
            extra_spawns += spawns
            extra_outcomes.append(
                StageOutcome(stage.name, stage.shard_ids[0], sample, False, f"promotion:{sample_index}")
            )
            if sample.status is EvalStatus.FAILED or not sample.has_metric(metric_name):
                return CascadeResult(
                    stages=(*result.stages, *extra_outcomes),
                    reached=stage.name,
                    ok=False,
                    terminal_failure=sample,
                    subprocess_count=result.subprocess_count + extra_spawns,
                    cache_hits=result.cache_hits,
                    wall_s=result.wall_s + sum(item.result.duration_s for item in extra_outcomes),
                )
            samples.append(sample.metric(metric_name).mean)

        spread = max(samples) - min(samples)
        tolerance = self.task.max_promotion_score_spread
        if tolerance is not None and spread > tolerance:
            failure = EvalResult(
                status=EvalStatus.FAILED,
                stage=stage.name,
                duration_s=sum(item.result.duration_s for item in extra_outcomes),
                failure_kind=FailureKind.NONDETERMINISTIC,
                failure_signature=(
                    f"promotion scores varied by {spread:.9g}, above {tolerance:.9g}: "
                    + ", ".join(f"{value:.9g}" for value in samples)
                ),
                machine_class=extra_outcomes[-1].result.machine_class if extra_outcomes else "unknown",
                evaluator_version=self.task.evaluator_version,
            )
            return CascadeResult(
                stages=(
                    *result.stages,
                    *extra_outcomes,
                    StageOutcome(stage.name, stage.shard_ids[0], failure, False, "promotion:failed"),
                ),
                reached=stage.name,
                ok=False,
                terminal_failure=failure,
                subprocess_count=result.subprocess_count + extra_spawns,
                cache_hits=result.cache_hits,
                wall_s=result.wall_s + failure.duration_s,
            )

        variance = statistics.pvariance(samples) if len(samples) > 1 else 0.0
        if job.candidate_id is not None:
            self._promotion_scores[job.candidate_id] = tuple(samples)
        aggregated = Metric(metric_name, statistics.fmean(samples), variance=variance, n=len(samples))
        stages: list[StageOutcome] = []
        for outcome in result.stages:
            if outcome.stage == self.scoring_stage and outcome.result.has_metric(metric_name):
                metrics = (*(metric for metric in outcome.result.metrics if metric.name != metric_name), aggregated)
                stages.append(dataclasses.replace(outcome, result=dataclasses.replace(outcome.result, metrics=metrics)))
            else:
                stages.append(outcome)
        return dataclasses.replace(
            result,
            stages=tuple(stages),
            subprocess_count=result.subprocess_count + extra_spawns,
            wall_s=result.wall_s + sum(item.result.duration_s for item in extra_outcomes),
        )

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
        result = await self._confirm_promotion(job, result)
        preverified = False
        if self.verify_cascade is not None and job.candidate_id is not None and result.ok:
            metric = result.metric(self.task.metrics[0].name, stage=self.scoring_stage)
            if metric is not None and metric.n >= self.task.promotion_repeats:
                verify_result = await self.verify_cascade.evaluate(
                    source_bytes=job.source_bytes,
                    norm_hash=job.norm_hash,
                    seed=job.seed,
                    candidate_id=job.candidate_id,
                )
                self.verified_count += 1
                preverified = True
                if not verify_result.ok:
                    self.verify_failures += 1
                    result = CascadeResult(
                        stages=(*result.stages, *verify_result.stages),
                        reached=verify_result.reached,
                        ok=False,
                        terminal_failure=verify_result.terminal_failure,
                        subprocess_count=result.subprocess_count + verify_result.subprocess_count,
                        cache_hits=result.cache_hits + verify_result.cache_hits,
                        wall_s=result.wall_s + verify_result.wall_s,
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
            and not preverified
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
            feedback = EvalFeedback(
                stage=self.scoring_stage,
                score=metric.mean if metric else None,
                duration_s=duration_s,
                timeout_s=timeout_s,
            )
            if job.candidate_id is not None:
                self.feedback_by_candidate[job.candidate_id] = feedback
            if metric is not None:
                self._check_target(metric.name, metric.mean)
            return

        failure = result.terminal_failure
        if failure is not None and not failure.is_infra_failure:
            feedback = EvalFeedback(
                failure_kind=failure.failure_kind,
                failure_signature=failure.failure_signature,
                stage=result.reached,
                program_output=failure.stdout_head or None,
            )
            if job.candidate_id is not None:
                self.feedback_by_candidate[job.candidate_id] = feedback
                debug_attempt = self._debug_attempt_of.get(job.candidate_id)
                if debug_attempt == 1:
                    baseline = self._debug_baseline_of.get(job.candidate_id)
                    stage_order = {stage.name: i for i, stage in enumerate(self.task.stages)}
                    later = (
                        baseline is not None
                        and baseline.stage is not None
                        and feedback.stage is not None
                        and stage_order.get(feedback.stage, -1) > stage_order.get(baseline.stage, -1)
                    )
                    changed_family = baseline is not None and baseline.failure_kind != feedback.failure_kind
                    if later or changed_family:
                        self._queue_debug(job.candidate_id, attempt=2)
                elif debug_attempt is None:
                    self._queue_debug(job.candidate_id, attempt=1)

    def _queue_debug(self, candidate_id: uuid.UUID, *, attempt: int) -> None:
        key = (candidate_id, attempt)
        if key in self._debug_scheduled:
            return
        self._debug_scheduled.add(key)
        self._debug_queue.append(
            DebugPick(
                candidate_id=candidate_id,
                attempt=attempt,
                approach_id=self._approach_of.get(candidate_id),
            )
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
    plateau_policy: str = "auto",
    max_consecutive_generate_errors: int = 8,
    campaign_name: str | None = None,
    cold: bool = False,
    initial_approaches: int = 0,
    reideate_after: int | None = None,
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
        async with graph.tx() as cx:
            resumed_row = await q.get_run(cx, run_id)
        campaign_id = resumed_row.campaign_id if resumed_row is not None else None
    else:
        async with graph.tx() as cx:
            campaign_id = (
                None
                if cold or campaign_name is None
                else await q.get_or_create_campaign(cx, task_name=task.name, name=campaign_name)
            )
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
                campaign_id=campaign_id,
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
        plateau_policy=plateau_policy,
        max_consecutive_generate_errors=max_consecutive_generate_errors,
        campaign_id=campaign_id,
        initial_approaches=initial_approaches,
        reideate_after=reideate_after,
        budget_usd=config.budget_usd,
    )

    prefix_tokens: dict[str, int] = {}
    if not skip_preflight:
        prefix_tokens = await preflight(adapter, harness.builder, allowed_tiers)

    if resume_run_id is not None:
        await harness.resume()
    else:
        await harness.seed()
    await harness.bootstrap_approaches()
    if resume_run_id is None:
        await harness.inherit_campaign_roots()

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
    harness.on_budget_exhausted = controller.note_budget_exhausted
    harness.on_plateau_stop = controller.note_plateau
    if harness.spent_at_target is not None:
        # The seed itself already met the target, checked before the
        # Controller existed to be told -- tell it now so the run doesn't
        # spend anything further chasing a bar already cleared.
        controller.note_target_reached()
    if harness.budget_exhausted:
        controller.note_budget_exhausted()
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
        generated_children=summary.candidates_admitted,
        imported_roots=harness.imported_roots,
        ideation_calls=harness.ideation_calls,
        promotion_rechecks=harness.promotion_rechecks,
        budget_reservations=harness.budget_reservations,
        budget_reservation_peak=harness.budget_reservation_peak,
        controller_errors=tuple(error for _meta, error in controller.errors),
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
