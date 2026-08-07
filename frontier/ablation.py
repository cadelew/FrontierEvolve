"""M5's ablation ladder: four configs, each adding exactly one M1/M2/M3
mechanism on top of a loop-shaped baseline. See docs/plan.md:504 for the
table this mirrors, and docs/plan.md:519 for the standard the D-C
comparison in particular is held to: a null result there is a publishable
finding, not a bug.
"""

from __future__ import annotations

import collections
import dataclasses
import decimal
import statistics
from typing import TYPE_CHECKING

from frontier.graph import queries as q
from frontier.types import MetricDirection

if TYPE_CHECKING:
    import pathlib

    from frontier.eval.cascade import CascadeResult
    from frontier.graph.store import GraphStore
    from frontier.spec import TaskSpec
    from frontier.store import ContentStore


@dataclasses.dataclass(frozen=True, slots=True)
class AblationConfig:
    label: str
    recipe: str
    scheduler: str
    tiers: tuple[str, ...]
    no_memo: bool


# A: loop-shaped baseline -- top-k context, one model, no memo benefit even
#    though B-D share a cache_namespace per config across seeds (the memo
#    is invisible within one cold run; --no-memo is what makes A structurally
#    unable to benefit from that shared namespace, which is what makes A-B a
#    real comparison rather than a vacuous one).
# B: + memoized evaluation (M1).
# C: + cost-aware routing (M2): the bandit picks (mode, tier) across all
#    three tiers instead of a fixed cheap-only table.
# D: + relational context (M3): cell_neighbours instead of top_k.
CONFIGS: dict[str, AblationConfig] = {
    "A": AblationConfig("A", recipe="top_k", scheduler="static", tiers=("cheap",), no_memo=True),
    "B": AblationConfig("B", recipe="top_k", scheduler="static", tiers=("cheap",), no_memo=False),
    "C": AblationConfig("C", recipe="top_k", scheduler="bandit", tiers=("cheap", "mid", "strong"), no_memo=False),
    "D": AblationConfig(
        "D", recipe="cell_neighbours", scheduler="bandit", tiers=("cheap", "mid", "strong"), no_memo=False
    ),
}

CONFIG_LABELS_IN_ORDER = ("A", "B", "C", "D")


def cache_namespace_for(task_ref: str, label: str) -> str:
    """Deterministic and shared across every seed of one (task, config) --
    the memo only pays off across runs in the same namespace, and repeated
    `frontier ablate` invocations must land on the same namespace as the
    first one for resumability to mean anything."""
    return f"ablate:{task_ref}:{label}"


def machine_class_for(adapter: str) -> str:
    """A free (fake-adapter) validation matrix and a live one deliberately
    share task, labels, and seed range -- the same command validates for
    free and then runs for real. machine_class is what keeps their cells
    from colliding on resume and their results from being averaged
    together; see find_finished_ablation_run's docstring for the failure
    this prevents."""
    return "ablate-fake" if adapter == "fake" else "ablate-live"


@dataclasses.dataclass(frozen=True, slots=True)
class EqualNRow:
    """One config's verified quality measured over a *fixed* number of
    candidates per seed, so configs that verify at different rates stay
    comparable."""

    label: str
    n_cells: int
    top_n: int
    mean_best_verified: float | None
    mean_mean_verified: float | None
    verified_attempted: int
    verified_ok: int

    @property
    def verify_failure_rate(self) -> float | None:
        return 1.0 - (self.verified_ok / self.verified_attempted) if self.verified_attempted else None


def held_out_score(result: CascadeResult, *, metric: str, stage: str) -> float | None:
    """One candidate's held-out score: the mean across *every* shard of
    `stage`, not one shard and not the best of them.

    `s3_holdout` runs two independent held-out instances, and they are not
    equally hard -- holdout_b tops out well above holdout_a on this task.
    Reading a single shard (which is what `CascadeResult.metric` does when
    given no `shard_id`) silently reports one instance; taking the max
    across shards reports whichever instance happened to be easier. Both
    are the cross-instance comparability error `CascadeResult.metric`'s own
    docstring warns about, one stage down.

    `None` when no shard produced the metric at all.
    """
    values = [
        outcome.result.metric(metric).mean
        for outcome in result.stages
        if outcome.stage == stage and outcome.result.has_metric(metric)
    ]
    return statistics.fmean(values) if values else None


async def reverify_equal_n(
    graph: GraphStore,
    task: TaskSpec,
    *,
    machine_class: str,
    top_n: int,
    work_root: pathlib.Path,
    store: ContentStore,
) -> list[EqualNRow]:
    """Re-verify each run's top-N scoring candidates on the held-out stage.

    Costs nothing: evaluation is a local sandboxed subprocess, and every
    candidate's source is already reconstructable from the graph. Runs that
    already verified a candidate get it served straight from the memo, since
    this reproduces the run's own cache-key inputs (`cache_namespace`,
    `machine_class`, `seed`) rather than inventing new ones.

    Fixes the sampling confound described in `top_candidates_by_score`: a
    static-scheduler run verifies everything while a bandit run verifies only
    what it admits, so their raw `best_verified_score`s are maxima over very
    different sample counts. Both the max and the *mean* over the same N are
    returned -- the mean is the more honest comparison, since a max still
    rewards whichever config happened to get lucky once.
    """
    from frontier.eval.cascade import Cascade, MemoStore, SourceMaterializer
    from frontier.eval.local import LocalRunner
    from frontier.lineage import materialize

    metric = task.metrics[0].name
    direction = task.metric_direction(metric)
    verification_stages = tuple(s.name for s in task.stages if s.verification)
    if not verification_stages:
        return []
    stage = verification_stages[-1]

    async with graph.tx() as cx:
        cells = await q.ablation_cells(cx, task_name=task.name, machine_class=machine_class)

    by_label: dict[str, list[q.AblationCellRow]] = collections.defaultdict(list)
    for cell in cells:
        by_label[cell.ablation_label].append(cell)

    rows: list[EqualNRow] = []
    for label in CONFIG_LABELS_IN_ORDER:
        group = by_label.get(label, [])
        if not group:
            continue
        per_cell_best: list[float] = []
        per_cell_mean: list[float] = []
        attempted = 0
        ok = 0
        for cell in group:
            async with graph.tx() as cx:
                run = await q.get_run(cx, cell.run_id)
                if run is None:
                    continue
                top = await q.top_candidates_by_score(
                    cx,
                    cell.run_id,
                    task_name=task.name,
                    metric=metric,
                    stage=task.scoring_stage,
                    direction=direction,
                    limit=top_n,
                )
            # Rebuilt per run: the memo's cache key is namespaced by the
            # run's own cache_namespace and machine_class, and a shared
            # instance would silently miss on every lookup.
            cascade = Cascade(
                task=task,
                runner=LocalRunner(store=store, work_root=work_root / "eval", machine_class=run.machine_class),
                memo=MemoStore(
                    graph,
                    run_id=cell.run_id,
                    task=task,
                    machine_class=run.machine_class,
                    cache_namespace=run.cache_namespace,
                ),
                materializer=SourceMaterializer(work_root / "materialized"),
                stages=(stage,),
            )
            scores: list[float] = []
            for candidate in top:
                async with graph.tx() as cx:
                    source = await materialize(cx, store, candidate.candidate_id)
                result = await cascade.evaluate(
                    source_bytes=source.encode("utf-8"),
                    norm_hash=candidate.norm_hash,
                    seed=run.seed,
                    candidate_id=candidate.candidate_id,
                )
                attempted += 1
                measured = held_out_score(result, metric=metric, stage=stage) if result.ok else None
                if measured is not None:
                    ok += 1
                    scores.append(measured)
            if scores:
                per_cell_best.append(max(scores) if direction is MetricDirection.MAXIMIZE else min(scores))
                per_cell_mean.append(statistics.fmean(scores))
        rows.append(
            EqualNRow(
                label=label,
                n_cells=len(group),
                top_n=top_n,
                mean_best_verified=statistics.fmean(per_cell_best) if per_cell_best else None,
                mean_mean_verified=statistics.fmean(per_cell_mean) if per_cell_mean else None,
                verified_attempted=attempted,
                verified_ok=ok,
            )
        )
    return rows


@dataclasses.dataclass(frozen=True, slots=True)
class AblationSummaryRow:
    label: str
    n_cells: int
    mean_spent_usd: decimal.Decimal
    mean_best_score: float | None
    mean_best_verified_score: float | None


async def summarize(graph: GraphStore, task: TaskSpec, *, machine_class: str) -> list[AblationSummaryRow]:
    """Cross-seed, per-config means, read straight from Postgres -- not from
    any in-memory state, so this works identically whether the cells behind
    it ran in this process or across a dozen resumed `frontier ablate`
    invocations. `best_score`/`best_verified_score` are recomputed per cell
    via `best_verified_score()`, which is stage-scoped rather than
    verification-specific: passing the task's own scoring stage reads the
    same number `RunHarness.best_score` tracked in memory during the run.

    `machine_class` selects which matrix to summarize -- a fake-adapter
    validation run and a live run can share every other identifier
    (task, labels, seeds), and must never be averaged together.
    """
    metric = task.metrics[0].name
    direction = task.metric_direction(metric)
    verification_stages = tuple(s.name for s in task.stages if s.verification)

    async with graph.tx() as cx:
        cells = await q.ablation_cells(cx, task_name=task.name, machine_class=machine_class)
        by_label: dict[str, list[q.AblationCellRow]] = collections.defaultdict(list)
        for cell in cells:
            by_label[cell.ablation_label].append(cell)

        rows: list[AblationSummaryRow] = []
        for label in CONFIG_LABELS_IN_ORDER:
            group = by_label.get(label, [])
            if not group:
                continue
            best_scores: list[float] = []
            best_verified: list[float] = []
            for cell in group:
                score = await q.best_verified_score(
                    cx, cell.run_id, task_name=task.name, metric=metric, stage=task.scoring_stage, direction=direction
                )
                if score is not None:
                    best_scores.append(score)
                if verification_stages:
                    verified = await q.best_verified_score(
                        cx,
                        cell.run_id,
                        task_name=task.name,
                        metric=metric,
                        stage=verification_stages[-1],
                        direction=direction,
                    )
                    if verified is not None:
                        best_verified.append(verified)
            rows.append(
                AblationSummaryRow(
                    label=label,
                    n_cells=len(group),
                    mean_spent_usd=sum((cell.spent_usd for cell in group), decimal.Decimal(0)) / len(group),
                    mean_best_score=statistics.fmean(best_scores) if best_scores else None,
                    mean_best_verified_score=statistics.fmean(best_verified) if best_verified else None,
                )
            )
        return rows
