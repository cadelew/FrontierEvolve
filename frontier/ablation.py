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

if TYPE_CHECKING:
    from frontier.graph.store import GraphStore
    from frontier.spec import TaskSpec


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
