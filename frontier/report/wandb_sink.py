"""W&B sink for `frontier ablate`'s cross-seed comparison (M5 PR5).

Postgres stays the source of truth -- every scalar this logs already lives
in the schema, directly or via frontier/graph/queries.py, and
`frontier.ablation.summarize` reads it back with no dependency on W&B at
all. This module exists because comparing runs across seeds and configs by
hand-written SQL is exactly the job an experiment-tracking tool exists to
do; adopting one instead of extending `frontier report` again was M5's own
build-vs-adopt call.

`wandb` is an optional dependency (`pip install '.[wandb]'`) and every
failure here is a warning, never an exception: a live run that already
cost real API money must not be lost because the logging sidecar broke.
"""

from __future__ import annotations

import dataclasses
import decimal
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from frontier.run import RunReport


def _scalar_metrics(report: RunReport) -> dict[str, float]:
    """Every numeric field on RunReport and its nested RunSummary, logged
    as a flat metric. Dicts (gate_rejections, arm_distribution, ...),
    enums, strings, and the run_id are deliberately not metrics -- they go
    into wandb's `config` instead, as run identity rather than a series."""
    metrics: dict[str, float] = {}
    for f in dataclasses.fields(report):
        value = getattr(report, f.name)
        if isinstance(value, (int, float, decimal.Decimal)):
            metrics[f.name] = float(value)
    for f in dataclasses.fields(report.summary):
        value = getattr(report.summary, f.name)
        if isinstance(value, (int, float, decimal.Decimal)):
            metrics[f"summary_{f.name}"] = float(value)
    return metrics


def log_run(
    report: RunReport,
    *,
    task_name: str,
    ablation_label: str | None,
    seed: int,
    project: str = "frontier-evolve",
) -> None:
    """Log one finished run as one W&B run. `ablation_label` and `seed`
    become the group/name so the W&B UI can compare seeds within a config
    and configs within a task exactly the way `frontier report --ablation`
    does over Postgres."""
    try:
        import wandb
    except ImportError:
        warnings.warn(
            "wandb is not installed (pip install '.[wandb]') -- skipping W&B logging for this run",
            stacklevel=2,
        )
        return

    try:
        run = wandb.init(
            project=project,
            group=f"{task_name}-{ablation_label}" if ablation_label else task_name,
            name=f"{ablation_label or task_name}-seed{seed}",
            config={
                "task": task_name,
                "ablation_label": ablation_label,
                "seed": seed,
                "recipe": report.recipe,
                "scheduler": report.scheduler,
                "stop_reason": report.summary.stop_reason.value,
                "run_id": str(report.run_id),
            },
            reinit=True,
        )
        try:
            run.log(_scalar_metrics(report))
        finally:
            run.finish()
    except Exception as exc:
        warnings.warn(f"W&B logging failed ({type(exc).__name__}: {exc}) -- continuing without it", stacklevel=2)
