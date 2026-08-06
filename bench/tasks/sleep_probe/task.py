"""TaskSpec for sleep_probe. Test infrastructure -- see evaluator.py."""

from __future__ import annotations

import pathlib

from frontier.spec import EvalMode, MetricSpec, StageSpec, TaskSpec
from frontier.types import MetricDirection

_HERE = pathlib.Path(__file__).parent

SPEC = TaskSpec(
    name="sleep_probe",
    description="Synthetic task with shard-parameterized duration. Test infrastructure, not a benchmark.",
    evaluator_path=_HERE / "evaluator.py",
    metrics=(
        MetricSpec("score", MetricDirection.MAXIMIZE),
        MetricSpec("slept_s", MetricDirection.MINIMIZE),
    ),
    stages=(
        StageSpec(name="fast", timeout_s=10.0, shard_ids=("instant",)),
        StageSpec(name="slow", timeout_s=30.0, shard_ids=("long",)),
        # The measurement-mode subject. A generous CV threshold: the point is
        # to exercise concurrency-1 serialization and the merge into
        # (mean, variance, n), not to police this machine's timer noise.
        StageSpec(
            name="timed",
            timeout_s=30.0,
            mode=EvalMode.MEASUREMENT,
            repeats=3,
            shard_ids=("short",),
            max_coefficient_of_variation=0.90,
        ),
    ),
    deterministic=True,
    evaluator_version="1",
    required_symbols=("run",),
)
