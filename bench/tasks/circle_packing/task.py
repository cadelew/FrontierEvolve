"""TaskSpec for circle_packing. See evaluator.py for the objective and the
candidate contract."""

from __future__ import annotations

import pathlib

from frontier.spec import EvalMode, MetricSpec, StageSpec, TaskSpec
from frontier.types import MetricDirection

_HERE = pathlib.Path(__file__).parent

SPEC = TaskSpec(
    name="circle_packing",
    description=(
        "Pack n non-overlapping circles into the unit square, maximizing "
        "the sum of radii. AlphaEvolve's paper used this objective (n=26) "
        "as one of its published results."
    ),
    evaluator_path=_HERE / "evaluator.py",
    metrics=(MetricSpec("total_radius", MetricDirection.MAXIMIZE),),
    stages=(
        StageSpec(name="parse_check", timeout_s=5.0, mode=EvalMode.THROUGHPUT),
        StageSpec(name="full", timeout_s=10.0, mode=EvalMode.THROUGHPUT),
        StageSpec(name="timing", timeout_s=15.0, mode=EvalMode.MEASUREMENT, repeats=5),
    ),
    deterministic=True,
    evaluator_version="1",
)
