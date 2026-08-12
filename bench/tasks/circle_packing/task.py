"""TaskSpec for circle_packing.

The cascade is the plan's four stages: parse and import, a tiny instance, the
full benchmark, then held-out verification. Most candidates die in the first
two for near-zero cost, which is what makes early kill worth more than any
other throughput optimization -- it removes work from the scarce resource.

Every stage is THROUGHPUT. The objective is a sum of radii: a quality score,
not a wall-clock measurement, so contention with sibling evaluations cannot
corrupt it. An earlier version declared a MEASUREMENT stage over this same
metric, which paid five times the cost to measure a variance that is zero by
construction. Measurement-mode coverage lives in `sleep_probe`, which has an
actual timing metric.

`descriptors` declares a 4x4 MAP-Elites grid (M2) over two axes the evaluator
computes alongside the objective -- see evaluator.py for what each measures
and why they are free. Four bins per axis is deliberately coarse: at the run
sizes affordable here (tens to low hundreds of candidates), a finer grid would
mostly be empty cells. Both read from `s2_full`, the scoring stage, so a
descriptor and the score it accompanies always describe the same run of the
same instance.
"""

from __future__ import annotations

import pathlib

from frontier.spec import DescriptorSpec, MetricSpec, StageSpec, TaskSpec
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
    descriptors=(
        DescriptorSpec("radius_cv", edges=(0.02, 0.10, 0.25)),
        DescriptorSpec("wall_contact", edges=(0.25, 0.50, 0.75)),
    ),
    stages=(
        # Stage 0: does it import and is `pack` callable at all? Declares
        # independence from both shard and seed, so one evaluation of a given
        # program serves every shard and every seed -- the cheapest and
        # highest-frequency memo hit in the system.
        StageSpec(
            name="s0_import",
            timeout_s=5.0,
            shard_ids=("tiny",),
            depends_on_shard=False,
            depends_on_seed=False,
        ),
        # Stage 1: a real but tiny instance. Catches most wrong answers for
        # roughly the cost of a process spawn.
        StageSpec(name="s1_smoke", timeout_s=5.0, shard_ids=("n10",)),
        # Stage 2: the published instance. The timeout is generous because
        # this is where a real candidate (annealing, gradient descent) is
        # supposed to spend time -- the stage has to permit an expensive
        # candidate for the cascade to be worth anything.
        StageSpec(name="s2_full", timeout_s=30.0, shard_ids=("n26",)),
        # Stage 3: held-out. Frontier candidates only. Shard names are opaque
        # on purpose -- see holdout.py.
        StageSpec(
            name="s3_holdout",
            timeout_s=30.0,
            shard_ids=("holdout_a", "holdout_b"),
            verification=True,
        ),
    ),
    deterministic=True,
    evaluator_version="4",  # stage zero is import-only; old stage-zero cache rows called pack()
    required_symbols=("pack",),
)
