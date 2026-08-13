import decimal
import pathlib

import pytest

from frontier.control.loop import EvalJob
from frontier.graph import queries as q
from frontier.llm.fake import MutatingAdapter
from frontier.llm.routing import Tier
from frontier.normalize import program_hashes
from frontier.run import RunHarness
from frontier.spec import MetricSpec, StageSpec, TaskSpec
from frontier.store import ContentStore
from frontier.types import FailureKind, MetricDirection

pytestmark = [pytest.mark.db, pytest.mark.sandbox, pytest.mark.timeout(120)]


async def _candidate(graph, harness, source: str):
    exact, norm = program_hashes(source.encode())
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx,
            run_id=harness.run_id,
            generation=1,
            exact_hash=exact,
            norm_hash=norm,
            status="candidate",
            source_hash=harness.store.put_text(source),
        )
    harness.generations[candidate_id] = 1
    harness.patch_depths[candidate_id] = 0
    harness._candidate_sources[candidate_id] = source
    return EvalJob(candidate_id=candidate_id, source_bytes=source.encode(), norm_hash=norm, seed=0)


async def test_promotion_rejects_process_randomness_and_persists_stable_aggregate(graph, tmp_path):
    evaluator = pathlib.Path(tmp_path) / "evaluator.py"
    evaluator.write_text(
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=float(candidate.solve()))\n"
    )
    task = TaskSpec(
        name="promotion_probe",
        description="Return a numeric score.",
        evaluator_path=evaluator,
        metrics=(MetricSpec("score", MetricDirection.MAXIMIZE),),
        stages=(StageSpec("score", timeout_s=5.0),),
        required_symbols=("solve",),
        promotion_repeats=3,
        max_promotion_score_spread=0.1,
    )
    store = ContentStore(pathlib.Path(tmp_path) / "cas")
    async with graph.tx() as cx:
        run_id = await q.insert_run(
            cx,
            task_name=task.name,
            config={},
            runtime_image="local:test",
            machine_class="local-dev",
            harness_version="test",
            normalizer_version="test",
            cache_namespace="promotion",
            seed=0,
            budget_usd=decimal.Decimal("1"),
        )
    harness = RunHarness(
        task=task,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source="def solve():\n    return 0.0\n",
        work_root=pathlib.Path(tmp_path),
        store=store,
        allowed_tiers=frozenset({Tier.CHEAP}),
    )
    await harness.seed()

    varying = await _candidate(graph, harness, "import os\ndef solve():\n    return float(os.getpid())\n")
    rejected = await harness.evaluate(varying)
    assert not rejected.ok
    assert rejected.terminal_failure is not None
    assert rejected.terminal_failure.failure_kind is FailureKind.NONDETERMINISTIC

    fixed = await _candidate(graph, harness, "def solve():\n    return 1.0\n")
    accepted = await harness.evaluate(fixed)
    assert accepted.ok
    metric = accepted.metric("score", stage="score")
    assert metric is not None and metric.n == 3 and metric.variance == 0
    async with graph.tx() as cx:
        row = await (await cx.execute("SELECT features FROM candidate WHERE id = %s", (fixed.candidate_id,))).fetchone()
    descriptors = row["features"]["descriptors"]
    assert descriptors["promotion_n"] == 3.0
    assert descriptors["promotion_scores"] == [1.0, 1.0, 1.0]
