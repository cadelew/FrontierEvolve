import dataclasses
import decimal
import pathlib
import uuid

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.control.loop import RunConfig
from frontier.llm.fake import MutatingAdapter
from frontier.llm.routing import Tier
from frontier.run import execute_run, seed_program
from frontier.store import ContentStore

pytestmark = [pytest.mark.db, pytest.mark.sandbox, pytest.mark.timeout(120)]


async def _campaign_run(
    graph,
    root: pathlib.Path,
    *,
    campaign: str,
    cold: bool,
    max_candidates: int,
    initial_approaches: int,
):
    task = dataclasses.replace(SPEC, promotion_repeats=1, max_promotion_score_spread=None)
    return await execute_run(
        task=task,
        graph=graph,
        adapter=MutatingAdapter(seed=4),
        config=RunConfig(
            max_candidates=max_candidates,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.03,
        ),
        seed_source=seed_program(task),
        work_root=root,
        store=ContentStore(root / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import", "s1_smoke"),
        install_signal_handlers=False,
        skip_preflight=True,
        campaign_name=campaign,
        cold=cold,
        initial_approaches=initial_approaches,
    )


async def test_campaign_warm_roots_are_re_evaluated_and_cold_runs_are_isolated(graph, tmp_path):
    campaign = f"test-{uuid.uuid4()}"
    first = await _campaign_run(
        graph,
        pathlib.Path(tmp_path),
        campaign=campaign,
        cold=False,
        max_candidates=6,
        initial_approaches=3,
    )
    assert first.generated_children == 6
    assert first.ideation_calls == 1

    async with graph.tx() as cx:
        counts = await (
            await cx.execute(
                """
                SELECT a.id, count(at.effect) AS attempts
                  FROM approach a
                  LEFT JOIN approach_attempt at ON at.approach_id = a.id
                 WHERE a.origin_run_id = %s
                 GROUP BY a.id
                """,
                (first.run_id,),
            )
        ).fetchall()
    assert len(counts) == 3
    assert all(row["attempts"] >= 2 for row in counts)

    warm = await _campaign_run(
        graph,
        pathlib.Path(tmp_path),
        campaign=campaign,
        cold=False,
        max_candidates=0,
        initial_approaches=3,
    )
    assert warm.generated_children == 0
    assert warm.imported_roots > 0

    cold = await _campaign_run(
        graph,
        pathlib.Path(tmp_path) / "cold",
        campaign=campaign,
        cold=True,
        max_candidates=0,
        initial_approaches=3,
    )
    assert cold.imported_roots == 0
    async with graph.tx() as cx:
        row = await (await cx.execute("SELECT campaign_id FROM run WHERE id = %s", (cold.run_id,))).fetchone()
    assert row["campaign_id"] is None
