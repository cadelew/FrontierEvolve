"""The whole pipeline, end to end, for zero dollars.

Real sandboxed subprocesses, a real Postgres graph, a real cascade and memo --
everything except the LLM, which is a deterministic fake emitting applicable
diffs. That combination is what lets the M1 criteria be checked without
spending anything, and it is why `MutatingAdapter` exists.
"""

import decimal
import pathlib

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.control.loop import RunConfig, StopReason
from frontier.llm.fake import MutatingAdapter, ScriptedAdapter
from frontier.llm.routing import Tier
from frontier.run import RunReport, execute_run, seed_program
from frontier.store import ContentStore

pytestmark = [pytest.mark.db, pytest.mark.sandbox, pytest.mark.timeout(300)]

_CHEAP = frozenset({Tier.CHEAP})
_FAST_STAGES = ("s0_import", "s1_smoke")


def _config(**kw) -> RunConfig:
    base = {
        "max_candidates": 8,
        "budget_usd": decimal.Decimal("100"),
        "sampler_concurrency": 4,
        "evaluator_concurrency": 2,
        "sample_interval_s": 0.05,
    }
    base.update(kw)
    return RunConfig(**base)


async def _run(graph, tmp_path, *, adapter=None, config=None, namespace="", stages=_FAST_STAGES, no_memo=False):
    return await execute_run(
        task=SPEC,
        graph=graph,
        adapter=adapter or MutatingAdapter(seed=0),
        config=config or _config(),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=_CHEAP,
        cache_namespace=namespace,
        stages=stages,
        install_signal_handlers=False,
        skip_preflight=True,
        no_memo=no_memo,
    )


async def test_a_run_produces_scored_candidates(graph, tmp_path):
    report = await _run(graph, tmp_path)

    assert report.summary.stop_reason is StopReason.MAX_CANDIDATES
    assert report.admitted > 0
    assert report.summary.candidates_evaluated > 0
    assert report.best_score is not None and report.best_score > 0
    assert report.subprocess_count > 0


async def test_a_real_run_populates_verified_score_and_graph_overhead(graph, tmp_path):
    """Two of M5's remaining reported metrics, against a real run rather
    than hand-built rows: best_verified_score needs a verification stage
    actually in scope (unlike _run()'s default _FAST_STAGES, which stops
    before s3_holdout), and graph_overhead_fraction needs GraphStore.tx()
    to have actually run inside a real execute_run call."""
    report = await _run(graph, tmp_path, stages=None, config=_config(max_candidates=6))
    assert report.best_verified_score is not None
    assert report.graph_overhead_fraction is not None
    assert 0.0 < report.graph_overhead_fraction <= 1.0


async def test_every_rejection_is_typed_and_none_are_unhandled(graph, tmp_path):
    """The M1 criterion. `generate_failures` counts tasks that raised out of
    the loop; a gate rejection is a handled outcome and is counted separately."""
    report = await _run(graph, tmp_path)
    assert report.generate_failures == 0, report.controller_errors
    for reason in report.gate_rejections:
        assert isinstance(reason, str) and reason


async def test_the_memo_pays_off_across_runs(graph, tmp_path):
    """Within one run the gate catches re-proposals before they ever reach the
    cascade, so memo hits come from the *second* run onward. That is the
    saving mechanism M1 actually delivers, and the two dedup layers are
    counted separately precisely so this is visible rather than conflated."""
    first = await _run(graph, tmp_path / "a")
    assert first.cache_hits == 0, "a single run should be deduped by the gate, not the memo"

    second = await _run(graph, tmp_path / "b")
    assert second.cache_hits > 0, "the memo did not serve anything on a repeat run"
    assert second.subprocess_count < first.subprocess_count


async def test_a_cache_namespace_forces_a_cold_run(graph, tmp_path):
    """Ablation arms must not warm-start from each other."""
    await _run(graph, tmp_path / "a")
    isolated = await _run(graph, tmp_path / "b", namespace="arm-b")
    assert isolated.cache_hits == 0


async def test_no_memo_prevents_cross_run_reuse_even_in_a_shared_namespace(graph, tmp_path):
    """M5's ablation config A: a loop-shaped baseline must see no benefit
    from memoization at all, even across seeds sharing one cache_namespace
    (the design this milestone uses so config B's memo has anything to hit).
    Same setup as `test_the_memo_pays_off_across_runs`, --no-memo added --
    contrasts directly with that test's second-run cache_hits > 0."""
    await _run(graph, tmp_path / "a", no_memo=True)
    second = await _run(graph, tmp_path / "b", no_memo=True)
    assert second.cache_hits == 0, "a no-memo run must never read back what an earlier one wrote"


async def test_target_metric_already_met_by_the_seed_stops_before_any_spend(graph, tmp_path):
    """M5's headline metric: dollars spent before first crossing a fixed
    score bar. The seed's own grid packing at n=10 is r = min(1/8, 1/6) =
    0.125 per circle, total_radius = 1.25 -- a target comfortably below
    that must be recognised as already met, before generate() ever runs,
    since on_evaluated (the ordinary path) is never called for the seed.
    """
    report = await _run(
        graph,
        tmp_path,
        config=_config(target_metric=("total_radius", 1.0)),
    )
    assert report.summary.stop_reason is StopReason.TARGET_REACHED
    assert report.spent_at_target == decimal.Decimal(0)
    assert report.candidates_at_target == 1
    assert report.summary.spent_usd == decimal.Decimal(0), "no generation should have run at all"


async def test_target_metric_stays_unset_when_never_reached(graph, tmp_path):
    report = await _run(
        graph,
        tmp_path,
        config=_config(target_metric=("total_radius", 100.0)),
    )
    assert report.summary.stop_reason is not StopReason.TARGET_REACHED
    assert report.spent_at_target is None
    assert report.candidates_at_target is None


async def test_target_metric_honours_minimize_direction(graph, tmp_path):
    """circle_packing's own metric is MAXIMIZE-only, so this overrides the
    task's metric direction to exercise the other branch directly against a
    real RunHarness -- _check_target must treat "at or below the bar" as
    reached for a MINIMIZE metric, the opposite sense from MAXIMIZE."""
    import dataclasses
    import uuid

    from frontier.eval.key import HARNESS_VERSION
    from frontier.graph import queries as q
    from frontier.normalize import NORMALIZER_VERSION
    from frontier.run import RunHarness
    from frontier.spec import MetricSpec
    from frontier.types import MetricDirection

    minimizing_task = dataclasses.replace(SPEC, metrics=(MetricSpec("total_radius", MetricDirection.MINIMIZE),))
    async with graph.tx() as cx:
        run_id = await q.insert_run(
            cx,
            task_name=minimizing_task.name,
            config={},
            runtime_image="local:test",
            machine_class="fake",
            harness_version=HARNESS_VERSION,
            normalizer_version=NORMALIZER_VERSION,
            cache_namespace="",
            seed=0,
            budget_usd=decimal.Decimal("1"),
        )
    harness = RunHarness(
        task=minimizing_task,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_program(minimizing_task),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=_CHEAP,
        stages=("s0_import",),
        target_metric=("total_radius", 2.0),
    )
    harness.gate.seen.add(f"sha256:{uuid.uuid4().hex}", f"ast1:{uuid.uuid4().hex}")  # so candidates_at_target != 0

    harness._check_target("total_radius", 3.0)  # above the bar -- not reached for MINIMIZE
    assert harness.spent_at_target is None

    harness._check_target("total_radius", 1.5)  # at or below the bar -- reached
    assert harness.spent_at_target is not None
    assert harness.candidates_at_target == 1


async def test_the_budget_is_a_hard_stop(graph, tmp_path):
    report = await _run(
        graph,
        tmp_path,
        config=_config(max_candidates=100_000, budget_usd=decimal.Decimal("0.002")),
    )
    assert report.summary.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert report.summary.spent_usd <= decimal.Decimal("0.002")
    assert report.summary.candidates_evaluated < 1000


async def test_an_adapter_that_only_emits_garbage_still_terminates(graph, tmp_path):
    """Every reply is rejected, so nothing is ever admitted. The run must end
    on a stop condition rather than spinning."""
    adapter = ScriptedAdapter(["not a diff at all"])
    report = await _run(
        graph,
        tmp_path,
        adapter=adapter,
        config=_config(max_candidates=10, budget_usd=decimal.Decimal("0.01")),
    )
    # One: the seed program, which is a candidate in its own right and is
    # registered with the gate so a model re-proposing it is caught as a
    # duplicate. Nothing the adapter produced was admitted.
    assert report.admitted == 1
    assert report.generate_failures == 0  # rejected, not crashed
    assert sum(report.gate_rejections.values()) > 0


async def test_the_graph_records_what_happened(graph, tmp_path):
    report = await _run(graph, tmp_path)

    async with graph.tx() as cx:
        runs = await (await cx.execute("SELECT * FROM run WHERE id = %s", (report.run_id,))).fetchone()
        actions = await (
            await cx.execute("SELECT count(*) AS n FROM action WHERE run_id = %s", (report.run_id,))
        ).fetchone()
        candidates = await (
            await cx.execute("SELECT count(*) AS n FROM candidate WHERE run_id = %s", (report.run_id,))
        ).fetchone()
        evaluations = await (await cx.execute("SELECT count(*) AS n FROM evaluation")).fetchone()
        edges = await (await cx.execute("SELECT count(*) AS n FROM edge WHERE kind = 'evaluated_by'")).fetchone()
        events = await (
            await cx.execute("SELECT count(*) AS n FROM event WHERE run_id = %s", (report.run_id,))
        ).fetchone()

    assert runs["status"] == "finished"
    assert runs["stop_reason"] == "max_candidates"
    assert actions["n"] > 0
    assert candidates["n"] == report.admitted
    assert evaluations["n"] > 0
    assert edges["n"] > 0, "candidates were evaluated but not linked to their evaluations"
    assert events["n"] > 0


async def test_real_usage_and_cost_are_recorded_per_action(graph, tmp_path):
    """Cost comes from usage fields, and the raw dict is kept so a wrong price
    table can be corrected retroactively."""
    report = await _run(graph, tmp_path)
    async with graph.tx() as cx:
        rows = await (
            await cx.execute(
                "SELECT usage, cost_usd, price_table_version FROM action "
                "WHERE run_id = %s AND kind = 'generate' AND status = 'done'",
                (report.run_id,),
            )
        ).fetchall()
    assert rows
    for row in rows:
        assert row["usage"]["output_tokens"] > 0
        assert row["cost_usd"] > 0
        assert row["price_table_version"]


async def test_the_run_config_is_recorded_so_the_run_is_reproducible(graph, tmp_path):
    report = await _run(graph, tmp_path, namespace="arm-x")
    async with graph.tx() as cx:
        row = await (await cx.execute("SELECT * FROM run WHERE id = %s", (report.run_id,))).fetchone()
    assert row["cache_namespace"] == "arm-x"
    assert row["config"]["allowed_tiers"] == ["cheap"]
    assert row["runtime_image"].startswith("local:")
    assert row["normalizer_version"] and row["harness_version"]


async def test_m1_criteria_are_reported_with_their_numbers(graph, tmp_path):
    """A bare pass/fail hides whether a criterion was met comfortably or by a
    hair, and one of them is known to be in tension with the rest."""
    report = await _run(graph, tmp_path)
    criteria = report.m1_criteria()
    assert {
        "duplicate_work_avoided",
        "zero_unhandled_patch_failures",
        "evaluator_idle_below_20pct",
        "evaluator_is_the_saturated_pool",
        "prefix_cached_from_the_second_sample",
    } == set(criteria)
    for _name, (ok, detail) in criteria.items():
        assert isinstance(ok, bool)
        assert detail, "a criterion reported no number behind its verdict"

    # The split is always shown, so a total cannot hide which layer did the work.
    ok, detail = criteria["duplicate_work_avoided"]
    assert "at the gate" in detail and "from the memo" in detail


async def test_circle_packing_is_sampler_bound_even_against_an_instant_fake(graph, tmp_path):
    """A measured property of this task, not of the LLM.

    circle_packing evaluates in roughly 65 ms per stage, and per-candidate
    bookkeeping -- the gate, four database transactions, the controller loop --
    costs more than that. So the evaluator cannot be saturated even by an
    adapter that returns instantly, let alone by a real model at several
    seconds a sample.

    This is the plan's own design precondition failing, quantified: the graph
    only pays for itself when evaluation is expensive, and here it is not. The
    utilization criteria are therefore reported as not applicable rather than
    failed, because failing them would be reporting the wrong thing.
    """
    report = await _run(graph, tmp_path)
    assert report.sampler_bound
    detail = report.m1_criteria()["evaluator_idle_below_20pct"][1]
    assert "n/a" in detail and "sampler-bound" in detail


def test_the_sampler_bound_test_is_a_measurement_not_an_assumption():
    """The arithmetic, in isolation: a workload is sampler-bound exactly when
    candidates arrive slower than the evaluator could chew through them."""
    from frontier.control.loop import RunSummary, StopReason
    from frontier.control.pool import PoolStats

    def report_with(*, evaluated: int, wall: float, mean_eval_s: float, limit: int = 4):
        summary = RunSummary(stop_reason=StopReason.MAX_CANDIDATES, candidates_evaluated=evaluated, wall_s=wall)
        summary.sampler = PoolStats(limit=8)
        summary.evaluator = PoolStats(limit=limit)
        return RunReport(
            run_id=None,
            summary=summary,
            gate_rejections={},
            admitted=evaluated,
            best_score=None,
            best_stage=None,
            cache_hits=0,
            subprocess_count=0,
            generate_failures=0,
            prefix_tokens={},
            mean_eval_s=mean_eval_s,
        )

    # 10/s delivered against 4/0.065 = 62/s capacity: sampler-bound.
    assert report_with(evaluated=100, wall=10.0, mean_eval_s=0.065).sampler_bound
    # 10/s delivered against 4/2.0 = 2/s capacity: the evaluator is the wall.
    assert not report_with(evaluated=100, wall=10.0, mean_eval_s=2.0).sampler_bound


async def test_sampling_statistics_are_recorded(graph, tmp_path):
    report = await _run(graph, tmp_path)
    assert report.sampling is not None
    assert report.sampling.samples > 0
    assert report.sampling.median_output_tokens > 0
    assert report.mean_eval_s > 0


# -- M2 criteria (--assert-m2) ------------------------------------------------


async def test_m2_criteria_are_reported_with_their_numbers(graph, tmp_path):
    """The same shape as `m1_criteria`: every criterion carries the number
    behind its verdict, not a bare pass/fail. Uses `TopK`, not
    `CellNeighbours` -- `CellNeighbours` only shows extra context when its
    filled cells happen to be spatially adjacent, which is a real, seed-
    dependent property of a run (R1's documented occupancy risk), not
    something a wiring test should depend on. `TopK(k=3)` shows multiple
    programs unconditionally once the archive holds 2+ elites, so this
    isolates "does the multi-parent path actually write the edges" from
    "did this particular run's archive happen to fill adjacent cells."""
    from frontier.context import TopK

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=4),
        config=_config(max_candidates=60),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas2"),
        allowed_tiers=_CHEAP,
        cache_namespace="assert-m2",
        stages=("s0_import", "s1_smoke"),
        recipe=TopK(k=3),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    criteria = report.m2_criteria()
    assert {
        "archive_filled_more_than_one_cell",
        "every_evaluated_candidate_has_a_cell_and_recipe",
        "inspired_by_exceeds_admitted_candidates",
        "recipe_attribution_has_children",
    } == set(criteria)
    for _name, (ok, detail) in criteria.items():
        assert isinstance(ok, bool)
        assert detail, "a criterion reported no number behind its verdict"

    assert report.archive_size > 1, "the archive did not fill enough for this to be a meaningful check"
    assert all(ok for ok, _ in criteria.values()), criteria
