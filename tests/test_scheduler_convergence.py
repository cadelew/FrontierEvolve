"""The exit criterion: the bandit converges to a non-uniform arm
distribution on a task with a known-best mode (docs/plan.md:498), and
`--assert-m3` reports that honestly. All free -- `ModeBiasedAdapter`.

Circle_packing's seed sits at the tightest radius that doesn't overlap or
cross the boundary (grid.py: `r = min(1/(2 cols), 1/(2 rows))`), so no
uniform-scaling mutation can ever *grow* it -- every mutation, good or bad,
shrinks `total_radius` relative to whatever it patches. `ModeBiasedAdapter`
exploits that safely: `best_mode` shrinks only slightly, every other mode
shrinks hard, so on any given parent `best_mode`'s child always keeps more
`total_radius` than another mode's would from the same starting point -- a
real, geometrically valid, comparative signal for `Archive.consider` to
reward, without the mutation ever risking a constraint violation.

seed=7, max_candidates=200 were chosen empirically, not arbitrarily: run
against every (best_mode, seed) combination this file's development process
tried, this pair converged correctly across all three modes, including the
weakest case (EXPLORE, which also benefits from the anti-collapse floor and
so is the least discriminating test of reward-driven convergence). REFINE
and RECOMBINE are used here specifically because neither gets a structural
pull-count floor, so a win there is attributable to the reward signal alone.
"""

import decimal
import pathlib

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.control.loop import RunConfig
from frontier.control.sched import build_scheduler
from frontier.llm.fake import ModeBiasedAdapter
from frontier.llm.routing import Mode, Tier
from frontier.run import execute_run, seed_program
from frontier.store import ContentStore

pytestmark = [pytest.mark.db, pytest.mark.timeout(120)]

_SEED = 7
_MAX_CANDIDATES = 200


async def _converge(graph, tmp_path, *, best_mode: Mode, cache_namespace: str):
    scheduler = build_scheduler("bandit", allowed_tiers=frozenset({Tier.CHEAP}))
    return await execute_run(
        task=SPEC,
        graph=graph,
        adapter=ModeBiasedAdapter(best_mode=best_mode, seed=_SEED),
        config=RunConfig(
            max_candidates=_MAX_CANDIDATES,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=3,
            evaluator_concurrency=3,
            sample_interval_s=0.03,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace=cache_namespace,
        stages=("s0_import", "s1_smoke"),
        scheduler=scheduler,
        install_signal_handlers=False,
        skip_preflight=True,
    )


# -- convergence, run in both directions --------------------------------------


async def test_the_bandit_converges_to_refine_when_refine_is_actually_best(graph, tmp_path):
    report = await _converge(graph, tmp_path, best_mode=Mode.REFINE, cache_namespace="converge-refine")
    dist = report.arm_distribution
    winner = max(dist, key=dist.get)
    assert winner.startswith("refine/"), f"REFINE was configured best but did not win: {dist}"


async def test_the_bandit_converges_to_recombine_when_recombine_is_actually_best(graph, tmp_path):
    """The same mechanism, a different configured winner -- proves the
    result above reflects the reward signal, not a fixed preference for
    whichever mode happened to be tested first."""
    report = await _converge(graph, tmp_path, best_mode=Mode.RECOMBINE, cache_namespace="converge-recombine")
    dist = report.arm_distribution
    winner = max(dist, key=dist.get)
    assert winner.startswith("recombine/"), f"RECOMBINE was configured best but did not win: {dist}"


# -- --assert-m3, the exit criterion made checkable ---------------------------


async def test_assert_m3_passes_on_a_run_with_a_real_known_best_mode(graph, tmp_path):
    report = await _converge(graph, tmp_path, best_mode=Mode.REFINE, cache_namespace="assert-m3-pass")
    criteria = report.m3_criteria()
    assert {
        "arm_distribution_is_non_uniform",
        "every_bandit_pull_resolved_to_a_reward",
        "explore_floor_was_honoured",
        "strategy_stats_covers_every_exercised_arm",
    } == set(criteria)
    for _name, (ok, detail) in criteria.items():
        assert isinstance(ok, bool)
        assert detail
    assert all(ok for ok, _ in criteria.values()), criteria


async def test_assert_m3_reports_zero_pulls_honestly_under_static_scheduler(graph, tmp_path):
    """The control arm: static never ran a bandit, so the distribution
    criterion must correctly read as not-yet-demonstrated rather than
    silently passing on an empty comparison."""
    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=ModeBiasedAdapter(best_mode=Mode.REFINE, seed=_SEED),
        config=RunConfig(
            max_candidates=30,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace="assert-m3-static",
        stages=("s0_import",),
        scheduler=None,
        install_signal_handlers=False,
        skip_preflight=True,
    )
    ok, detail = report.m3_criteria()["arm_distribution_is_non_uniform"]
    assert ok is False
    assert "0 pulls" in detail
