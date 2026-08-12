"""The bandit wired into a real run: `--scheduler bandit` end to end.

`tests/test_scheduler.py` covers `DiscountedUCB`/`reward_for`/`CostTracker`
in isolation. This file covers the wiring that connects them to a real run --
propensity and reward actually landing on `action` rows, a gate rejection
being rewarded immediately rather than left unresolved, and bandit state
surviving `--resume` -- none of which the pure-logic tests can see, since
they never touch `RunHarness` or the database.

The `static` scheduler (default, unchanged M1/M2 behaviour) is exercised
implicitly by every other DB test in this suite continuing to pass unmodified
against the wiring in this file; it gets no dedicated tests of its own here.
"""

import decimal
import itertools
import math
import pathlib
import uuid

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.archive import Elite
from frontier.control.loop import RunConfig, StopReason
from frontier.control.sched import Arm, DiscountedUCB, build_scheduler
from frontier.eval.key import HARNESS_VERSION
from frontier.graph import queries as q
from frontier.llm.fake import MutatingAdapter
from frontier.llm.routing import Mode, Tier
from frontier.normalize import NORMALIZER_VERSION
from frontier.run import RunHarness, execute_run, seed_program
from frontier.store import ContentStore

pytestmark = [pytest.mark.db, pytest.mark.timeout(60)]


def _bandit(tiers=frozenset({Tier.CHEAP})) -> DiscountedUCB:
    scheduler = build_scheduler("bandit", allowed_tiers=tiers)
    assert scheduler is not None
    return scheduler


async def _run(
    graph,
    tmp_path,
    *,
    scheduler,
    max_candidates=40,
    seed=5,
    cache_namespace="scheduler-wiring",
    tiers=frozenset({Tier.CHEAP}),
    stages=("s0_import",),
):
    return await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=seed),
        config=RunConfig(
            max_candidates=max_candidates,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=tiers,
        cache_namespace=cache_namespace,
        stages=stages,
        scheduler=scheduler,
        install_signal_handlers=False,
        skip_preflight=True,
    )


# -- build_scheduler ----------------------------------------------------------


def test_build_scheduler_static_is_none():
    assert build_scheduler("static", allowed_tiers=frozenset({Tier.CHEAP})) is None


def test_build_scheduler_bandit_respects_allowed_tiers():
    """A single-tier run must degrade to a mode-only bandit -- the
    milestone's own stated validation case."""
    scheduler = _bandit(frozenset({Tier.CHEAP}))
    assert {arm.tier for arm in scheduler.arms} == {Tier.CHEAP}
    assert {arm.mode for arm in scheduler.arms} == {Mode.REFINE, Mode.EXPLORE, Mode.RECOMBINE}


def test_build_scheduler_rejects_an_unknown_name():
    with pytest.raises(KeyError, match="unknown scheduler"):
        build_scheduler("bogus", allowed_tiers=frozenset({Tier.CHEAP}))


# -- wiring: propensity and reward land on real action rows -------------------


async def test_a_bandit_run_records_mode_tier_propensity_and_reward(graph, tmp_path):
    report = await _run(graph, tmp_path, scheduler=_bandit())
    assert report.scheduler == "bandit"
    assert sum(report.arm_distribution.values()) > 0

    async with graph.tx() as cx:
        rows = await (
            await cx.execute(
                "SELECT mode, tier, propensity, reward FROM action WHERE run_id = %s AND kind = 'generate'",
                (report.run_id,),
            )
        ).fetchall()

    assert rows, "no generate actions were recorded"
    for row in rows:
        assert row["mode"] in {"refine", "explore", "recombine"}
        assert row["tier"] == "cheap"
        assert row["propensity"] is not None, "a bandit-driven action was recorded with no propensity"
        assert 0.0 < row["propensity"] <= 1.0
        assert row["reward"] is not None, "a completed bandit-driven action must resolve to a reward"
        assert math.isfinite(row["reward"]), "a completed bandit-driven action must record a finite signed reward"


async def test_a_gate_rejected_action_is_rewarded_zero_immediately(graph, tmp_path):
    """Per the design, a gate rejection can never reach `_register_result`
    (no candidate exists to evaluate), so it must be rewarded at rejection
    time rather than left permanently unresolved."""
    report = await _run(graph, tmp_path, scheduler=_bandit(), max_candidates=40, seed=5)

    async with graph.tx() as cx:
        rejected = await (
            await cx.execute(
                "SELECT a.reward FROM action a "
                "JOIN event e ON e.run_id = a.run_id AND (e.payload ->> 'seq')::bigint = a.seq "
                "WHERE a.run_id = %s AND e.kind = 'gate_rejected'",
                (report.run_id,),
            )
        ).fetchall()

    assert rejected, "this run produced no gate rejections to check -- adjust the fixture, not the assertion"
    assert all(r["reward"] == 0.0 for r in rejected)


async def test_static_scheduler_leaves_propensity_and_reward_null(graph, tmp_path):
    """The control arm: with no scheduler, nothing in this milestone should
    write to columns that didn't exist before it."""
    report = await _run(graph, tmp_path, scheduler=None)
    assert report.scheduler == "static"
    assert report.arm_distribution == {}

    async with graph.tx() as cx:
        rows = await (
            await cx.execute(
                "SELECT propensity, reward FROM action WHERE run_id = %s AND kind = 'generate'", (report.run_id,)
            )
        ).fetchall()
    assert rows
    assert all(r["propensity"] is None and r["reward"] is None for r in rows)


async def test_strategy_stats_mean_reward_is_populated_by_a_real_bandit_run(graph, tmp_path):
    report = await _run(graph, tmp_path, scheduler=_bandit())
    async with graph.tx() as cx:
        stats = await q.strategy_stats(
            cx,
            run_id=report.run_id,
            task_name=SPEC.name,
            metric=SPEC.metrics[0].name,
            stage="s0_import",
            direction=SPEC.metric_direction(SPEC.metrics[0].name),
        )
    assert stats
    assert any(s.mean_reward is not None for s in stats)


# -- resume replays bandit state, not a fresh cold start -----------------------


async def test_resume_replays_bandit_history_instead_of_restarting_cold(graph, tmp_path):
    first = await _run(graph, tmp_path, scheduler=_bandit(), max_candidates=20, cache_namespace="bandit-resume-1")
    first_total = sum(first.arm_distribution.values())
    assert first_total > 0

    second = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=5),
        config=RunConfig(
            max_candidates=40,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
        scheduler=_bandit(),
        resume_run_id=first.run_id,
        install_signal_handlers=False,
        skip_preflight=True,
    )

    second_total = sum(second.arm_distribution.values())
    assert second_total > first_total, (
        "resume's bandit distribution must include the replayed history, not just new pulls"
    )


async def test_resume_primes_the_cost_tracker_so_reward_normalization_is_not_reset(graph, tmp_path):
    """Exercises `RunHarness.resume()` directly: a fresh harness sharing the
    first harness's run_id must, after `resume()`, have a bandit whose
    internal state reflects the first harness's pulls -- checked by
    confirming the resumed bandit's total pull count already exceeds zero
    before any new `generate()` call happens."""
    from frontier.eval.key import HARNESS_VERSION
    from frontier.normalize import NORMALIZER_VERSION

    async with graph.tx() as cx:
        run_id = await q.insert_run(
            cx,
            task_name=SPEC.name,
            config={},
            runtime_image="local:test",
            machine_class="fake",
            harness_version=HARNESS_VERSION,
            normalizer_version=NORMALIZER_VERSION,
            cache_namespace="",
            seed=0,
            budget_usd=decimal.Decimal("100"),
        )

    seed_source = seed_program(SPEC)
    first = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_source,
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
        scheduler=_bandit(),
    )
    await first.seed()
    for _ in range(10):
        job = first.next_job()
        assert job is not None
        eval_jobs = await first.generate(job)
        # A gate rejection resolves its own reward inside generate() and
        # returns no EvalJob; an admission needs evaluate() to run before
        # _register_result can resolve reward -- generate() alone is not
        # enough, same as the real Controller never calling evaluate itself.
        for eval_job in eval_jobs:
            result = await first.evaluate(eval_job)
            first.on_evaluated(eval_job, result)

    async with graph.tx() as cx:
        pulled = await (
            await cx.execute(
                "SELECT count(*) AS n FROM action WHERE run_id = %s AND kind = 'generate' AND reward IS NOT NULL",
                (run_id,),
            )
        ).fetchone()
    assert pulled["n"] > 0, "sanity: the first harness must have actually recorded some rewards"

    second_scheduler = _bandit()
    second = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_source,
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
        scheduler=second_scheduler,
    )
    assert sum(second_scheduler.distribution().values()) == 0, "sanity: a fresh bandit starts with no pulls"

    await second.resume()

    assert sum(second_scheduler.distribution().values()) == pulled["n"], (
        "resume must replay every rewarded pull into the fresh bandit's state"
    )
    assert second.cost_tracker is not None
    assert second.cost_tracker.reference() is not None, "resume must also prime the cost tracker, not just the bandit"


# -- credit assignment reflects the arm actually pulled -----------------------


async def test_reward_is_attributed_to_the_arm_actually_used_not_just_requested(graph, tmp_path):
    """`Arm(mode, outcome.tier)` -- built from what the Generator actually
    used, not the scheduler's raw request -- is what generate() records.
    Under no circuit-breaker pressure the two coincide, so this checks the
    weaker but still load-bearing property: every reward attributed to an
    arm in `strategy_stats` matches an arm the run's own `action.tier`
    column says was actually used, for every row."""
    report = await _run(graph, tmp_path, scheduler=_bandit())
    async with graph.tx() as cx:
        rows = await (
            await cx.execute(
                "SELECT mode, tier FROM action WHERE run_id = %s AND kind = 'generate' AND reward IS NOT NULL",
                (report.run_id,),
            )
        ).fetchall()
    used_arms = {Arm(Mode(r["mode"]), Tier(r["tier"])) for r in rows}
    assert used_arms <= set(_bandit().arms), "an action recorded an arm outside the bandit's own arm set"


# -- the anti-collapse floors (PR5) -------------------------------------------


async def _harness(
    graph,
    tmp_path,
    *,
    scheduler,
    stages=("s0_import",),
    allowed_tiers=frozenset({Tier.CHEAP}),
    plateau_patience=None,
) -> RunHarness:
    async with graph.tx() as cx:
        run_id = await q.insert_run(
            cx,
            task_name=SPEC.name,
            config={},
            runtime_image="local:test",
            machine_class="fake",
            harness_version=HARNESS_VERSION,
            normalizer_version=NORMALIZER_VERSION,
            cache_namespace="",
            seed=0,
            budget_usd=decimal.Decimal("100"),
        )
    return RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=allowed_tiers,
        stages=stages,
        scheduler=scheduler,
        plateau_patience=plateau_patience,
    )


def _fill_every_cell(harness: RunHarness) -> None:
    """Directly populate every cell of the harness's own grid, so
    `Archive.underfilled()` genuinely returns empty rather than being
    stubbed -- exercises the real computation the diversity floor reads."""
    for cell in itertools.product(*(range(n) for n in harness.grid.shape)):
        harness.archive.consider(
            Elite(
                candidate_id=uuid.uuid4(),
                norm_hash=f"ast1:{uuid.uuid4().hex}",
                source="# filler",
                score=1.0,
                cell=cell,
                generation=0,
                patch_depth=0,
            )
        )


async def test_explore_floor_triggers_when_explore_is_underspent(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    assert harness.cost_tracker is not None
    refine_arm = Arm(Mode.REFINE, Tier.CHEAP)
    harness.cost_tracker.record(refine_arm, decimal.Decimal("1.00"))
    assert harness._explore_floor_triggered()

    job = harness.next_job()
    assert job is not None
    assert job.payload.arm.mode is Mode.EXPLORE
    assert job.payload.forced is True
    assert job.payload.propensity == pytest.approx(1.0)
    assert harness.explore_floor_triggers == 1


async def test_explore_floor_does_not_trigger_once_the_quota_is_met(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    assert harness.cost_tracker is not None
    harness.cost_tracker.record(Arm(Mode.REFINE, Tier.CHEAP), decimal.Decimal("0.75"))
    harness.cost_tracker.record(Arm(Mode.EXPLORE, Tier.CHEAP), decimal.Decimal("0.25"))
    assert not harness._explore_floor_triggered()


async def test_explore_floor_does_not_trigger_before_any_spend(graph, tmp_path):
    """0/0 is not "underspent" -- the first pick must go through normally."""
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    assert not harness._explore_floor_triggered()


async def test_diversity_floor_triggers_when_ratio_is_low_and_room_remains(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    harness._total_actions = 10
    harness._diversity_actions = 1  # 10% < 25%
    assert harness.archive.underfilled(), "sanity: a fresh archive has empty cells"
    assert harness._diversity_floor_triggered()


async def test_diversity_floor_does_not_trigger_when_the_archive_is_full(graph, tmp_path):
    """No point forcing a diversity pick into an archive with nowhere left
    to diversify into."""
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    _fill_every_cell(harness)
    assert harness.archive.underfilled() == []
    harness._total_actions = 10
    harness._diversity_actions = 1
    assert not harness._diversity_floor_triggered()


async def test_diversity_floor_does_not_trigger_before_any_actions(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    assert harness.archive.underfilled()
    assert not harness._diversity_floor_triggered()


async def test_a_diversity_forced_pick_uses_cell_neighbours_and_is_logged(graph, tmp_path):
    from frontier.control.loop import GenerateJob as ControllerJob
    from frontier.control.sched import ScheduledPick

    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    await harness.seed()
    harness._total_actions = 10
    harness._diversity_actions = 0  # force it

    assert harness.scheduler is not None
    arm, propensity = harness.scheduler.select(harness._rng)
    await harness.generate(ControllerJob(payload=ScheduledPick(arm, propensity)))

    assert harness.diversity_floor_triggers == 1
    async with graph.tx() as cx:
        row = await (
            await cx.execute(
                "SELECT payload FROM event WHERE run_id = %s AND kind = 'generated' ORDER BY seq DESC LIMIT 1",
                (harness.run_id,),
            )
        ).fetchone()
    assert row is not None
    assert row["payload"]["diversity_floor_forced"] is True


async def test_a_real_bandit_run_pushes_explore_share_above_the_floor(graph, tmp_path):
    """End-to-end: a run long enough for the floor to matter must not let
    EXPLORE's spend share collapse toward zero the way an unconstrained
    reward-per-dollar bandit structurally would (docs/plan.md:387).

    Does not assert `explore_floor_triggers > 0` -- whether the floor
    actually needs to *intervene* depends on how skewed this particular
    run's reward noise happened to be, and on a run where EXPLORE holds its
    own share unaided that count can legitimately be 0. The mechanism
    itself, and that it fires under conditions that need it, is what
    `test_explore_floor_triggers_when_explore_is_underspent` proves under
    controlled state; this test checks the outcome the floor exists to
    guarantee, not the intervention count.
    """
    report = await _run(graph, tmp_path, scheduler=_bandit(), max_candidates=120, cache_namespace="explore-floor-e2e")

    async with graph.tx() as cx:
        rows = await (
            await cx.execute(
                "SELECT mode, cost_usd FROM action WHERE run_id = %s AND kind = 'generate' AND cost_usd > 0",
                (report.run_id,),
            )
        ).fetchall()
    total = sum(r["cost_usd"] for r in rows)
    explore = sum(r["cost_usd"] for r in rows if r["mode"] == "explore")
    assert total > 0
    assert explore / total >= decimal.Decimal("0.20"), "explore's spend share dropped well below the 25% floor"


# -- holdout gating and VerifyPolicy (PR6) -------------------------------------


async def test_verify_cascade_is_none_under_static_scheduler(graph, tmp_path):
    """The control arm: static must keep running one unrestricted cascade,
    exactly as M1/M2 did -- a holdout stage in scope still runs for every
    candidate, and a later-stage failure can still sink the whole result."""
    harness = await _harness(graph, tmp_path, scheduler=None, stages=None)
    assert harness.verify_cascade is None
    assert harness.cascade.stages is None


async def test_verify_cascade_is_none_when_no_verification_stage_is_in_scope(graph, tmp_path):
    """Even under the bandit, restricting --stages to only scoring stages
    leaves nothing to verify -- forcing a verify_cascade into existence
    would just be a second identical evaluation of stages already run."""
    harness = await _harness(graph, tmp_path, scheduler=_bandit(), stages=("s0_import",))
    assert harness.verify_cascade is None


async def test_verify_cascade_exists_under_bandit_when_holdout_is_in_scope(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit(), stages=None)
    assert harness.verify_cascade is not None
    assert harness.verify_cascade.stages == ("s3_holdout",)
    assert harness.cascade.stages == ("s0_import", "s1_smoke", "s2_full")


async def test_a_bandit_run_verifies_admitted_candidates_end_to_end(graph, tmp_path):
    report = await _run(
        graph, tmp_path, scheduler=_bandit(), max_candidates=60, stages=None, cache_namespace="verify-e2e"
    )
    assert report.verified_count > 0
    assert report.verify_failures >= 0

    async with graph.tx() as cx:
        rows = await (
            await cx.execute(
                "SELECT payload FROM event WHERE run_id = %s AND kind = 'generated'",
                (report.run_id,),
            )
        ).fetchall()
    assert any(r["payload"].get("diversity_floor_forced") is not None for r in rows), (
        "sanity: the generated event payload should carry the floor flags added in this PR"
    )


async def test_static_scheduler_never_verifies(graph, tmp_path):
    """The control arm again, end to end this time: with no scheduler,
    verified_count must stay 0 regardless of how many stages are in scope."""
    report = await _run(
        graph, tmp_path, scheduler=None, max_candidates=40, stages=None, cache_namespace="verify-static"
    )
    assert report.verified_count == 0
    assert report.verify_failures == 0


async def test_bandit_verification_spawns_fewer_subprocesses_than_running_holdout_for_everyone(graph, tmp_path):
    """The cost argument the plan makes for gating verification at all: the
    M2 live run spent 138 subprocesses on 37 candidates running every stage
    for every candidate. Confirmed here on the free fake adapter instead,
    holding candidate count and seed fixed so the two runs are comparable."""
    gated = await _run(
        graph, tmp_path, scheduler=_bandit(), max_candidates=80, stages=None, cache_namespace="subproc-gated"
    )
    ungated = await _run(
        graph, tmp_path, scheduler=None, max_candidates=80, stages=None, cache_namespace="subproc-ungated"
    )
    assert gated.subprocess_count < ungated.subprocess_count


# -- plateau escalation --------------------------------------------------------


async def test_plateau_escalation_is_off_unless_asked_for(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    harness.candidates_since_best = 10_000
    assert harness._plateau_triggered() is False


async def test_plateau_triggers_only_after_patience_is_exhausted(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit(), plateau_patience=3)
    harness._since_escalation = 2
    assert harness._plateau_triggered() is False
    harness._since_escalation = 3
    assert harness._plateau_triggered() is True


async def test_escalation_forces_explore_at_the_strongest_allowed_tier(graph, tmp_path):
    """The point of escalating: the bandit's own preference is what produced
    the plateau, so the override ignores it and reaches for the most capable
    tier the run is allowed."""
    harness = await _harness(
        graph,
        tmp_path,
        scheduler=build_scheduler("bandit", allowed_tiers=frozenset({Tier.CHEAP, Tier.MID, Tier.STRONG})),
        allowed_tiers=frozenset({Tier.CHEAP, Tier.MID, Tier.STRONG}),
        plateau_patience=2,
    )
    harness._since_escalation = 5

    job = harness.next_job()
    pick = job.payload
    assert pick.arm.mode is Mode.EXPLORE
    assert pick.arm.tier is Tier.STRONG
    assert pick.escalated is True
    assert pick.forced is True
    assert harness.plateau_escalations == 1


async def test_escalation_respects_a_cheap_only_run(graph, tmp_path):
    """`--tiers cheap` is a spending decision. Escalation may not silently
    promote past it."""
    harness = await _harness(graph, tmp_path, scheduler=_bandit(), plateau_patience=1)
    harness._since_escalation = 4

    pick = harness.next_job().payload
    assert pick.arm.tier is Tier.CHEAP
    assert pick.arm.mode is Mode.EXPLORE


async def test_escalating_resets_the_counter_so_it_does_not_fire_forever(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit(), plateau_patience=3)
    harness._since_escalation = 3

    harness.next_job()
    assert harness._since_escalation == 0
    assert harness._plateau_triggered() is False
    assert harness.plateau_escalations == 1


# -- fail fast on a permanently broken adapter ---------------------------------


async def test_a_permanently_failing_adapter_stops_the_run_instead_of_spinning(graph, tmp_path):
    """A rejected API key trips the CircuitBreaker, which opens, half-opens
    after its cooldown, fails again, and re-opens -- forever. No candidate is
    produced to count against max_candidates and nothing is spent to exhaust
    the budget, so before the give-up existed a bad key hung a real run for
    ten minutes and would have hung a 250-candidate run indefinitely."""
    from frontier.llm.adapter import AdapterError

    class _AlwaysFails:
        def model_for(self, tier):
            return "broken-model"

        async def propose(self, *, parts, mode, tier):
            raise AdapterError("HTTP 400: Incorrect API key provided")

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=_AlwaysFails(),
        config=RunConfig(
            max_candidates=250,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
        cache_namespace="fail-fast",
        # Below the CircuitBreaker's own threshold, so the give-up fires on
        # the real errors rather than after several 30s cooldowns.
        max_consecutive_generate_errors=3,
        install_signal_handlers=False,
        skip_preflight=True,
    )

    assert report.summary.stop_reason is StopReason.FATAL
    assert report.summary.spent_usd == decimal.Decimal(0)
    assert report.admitted <= 1  # the seed only -- no LLM candidate ever landed


async def test_transient_failures_do_not_trip_the_give_up(graph, tmp_path):
    """RateLimited means try again -- a read timeout or a 429 says the
    provider is slow, not that the run is broken. Counting it killed a
    healthy grok-4.5 run at 18 candidates: a few slow replies tripped the
    CircuitBreaker, its own 'every allowed tier is circuit-broken' verdict
    counted as further failures, and the cascade hit the give-up ceiling."""
    from frontier.llm.adapter import RateLimited

    class _AlwaysRateLimited:
        def model_for(self, tier):
            return "slow-model"

        async def propose(self, *, parts, mode, tier):
            raise RateLimited("ReadTimeout")

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=_AlwaysRateLimited(),
        config=RunConfig(
            max_candidates=6,
            budget_usd=decimal.Decimal("100"),
            wall_clock_s=8.0,
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
        cache_namespace="transient-no-fatal",
        install_signal_handlers=False,
        skip_preflight=True,
    )
    assert report.summary.stop_reason is not StopReason.FATAL


# -- plateau stop --------------------------------------------------------------


async def test_escalating_no_longer_hides_the_stall_from_the_report(graph, tmp_path):
    """One counter used to serve both escalation pacing and stall reporting,
    so every escalation reset it -- run 1's real 21-candidate flat stretch
    was reported as 11, and a plateau stop reading it would never fire."""
    harness = await _harness(graph, tmp_path, scheduler=_bandit(), plateau_patience=3)
    harness.candidates_since_best = 9
    harness._since_escalation = 3

    harness.next_job()  # escalates

    assert harness.plateau_escalations == 1
    assert harness._since_escalation == 0, "escalation must reset its own pacing counter"
    assert harness.candidates_since_best == 9, "escalation must not erase the real stall"


async def test_plateau_stop_is_off_by_default(graph, tmp_path):
    harness = await _harness(graph, tmp_path, scheduler=_bandit())
    assert harness.plateau_stop is None
    fired = []
    harness.on_plateau_stop = fired.append
    for _ in range(50):
        harness.candidates_since_best += 1
    assert fired == []


async def test_a_run_that_stops_improving_ends_instead_of_spending(graph, tmp_path):
    """The measured case: a run peaked at candidate 21 and spent ~$2.70 on
    30 further candidates that improved nothing."""
    from frontier.llm.fake import MutatingAdapter

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=5),
        config=RunConfig(
            max_candidates=200,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import", "s1_smoke"),
        cache_namespace="plateau-stop",
        scheduler=_bandit(),
        plateau_stop=5,
        install_signal_handlers=False,
        skip_preflight=True,
    )
    assert report.summary.stop_reason is StopReason.PLATEAU
    assert report.summary.candidates_admitted < 200, "it must stop early, not run to max_candidates"
    assert report.longest_plateau >= 5


# -- lineage-distance diversity (the graph-native answer to islands) ----------


def _chain(harness, ids):
    """Record `ids` as a parent->child lineage."""
    for parent, child in itertools.pairwise(ids):
        harness.parents[child] = parent


async def test_lineage_distance_separates_siblings_from_strangers(graph, tmp_path):
    """The measurement islands get by partitioning the population, taken
    off the lineage DAG instead."""
    h = await _harness(graph, tmp_path, scheduler=_bandit())
    root, a1, a2, b1 = (uuid.uuid4() for _ in range(4))
    _chain(h, [root, a1, a2])  # a2 descends from a1 descends from root
    _chain(h, [root, b1])  # b1 is a cousin: shares only root

    close = h.lineage_distance(a2, a1)
    far = h.lineage_distance(a2, b1)
    assert close < far, "a child should be nearer its own parent than its cousin"


async def test_an_unrelated_program_is_maximally_distant(graph, tmp_path):
    h = await _harness(graph, tmp_path, scheduler=_bandit())
    root, a1 = uuid.uuid4(), uuid.uuid4()
    stranger = uuid.uuid4()
    _chain(h, [root, a1])
    assert h.lineage_distance(a1, stranger) == 1.0


async def test_ancestor_walk_survives_a_cycle(graph, tmp_path):
    """The DAG cannot cycle by construction, but a bug upstream must not
    hang the sampler."""
    h = await _harness(graph, tmp_path, scheduler=_bandit())
    a, b = uuid.uuid4(), uuid.uuid4()
    h.parents[a] = b
    h.parents[b] = a
    assert h._ancestors(a) == {a, b}


async def test_escalation_patches_the_most_lineage_distant_elite(graph, tmp_path):
    """Not the incumbent. Showing the best program while asking for a
    structurally different one anchors the model on what it should leave --
    two escalations in the last live run changed nothing."""
    h = await _harness(graph, tmp_path, scheduler=_bandit(), plateau_patience=2)

    root = uuid.uuid4()
    best_id, cousin_id = uuid.uuid4(), uuid.uuid4()
    mid = uuid.uuid4()
    _chain(h, [root, mid, best_id])  # best sits deep in one lineage
    _chain(h, [uuid.uuid4(), cousin_id])  # cousin comes from elsewhere entirely

    for cid, cell, score in ((best_id, (0, 0), 9.0), (cousin_id, (1, 1), 1.0)):
        h.archive.consider(
            Elite(
                candidate_id=cid,
                norm_hash=f"ast1:{uuid.uuid4().hex}",
                source="# x",
                score=score,
                cell=cell,
                generation=0,
                patch_depth=0,
            )
        )
    assert h.archive.best() is not None and h.archive.best().candidate_id == best_id

    selection = h._lineage_distant_selection()
    assert selection is not None
    assert selection.base.candidate_id == cousin_id, "escalation must leave the incumbent's lineage"
    assert selection.recipe == "lineage_distant"


async def test_no_distant_selection_before_the_archive_has_alternatives(graph, tmp_path):
    """With one elite there is nowhere else to go; escalation falls back to
    the ordinary widened-context path rather than inventing a parent."""
    h = await _harness(graph, tmp_path, scheduler=_bandit(), plateau_patience=2)
    h.archive.consider(
        Elite(
            candidate_id=uuid.uuid4(),
            norm_hash="ast1:solo",
            source="# x",
            score=1.0,
            cell=(0, 0),
            generation=0,
            patch_depth=0,
        )
    )
    assert h._lineage_distant_selection() is None


def test_a_stalled_prompt_tells_the_model_to_stop_tuning():
    """Each call sees one parent and no history, so the model cannot know
    the search has stalled -- it keeps refining whatever it is handed."""
    from frontier.llm.prompt import EvalFeedback, PromptBuilder

    builder = PromptBuilder(task_name="circle_packing", contract="contract")
    parts = builder.build(
        parents=(),
        mode=Mode.EXPLORE,
        feedback=EvalFeedback(stalled_for=30, stalled_best=2.6207, stage="s2_full"),
    )
    text = parts.volatile_text
    assert "30" in text
    assert "2.6207" in text
    assert "structurally different" in text
