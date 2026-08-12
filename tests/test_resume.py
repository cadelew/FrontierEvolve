"""`frontier run --resume`: continuing a run whose process restarted.

The load-bearing property is that a resumed run does not repeat the run it is
continuing -- it must not re-seed, must not re-admit content the gate already
rejected, and must not throw the archive away and start over. A fresh
`MutatingAdapter` seeded identically to the original is a convenient stand-in
for "the process restarted": it deterministically replays the same sequence
of diffs the first session saw, so a resume with a broken gate rebuild would
attempt to re-insert candidates the database's own unique index on
(run_id, norm_hash) refuses -- surfacing as a crash rather than a silent
duplicate, which is exactly the failure this suite is watching for.
"""

import dataclasses
import decimal
import pathlib
import uuid

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.control.loop import RunConfig
from frontier.graph import queries as q
from frontier.llm.fake import MutatingAdapter
from frontier.llm.routing import Tier
from frontier.run import execute_run, seed_program
from frontier.spec import MetricSpec
from frontier.store import ContentStore
from frontier.types import MetricDirection

pytestmark = [pytest.mark.db, pytest.mark.timeout(60)]


async def _run(graph, tmp_path, *, resume_run_id=None, max_candidates, cache_namespace="resume", seed=7, task=SPEC):
    return await execute_run(
        task=task,
        graph=graph,
        adapter=MutatingAdapter(seed=seed),
        config=RunConfig(
            max_candidates=max_candidates,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(task),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace=cache_namespace,
        stages=("s0_import",),
        install_signal_handlers=False,
        skip_preflight=True,
        resume_run_id=resume_run_id,
    )


# -- refusals -----------------------------------------------------------------


async def test_resume_rejects_an_unknown_run_id(graph, tmp_path):
    with pytest.raises(ValueError, match="no such run"):
        await _run(graph, tmp_path, resume_run_id=uuid.uuid4(), max_candidates=2)


async def test_resume_rejects_a_different_task(graph, tmp_path):
    first = await _run(graph, tmp_path, max_candidates=3)
    other_task = dataclasses.replace(SPEC, name="not_circle_packing")
    with pytest.raises(ValueError, match="not_circle_packing"):
        await _run(graph, tmp_path, resume_run_id=first.run_id, max_candidates=2, task=other_task)


async def test_resume_rejects_a_changed_harness_version(graph, tmp_path):
    first = await _run(graph, tmp_path, max_candidates=3)
    async with graph.tx() as cx:
        await cx.execute("UPDATE run SET harness_version = 'some-older-version' WHERE id = %s", (first.run_id,))
    with pytest.raises(ValueError, match="harness_version"):
        await _run(graph, tmp_path, resume_run_id=first.run_id, max_candidates=2)


async def test_resume_rejects_a_changed_normalizer_version(graph, tmp_path):
    first = await _run(graph, tmp_path, max_candidates=3)
    async with graph.tx() as cx:
        await cx.execute("UPDATE run SET normalizer_version = 'some-older-version' WHERE id = %s", (first.run_id,))
    with pytest.raises(ValueError, match="normalizer_version"):
        await _run(graph, tmp_path, resume_run_id=first.run_id, max_candidates=2)


# -- continuation ---------------------------------------------------------------


async def test_a_resumed_run_does_not_re_seed(graph, tmp_path):
    first = await _run(graph, tmp_path, max_candidates=15)

    async with graph.tx() as cx:
        seeds_before = await (
            await cx.execute(
                "SELECT count(*) AS n FROM candidate WHERE run_id = %s AND status = 'seed'", (first.run_id,)
            )
        ).fetchone()
    assert seeds_before["n"] == 1

    second = await _run(graph, tmp_path, resume_run_id=first.run_id, max_candidates=30)

    assert second.run_id == first.run_id, "resume must continue the same run, not start a new one"

    async with graph.tx() as cx:
        seeds_after = await (
            await cx.execute(
                "SELECT count(*) AS n FROM candidate WHERE run_id = %s AND status = 'seed'", (first.run_id,)
            )
        ).fetchone()
    assert seeds_after["n"] == 1, "resume re-inserted a root candidate"


async def test_resume_rebuilds_the_gate_so_it_will_not_re_admit_a_seen_program(graph, tmp_path):
    """The precise regression this suite exists to catch: exercises
    `RunHarness.resume()` directly rather than through a full run, so it
    fails deterministically if the gate rebuild is ever dropped or broken --
    a full-run assertion on `duplicate_*` rejection counts would not, since
    a fresh run produces some of those on its own regardless of resume."""
    from frontier.eval.key import HARNESS_VERSION
    from frontier.normalize import NORMALIZER_VERSION, program_hashes
    from frontier.run import RunHarness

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
            budget_usd=decimal.Decimal("1"),
        )

    seed_source = seed_program(SPEC)
    first_process = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_source,
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
    )
    await first_process.seed()

    exact_hash, norm_hash = program_hashes(seed_source.encode("utf-8"), mode=SPEC.normalization)
    assert first_process.gate.seen.seen_exact(exact_hash), "sanity: seed() itself must register with the gate"

    second_process = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_source,
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import",),
    )
    assert not second_process.gate.seen.seen_exact(exact_hash), "sanity: a fresh harness starts with an empty gate"

    await second_process.resume()

    assert second_process.gate.seen.seen_exact(exact_hash)
    assert second_process.gate.seen.seen_normalized(norm_hash)


async def test_a_resumed_run_carries_the_archive_forward_rather_than_starting_over(graph, tmp_path):
    import_task = dataclasses.replace(
        SPEC,
        metrics=(MetricSpec("imported", MetricDirection.MAXIMIZE),),
        descriptors=(),
        promotion_repeats=1,
        max_promotion_score_spread=None,
    )
    first = await _run(graph, tmp_path, max_candidates=15, task=import_task)
    assert first.archive_size >= 1
    assert first.best_score is not None

    second = await _run(graph, tmp_path, resume_run_id=first.run_id, max_candidates=40, task=import_task)

    assert second.archive_size >= first.archive_size, "the archive shrank across a resume"
    assert second.best_score is not None
    assert second.best_score >= first.best_score, "circle_packing maximizes total_radius -- the best must not regress"


async def test_resuming_ignores_the_caller_supplied_cache_namespace(graph, tmp_path):
    """The memo's cache key is namespaced; continuing under a different one
    would stop deduplicating against everything the run already evaluated."""
    first = await _run(graph, tmp_path, max_candidates=3, cache_namespace="original-namespace")
    second = await _run(
        graph, tmp_path, resume_run_id=first.run_id, max_candidates=5, cache_namespace="a-different-namespace"
    )
    async with graph.tx() as cx:
        row = await q.get_run(cx, second.run_id)
    assert row is not None
    assert row.cache_namespace == "original-namespace"


async def test_reclaim_expired_leases_is_called_on_resume(graph, tmp_path):
    """M1 debt: `reclaim_expired_leases` existed with no caller anywhere in
    the codebase. A stale 'running' action with an expired lease must be
    returned to 'ready' by a resume."""
    first = await _run(graph, tmp_path, max_candidates=3)
    async with graph.tx() as cx:
        action_id = await q.insert_action(
            cx,
            run_id=first.run_id,
            seq=9999,
            kind="generate",
            mode="refine",
            tier="cheap",
            model="test-model",
            status="running",
        )
        await cx.execute(
            "UPDATE action SET lease_owner = 'dead-worker', lease_expires_at = now() - interval '1 hour' WHERE id = %s",
            (action_id,),
        )

    await _run(graph, tmp_path, resume_run_id=first.run_id, max_candidates=4)

    async with graph.tx() as cx:
        status = await (
            await cx.execute("SELECT status, lease_owner FROM action WHERE id = %s", (action_id,))
        ).fetchone()
    assert status["status"] == "ready"
    assert status["lease_owner"] is None
