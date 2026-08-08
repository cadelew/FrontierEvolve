"""Graph schema and query behaviour.

Marked `db`; skips cleanly when no Postgres is reachable. The invariants
asserted here are the ones the schema enforces rather than the application:
if they can be violated through the query layer, they are not invariants.
"""

import asyncio
import decimal
import uuid

import pytest

from frontier.eval.key import HARNESS_VERSION, CacheKeyInputs, cache_key
from frontier.graph import queries as q
from frontier.graph.store import apply_migrations
from frontier.types import EvalResult, EvalStatus, FailureKind, Metric

pytestmark = [pytest.mark.db, pytest.mark.timeout(60)]


def _key_inputs(**overrides) -> CacheKeyInputs:
    kwargs = {
        "cache_namespace": "",
        "task_name": "circle_packing",
        "normalizer_version": "1",
        "norm_hash": "ast1:" + "a" * 64,
        "evaluator_version": "1",
        "stage": "s2_full",
        "stage_spec_hash": "ss1:" + "b" * 32,
        "shard_id": "n26",
        "seed": "0",
        "runtime_image": "local:deadbeef",
        "machine_class": "local-dev",
        "harness_version": HARNESS_VERSION,
    }
    kwargs.update(overrides)
    return CacheKeyInputs(**kwargs)


def _ok_result(**overrides) -> EvalResult:
    kwargs = {
        "status": EvalStatus.OK,
        "stage": "s2_full",
        "duration_s": 1.5,
        "metrics": (Metric(name="total_radius", mean=2.6, variance=0.0, n=1),),
        "machine_class": "local-dev",
        "evaluator_version": "1",
    }
    kwargs.update(overrides)
    return EvalResult(**kwargs)


async def _make_run(graph, *, config: dict | None = None, seed: int = 0, machine_class: str = "local-dev") -> uuid.UUID:
    async with graph.tx() as cx:
        return await q.insert_run(
            cx,
            task_name="circle_packing",
            config=config if config is not None else {"max_candidates": 200},
            runtime_image="local:deadbeef",
            machine_class=machine_class,
            harness_version=HARNESS_VERSION,
            normalizer_version="1",
            cache_namespace="",
            seed=seed,
            budget_usd=decimal.Decimal("5"),
        )


# -- migrations ------------------------------------------------------------


def test_migrations_are_idempotent(dsn):
    assert apply_migrations(dsn) == []  # the session fixture already applied them


# -- graph overhead (M5) -----------------------------------------------------


async def test_tx_accumulates_elapsed_time(graph):
    """M5's graph-overhead metric reads GraphStore.cumulative_tx_s directly
    -- confirms tx() actually accumulates across multiple transactions
    rather than only timing the most recent one."""
    before = graph.cumulative_tx_s
    async with graph.tx() as cx:
        await cx.execute("SELECT 1")
    async with graph.tx() as cx:
        await cx.execute("SELECT 1")
    assert graph.cumulative_tx_s > before


async def test_tx_accumulates_even_when_the_transaction_raises(graph):
    before = graph.cumulative_tx_s
    with pytest.raises(RuntimeError):
        async with graph.tx() as cx:
            await cx.execute("SELECT 1")
            raise RuntimeError("boom")
    assert graph.cumulative_tx_s > before


# -- runs ------------------------------------------------------------------


async def test_spend_accumulates_and_is_read_back_from_the_database(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        assert await q.add_spend(cx, run_id, decimal.Decimal("0.25")) == decimal.Decimal("0.250000")
        assert await q.add_spend(cx, run_id, decimal.Decimal("0.10")) == decimal.Decimal("0.350000")


# -- candidates ------------------------------------------------------------


async def test_the_same_normalized_program_cannot_be_admitted_twice(graph):
    """Gate-level dedup is a database constraint, not an application check."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:x", source_hash="sha256:a"
        )

    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await q.insert_candidate(
                cx, run_id=run_id, generation=1, exact_hash="sha256:b", norm_hash="ast1:x", source_hash="sha256:b"
            )
    assert "candidate_run_norm_uq" in str(excinfo.value)


async def test_a_candidate_must_be_materializable(graph):
    """Either a snapshot or a base plus a patch -- never neither, or the
    program cannot be reconstructed at all."""
    run_id = await _make_run(graph)
    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await q.insert_candidate(cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:x")
    assert "candidate_is_materializable" in str(excinfo.value)


async def test_patch_depth_is_bounded(graph):
    """Re-snapshot every 20 patches, so materialization stays O(1) amortized."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        base = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await q.insert_candidate(
                cx,
                run_id=run_id,
                generation=1,
                exact_hash="sha256:b",
                norm_hash="ast1:b",
                base_ref=base,
                patch_hash="sha256:p",
                patch_depth=21,
            )
    assert "candidate_patch_depth_bounded" in str(excinfo.value)


async def test_next_generation_is_one_past_the_deepest_parent(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        a = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        b = await q.insert_candidate(
            cx, run_id=run_id, generation=7, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )
        assert await q.next_generation(cx, run_id, []) == 0
        assert await q.next_generation(cx, run_id, [a]) == 1
        assert await q.next_generation(cx, run_id, [a, b]) == 8


async def test_find_candidate_by_norm_hash(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        cid = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:x", source_hash="sha256:a"
        )
        assert await q.find_candidate_by_norm_hash(cx, run_id, "ast1:x") == cid
        assert await q.find_candidate_by_norm_hash(cx, run_id, "ast1:missing") is None


# -- the DAG invariant -----------------------------------------------------


async def test_a_child_must_outrank_its_parent(graph):
    """DAG-ness by construction. Recombination is exactly where an accidental
    cycle would otherwise be introduced, so this is enforced in the database
    rather than trusted to the caller."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        old = await q.insert_candidate(
            cx, run_id=run_id, generation=5, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        new = await q.insert_candidate(
            cx, run_id=run_id, generation=6, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )
        # Forwards is fine: child 6 derives from parent 5.
        await q.add_edge(
            cx, run_id=run_id, kind="derived_from", src_type="candidate", src_id=new, dst_type="candidate", dst_id=old
        )

    # Backwards is a cycle waiting to happen.
    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await q.add_edge(
                cx,
                run_id=run_id,
                kind="derived_from",
                src_type="candidate",
                src_id=old,
                dst_type="candidate",
                dst_id=new,
            )
    assert "DAG violation" in str(excinfo.value)


async def test_non_lineage_edges_skip_the_generation_check(graph):
    """`inspired_by` records what was shown in a prompt, which carries no
    ordering constraint -- a candidate can be inspired by a newer one."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        old = await q.insert_candidate(
            cx, run_id=run_id, generation=5, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        new = await q.insert_candidate(
            cx, run_id=run_id, generation=6, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )
        await q.add_edge(
            cx, run_id=run_id, kind="inspired_by", src_type="candidate", src_id=old, dst_type="candidate", dst_id=new
        )


async def test_edges_are_idempotent(graph):
    """At-least-once delivery means a commit can be replayed."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        a = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        b = await q.insert_candidate(
            cx, run_id=run_id, generation=1, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )
        for _ in range(3):
            await q.add_edge(
                cx, run_id=run_id, kind="derived_from", src_type="candidate", src_id=b, dst_type="candidate", dst_id=a
            )
        row = await (await cx.execute("SELECT count(*) AS n FROM edge WHERE run_id = %s", (run_id,))).fetchone()
        assert row["n"] == 1


async def test_unknown_edge_kinds_are_rejected(graph):
    run_id = await _make_run(graph)
    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await q.add_edge(
                cx,
                run_id=run_id,
                kind="vibes_like",
                src_type="candidate",
                src_id=uuid.uuid4(),
                dst_type="candidate",
                dst_id=uuid.uuid4(),
            )
    assert "edge_kind_known" in str(excinfo.value)


# -- evaluations -----------------------------------------------------------


async def test_upsert_reports_whether_it_inserted(graph):
    """The signal that keeps credit assignment honest: a memo hit must link to
    the existing evaluation, not write a second one."""
    run_id = await _make_run(graph)
    inputs = _key_inputs()
    key = cache_key(inputs)

    async with graph.tx() as cx:
        first_id, was_insert = await q.upsert_evaluation(cx, key=key, inputs=inputs, run_id=run_id, result=_ok_result())
        assert was_insert

    async with graph.tx() as cx:
        second_id, was_insert = await q.upsert_evaluation(
            cx, key=key, inputs=inputs, run_id=run_id, result=_ok_result()
        )
        assert not was_insert
        assert second_id == first_id
        row = await (await cx.execute("SELECT count(*) AS n FROM evaluation")).fetchone()
        assert row["n"] == 1


async def test_stored_columns_match_the_key_they_were_computed_from(graph):
    """Passing CacheKeyInputs rather than loose arguments is what makes this
    hold: a row whose columns describe different conditions than its key is
    the silent-wrong-result failure the key exists to prevent."""
    run_id = await _make_run(graph)
    inputs = _key_inputs(shard_id="n21", seed="7")
    async with graph.tx() as cx:
        await q.upsert_evaluation(cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=_ok_result())
        row = await q.lookup_evaluation(cx, cache_key(inputs))
    assert row is not None
    for field in (
        "task_name",
        "stage",
        "shard_id",
        "seed",
        "norm_hash",
        "normalizer_version",
        "evaluator_version",
        "stage_spec_hash",
        "runtime_image",
        "machine_class",
        "harness_version",
    ):
        assert row[field] == getattr(inputs, field), field


async def test_metrics_round_trip_through_jsonb(graph):
    run_id = await _make_run(graph)
    inputs = _key_inputs()
    result = _ok_result(metrics=(Metric(name="total_radius", mean=2.635, variance=0.01, n=5),))
    async with graph.tx() as cx:
        await q.upsert_evaluation(cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=result)
        row = await q.lookup_evaluation(cx, cache_key(inputs))
    restored = q.metrics_from_json(row["metrics"])
    assert restored == result.metrics


async def test_a_failed_evaluation_must_carry_a_failure_kind(graph):
    run_id = await _make_run(graph)
    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await cx.execute(
                "INSERT INTO evaluation (id, cache_key, first_run_id, task_name, stage, shard_id, seed,"
                " norm_hash, normalizer_version, evaluator_version, stage_spec_hash, runtime_image,"
                " machine_class, harness_version, status, duration_s)"
                " VALUES (%s,%s,%s,'t','s','sh','0','n','1','1','ss','ri','mc','hv','failed', 1.0)",
                (uuid.uuid4(), "ek1:bogus", run_id),
            )
    assert "evaluation_failure_is_typed" in str(excinfo.value)


async def test_failed_evaluations_are_stored_with_their_taxonomy(graph):
    run_id = await _make_run(graph)
    inputs = _key_inputs()
    result = EvalResult(
        status=EvalStatus.FAILED,
        stage="s2_full",
        duration_s=0.3,
        failure_kind=FailureKind.CONSTRAINT_VIOLATION,
        failure_signature="circles 0 and 3 overlap",
        machine_class="local-dev",
        evaluator_version="1",
    )
    async with graph.tx() as cx:
        await q.upsert_evaluation(cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=result)
        row = await q.lookup_evaluation(cx, cache_key(inputs))
    assert row["status"] == "failed"
    assert row["failure_kind"] == "constraint_violation"
    assert "overlap" in row["failure_signature"]


async def test_hit_count_tracks_memo_reuse(graph):
    run_id = await _make_run(graph)
    inputs = _key_inputs()
    async with graph.tx() as cx:
        eval_id, _ = await q.upsert_evaluation(
            cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=_ok_result()
        )
        await q.bump_hit(cx, eval_id)
        await q.bump_hit(cx, eval_id)
        row = await q.lookup_evaluation(cx, cache_key(inputs))
    assert row["hit_count"] == 2


# -- actions and leases ----------------------------------------------------


async def test_ready_actions_are_claimed_in_priority_order(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        for seq, priority in enumerate([0.1, 0.9, 0.5]):
            await q.insert_action(cx, run_id=run_id, seq=seq, kind="generate", priority=priority)

    async with graph.tx() as cx:
        claimed = await q.claim_ready_actions(cx, run_id, owner="w1", limit=3)
    assert [c.seq for c in claimed] == [1, 2, 0]


async def test_skip_locked_never_hands_the_same_action_to_two_workers(graph):
    """M1 runs one controller, so this never contends in practice -- but it is
    the index and locking shape M3's multi-worker scheduler is designed
    around, and proving it now makes enabling workers a config change."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        for seq in range(4):
            await q.insert_action(cx, run_id=run_id, seq=seq, kind="generate")

    barrier = asyncio.Event()

    async def worker(name: str) -> list[int]:
        async with graph.tx() as cx:
            claimed = await q.claim_ready_actions(cx, run_id, owner=name, limit=2)
            barrier.set()
            await asyncio.sleep(0.1)  # hold the transaction open
            return [c.seq for c in claimed]

    a, b = await asyncio.gather(worker("w1"), worker("w2"))
    assert sorted(a + b) == [0, 1, 2, 3]
    assert not (set(a) & set(b)), "an action was claimed twice"


async def test_expired_leases_are_reclaimed(graph):
    """M1's crash-recovery path: reconciliation, not event replay."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        await q.insert_action(cx, run_id=run_id, seq=0, kind="evaluate")
        claimed = await q.claim_ready_actions(cx, run_id, owner="dead-worker", limit=1, lease_s=-1.0)
        assert len(claimed) == 1
        assert await q.reclaim_expired_leases(cx, run_id) == 1
        again = await q.claim_ready_actions(cx, run_id, owner="live-worker", limit=1)
    assert [c.seq for c in again] == [0]


async def test_a_live_lease_is_not_reclaimed(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        await q.insert_action(cx, run_id=run_id, seq=0, kind="evaluate")
        await q.claim_ready_actions(cx, run_id, owner="busy", limit=1, lease_s=300.0)
        assert await q.reclaim_expired_leases(cx, run_id) == 0


async def test_completing_an_action_records_real_usage_and_clears_the_lease(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        action_id = await q.insert_action(cx, run_id=run_id, seq=0, kind="generate", tier="cheap")
        await q.claim_ready_actions(cx, run_id, owner="w1", limit=1)
        await q.complete_action(
            cx,
            action_id,
            usage={"input_tokens": 8000, "cache_read_input_tokens": 6000, "output_tokens": 1500},
            cost_usd=decimal.Decimal("0.0135"),
            price_table_version="2026-08-05",
        )
        row = await (await cx.execute("SELECT * FROM action WHERE id = %s", (action_id,))).fetchone()
    assert row["status"] == "done"
    assert row["usage"]["cache_read_input_tokens"] == 6000
    assert row["cost_usd"] == decimal.Decimal("0.013500")
    assert row["lease_owner"] is None
    assert row["finished_at"] is not None


async def test_action_seq_is_unique_per_run(graph):
    """Ordering is by monotonic sequence, not wall-clock, so a duplicate seq
    would make the total order ambiguous."""
    run_id = await _make_run(graph)
    with pytest.raises(Exception) as excinfo:
        async with graph.tx() as cx:
            await q.insert_action(cx, run_id=run_id, seq=0, kind="generate")
            await q.insert_action(cx, run_id=run_id, seq=0, kind="evaluate")
    assert "action_seq_uq" in str(excinfo.value)


# -- events ----------------------------------------------------------------


async def test_events_are_appended_with_monotonic_sequence(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        first = await q.append_event(cx, run_id, "run_started", {"task": "circle_packing"})
        second = await q.append_event(cx, run_id, "pool_sample", {"eval_in_flight": 4})
    assert second > first


# -- the archive (M2) -------------------------------------------------------


async def _candidate_with_evaluation(graph, run_id, *, cell, score, generation=0, patch_depth=0, norm_hash=None):
    """A candidate whose features carry a cell and which has a real
    evaluated_by edge to an evaluation scoring `score` for total_radius."""

    norm_hash = norm_hash or f"ast1:{uuid.uuid4().hex}"
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx,
            run_id=run_id,
            generation=generation,
            exact_hash=f"sha256:{uuid.uuid4().hex}",
            norm_hash=norm_hash,
            source_hash=f"sha256:{uuid.uuid4().hex}",
            patch_depth=patch_depth,
        )
        await q.set_candidate_features(cx, candidate_id, {"cell": list(cell)})
        inputs = _key_inputs(norm_hash=norm_hash, shard_id="n26")
        evaluation_id, _ = await q.upsert_evaluation(
            cx,
            key=cache_key(inputs),
            inputs=inputs,
            run_id=run_id,
            result=_ok_result(metrics=(Metric(name="total_radius", mean=score, variance=0.0, n=1),)),
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=candidate_id,
            dst_type="evaluation",
            dst_id=evaluation_id,
        )
    return candidate_id


async def test_set_candidate_features_persists_the_cell(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        await q.set_candidate_features(cx, candidate_id, {"cell": [1, 2], "descriptors": {"radius_cv": 0.1}})
        row = await (await cx.execute("SELECT features FROM candidate WHERE id = %s", (candidate_id,))).fetchone()
    assert row["features"] == {"cell": [1, 2], "descriptors": {"radius_cv": 0.1}}


async def test_archive_rows_returns_the_best_candidate_per_cell(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _candidate_with_evaluation(graph, run_id, cell=(0, 0), score=1.0)
    best_in_cell = await _candidate_with_evaluation(graph, run_id, cell=(0, 0), score=2.0)
    await _candidate_with_evaluation(graph, run_id, cell=(1, 1), score=1.5)

    async with graph.tx() as cx:
        rows = await q.archive_rows(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )

    by_cell = {r.cell: r for r in rows}
    assert set(by_cell) == {(0, 0), (1, 1)}
    assert by_cell[(0, 0)].candidate_id == best_in_cell
    assert by_cell[(0, 0)].score == 2.0


async def test_archive_rows_honours_minimize_direction(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _candidate_with_evaluation(graph, run_id, cell=(0,), score=5.0)
    lower = await _candidate_with_evaluation(graph, run_id, cell=(0,), score=1.0)

    async with graph.tx() as cx:
        rows = await q.archive_rows(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MINIMIZE,
        )

    assert len(rows) == 1
    assert rows[0].candidate_id == lower
    assert rows[0].score == 1.0


async def test_archive_rows_ignores_candidates_without_a_cell(graph):
    """A candidate whose features are still `{}` -- the M1-era default, or
    any task that declares no descriptors -- is not an archive member."""
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        inputs = _key_inputs(norm_hash="ast1:a")
        evaluation_id, _ = await q.upsert_evaluation(
            cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=_ok_result()
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=candidate_id,
            dst_type="evaluation",
            dst_id=evaluation_id,
        )

    async with graph.tx() as cx:
        rows = await q.archive_rows(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )
    assert rows == []


async def test_archive_rows_scoped_to_the_run(graph):
    """Two runs' candidates must not bleed into each other's archive."""
    from frontier.types import MetricDirection

    run_a = await _make_run(graph)
    run_b = await _make_run(graph)
    await _candidate_with_evaluation(graph, run_a, cell=(0,), score=1.0)
    await _candidate_with_evaluation(graph, run_b, cell=(0,), score=99.0)

    async with graph.tx() as cx:
        rows = await q.archive_rows(
            cx,
            run_a,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )
    assert len(rows) == 1
    assert rows[0].score == 1.0


async def test_inspired_by_returns_what_was_shown(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        parent = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        sibling = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )
        child = await q.insert_candidate(
            cx, run_id=run_id, generation=1, exact_hash="sha256:c", norm_hash="ast1:c", source_hash="sha256:c"
        )
        for shown in (parent, sibling):
            await q.add_edge(
                cx,
                run_id=run_id,
                kind="inspired_by",
                src_type="candidate",
                src_id=child,
                dst_type="candidate",
                dst_id=shown,
            )
        shown_ids = await q.inspired_by(cx, child)
    assert set(shown_ids) == {parent, sibling}


async def test_inspired_by_is_empty_for_a_candidate_with_no_recorded_context(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        shown_ids = await q.inspired_by(cx, candidate_id)
    assert shown_ids == []


# -- recipe_attribution (M2) -------------------------------------------------


_seq_counter = iter(range(1_000_000, 2_000_000))


async def _child_of(graph, run_id, *, recipe, parent_score, child_score, cost_usd=decimal.Decimal("0.01")) -> uuid.UUID:
    """A parent/child pair linked by `derived_from`, both evaluated, with the
    child produced by a `generate` action carrying `recipe` and `cost_usd`."""
    async with graph.tx() as cx:
        parent = await q.insert_candidate(
            cx,
            run_id=run_id,
            generation=0,
            exact_hash=f"sha256:{uuid.uuid4().hex}",
            norm_hash=f"ast1:{uuid.uuid4().hex}",
            source_hash=f"sha256:{uuid.uuid4().hex}",
        )
        parent_inputs = _key_inputs(norm_hash=f"ast1:{uuid.uuid4().hex}")
        parent_eval, _ = await q.upsert_evaluation(
            cx,
            key=cache_key(parent_inputs),
            inputs=parent_inputs,
            run_id=run_id,
            result=_ok_result(metrics=(Metric(name="total_radius", mean=parent_score, variance=0.0, n=1),)),
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=parent,
            dst_type="evaluation",
            dst_id=parent_eval,
        )

        child = await q.insert_candidate(
            cx,
            run_id=run_id,
            generation=1,
            exact_hash=f"sha256:{uuid.uuid4().hex}",
            norm_hash=f"ast1:{uuid.uuid4().hex}",
            source_hash=f"sha256:{uuid.uuid4().hex}",
        )
        child_inputs = _key_inputs(norm_hash=f"ast1:{uuid.uuid4().hex}")
        child_eval, _ = await q.upsert_evaluation(
            cx,
            key=cache_key(child_inputs),
            inputs=child_inputs,
            run_id=run_id,
            result=_ok_result(metrics=(Metric(name="total_radius", mean=child_score, variance=0.0, n=1),)),
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=child,
            dst_type="evaluation",
            dst_id=child_eval,
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="derived_from",
            src_type="candidate",
            src_id=child,
            dst_type="candidate",
            dst_id=parent,
        )

        action_id = await q.insert_action(
            cx, run_id=run_id, seq=next(_seq_counter), kind="generate", context_recipe=recipe
        )
        await q.complete_action(cx, action_id, cost_usd=cost_usd)
        await q.link_action_candidate(cx, action_id, child)
    return child


async def _duplicate_rejection(graph, run_id, *, recipe, cost_usd=decimal.Decimal("0.01")) -> None:
    """A `generate` action that spent money but whose proposal the gate
    rejected as a duplicate -- linked to the rejection only by the shared
    per-run `seq`, since a rejected proposal never produces a candidate."""
    async with graph.tx() as cx:
        seq = next(_seq_counter)
        action_id = await q.insert_action(cx, run_id=run_id, seq=seq, kind="generate", context_recipe=recipe)
        await q.complete_action(cx, action_id, cost_usd=cost_usd)
        await q.append_event(cx, run_id, "gate_rejected", {"seq": seq, "reason": "duplicate_normalized"})


async def test_recipe_attribution_counts_improvement_and_cost_per_recipe(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _child_of(graph, run_id, recipe="top_k", parent_score=1.0, child_score=2.0, cost_usd=decimal.Decimal("0.03"))
    await _child_of(graph, run_id, recipe="top_k", parent_score=1.0, child_score=0.5, cost_usd=decimal.Decimal("0.02"))
    await _child_of(
        graph, run_id, recipe="best_only", parent_score=1.0, child_score=1.5, cost_usd=decimal.Decimal("0.05")
    )

    async with graph.tx() as cx:
        stats = await q.recipe_attribution(
            cx,
            run_id=run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )

    by_recipe = {s.recipe: s for s in stats}
    assert by_recipe["top_k"].children == 2
    assert by_recipe["top_k"].improved == 1
    assert by_recipe["top_k"].cost_usd == decimal.Decimal("0.05")
    assert by_recipe["top_k"].improvement_rate == pytest.approx(0.5)
    assert by_recipe["best_only"].children == 1
    assert by_recipe["best_only"].improved == 1
    assert by_recipe["best_only"].mean_delta == pytest.approx(0.5)


async def test_recipe_attribution_honours_minimize_direction(graph):
    """A child that *lowered* the metric is an improvement under MINIMIZE --
    delta must flip sign so `improved`/`mean_delta` stay positive-is-better."""
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _child_of(graph, run_id, recipe="near_miss", parent_score=5.0, child_score=2.0)

    async with graph.tx() as cx:
        stats = await q.recipe_attribution(
            cx,
            run_id=run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MINIMIZE,
        )

    assert len(stats) == 1
    assert stats[0].improved == 1
    assert stats[0].mean_delta == pytest.approx(3.0)


async def test_recipe_attribution_counts_duplicate_rejections(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _duplicate_rejection(graph, run_id, recipe="cell_neighbours")
    await _duplicate_rejection(graph, run_id, recipe="cell_neighbours")
    await _child_of(graph, run_id, recipe="cell_neighbours", parent_score=1.0, child_score=1.1)

    async with graph.tx() as cx:
        stats = await q.recipe_attribution(
            cx,
            run_id=run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )

    assert len(stats) == 1
    assert stats[0].duplicates == 2
    assert stats[0].children == 1


async def test_recipe_attribution_scoped_to_run_when_given(graph):
    from frontier.types import MetricDirection

    run_a = await _make_run(graph)
    run_b = await _make_run(graph)
    await _child_of(graph, run_a, recipe="top_k", parent_score=1.0, child_score=2.0)
    await _child_of(graph, run_b, recipe="top_k", parent_score=1.0, child_score=2.0)

    async with graph.tx() as cx:
        scoped = await q.recipe_attribution(
            cx,
            run_id=run_a,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )
        unscoped = await q.recipe_attribution(
            cx, task_name="circle_packing", metric="total_radius", stage="s2_full", direction=MetricDirection.MAXIMIZE
        )

    assert scoped[0].children == 1
    assert unscoped[0].children == 2, "omitting run_id must aggregate across every run of the task"


# -- archive_health (M2, --assert-m2) ----------------------------------------


async def _generate_action_for(graph, run_id, *, candidate_id, recipe="cell_neighbours") -> None:
    async with graph.tx() as cx:
        action_id = await q.insert_action(
            cx, run_id=run_id, seq=next(_seq_counter), kind="generate", context_recipe=recipe
        )
        await q.link_action_candidate(cx, action_id, candidate_id)


async def test_archive_health_ignores_a_candidate_that_failed_evaluation(graph):
    """A candidate that fails partway through the cascade -- not a gate
    rejection, which never produces a candidate, but a genuine runtime
    failure in code that passed the gate -- has no cell by design. Flagging
    it as missing would treat every ordinary evaluation failure against a
    real model as a wiring bug, which is exactly the false positive PR8's
    live run surfaced before this scoping was added."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        inputs = _key_inputs(norm_hash="ast1:a")
        eval_id, _ = await q.upsert_evaluation(
            cx,
            key=cache_key(inputs),
            inputs=inputs,
            run_id=run_id,
            result=EvalResult(
                status=EvalStatus.FAILED,
                stage="s2_full",
                duration_s=0.1,
                failure_kind=FailureKind.CONSTRAINT_VIOLATION,
                failure_signature="broke",
                machine_class="local-dev",
                evaluator_version="1",
            ),
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=candidate_id,
            dst_type="evaluation",
            dst_id=eval_id,
        )
    await _generate_action_for(graph, run_id, candidate_id=candidate_id)

    async with graph.tx() as cx:
        health = await q.archive_health(cx, run_id, task_name="circle_packing", stage="s2_full")
    assert health.candidates_missing_cell_or_recipe == 0


async def test_archive_health_flags_a_successfully_evaluated_candidate_with_no_cell(graph):
    """The real invariant: a candidate that *did* succeed at the scoring
    stage must have a cell. If it doesn't, that's the wiring bug this check
    exists to catch."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        inputs = _key_inputs(norm_hash="ast1:a")
        eval_id, _ = await q.upsert_evaluation(
            cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=_ok_result()
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=candidate_id,
            dst_type="evaluation",
            dst_id=eval_id,
        )
        # Deliberately never call set_candidate_features -- features stays {}.
    await _generate_action_for(graph, run_id, candidate_id=candidate_id)

    async with graph.tx() as cx:
        health = await q.archive_health(cx, run_id, task_name="circle_packing", stage="s2_full")
    assert health.candidates_missing_cell_or_recipe == 1


async def test_archive_health_counts_inspired_by_edges(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        a = await q.insert_candidate(
            cx, run_id=run_id, generation=0, exact_hash="sha256:a", norm_hash="ast1:a", source_hash="sha256:a"
        )
        b = await q.insert_candidate(
            cx, run_id=run_id, generation=1, exact_hash="sha256:b", norm_hash="ast1:b", source_hash="sha256:b"
        )
        await q.add_edge(
            cx, run_id=run_id, kind="inspired_by", src_type="candidate", src_id=b, dst_type="candidate", dst_id=a
        )

    async with graph.tx() as cx:
        health = await q.archive_health(cx, run_id, task_name="circle_packing", stage="s2_full")
    assert health.inspired_by_edges == 1


# -- the scheduler (M3) -------------------------------------------------------


async def test_set_action_reward_persists_the_value(graph):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        action_id = await q.insert_action(cx, run_id=run_id, seq=next(_seq_counter), kind="generate")
        await q.set_action_reward(cx, action_id, 0.25)
        row = await (await cx.execute("SELECT reward FROM action WHERE id = %s", (action_id,))).fetchone()
    assert row["reward"] == pytest.approx(0.25)


async def _child_with_strategy(
    graph, run_id, *, mode, tier, recipe, parent_score, child_score, cost_usd=decimal.Decimal("0.01"), reward=None
) -> uuid.UUID:
    """Like `_child_of`, but records `mode`/`tier` on the producing action so
    `strategy_stats` has something to group by, and optionally a reward."""
    async with graph.tx() as cx:
        parent = await q.insert_candidate(
            cx,
            run_id=run_id,
            generation=0,
            exact_hash=f"sha256:{uuid.uuid4().hex}",
            norm_hash=f"ast1:{uuid.uuid4().hex}",
            source_hash=f"sha256:{uuid.uuid4().hex}",
        )
        parent_inputs = _key_inputs(norm_hash=f"ast1:{uuid.uuid4().hex}")
        parent_eval, _ = await q.upsert_evaluation(
            cx,
            key=cache_key(parent_inputs),
            inputs=parent_inputs,
            run_id=run_id,
            result=_ok_result(metrics=(Metric(name="total_radius", mean=parent_score, variance=0.0, n=1),)),
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=parent,
            dst_type="evaluation",
            dst_id=parent_eval,
        )

        child = await q.insert_candidate(
            cx,
            run_id=run_id,
            generation=1,
            exact_hash=f"sha256:{uuid.uuid4().hex}",
            norm_hash=f"ast1:{uuid.uuid4().hex}",
            source_hash=f"sha256:{uuid.uuid4().hex}",
        )
        child_inputs = _key_inputs(norm_hash=f"ast1:{uuid.uuid4().hex}")
        child_eval, _ = await q.upsert_evaluation(
            cx,
            key=cache_key(child_inputs),
            inputs=child_inputs,
            run_id=run_id,
            result=_ok_result(metrics=(Metric(name="total_radius", mean=child_score, variance=0.0, n=1),)),
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=child,
            dst_type="evaluation",
            dst_id=child_eval,
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="derived_from",
            src_type="candidate",
            src_id=child,
            dst_type="candidate",
            dst_id=parent,
        )

        action_id = await q.insert_action(
            cx, run_id=run_id, seq=next(_seq_counter), kind="generate", mode=mode, tier=tier, context_recipe=recipe
        )
        await q.complete_action(cx, action_id, cost_usd=cost_usd)
        await q.link_action_candidate(cx, action_id, child)
        if reward is not None:
            await q.set_action_reward(cx, action_id, reward)
    return child


async def test_strategy_stats_groups_by_mode_tier_and_recipe(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _child_with_strategy(
        graph, run_id, mode="refine", tier="cheap", recipe="top_k", parent_score=1.0, child_score=2.0, reward=1.0
    )
    await _child_with_strategy(
        graph, run_id, mode="refine", tier="cheap", recipe="top_k", parent_score=1.0, child_score=0.5, reward=0.0
    )
    await _child_with_strategy(
        graph, run_id, mode="explore", tier="strong", recipe="top_k", parent_score=1.0, child_score=1.5, reward=0.5
    )

    async with graph.tx() as cx:
        stats = await q.strategy_stats(
            cx,
            run_id=run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )

    by_key = {(s.mode, s.tier, s.recipe): s for s in stats}
    refine_cheap = by_key[("refine", "cheap", "top_k")]
    assert refine_cheap.children == 2
    assert refine_cheap.improved == 1
    assert refine_cheap.mean_reward == pytest.approx(0.5)

    explore_strong = by_key[("explore", "strong", "top_k")]
    assert explore_strong.children == 1
    assert explore_strong.mean_reward == pytest.approx(0.5)


async def test_strategy_stats_mean_reward_is_none_when_never_recorded(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _child_with_strategy(
        graph, run_id, mode="refine", tier="cheap", recipe="best_only", parent_score=1.0, child_score=2.0, reward=None
    )

    async with graph.tx() as cx:
        stats = await q.strategy_stats(
            cx,
            run_id=run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )
    assert stats[0].mean_reward is None


async def test_strategy_stats_honours_minimize_direction(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _child_with_strategy(
        graph, run_id, mode="refine", tier="cheap", recipe="near_miss", parent_score=5.0, child_score=2.0, reward=1.0
    )

    async with graph.tx() as cx:
        stats = await q.strategy_stats(
            cx,
            run_id=run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MINIMIZE,
        )
    assert stats[0].improved == 1
    assert stats[0].mean_delta == pytest.approx(3.0)


# -- M5: best_verified_score, failure_family_rate ----------------------------


async def _candidate_evaluated_at(
    graph, run_id, *, stage, score=None, status="ok", failure_signature=None
) -> uuid.UUID:
    norm_hash = f"ast1:{uuid.uuid4().hex}"
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx,
            run_id=run_id,
            generation=0,
            exact_hash=f"sha256:{uuid.uuid4().hex}",
            norm_hash=norm_hash,
            source_hash=f"sha256:{uuid.uuid4().hex}",
        )
        inputs = _key_inputs(norm_hash=norm_hash, stage=stage)
        if status == "ok":
            result = _ok_result(stage=stage, metrics=(Metric(name="total_radius", mean=score, variance=0.0, n=1),))
        else:
            result = EvalResult(
                status=EvalStatus.FAILED,
                stage=stage,
                duration_s=0.1,
                failure_kind=FailureKind.CONSTRAINT_VIOLATION,
                failure_signature=failure_signature,
                machine_class="local-dev",
                evaluator_version="1",
            )
        evaluation_id, _ = await q.upsert_evaluation(
            cx, key=cache_key(inputs), inputs=inputs, run_id=run_id, result=result
        )
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=candidate_id,
            dst_type="evaluation",
            dst_id=evaluation_id,
        )
    return candidate_id


async def test_best_verified_score_reads_the_verification_stage_not_scoring(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=999.0)  # scoring stage -- must be ignored
    await _candidate_evaluated_at(graph, run_id, stage="s3_holdout", score=1.5)
    await _candidate_evaluated_at(graph, run_id, stage="s3_holdout", score=2.0)

    async with graph.tx() as cx:
        best = await q.best_verified_score(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s3_holdout",
            direction=MetricDirection.MAXIMIZE,
        )
    assert best == 2.0


async def test_best_verified_score_is_none_when_nothing_was_verified(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=1.0)

    async with graph.tx() as cx:
        best = await q.best_verified_score(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s3_holdout",
            direction=MetricDirection.MAXIMIZE,
        )
    assert best is None


async def test_best_verified_score_honours_minimize_direction(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    await _candidate_evaluated_at(graph, run_id, stage="s3_holdout", score=5.0)
    await _candidate_evaluated_at(graph, run_id, stage="s3_holdout", score=1.0)

    async with graph.tx() as cx:
        best = await q.best_verified_score(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s3_holdout",
            direction=MetricDirection.MINIMIZE,
        )
    assert best == 1.0


async def test_failure_family_rate_counts_repeats_not_first_occurrences(graph):
    run_id = await _make_run(graph)
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", status="failed", failure_signature="overlap")
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", status="failed", failure_signature="overlap")
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", status="failed", failure_signature="overlap")
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", status="failed", failure_signature="out_of_bounds")

    async with graph.tx() as cx:
        stats = await q.failure_family_rate(cx, run_id)

    assert stats.total_failed == 4
    assert stats.distinct_signatures == 2
    assert stats.repeated == 2  # "overlap" repeated twice beyond its first occurrence
    assert stats.repeated_rate == pytest.approx(0.5)


async def test_failure_family_rate_is_none_when_nothing_failed(graph):
    run_id = await _make_run(graph)
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=1.0)

    async with graph.tx() as cx:
        stats = await q.failure_family_rate(cx, run_id)
    assert stats.total_failed == 0
    assert stats.repeated_rate is None


# -- M5: frontier ablate (resume lookup, cross-config summary) --------------


_ABLATE_MC = "ablate-fake"  # arbitrary but consistent stand-in for machine_class_for()'s output


async def test_find_finished_ablation_run_ignores_a_run_still_in_progress(graph):
    run_id = await _make_run(graph, config={"ablation_label": "A"}, seed=0, machine_class=_ABLATE_MC)

    async with graph.tx() as cx:
        found = await q.find_finished_ablation_run(
            cx, task_name="circle_packing", ablation_label="A", seed=0, machine_class=_ABLATE_MC
        )
    assert found is None  # insert_run leaves status='running' -- resume must not skip this cell

    async with graph.tx() as cx:
        await q.finish_run(cx, run_id, status="finished", stop_reason="max_candidates")
        found = await q.find_finished_ablation_run(
            cx, task_name="circle_packing", ablation_label="A", seed=0, machine_class=_ABLATE_MC
        )
    assert found == run_id


async def test_find_finished_ablation_run_scopes_by_label_and_seed(graph):
    run_a0 = await _make_run(graph, config={"ablation_label": "A"}, seed=0, machine_class=_ABLATE_MC)
    run_b0 = await _make_run(graph, config={"ablation_label": "B"}, seed=0, machine_class=_ABLATE_MC)
    async with graph.tx() as cx:
        await q.finish_run(cx, run_a0, status="finished", stop_reason="max_candidates")
        await q.finish_run(cx, run_b0, status="finished", stop_reason="max_candidates")

    async with graph.tx() as cx:
        found_a = await q.find_finished_ablation_run(
            cx, task_name="circle_packing", ablation_label="A", seed=0, machine_class=_ABLATE_MC
        )
        found_b = await q.find_finished_ablation_run(
            cx, task_name="circle_packing", ablation_label="B", seed=0, machine_class=_ABLATE_MC
        )
        # Same label, a seed that was never run -- distinct cell, must not match.
        found_other_seed = await q.find_finished_ablation_run(
            cx, task_name="circle_packing", ablation_label="A", seed=1, machine_class=_ABLATE_MC
        )
    assert found_a == run_a0
    assert found_b == run_b0
    assert found_other_seed is None


async def test_find_finished_ablation_run_does_not_cross_machine_classes(graph):
    """A free (fake-adapter) matrix and a live one deliberately share task,
    label, and seed -- machine_class is what stops a live run from seeing
    the free matrix's cells as already finished and silently skipping all
    of them for zero spend."""
    fake_run = await _make_run(graph, config={"ablation_label": "A"}, seed=0, machine_class="ablate-fake")
    async with graph.tx() as cx:
        await q.finish_run(cx, fake_run, status="finished", stop_reason="max_candidates")

    async with graph.tx() as cx:
        found = await q.find_finished_ablation_run(
            cx, task_name="circle_packing", ablation_label="A", seed=0, machine_class="ablate-live"
        )
    assert found is None


async def test_ablation_cells_excludes_unlabelled_unfinished_and_other_machine_classes(graph):
    unlabelled = await _make_run(graph, machine_class=_ABLATE_MC)  # an ordinary `frontier run`, no ablation tag
    labelled_unfinished = await _make_run(graph, config={"ablation_label": "C"}, seed=0, machine_class=_ABLATE_MC)
    labelled_finished = await _make_run(graph, config={"ablation_label": "C"}, seed=1, machine_class=_ABLATE_MC)
    other_machine_class = await _make_run(graph, config={"ablation_label": "C"}, seed=2, machine_class="ablate-live")
    async with graph.tx() as cx:
        await q.finish_run(cx, unlabelled, status="finished", stop_reason="max_candidates")
        await q.finish_run(cx, labelled_finished, status="finished", stop_reason="max_candidates")
        await q.finish_run(cx, other_machine_class, status="finished", stop_reason="max_candidates")

    async with graph.tx() as cx:
        cells = await q.ablation_cells(cx, task_name="circle_packing", machine_class=_ABLATE_MC)
    assert [c.run_id for c in cells] == [labelled_finished]
    assert labelled_unfinished not in [c.run_id for c in cells]
    assert other_machine_class not in [c.run_id for c in cells]


async def test_ablation_summarize_reads_per_config_means_from_postgres(graph):
    from bench.tasks.circle_packing.task import SPEC
    from frontier.ablation import summarize

    run_a0 = await _make_run(graph, config={"ablation_label": "A"}, seed=0, machine_class=_ABLATE_MC)
    await _candidate_evaluated_at(graph, run_a0, stage=SPEC.scoring_stage, score=2.0)
    run_a1 = await _make_run(graph, config={"ablation_label": "A"}, seed=1, machine_class=_ABLATE_MC)
    await _candidate_evaluated_at(graph, run_a1, stage=SPEC.scoring_stage, score=4.0)
    run_b0 = await _make_run(
        graph, config={"ablation_label": "B"}, seed=0, machine_class=_ABLATE_MC
    )  # finished, but never evaluated
    async with graph.tx() as cx:
        for run_id in (run_a0, run_a1, run_b0):
            await q.finish_run(cx, run_id, status="finished", stop_reason="max_candidates")

    rows = await summarize(graph, SPEC, machine_class=_ABLATE_MC)
    by_label = {r.label: r for r in rows}

    assert by_label["A"].n_cells == 2
    assert by_label["A"].mean_best_score == pytest.approx(3.0)  # mean of this run's own best: 2.0 and 4.0
    assert by_label["B"].n_cells == 1
    assert by_label["B"].mean_best_score is None  # no evaluation ever recorded for this cell


async def test_ablation_summarize_omits_configs_with_no_finished_cells(graph):
    from bench.tasks.circle_packing.task import SPEC
    from frontier.ablation import summarize

    run_id = await _make_run(graph, config={"ablation_label": "D"}, seed=0, machine_class=_ABLATE_MC)
    async with graph.tx() as cx:
        await q.finish_run(cx, run_id, status="finished", stop_reason="max_candidates")

    rows = await summarize(graph, SPEC, machine_class=_ABLATE_MC)
    assert {r.label for r in rows} == {"D"}  # A, B, C never ran -- must not appear as empty rows


async def test_top_candidates_by_score_ranks_and_limits(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph, machine_class=_ABLATE_MC)
    for score in (1.0, 5.0, 3.0, 4.0):
        await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=score)

    async with graph.tx() as cx:
        top = await q.top_candidates_by_score(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
            limit=2,
        )
    assert [row.score for row in top] == [5.0, 4.0]
    assert all(row.norm_hash for row in top)


async def test_top_candidates_by_score_honours_minimize_direction(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph, machine_class=_ABLATE_MC)
    for score in (1.0, 5.0, 3.0):
        await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=score)

    async with graph.tx() as cx:
        top = await q.top_candidates_by_score(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MINIMIZE,
            limit=2,
        )
    assert [row.score for row in top] == [1.0, 3.0]


async def test_top_candidates_by_score_counts_a_candidate_once(graph):
    """A memo re-serve writes a second `evaluated_by` edge to the same
    candidate. Without DISTINCT ON, one candidate would occupy several of
    the N slots and the equal-N comparison would silently shrink."""
    from frontier.types import MetricDirection

    run_id = await _make_run(graph, machine_class=_ABLATE_MC)
    candidate_id = await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=7.0)
    async with graph.tx() as cx:
        rows = await (
            await cx.execute("SELECT dst_id FROM edge WHERE src_id = %s AND kind = 'evaluated_by'", (candidate_id,))
        ).fetchall()
        # A second edge to the same evaluation, exactly as a memo hit writes.
        await q.add_edge(
            cx,
            run_id=run_id,
            kind="evaluated_by",
            src_type="candidate",
            src_id=candidate_id,
            dst_type="evaluation",
            dst_id=rows[0]["dst_id"],
        )
    await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=6.0)

    async with graph.tx() as cx:
        top = await q.top_candidates_by_score(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
            limit=2,
        )
    assert [row.candidate_id for row in top].count(candidate_id) == 1
    assert [row.score for row in top] == [7.0, 6.0]


async def test_ablation_summarize_does_not_blend_machine_classes(graph):
    """The failure this whole scoping exists to prevent: averaging a free
    validation matrix's results into the real one's cross-seed comparison."""
    from bench.tasks.circle_packing.task import SPEC
    from frontier.ablation import summarize

    fake_run = await _make_run(graph, config={"ablation_label": "A"}, seed=0, machine_class="ablate-fake")
    await _candidate_evaluated_at(graph, fake_run, stage=SPEC.scoring_stage, score=1.0)
    live_run = await _make_run(graph, config={"ablation_label": "A"}, seed=0, machine_class="ablate-live")
    await _candidate_evaluated_at(graph, live_run, stage=SPEC.scoring_stage, score=9.0)
    async with graph.tx() as cx:
        await q.finish_run(cx, fake_run, status="finished", stop_reason="max_candidates")
        await q.finish_run(cx, live_run, status="finished", stop_reason="max_candidates")

    live_rows = {r.label: r for r in await summarize(graph, SPEC, machine_class="ablate-live")}
    assert live_rows["A"].n_cells == 1
    assert live_rows["A"].mean_best_score == pytest.approx(9.0)


# -- run_timeline: retrieving what a run produced -----------------------------


async def test_run_timeline_marks_where_the_search_actually_moved(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    for score in (2.0, 1.5, 3.0, 2.5, 4.0):
        await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=score)

    async with graph.tx() as cx:
        rows = await q.run_timeline(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )

    assert [r.ordinal for r in rows] == [1, 2, 3, 4, 5]
    assert [r.score for r in rows] == [2.0, 1.5, 3.0, 2.5, 4.0]
    # 2.0 opens, 3.0 and 4.0 advance; 1.5 and 2.5 do not.
    assert [r.is_new_best for r in rows] == [True, False, True, False, True]


async def test_run_timeline_honours_minimize_direction(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    for score in (5.0, 6.0, 3.0):
        await _candidate_evaluated_at(graph, run_id, stage="s2_full", score=score)

    async with graph.tx() as cx:
        rows = await q.run_timeline(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MINIMIZE,
        )
    assert [r.is_new_best for r in rows] == [True, False, True]


async def test_run_timeline_is_empty_for_a_run_that_scored_nothing(graph):
    from frontier.types import MetricDirection

    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        rows = await q.run_timeline(
            cx,
            run_id,
            task_name="circle_packing",
            metric="total_radius",
            stage="s2_full",
            direction=MetricDirection.MAXIMIZE,
        )
    assert rows == []
