"""Patch-chain storage and the lineage edges built on it.

The round-trip test is the load-bearing one. A chain that is written but
never reconstructed from is data whose correctness cannot be checked, and the
failure would surface at M2 -- the first time an archive elite needed
rebuilding -- with a hundred runs of unusable history behind it.
"""

import decimal
import uuid

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.eval.key import HARNESS_VERSION
from frontier.graph import queries as q
from frontier.lineage import SNAPSHOT_INTERVAL, materialize, plan_storage
from frontier.normalize import NORMALIZER_VERSION, program_hashes
from frontier.store import ContentStore

pytestmark = [pytest.mark.db, pytest.mark.timeout(60)]

BASE = "def pack(n):\n    r = 0.5\n    return [(0.5, 0.5, r)] * n\n"


def block(search: str, replace: str) -> str:
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


@pytest.fixture
def store(tmp_path) -> ContentStore:
    return ContentStore(tmp_path / "cas")


async def _make_run(graph) -> uuid.UUID:
    async with graph.tx() as cx:
        return await q.insert_run(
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


async def _insert(cx, run_id, *, source, storage, generation):
    exact, norm = program_hashes(source.encode())
    return await q.insert_candidate(
        cx,
        run_id=run_id,
        generation=generation,
        exact_hash=exact,
        norm_hash=norm,
        base_ref=storage.base_ref,
        patch_depth=storage.patch_depth,
        source_hash=storage.source_hash,
        patch_hash=storage.patch_hash,
    )


# -- storage decisions -----------------------------------------------------


def test_a_candidate_with_no_parent_must_be_a_snapshot(store):
    """There is nothing for it to be a patch of."""
    storage = plan_storage(store=store, source=BASE, diff_text="whatever", parent_id=None, parent_depth=0)
    assert storage.is_snapshot
    assert storage.base_ref is None and storage.patch_depth == 0


def test_a_candidate_with_a_parent_is_stored_as_a_diff(store):
    parent = uuid.uuid4()
    storage = plan_storage(store=store, source=BASE, diff_text="a diff", parent_id=parent, parent_depth=3)
    assert not storage.is_snapshot
    assert storage.base_ref == parent
    assert storage.patch_depth == 4
    assert store.get_text(storage.patch_hash) == "a diff"


def test_the_chain_re_snapshots_before_it_can_exceed_the_cap(store):
    """The table CHECKs patch_depth <= 20, so a caller that never snapshotted
    would start failing inserts rather than growing an unbounded chain."""
    storage = plan_storage(
        store=store, source=BASE, diff_text="d", parent_id=uuid.uuid4(), parent_depth=SNAPSHOT_INTERVAL - 1
    )
    assert storage.is_snapshot
    assert storage.patch_depth == 0


# -- materialization -------------------------------------------------------


async def test_a_chain_round_trips_to_the_program_it_describes(graph, store):
    """Write a snapshot, then a run of diffs on top, then rebuild from the
    root and check the result is byte-identical to what was stored."""
    run_id = await _make_run(graph)
    source = BASE
    diffs = [
        block("    r = 0.5", "    r = 0.4"),
        block("    r = 0.4", "    r = 0.3"),
        block("    return [(0.5, 0.5, r)] * n", "    return [(0.5, 0.5, r) for _ in range(n)]"),
    ]

    async with graph.tx() as cx:
        root_storage = plan_storage(store=store, source=source, diff_text=None, parent_id=None, parent_depth=0)
        current = await _insert(cx, run_id, source=source, storage=root_storage, generation=0)
        depth = 0

        from frontier.patch import apply_response

        for i, diff in enumerate(diffs, start=1):
            applied = apply_response(source, diff)
            assert applied.ok, applied.detail
            source = applied.text
            storage = plan_storage(store=store, source=source, diff_text=diff, parent_id=current, parent_depth=depth)
            current = await _insert(cx, run_id, source=source, storage=storage, generation=i)
            depth = storage.patch_depth

        rebuilt = await materialize(cx, store, current)

    assert rebuilt == source
    assert "0.3" in rebuilt and "for _ in range(n)" in rebuilt


async def test_materializing_a_snapshot_is_just_a_read(graph, store):
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        storage = plan_storage(store=store, source=BASE, diff_text=None, parent_id=None, parent_depth=0)
        cid = await _insert(cx, run_id, source=BASE, storage=storage, generation=0)
        assert await materialize(cx, store, cid) == BASE


async def test_a_chain_whose_patch_no_longer_applies_raises(graph, store):
    """A silently wrong reconstruction would be scored as though it were the
    candidate, which is the worst available outcome."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        root = plan_storage(store=store, source=BASE, diff_text=None, parent_id=None, parent_depth=0)
        parent = await _insert(cx, run_id, source=BASE, storage=root, generation=0)
        bad = plan_storage(
            store=store,
            source="whatever",
            diff_text=block("text that is not in the base", "x"),
            parent_id=parent,
            parent_depth=0,
        )
        child = await _insert(cx, run_id, source="whatever", storage=bad, generation=1)

        with pytest.raises(ValueError) as excinfo:
            await materialize(cx, store, child)
    assert "no longer applies" in str(excinfo.value)


async def test_the_chain_walk_is_bounded(graph, store):
    """A corrupt base_ref cycle must raise rather than loop forever."""
    run_id = await _make_run(graph)
    async with graph.tx() as cx:
        root = plan_storage(store=store, source=BASE, diff_text=None, parent_id=None, parent_depth=0)
        a = await _insert(cx, run_id, source=BASE, storage=root, generation=0)
        # Genuinely different source: a comment-only variant normalizes to the
        # same hash and would trip the dedup index instead.
        other = BASE.replace("r = 0.5", "r = 0.25")
        b = await _insert(
            cx,
            run_id,
            source=other,
            storage=plan_storage(store=store, source=other, diff_text="d", parent_id=a, parent_depth=0),
            generation=1,
        )
        # Force a cycle the application would never create. Note the schema
        # already refuses the simpler corruption: clearing source_hash without
        # supplying a patch_hash trips candidate_is_materializable, so a row
        # that is unreachable *and* unmaterializable cannot exist at all.
        await cx.execute(
            "UPDATE candidate SET base_ref = %s, source_hash = NULL, patch_hash = %s WHERE id = %s",
            (b, "sha256:" + "0" * 64, a),
        )
        with pytest.raises(RuntimeError) as excinfo:
            await materialize(cx, store, b)
    assert "longer than any legal patch depth" in str(excinfo.value)


# -- the edges M2 is built on ----------------------------------------------


async def test_a_real_run_records_lineage_and_inspiration(graph, tmp_path):
    """The two edge kinds M2 queries. Before this, the only edges a run wrote
    were `evaluated_by` -- so MAP-Elites would have had no ancestry and
    relational context assembly no record of what was shown."""
    import pathlib

    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.run import execute_run, seed_program

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        config=RunConfig(
            max_candidates=10,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace="lineage",
        stages=("s0_import",),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    async with graph.tx() as cx:
        kinds = await (
            await cx.execute("SELECT kind, count(*) AS n FROM edge WHERE run_id = %s GROUP BY kind", (report.run_id,))
        ).fetchall()
        by_kind = {r["kind"]: r["n"] for r in kinds}

        depths = await (
            await cx.execute(
                "SELECT count(*) FILTER (WHERE source_hash IS NOT NULL) AS snapshots,"
                "       count(*) FILTER (WHERE patch_hash IS NOT NULL) AS patches"
                "  FROM candidate WHERE run_id = %s",
                (report.run_id,),
            )
        ).fetchone()

    assert by_kind.get("evaluated_by", 0) > 0
    assert by_kind.get("derived_from", 0) > 0, "no lineage was recorded"
    assert by_kind.get("inspired_by", 0) > 0, "no record of what was shown in the prompt"
    assert depths["patches"] > 0, "every candidate was stored as a full copy"


async def test_stored_candidates_rebuild_to_programs_that_still_parse(graph, tmp_path):
    """End-to-end proof the chain is real: reconstruct every candidate a run
    produced and check each one is the program it claimed to be."""
    import ast
    import pathlib

    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.run import execute_run, seed_program

    store = ContentStore(pathlib.Path(tmp_path) / "cas")
    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=2),
        config=RunConfig(
            max_candidates=12,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=store,
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace="lineage2",
        stages=("s0_import",),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    async with graph.tx() as cx:
        rows = await (
            await cx.execute("SELECT id, exact_hash FROM candidate WHERE run_id = %s", (report.run_id,))
        ).fetchall()
        assert rows
        for row in rows:
            source = await materialize(cx, store, row["id"])
            ast.parse(source)  # it is a program, not a fragment
            assert program_hashes(source.encode())[0] == row["exact_hash"], (
                f"candidate {row['id']} rebuilt to different bytes than were scored"
            )


# -- the held-out stage must not become the objective ----------------------


def test_the_scoring_stage_is_never_the_held_out_one():
    """The held-out stage exists to check that a candidate generalizes past
    the instance the search optimized against. Selecting on it would mean the
    data is held out from the *prompt* but not from the *selection pressure*,
    which is the half that matters -- it would be verifying nothing."""
    assert SPEC.stage_names_in_order[-1] == "s3_holdout"
    assert SPEC.stage("s3_holdout").verification
    assert SPEC.scoring_stage == "s2_full"


def test_a_task_with_only_verification_stages_is_rejected():
    import dataclasses

    with pytest.raises(ValueError, match="verification-only"):
        _ = dataclasses.replace(
            SPEC, stages=(dataclasses.replace(SPEC.stage("s3_holdout"), verification=True),)
        ).scoring_stage


async def test_a_run_optimizes_against_the_benchmark_not_the_held_out_stage(graph, tmp_path):
    import pathlib

    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.run import execute_run, seed_program

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=5),
        config=RunConfig(
            max_candidates=6,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace="holdout-check",
        install_signal_handlers=False,
        skip_preflight=True,
    )
    assert report.best_stage == "s2_full", "the search selected on the held-out stage"


async def test_restricting_stages_still_refuses_to_score_on_a_verification_stage(graph, tmp_path):
    """Even asked to run only the held-out stage, the run refuses rather than
    quietly optimizing against it."""
    import pathlib

    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.run import execute_run, seed_program

    with pytest.raises(ValueError, match="verification-only"):
        await execute_run(
            task=SPEC,
            graph=graph,
            adapter=MutatingAdapter(seed=0),
            config=RunConfig(max_candidates=2, budget_usd=decimal.Decimal("1")),
            seed_source=seed_program(SPEC),
            work_root=pathlib.Path(tmp_path),
            store=ContentStore(pathlib.Path(tmp_path) / "cas"),
            allowed_tiers=frozenset({Tier.CHEAP}),
            stages=("s3_holdout",),
            install_signal_handlers=False,
            skip_preflight=True,
        )
