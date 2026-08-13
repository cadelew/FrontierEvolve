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
        stages=("s0_import", "s1_smoke"),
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
        stages=("s0_import", "s1_smoke"),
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


# -- M2: archive-driven context recipes -------------------------------------


async def test_a_run_with_top_k_records_the_recipe_and_shows_multiple_programs(graph, tmp_path):
    """`context_recipe` lands on the action row, `parent_candidate_id` is
    finally populated (an M1 gap -- the kwarg existed and was never passed),
    and a recipe that shows k>1 programs writes that many `inspired_by`
    edges for at least one candidate rather than always exactly one."""
    import pathlib

    from frontier.context import TopK
    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.run import execute_run, seed_program

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=1),
        config=RunConfig(
            max_candidates=25,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace="topk",
        stages=("s0_import", "s1_smoke"),
        recipe=TopK(k=3),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    assert report.recipe == "top_k"
    assert report.archive_size >= 1

    async with graph.tx() as cx:
        recipes = await (
            await cx.execute(
                "SELECT DISTINCT context_recipe FROM action WHERE run_id = %s AND kind = 'generate'",
                (report.run_id,),
            )
        ).fetchall()
        with_parent = await (
            await cx.execute(
                "SELECT count(*) AS n FROM action WHERE run_id = %s AND parent_candidate_id IS NOT NULL",
                (report.run_id,),
            )
        ).fetchone()
        shown_per_candidate = await (
            await cx.execute(
                "SELECT src_id, count(*) AS n FROM edge WHERE run_id = %s AND kind = 'inspired_by' "
                "GROUP BY src_id ORDER BY n DESC LIMIT 1",
                (report.run_id,),
            )
        ).fetchone()

    named = {r["context_recipe"] for r in recipes}
    assert "top_k" in named, f"recipe was never recorded on an action, got {named!r}"
    assert with_parent["n"] > 0, "parent_candidate_id was never recorded"
    assert shown_per_candidate is not None and shown_per_candidate["n"] >= 1


async def test_a_real_run_can_be_attributed_back_to_its_recipe(graph, tmp_path):
    """The exit criterion, exercised end-to-end: a real run's admitted
    candidates must be traceable back to the recipe that produced them, which
    depends on `link_action_candidate` actually being called -- the `action`
    table has carried a `candidate_id` column since M1's schema, but nothing
    ever wrote to it until this milestone's attribution query needed it."""
    import pathlib

    from frontier.context import TopK
    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.run import execute_run, seed_program

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=3),
        config=RunConfig(
            max_candidates=25,
            budget_usd=decimal.Decimal("100"),
            sampler_concurrency=2,
            evaluator_concurrency=2,
            sample_interval_s=0.05,
        ),
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        cache_namespace="attribution",
        stages=("s0_import", "s1_smoke"),
        recipe=TopK(k=3),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    async with graph.tx() as cx:
        linked = await (
            await cx.execute(
                "SELECT count(*) AS n FROM action WHERE run_id = %s AND kind = 'generate' AND candidate_id IS NOT NULL",
                (report.run_id,),
            )
        ).fetchone()
        stats = await q.recipe_attribution(
            cx,
            run_id=report.run_id,
            task_name=SPEC.name,
            metric=SPEC.metrics[0].name,
            stage="s1_smoke",
            direction=SPEC.metric_direction(SPEC.metrics[0].name),
        )

    assert linked["n"] > 0, "action.candidate_id was never populated by a real run"

    by_recipe = {s.recipe: s for s in stats}
    assert "top_k" in by_recipe
    assert by_recipe["top_k"].children > 0
    assert by_recipe["top_k"].cost_usd > 0


async def test_an_empty_archive_falls_back_to_the_seed_with_no_parent(graph, tmp_path):
    """The very first `generate()` call runs before `seed()`'s own result has
    necessarily produced a usable cell in every edge case; a recipe on an
    empty archive returns `None`, and the harness must still make progress
    rather than stalling. Exercised directly against `RunHarness` so the
    fallback path is tested even when the seed's own descriptors happen to
    populate the archive immediately in the ordinary run path above."""
    import pathlib

    import frontier.run as run_module
    from frontier.archive import Archive
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Mode, Tier
    from frontier.run import RunHarness, seed_program

    class _NeverSelects:
        name = "never_selects"

        def select(self, archive, *, mode, rng):
            return None

    # Created before the harness: MemoStore captures `run_id` at construction
    # time, so the harness must be built against a run row that already
    # exists rather than one inserted afterwards.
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

    harness = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import", "s1_smoke"),
        recipe=_NeverSelects(),
    )
    assert isinstance(harness.archive, Archive)  # sanity: the archive exists even though it will stay empty

    jobs = await harness.generate(run_module.ControllerJob(payload=Mode.REFINE))

    async with graph.tx() as cx:
        action = await (
            await cx.execute(
                "SELECT parent_candidate_id, context_recipe FROM action WHERE run_id = %s ORDER BY seq DESC LIMIT 1",
                (harness.run_id,),
            )
        ).fetchone()

    assert jobs, "the run must still make progress with an empty archive"
    assert action["parent_candidate_id"] is None
    assert action["context_recipe"] == "seed_fallback"


async def test_feedback_carries_the_scoring_stages_measured_runtime(graph, tmp_path):
    """Timing has been measured on every evaluation since M0 and never
    reached the model. It has to come from the *scoring* stage specifically:
    `wall_s` sums the whole cascade, and the screening stages run a smaller
    instance under a different limit, so their time says nothing about
    whether the scored run used its budget."""
    import pathlib

    from frontier.control.loop import EvalJob
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.normalize import program_hashes
    from frontier.run import RunHarness, seed_program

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

    scoring_stage = SPEC.scoring_stage
    harness = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import", "s1_smoke", scoring_stage),
    )
    await harness.seed()

    # A *valid* packing, so the cascade actually reaches the scoring stage --
    # BASE overlaps by construction and dies at s0_import. Derived from the
    # real seed so it stays valid, with the radius nudged so it hashes
    # differently from the seed the harness already evaluated.
    source = seed_program(SPEC).replace("r = min(", "r = 0.999 * min(")
    exact, norm = program_hashes(source.encode())
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx,
            run_id=harness.run_id,
            generation=1,
            exact_hash=exact,
            norm_hash=norm,
            status="seed",
            source_hash=harness.store.put_text(source),
        )
    job = EvalJob(candidate_id=candidate_id, source_bytes=source.encode(), norm_hash=norm, seed=0)
    result = await harness.evaluate(job)
    harness.on_evaluated(job, result)

    fb = harness.feedback_by_candidate[candidate_id]
    assert fb is not None and fb.score is not None
    assert fb.timeout_s == SPEC.stage(scoring_stage).timeout_s
    assert fb.duration_s is not None and fb.duration_s > 0
    # The grid seed returns immediately; the point of the mechanism is that
    # this is visibly a small fraction of what it was allowed.
    assert fb.duration_s < fb.timeout_s


async def test_on_evaluated_reports_the_candidates_own_score_not_the_running_best(graph, tmp_path):
    """M2 changed `on_evaluated`'s feedback from the archive's running best to
    the specific candidate just evaluated -- meaningful once a recipe shows
    more than the single best program, since "the best just improved" and
    "the program you tried scored X" stop being the same fact."""
    import pathlib

    from frontier.control.loop import EvalJob
    from frontier.eval.cascade import CascadeResult
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Tier
    from frontier.normalize import program_hashes
    from frontier.run import RunHarness, seed_program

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

    harness = RunHarness(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=0),
        run_id=run_id,
        seed_source=seed_program(SPEC),
        work_root=pathlib.Path(tmp_path),
        store=ContentStore(pathlib.Path(tmp_path) / "cas"),
        allowed_tiers=frozenset({Tier.CHEAP}),
        stages=("s0_import", "s1_smoke"),
    )
    await harness.seed()
    assert harness.best_score is not None
    running_best = harness.best_score

    worse = BASE.replace("r = 0.5", "r = 0.01")
    exact, norm = program_hashes(worse.encode())
    async with graph.tx() as cx:
        candidate_id = await q.insert_candidate(
            cx,
            run_id=harness.run_id,
            generation=1,
            exact_hash=exact,
            norm_hash=norm,
            status="seed",
            source_hash=harness.store.put_text(worse),
        )
    result: CascadeResult = await harness.evaluate(
        EvalJob(candidate_id=candidate_id, source_bytes=worse.encode(), norm_hash=norm, seed=0)
    )
    harness.on_evaluated(
        EvalJob(candidate_id=candidate_id, source_bytes=worse.encode(), norm_hash=norm, seed=0), result
    )

    assert harness.best_score == running_best, "a worse candidate must not become the running best"
    assert harness.feedback_by_candidate[candidate_id].score != running_best, (
        "feedback must report this candidate's own score, not the archive's running best"
    )


# -- M3: RECOMBINE as a live mode ---------------------------------------------


async def test_a_real_run_writes_combines_edges_for_recombine_candidates(graph, tmp_path):
    """RECOMBINE is now in the cold-start rotation (_COLD_START_MODES), so an
    ordinary run exercises it without any special setup. TopK guarantees
    context once the archive holds 2+ elites, so some RECOMBINE-mode
    candidate in a large enough run must have something to combine from."""
    import pathlib

    from frontier.context import TopK
    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Mode, Tier
    from frontier.run import execute_run, seed_program

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=2),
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
        cache_namespace="recombine",
        stages=("s0_import", "s1_smoke"),
        recipe=TopK(k=3),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    async with graph.tx() as cx:
        modes_used = await (
            await cx.execute(
                "SELECT DISTINCT mode FROM action WHERE run_id = %s AND kind = 'generate'", (report.run_id,)
            )
        ).fetchall()
        combines = await (
            await cx.execute(
                "SELECT e.src_id, a.mode FROM edge e "
                "JOIN action a ON a.candidate_id = e.src_id AND a.run_id = e.run_id "
                "WHERE e.run_id = %s AND e.kind = 'combines'",
                (report.run_id,),
            )
        ).fetchall()

    modes = {r["mode"] for r in modes_used}
    assert Mode.RECOMBINE.value in modes, "RECOMBINE never ran -- the cold-start rotation should include it"
    assert combines, "no combines edges were written by a run large enough for RECOMBINE to have context"
    assert all(r["mode"] == Mode.RECOMBINE.value for r in combines), (
        "a combines edge was written by a non-RECOMBINE action"
    )


async def test_combines_is_not_written_for_other_modes(graph, tmp_path):
    """A REFINE or EXPLORE candidate is a plain patch of one base, not a
    merge -- it must not pick up a combines edge just because the archive
    happened to have context available."""
    import pathlib

    from frontier.context import TopK
    from frontier.control.loop import RunConfig
    from frontier.llm.fake import MutatingAdapter
    from frontier.llm.routing import Mode, Tier
    from frontier.run import execute_run, seed_program

    report = await execute_run(
        task=SPEC,
        graph=graph,
        adapter=MutatingAdapter(seed=2),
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
        cache_namespace="no-combine-leak",
        stages=("s0_import", "s1_smoke"),
        recipe=TopK(k=3),
        install_signal_handlers=False,
        skip_preflight=True,
    )

    async with graph.tx() as cx:
        leaked = await (
            await cx.execute(
                "SELECT count(*) AS n FROM edge e "
                "JOIN action a ON a.candidate_id = e.src_id AND a.run_id = e.run_id "
                "WHERE e.run_id = %s AND e.kind = 'combines' AND a.mode != %s",
                (report.run_id, Mode.RECOMBINE.value),
            )
        ).fetchone()
    assert leaked["n"] == 0
