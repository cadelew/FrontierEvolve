"""A real task end to end through TaskSpec -> LocalRunner, across all four
cascade stages, against a valid and a deliberately invalid candidate.

This is the proof that spec + sandbox + runner + store compose, not just that
each works alone. It runs the stages individually; PR7's cascade is what
chains them with early kill and memoization.
"""

import pathlib

import pytest

from bench.tasks.circle_packing.evaluator import VISIBLE_N, shard_size
from bench.tasks.circle_packing.holdout import HOLDOUT_N
from bench.tasks.circle_packing.task import SPEC
from frontier.eval.local import LocalRunner
from frontier.store import ContentStore
from frontier.types import EvalStatus, FailureKind

pytestmark = [pytest.mark.sandbox, pytest.mark.timeout(120)]

_CANDIDATES = pathlib.Path(__file__).parent.parent / "bench" / "tasks" / "circle_packing" / "candidates"


@pytest.fixture
def runner(tmp_path):
    return LocalRunner(
        store=ContentStore(tmp_path / "cas"),
        work_root=tmp_path / "work",
        required_symbols=SPEC.required_symbols,
    )


async def _run(runner, candidate: str, stage_name: str, shard: str | None = None):
    stage = SPEC.stage(stage_name)
    return await runner.evaluate(
        candidate_path=_CANDIDATES / candidate,
        evaluator_path=SPEC.evaluator_path,
        stage=stage,
        shard_id=shard or stage.shard_ids[0],
        seed=0,
        evaluator_version=SPEC.evaluator_version,
    )


# -- the cascade -----------------------------------------------------------


@pytest.mark.parametrize("stage_name", ["s0_import", "s1_smoke", "s2_full"])
async def test_valid_candidate_clears_every_visible_stage(runner, stage_name):
    result = await _run(runner, "grid.py", stage_name)
    assert result.status is EvalStatus.OK, result.failure_signature
    metric = "imported" if stage_name == "s0_import" else "total_radius"
    assert result.metric(metric).mean > 0


async def test_import_screening_does_not_call_pack(tmp_path, runner):
    candidate = tmp_path / "raises.py"
    candidate.write_text("def pack(n):\n    raise AssertionError('must not be called')\n")
    stage = SPEC.stage("s0_import")
    result = await runner.evaluate(
        candidate_path=candidate,
        evaluator_path=SPEC.evaluator_path,
        stage=stage,
        shard_id=stage.shard_ids[0],
        seed=0,
        evaluator_version=SPEC.evaluator_version,
    )
    assert result.status is EvalStatus.OK
    assert result.metric("imported").mean == 1.0


async def test_stage_two_scores_the_published_instance(runner):
    """n=26 is the value AlphaEvolve published (~2.635), so this score is
    directly comparable rather than only comparable to itself."""
    result = await _run(runner, "grid.py", "s2_full")
    assert result.status is EvalStatus.OK
    total = result.metric("total_radius").mean
    # A 6x5 grid at n=26 gives r = 1/12 per circle -> 26/12 ~= 2.167. Well
    # short of 2.635, which is the room the search is supposed to close.
    assert 2.0 < total < 2.3
    assert SPEC.metric_direction("total_radius").value == "maximize"


async def test_held_out_stage_runs_on_shards_the_prompt_never_sees(runner):
    for shard in SPEC.stage("s3_holdout").shard_ids:
        result = await _run(runner, "grid.py", "s3_holdout", shard=shard)
        assert result.status is EvalStatus.OK, f"{shard}: {result.failure_signature}"
        assert result.metric("total_radius").mean > 0


async def test_invalid_candidate_is_rejected_with_the_right_taxonomy(runner):
    result = await _run(runner, "overlapping.py", "s1_smoke")
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CONSTRAINT_VIOLATION
    assert "overlap" in result.failure_signature


# -- shard wiring ----------------------------------------------------------


def test_instance_size_comes_from_the_shard_not_the_stage_name():
    """The cascade's shape can change without touching scoring logic."""
    assert shard_size("tiny") == 2
    assert shard_size("n26") == 26
    assert shard_size("holdout_a") == HOLDOUT_N["holdout_a"]
    with pytest.raises(KeyError):
        shard_size("no_such_shard")


def test_every_declared_shard_resolves():
    """A stage declaring a shard the evaluator does not know would fail only
    at run time, deep into a cascade."""
    for stage in SPEC.stages:
        for shard in stage.shard_ids:
            assert shard_size(shard) > 0


def test_held_out_shards_are_disjoint_from_visible_ones():
    """If a held-out shard were also a visible one, stage 3 would be
    verifying against an instance the search already optimized against."""
    assert not (set(HOLDOUT_N) & set(VISIBLE_N))
    assert not (set(HOLDOUT_N.values()) & set(VISIBLE_N.values()))


def test_held_out_shard_names_do_not_encode_their_parameters():
    """Shard names appear in run config and logs. A name like `n21` would
    leak the parameter through a channel the holdout module cannot control."""
    for name, n in HOLDOUT_N.items():
        assert str(n) not in name


# -- what a prompt is allowed to contain -----------------------------------


def test_the_prompt_facing_contract_does_not_leak_held_out_parameters():
    """contract.md is what the Generator is shown. evaluator.py and
    holdout.py never are -- this asserts the boundary holds today rather than
    trusting it to be remembered at PR9."""
    contract = (SPEC.evaluator_path.parent / "contract.md").read_text()
    for name, n in HOLDOUT_N.items():
        assert name not in contract
        assert str(n) not in contract


async def test_artifacts_land_in_the_content_store(tmp_path):
    store = ContentStore(tmp_path / "cas")
    runner = LocalRunner(store=store, work_root=tmp_path / "work")
    result = await _run(runner, "grid.py", "s1_smoke")
    assert result.status is EvalStatus.OK
    if result.stdout_hash is not None:
        assert store.exists(result.stdout_hash)
