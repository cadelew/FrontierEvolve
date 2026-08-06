"""sleep_probe is test infrastructure, so it needs its own tests: the pool
tests in PR8 assume its durations are real and its measurement stage merges
correctly, and a broken probe would make those tests pass vacuously.
"""

import pathlib

import pytest

from bench.tasks.sleep_probe.evaluator import SHARD_SECONDS
from bench.tasks.sleep_probe.task import SPEC
from frontier.eval.local import LocalRunner
from frontier.spec import EvalMode
from frontier.types import EvalStatus

pytestmark = [pytest.mark.sandbox, pytest.mark.timeout(120)]

_CANDIDATE = pathlib.Path(__file__).parent.parent / "bench" / "tasks" / "sleep_probe" / "candidates" / "constant.py"


@pytest.fixture
def runner(tmp_path):
    return LocalRunner(work_root=tmp_path / "work")


async def _run(runner, stage_name: str):
    stage = SPEC.stage(stage_name)
    return await runner.evaluate(
        candidate_path=_CANDIDATE,
        evaluator_path=SPEC.evaluator_path,
        stage=stage,
        shard_id=stage.shard_ids[0],
        seed=0,
        evaluator_version=SPEC.evaluator_version,
    )


async def test_fast_stage_returns_immediately(runner):
    result = await _run(runner, "fast")
    assert result.status is EvalStatus.OK, result.failure_signature
    assert result.metric("score").mean == 1.0
    assert result.metric("slept_s").mean < 0.5


async def test_the_shard_actually_controls_the_duration(runner):
    """The property every pool test depends on. If the sleep were a no-op,
    'one slow evaluation among many fast ones' would prove nothing."""
    result = await _run(runner, "slow")
    assert result.status is EvalStatus.OK, result.failure_signature
    assert result.metric("slept_s").mean >= SHARD_SECONDS["long"] * 0.9


async def test_measurement_mode_merges_repeats_into_mean_and_variance(runner):
    """The only remaining exercise of MEASUREMENT mode, now that
    circle_packing correctly stopped declaring a stage over a quality metric."""
    stage = SPEC.stage("timed")
    assert stage.mode is EvalMode.MEASUREMENT

    result = await _run(runner, "timed")
    assert result.status is EvalStatus.OK, result.failure_signature

    slept = result.metric("slept_s")
    assert slept.n == stage.repeats
    assert slept.mean >= SHARD_SECONDS["short"] * 0.9
    # A real wall-clock metric, so unlike a quality score its variance is
    # machine noise rather than zero by construction.
    assert slept.variance >= 0.0

    # The candidate's own value is deterministic, so it merges to exactly zero
    # variance -- which distinguishes "measured something stable" from
    # "measured nothing".
    score = result.metric("score")
    assert score.n == stage.repeats
    assert score.variance == 0.0
