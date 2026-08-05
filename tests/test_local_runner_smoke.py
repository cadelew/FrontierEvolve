"""Basic wiring smoke tests for LocalRunner, before the full adversarial
suite (test_sandbox_adversarial.py) gets into attack scenarios."""

import pathlib

import pytest

from frontier.eval.local import LocalRunner
from frontier.spec import EvalMode, StageSpec
from frontier.store import ContentStore
from frontier.types import EvalStatus, FailureKind

pytestmark = pytest.mark.timeout(30)


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.write_text(text)
    return path


@pytest.fixture
def runner(tmp_path):
    store = ContentStore(tmp_path / "cas")
    return LocalRunner(store=store, work_root=tmp_path / "work")


async def test_success_path(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return n * 2\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    r = candidate.solve(21)\n"
        "    return EvalOutcome.success(score=float(r))\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.OK
    assert result.metric("score").mean == 42.0
    assert result.exit_code == 0


async def test_candidate_crash_path(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    raise RuntimeError('boom')\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    r = candidate.solve(21)\n"
        "    return EvalOutcome.success(score=float(r))\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH
    assert "RuntimeError" in result.failure_signature


async def test_candidate_syntax_error(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n)\n    return n\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=1.0)\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.failure_kind is FailureKind.NO_PARSE


async def test_declared_failure_outcome(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return -1\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "from frontier.types import FailureKind\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    r = candidate.solve(21)\n"
        "    if r < 0:\n"
        "        return EvalOutcome.failure(FailureKind.WRONG_ANSWER, 'negative result')\n"
        "    return EvalOutcome.success(score=float(r))\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.WRONG_ANSWER
    assert result.failure_signature == "negative result"


async def test_broken_evaluator_is_infra_error(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return n\n")
    evaluator = _write(tmp_path / "evaluator.py", "x = 1\n")  # no evaluate() function
    stage = StageSpec(name="s0", timeout_s=10.0)
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.failure_kind is FailureKind.INFRA_ERROR
    assert result.is_infra_failure


async def test_scratch_dir_cleaned_up_by_default(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return n\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=1.0)\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)
    await runner.evaluate(candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0)
    remaining = list((tmp_path / "work").iterdir())
    assert remaining == []


async def test_measurement_mode_merges_metrics(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return n\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(timing=1.0)\n",
    )
    stage = StageSpec(name="timing", timeout_s=10.0, mode=EvalMode.MEASUREMENT, repeats=3)
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.OK
    m = result.metric("timing")
    assert m.mean == 1.0
    assert m.n == 3
    assert m.variance == 0.0  # identical every repeat -> zero variance


async def test_measurement_mode_rejects_high_variance(tmp_path, runner):
    candidate = _write(tmp_path / "candidate.py", "import random\ndef solve(n):\n    return random.random()\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(timing=candidate.solve(0) * 1000 + 0.001)\n",
    )
    stage = StageSpec(
        name="timing", timeout_s=10.0, mode=EvalMode.MEASUREMENT, repeats=5, max_coefficient_of_variation=0.01
    )
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.INFRA_ERROR
    assert result.is_infra_failure
    assert "coefficient of variation" in result.failure_signature
