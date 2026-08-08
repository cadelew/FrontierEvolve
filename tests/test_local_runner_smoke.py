"""Basic wiring smoke tests for LocalRunner, before the full adversarial
suite (test_sandbox_adversarial.py) gets into attack scenarios."""

import asyncio
import pathlib
import time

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


async def test_a_relative_work_root_still_evaluates(tmp_path, monkeypatch):
    """The child runs with `cwd=scratch` and sandbox-exec is handed the
    Seatbelt profile by path. A relative work root therefore resolves against
    the scratch dir rather than the caller's cwd, and sandbox-exec looks for
    the profile nested inside itself -- exit 65, before Python starts, with an
    empty traceback.

    Not hypothetical: the default moved from tempfile.mkdtemp() (absolute) to
    `.frontier` (relative) so program sources would survive a reboot, and
    every evaluation in the next live run failed identically at s0_import.
    """
    monkeypatch.chdir(tmp_path)
    runner = LocalRunner(store=ContentStore(tmp_path / "cas"), work_root=pathlib.Path("relative-work"))
    assert runner.work_root.is_absolute()

    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return n * 2\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=float(candidate.solve(21)))\n",
    )
    result = await runner.evaluate(
        candidate_path=candidate,
        evaluator_path=evaluator,
        stage=StageSpec(name="s0", timeout_s=10.0),
        shard_id="default",
        seed=0,
    )
    assert result.status is EvalStatus.OK, f"exit={result.exit_code} stderr={result.stderr_head!r}"
    assert result.metric("score").mean == 42.0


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


# ---------------------------------------------------------------------
# Cancellation must not leave an orphan burning a core.
# ---------------------------------------------------------------------


async def test_cancelling_an_evaluation_kills_the_sandboxed_process(tmp_path):
    """The controller cancels evaluations routinely -- Ctrl-C, budget kill,
    lease expiry -- and the sandboxed process is in its own session, so it
    never sees the terminal's SIGINT. Without an explicit kill it survives as
    an orphan, spinning until its CPU rlimit fires, while the scratch
    directory is deleted out from under it.

    Asserted behaviourally rather than by pid: a killed process stops writing
    its heartbeat. A zombie that has been reaped or not is irrelevant -- what
    matters is that it stopped executing.
    """
    work_root = tmp_path / "work"
    runner = LocalRunner(work_root=work_root, keep_scratch=True)
    candidate = _write(
        tmp_path / "candidate.py",
        "import os, time\n"
        "def solve(n):\n"
        "    beat = os.path.join(os.getcwd(), 'heartbeat')\n"
        "    while True:\n"
        "        with open(beat, 'w') as f:\n"
        "            f.write(repr(time.time()))\n"
        "        time.sleep(0.02)\n",
    )
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    candidate.solve(0)\n"
        "    return EvalOutcome.success(score=1.0)\n",
    )
    # Long enough that only the cancellation can end this run.
    stage = StageSpec(name="s0", timeout_s=60.0)

    task = asyncio.create_task(
        runner.evaluate(candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0)
    )

    beats: list[pathlib.Path] = []
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        beats = list(work_root.glob("*/heartbeat"))
        if beats:
            break
        await asyncio.sleep(0.05)
    assert beats, "candidate never started; the test proves nothing"
    heartbeat = beats[0]

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.sleep(0.5)
    settled = heartbeat.read_text()
    await asyncio.sleep(0.5)
    assert heartbeat.read_text() == settled, "sandboxed process survived cancellation and is still running"


# ---------------------------------------------------------------------
# A metric the runner cannot represent is the candidate's failure, not ours.
# ---------------------------------------------------------------------


@pytest.mark.parametrize("value", ["float('inf')", "float('-inf')", "float('nan')"])
async def test_non_finite_metric_fails_the_candidate_rather_than_the_runner(tmp_path, runner, value):
    """NaN and inf round-trip through JSON, so an evaluator can report one
    without noticing -- a candidate returning infinite radii is enough. Metric
    rejects non-finite means, and unguarded that ValueError propagates out of
    the runner and takes down the controller task instead of scoring the
    candidate."""
    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return 1\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        f"    return EvalOutcome.success(score={value})\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.WRONG_ANSWER
    assert "metric" in (result.failure_signature or "")
    assert not result.has_metric("score")
