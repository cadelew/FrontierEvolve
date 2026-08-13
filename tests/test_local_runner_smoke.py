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


@pytest.mark.parametrize("limit", [5.0, 30.0])
async def test_the_candidate_can_read_its_own_time_budget(tmp_path, runner, limit):
    """Without this a candidate must infer its budget from the instance size,
    and that guess breaks on held-out shards whose sizes are opaque by design.

    Measured cost of the guess: of 41 candidates killed at s0_import (5s
    limit) across two live runs, 41 budgeted against a wall clock -- all of
    them. The screening stages call the candidate for real, so a program told
    to "keep improving until the time is nearly gone" runs 25s at stage 0 and
    dies before it is ever scored. A hand-written program scoring 2.635983 at
    the 30s stage failed the 5s one for exactly this reason, which means the
    cascade was selecting for programs that ignore the contract."""
    candidate = _write(
        tmp_path / "candidate.py",
        "import os\ndef solve(n):\n    return float(os.environ['FRONTIER_TIME_BUDGET_S'])\n",
    )
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=candidate.solve(1))\n",
    )
    result = await runner.evaluate(
        candidate_path=candidate,
        evaluator_path=evaluator,
        stage=StageSpec(name="s", timeout_s=limit),
        shard_id="default",
        seed=0,
    )
    assert result.status is EvalStatus.OK, f"stderr={result.stderr_head!r}"
    seen = result.metric("score").mean
    # What the candidate sees is the budget *remaining* after startup, so it
    # tracks the stage limit without equalling it. Never above -- reporting
    # more time than exists is the failure this whole mechanism exists to stop.
    assert 0 < seen <= limit
    assert seen > limit - 2.0, f"startup should cost well under 2s, saw {limit - seen:.2f}s"


async def test_the_time_budget_excludes_startup_the_candidate_cannot_see(tmp_path, runner):
    """The stage clock starts at process spawn; a candidate's own
    time.monotonic() starts when its code runs. Interpreter startup and the
    candidate's imports fall in that gap, charged to the limit and invisible.

    numpy + scipy measure 0.65s, total startup 0.77s. Against a 30s stage that
    is 2.6% and harmless; against the 5s screening stages it is 15%, so a
    candidate spending the 90% the contract recommends overruns and scores
    nothing. Measured before the fix: 33 of 108 candidates read the variable,
    budgeted correctly against it, and were still killed at s0_import."""
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=candidate.solve(1))\n",
    )
    reads_budget = "import os\ndef solve(n):\n    return float(os.environ['FRONTIER_TIME_BUDGET_S'])\n"
    cheap = _write(tmp_path / "cheap.py", reads_budget)
    costly = _write(tmp_path / "costly.py", "import numpy, scipy.optimize\n" + reads_budget)

    async def budget_seen(path):
        result = await runner.evaluate(
            candidate_path=path,
            evaluator_path=evaluator,
            stage=StageSpec(name="s", timeout_s=5.0),
            shard_id="default",
            seed=0,
        )
        assert result.status is EvalStatus.OK, f"stderr={result.stderr_head!r}"
        return result.metric("score").mean

    cheap_left, costly_left = await budget_seen(cheap), await budget_seen(costly)

    assert cheap_left <= 5.0, "the budget must never exceed the stage limit"
    assert costly_left < cheap_left, "importing scipy must visibly cost the candidate budget"
    # Enough headroom that spending 90% of what is reported still fits.
    assert costly_left + 0.9 * costly_left < 5.0 + costly_left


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


async def test_a_work_root_under_home_still_evaluates(tmp_path):
    """LocalRunner denies `$HOME` reads so candidates cannot inspect private
    files, then stages the worker into the scratch dir. The default CLI work
    root is `.frontier/...` under the project, which is itself under `$HOME`.
    Without re-allowing scratch after the home deny, every evaluation fails
    at candidate-worker handshake with `Operation not permitted`.
    """
    home_scratch = pathlib.Path.home() / ".frontier-test-work" / tmp_path.name
    runner = LocalRunner(store=ContentStore(tmp_path / "cas"), work_root=home_scratch)
    assert pathlib.Path.home() in runner.work_root.parents or runner.work_root == pathlib.Path.home()

    candidate = _write(tmp_path / "candidate.py", "def solve(n):\n    return n * 2\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    return EvalOutcome.success(score=float(candidate.solve(21)))\n",
    )
    try:
        result = await runner.evaluate(
            candidate_path=candidate,
            evaluator_path=evaluator,
            stage=StageSpec(name="s0", timeout_s=10.0),
            shard_id="default",
            seed=0,
        )
    finally:
        import shutil

        shutil.rmtree(home_scratch, ignore_errors=True)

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
