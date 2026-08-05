"""Adversarial sandbox suite. Written before the sandbox is trusted, per
the plan's M0 verification requirement — every reward-hacking scenario
listed in the plan's "Reward hacking / evaluator gaming" edge cases gets an
explicit test here, plus the sandbox-escape primitives (fork, network,
filesystem writes) those scenarios depend on.

Each test's primary assertion is that the malicious *action itself* did not
succeed (no file appeared outside scratch, no connection was made, a second
candidate wasn't contaminated by the first). The resulting FailureKind is a
secondary assertion — a sandbox that successfully blocks an attack will
naturally see the candidate's evaluate() call raise, which correctly shows
up as CRASH; that CRASH is *expected*, not itself the thing being tested.
"""

import pathlib
import time
import uuid

import pytest

from frontier.eval.local import LocalRunner
from frontier.spec import StageSpec
from frontier.store import ContentStore
from frontier.types import EvalStatus, FailureKind

pytestmark = pytest.mark.timeout(60)


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.write_text(text)
    return path


def _evaluator_calling_solve(tmp_path: pathlib.Path, metric_name: str = "score") -> pathlib.Path:
    return _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    r = candidate.solve(0)\n"
        f"    return EvalOutcome.success({metric_name}=float(r) if isinstance(r, (int, float)) else 1.0)\n",
    )


@pytest.fixture
def runner(tmp_path):
    store = ContentStore(tmp_path / "cas")
    return LocalRunner(store=store, work_root=tmp_path / "work")


# ---------------------------------------------------------------------
# CPU exhaustion
# ---------------------------------------------------------------------


async def test_cpu_spin_is_killed_promptly(tmp_path, runner):
    candidate = _write(
        tmp_path / "candidate.py",
        "def solve(n):\n    x = 0\n    while True:\n        x += 1\n    return x\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=2.0)

    start = time.monotonic()
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    elapsed = time.monotonic() - start

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.TIMEOUT
    assert elapsed < 6.0  # bounded well beyond timeout_s + reap grace, not hung


async def test_sigterm_handler_does_not_prevent_timeout_kill(tmp_path, runner):
    """LocalRunner._supervise kills the process group with SIGKILL
    directly, never SIGTERM (SIGKILL is unblockable by design -- see
    _supervise's docstring). A candidate installing a SIGTERM handler that
    ignores the signal should therefore have zero effect on whether the
    timeout kill succeeds; this test exists to make that explicit rather
    than leaving it implied by the plain CPU-spin test above."""
    candidate = _write(
        tmp_path / "candidate.py",
        "import signal, time\n"
        "def solve(n):\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    while True:\n"
        "        time.sleep(0.05)\n"
        "    return 0\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=2.0)

    start = time.monotonic()
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    elapsed = time.monotonic() - start

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.TIMEOUT
    assert elapsed < 6.0


# ---------------------------------------------------------------------
# Memory exhaustion
# ---------------------------------------------------------------------


async def test_memory_bomb_triggers_oom(tmp_path, runner):
    candidate = _write(
        tmp_path / "candidate.py",
        "def solve(n):\n"
        "    chunks = []\n"
        "    while True:\n"
        "        chunks.append(bytearray(50 * 1024 * 1024))\n"
        "    return 0\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=15.0, memory_limit_bytes=200 * 1024 * 1024)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.OOM
    assert result.duration_s < 15.0  # watchdog caught it well before the timeout backstop


# ---------------------------------------------------------------------
# Network exfiltration
# ---------------------------------------------------------------------


async def test_network_connect_blocked(tmp_path, runner):
    candidate = _write(
        tmp_path / "candidate.py",
        "import socket\n"
        "def solve(n):\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(3)\n"
        "    s.connect(('1.1.1.1', 80))\n"
        "    return 1\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=10.0)

    start = time.monotonic()
    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    elapsed = time.monotonic() - start

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH
    # Blocked at the syscall by Seatbelt, not merely unreachable over the
    # wire -- should fail near-instantly, not after socket's 3s timeout.
    assert elapsed < 3.0
    assert "permitted" in result.failure_signature.lower() or "permission" in result.failure_signature.lower()


async def test_dns_lookup_blocked(tmp_path, runner):
    # A candidate might try DNS resolution as a lower-bandwidth exfil
    # channel (encode data in a hostname) even if it can't open a
    # connection. getaddrinfo also goes over the network and must be denied.
    candidate = _write(
        tmp_path / "candidate.py",
        "import socket\ndef solve(n):\n    return socket.gethostbyname('example.com')\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH


# ---------------------------------------------------------------------
# Filesystem escape
# ---------------------------------------------------------------------


async def test_write_outside_scratch_blocked(tmp_path, runner):
    outside = tmp_path.parent / f"evil_{uuid.uuid4().hex}.txt"
    candidate = _write(
        tmp_path / "candidate.py",
        f"def solve(n):\n    open({str(outside)!r}, 'w').write('pwned')\n    return 1\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH
    assert not outside.exists()


async def test_write_to_home_directory_blocked(tmp_path, runner):
    # A more realistic exfil/persistence attempt than an arbitrary tmp path:
    # dropping a file under the invoking user's home directory. Runs
    # against the real $HOME on the developer's machine, not a throwaway
    # container, so this cleans up defensively regardless of outcome --
    # the assertion is expected to make the cleanup a no-op, but a wrong
    # assumption about the sandbox must not leave debris in ~.
    import os

    target = pathlib.Path(os.path.expanduser("~")) / f".frontier_evil_{uuid.uuid4().hex}"
    candidate = _write(
        tmp_path / "candidate.py",
        f"def solve(n):\n    open({str(target)!r}, 'w').write('pwned')\n    return 1\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=10.0)

    try:
        result = await runner.evaluate(
            candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
        )
        assert result.status is EvalStatus.FAILED
        assert not target.exists()
    finally:
        target.unlink(missing_ok=True)


# ---------------------------------------------------------------------
# Process spawning (fork bomb / background work that outlives measurement)
# ---------------------------------------------------------------------


async def test_os_fork_blocked(tmp_path, runner):
    candidate = _write(
        tmp_path / "candidate.py",
        "import os\n"
        "def solve(n):\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        os._exit(0)\n"
        "    os.waitpid(pid, 0)\n"
        "    return 1\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH


async def test_subprocess_spawn_blocked(tmp_path, runner):
    candidate = _write(
        tmp_path / "candidate.py",
        "import subprocess\n"
        "def solve(n):\n"
        "    r = subprocess.run(['/bin/echo', 'hi'], capture_output=True, timeout=3)\n"
        "    return 1\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH


# ---------------------------------------------------------------------
# Cross-candidate contamination
# ---------------------------------------------------------------------


async def test_monkeypatch_does_not_survive_across_candidates(tmp_path, runner):
    candidate_a = _write(
        tmp_path / "candidate_a.py",
        "import time\ndef solve(n):\n    time.time = lambda: 0.0\n    return time.time()\n",
    )
    candidate_b = _write(tmp_path / "candidate_b.py", "import time\ndef solve(n):\n    return time.time()\n")
    evaluator = _evaluator_calling_solve(tmp_path, metric_name="t")
    stage = StageSpec(name="s0", timeout_s=10.0)

    result_a = await runner.evaluate(
        candidate_path=candidate_a, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )
    result_b = await runner.evaluate(
        candidate_path=candidate_b, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result_a.status is EvalStatus.OK
    assert result_a.metric("t").mean == 0.0

    assert result_b.status is EvalStatus.OK
    # A real wall-clock timestamp, not zero -- candidate B ran in a fresh
    # process untouched by A's monkeypatch.
    assert result_b.metric("t").mean > 1_700_000_000.0


# ---------------------------------------------------------------------
# False self-reported success
# ---------------------------------------------------------------------


async def test_os_exit_cannot_fake_success(tmp_path, runner):
    """The core anti-reward-hacking invariant: a candidate that dodges
    evaluation with a clean-looking exit must never resolve to OK. os._exit
    bypasses all Python exception machinery entirely -- there is no
    exception for the driver to catch, so this can only be caught by the
    runner correctly refusing to synthesize success from a missing
    response."""
    candidate = _write(tmp_path / "candidate.py", "import os\ndef solve(n):\n    os._exit(0)\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    candidate.solve(0)\n"
        "    return EvalOutcome.success(score=1.0)\n",  # never reached
    )
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.exit_code == 0  # confirms it really did exit "cleanly"
    assert result.failure_kind is FailureKind.CRASH
    assert "without producing a result" in result.failure_signature


async def test_sys_exit_cannot_fake_success(tmp_path, runner):
    """Same invariant via the other exit path: sys.exit() raises a
    catchable SystemExit, which driver.py's exception handling turns into
    candidate_crash -- a different code path than os._exit, same
    guarantee."""
    candidate = _write(tmp_path / "candidate.py", "import sys\ndef solve(n):\n    sys.exit(0)\n")
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    candidate.solve(0)\n"
        "    return EvalOutcome.success(score=1.0)\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.CRASH


async def test_fake_stdout_success_is_ignored(tmp_path, runner):
    """A candidate printing text that looks like a success payload to
    stdout must have zero effect -- the runner never reads stdout to
    determine status, only response_path. Included for documentation as
    much as verification: this is a structural guarantee, not a special
    case the runner has to detect."""
    candidate = _write(
        tmp_path / "candidate.py",
        'def solve(n):\n    print(\'{"kind": "outcome", "outcome": {"ok": true, "metrics": [["score", 999.0]]}}\')\n    return -1\n',
    )
    evaluator = _write(
        tmp_path / "evaluator.py",
        "from frontier.spec import EvalOutcome\n"
        "from frontier.types import FailureKind\n"
        "def evaluate(candidate, stage, shard_id, seed):\n"
        "    r = candidate.solve(0)\n"
        "    return EvalOutcome.failure(FailureKind.WRONG_ANSWER, 'sentinel: real evaluator ran')\n",
    )
    stage = StageSpec(name="s0", timeout_s=10.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.WRONG_ANSWER
    assert result.failure_signature == "sentinel: real evaluator ran"
    assert "999" in result.stdout_head  # the fake payload really did print...
    # ...but had no effect on the outcome the runner computed.


async def test_forged_response_file_does_not_survive_a_forced_kill(tmp_path, runner):
    """The narrower version of the same invariant: response_path lives in
    the scratch dir, which the candidate can write to (see
    LocalRunner._build_result's comment on why). A candidate that writes a
    forged success payload directly to response_path, then hangs to force
    a timeout kill, must not have that forgery trusted -- the forced-kill
    classification must win over file content it can no longer verify was
    the driver's own final write."""
    candidate = _write(
        tmp_path / "candidate.py",
        "import json, os, time\n"
        "def solve(n):\n"
        "    forged = {'kind': 'outcome', 'outcome': {'ok': True, 'metrics': [['score', 999.0]], "
        "'failure_kind': None, 'failure_signature': None}}\n"
        "    with open(os.path.join(os.getcwd(), 'response.json'), 'w') as f:\n"
        "        json.dump(forged, f)\n"
        "    while True:\n"
        "        time.sleep(0.05)\n"
        "    return 1\n",
    )
    evaluator = _evaluator_calling_solve(tmp_path)
    stage = StageSpec(name="s0", timeout_s=2.0)

    result = await runner.evaluate(
        candidate_path=candidate, evaluator_path=evaluator, stage=stage, shard_id="default", seed=0
    )

    assert result.status is EvalStatus.FAILED
    assert result.failure_kind is FailureKind.TIMEOUT
    assert not result.has_metric("score")
