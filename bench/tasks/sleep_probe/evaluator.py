"""Test infrastructure, not a benchmark.

Sleeps for a shard-parameterized duration and reports how long that took.
Exists so the controller's pool behaviour can be tested deterministically:
head-of-line blocking, measurement-mode serialization, and idle-fraction
accounting all need evaluations whose durations are known in advance and
cheap to produce. Deriving those from a real optimization task would make
the tests depend on optimization behaviour, which is not what they measure.

It is also the only remaining exercise of EvalMode.MEASUREMENT, since
circle_packing correctly stopped using it -- a sum of radii is a quality
score, not a timing.

Candidate contract:

    def run() -> float

Returns a value used as the `score` metric.
"""

from __future__ import annotations

import time

from frontier.spec import EvalOutcome
from frontier.types import FailureKind

# Shard -> seconds to sleep. `long` is deliberately far larger than the
# others so a single slow evaluation can be scheduled against a stream of
# fast ones to prove the controller does not head-of-line block.
SHARD_SECONDS: dict[str, float] = {
    "instant": 0.0,
    "short": 0.05,
    "long": 2.0,
}


def evaluate(candidate, stage, shard_id, seed):
    try:
        seconds = SHARD_SECONDS[shard_id]
    except KeyError:
        return EvalOutcome.failure(
            FailureKind.WRONG_ANSWER, f"unknown shard {shard_id!r}; known: {sorted(SHARD_SECONDS)}"
        )

    started = time.monotonic()
    time.sleep(seconds)
    elapsed = time.monotonic() - started

    value = candidate.run()  # may raise; the driver classifies that as CRASH
    if not isinstance(value, (int, float)):
        return EvalOutcome.failure(FailureKind.WRONG_ANSWER, f"run() must return a number, got {value!r}")

    # `slept_s` is a genuine wall-clock metric, which is what makes this task
    # a meaningful MEASUREMENT-mode subject: its variance is real machine
    # noise rather than zero by construction.
    return EvalOutcome.success(score=float(value), slept_s=elapsed)
