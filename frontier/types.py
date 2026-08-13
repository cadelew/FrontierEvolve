"""Core result types and the failure taxonomy.

Every evaluation outcome in the system is expressed as an `EvalResult`. The
failure taxonomy exists so that different failure modes get different
scheduler treatment (a TIMEOUT is not necessarily a score of zero; an
INFRA_ERROR must never be scored or penalize a candidate at all).
"""

from __future__ import annotations

import dataclasses
import enum
import math


class MetricDirection(enum.Enum):
    """Whether higher or lower is better for a given metric."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class FailureKind(enum.Enum):
    """Closed set of ways a candidate evaluation can fail.

    Each kind implies a different scheduler/credit-assignment response —
    see the plan's "Scoring & evaluation" edge cases. Keep this set closed;
    adding a catch-all "OTHER" defeats the purpose of a taxonomy.
    """

    NO_PARSE = "no_parse"
    NO_COMPILE = "no_compile"
    TIMEOUT = "timeout"
    CRASH = "crash"
    WRONG_ANSWER = "wrong_answer"
    CONSTRAINT_VIOLATION = "constraint_violation"
    OOM = "oom"
    NONDETERMINISTIC = "nondeterministic"
    INFRA_ERROR = "infra_error"


# Failures caused by our own harness (sandbox setup, IPC, disk full, ...) —
# never the candidate's fault. These must retry and must never be scored or
# recorded as a strike against the candidate. See plan: "Infra failure vs
# candidate failure must be distinguishable — infra errors retry and do
# not score, or flaky workers silently penalize good candidates."
INFRA_FAILURE_KINDS = frozenset({FailureKind.INFRA_ERROR})


class EvalStatus(enum.Enum):
    OK = "ok"
    FAILED = "failed"


@dataclasses.dataclass(frozen=True, slots=True)
class Metric:
    """A single measured value.

    Nondeterministic evaluators are stored as (mean, variance, n) rather than
    a scalar, per the plan: "a lucky run enters the archive and is never
    dethroned" otherwise. Deterministic evaluators simply have n=1,
    variance=0.
    """

    name: str
    mean: float
    variance: float = 0.0
    n: int = 1

    def __post_init__(self) -> None:
        if math.isnan(self.mean) or math.isinf(self.mean):
            raise ValueError(f"metric {self.name!r} has non-finite mean: {self.mean!r}")
        if math.isnan(self.variance) or self.variance < 0:
            raise ValueError(f"metric {self.name!r} has invalid variance: {self.variance!r}")
        if self.n < 1:
            raise ValueError(f"metric {self.name!r} has n < 1: {self.n!r}")

    @property
    def stddev(self) -> float:
        return math.sqrt(self.variance)


# Inline preview size for captured stdout/stderr. Full output goes to the
# content store (when one is supplied); this bound keeps EvalResult cheap to
# pass around and keeps prompt-injection surface area small when a head is
# later embedded in an LLM prompt as untrusted data.
STDOUT_HEAD_BYTES = 4096


@dataclasses.dataclass(frozen=True, slots=True)
class EvalResult:
    """The outcome of running one candidate through one evaluation stage."""

    status: EvalStatus
    stage: str
    duration_s: float
    metrics: tuple[Metric, ...] = ()
    failure_kind: FailureKind | None = None
    failure_signature: str | None = None
    exit_code: int | None = None
    timed_out: bool = False
    stdout_head: str = ""
    stderr_head: str = ""
    stdout_hash: str | None = None
    stderr_hash: str | None = None
    machine_class: str = "unknown"
    evaluator_version: str = "unknown"

    def __post_init__(self) -> None:
        if self.status is EvalStatus.OK and self.failure_kind is not None:
            raise ValueError("OK result must not carry a failure_kind")
        if self.status is EvalStatus.FAILED and self.failure_kind is None:
            raise ValueError("FAILED result must carry a failure_kind")
        if self.duration_s < 0:
            raise ValueError(f"duration_s must be >= 0, got {self.duration_s!r}")

    @property
    def is_infra_failure(self) -> bool:
        """True iff this failure is ours, not the candidate's.

        Callers (scheduler, archive) must check this before treating a
        FAILED result as evidence about the candidate — an infra failure
        should be retried, never scored, and never recorded against the
        candidate's stats.
        """
        return self.failure_kind in INFRA_FAILURE_KINDS

    def metric(self, name: str) -> Metric:
        for m in self.metrics:
            if m.name == name:
                return m
        raise KeyError(f"no metric named {name!r} in result for stage {self.stage!r}")

    def has_metric(self, name: str) -> bool:
        return any(m.name == name for m in self.metrics)
