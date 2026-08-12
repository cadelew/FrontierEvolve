"""Task specification and the evaluator contract.

A *task* pairs a metric declaration with an evaluator: user-provided Python
code that scores a candidate program. This module defines the data shapes
(`TaskSpec`, `StageSpec`, `MetricSpec`) and the contract an evaluator module
must satisfy (`EvalOutcome`, the `evaluate()` function signature below).

Trusted evaluator code runs in a driver process and receives a proxy for the
candidate module. Candidate import and calls execute in a separate Seatbelt
worker over framed JSON IPC. The worker can read its source, the interpreter,
standard library, installed packages, and scratch space; it cannot read the
workspace, evaluator, held-out data, or driver response channel.
"""

from __future__ import annotations

import dataclasses
import enum
import pathlib

from frontier.types import INFRA_FAILURE_KINDS, FailureKind, MetricDirection


class EvalMode(enum.Enum):
    """Which of the two evaluation disciplines a stage uses.

    THROUGHPUT: run at full worker concurrency. Correct for metrics where
    contention with sibling evaluations doesn't corrupt the number
    (correctness checks, counts, quality scores).

    MEASUREMENT: run at concurrency 1, elevated QoS, best-of-`repeats` with
    variance reported. Required for any wall-clock metric — on a
    heterogeneous-core machine (P-cores/E-cores) a throughput-mode timing is
    not a number to be trusted.
    """

    THROUGHPUT = "throughput"
    MEASUREMENT = "measurement"


@dataclasses.dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    direction: MetricDirection


@dataclasses.dataclass(frozen=True, slots=True)
class DescriptorSpec:
    """One axis of a MAP-Elites grid.

    A descriptor is a metric name, not a new evaluator concept -- it rides the
    same channel as any other metric (`EvalOutcome.success(**metrics)`), so
    declaring one requires no schema change and no new plumbing between the
    evaluator and the database. What makes a metric a *descriptor* rather than
    an objective is purely that something bins it into `edges` and uses the
    bin as a grid coordinate instead of a score to maximize.

    `edges` are ascending bin boundaries, producing `len(edges) + 1` bins (the
    two open-ended outer bins included). Four edges means five bins; keep this
    small on purpose -- at the run sizes affordable here (tens to low hundreds
    of candidates), a fine grid is mostly empty cells, and an archive that is
    90% holes conveys nothing a plain list wouldn't.
    """

    name: str
    edges: tuple[float, ...]
    stage: str | None = None
    """Which stage's value to read. None means the task's scoring stage --
    the same stage the objective is read from, so a descriptor and the score
    it accompanies always describe the same run of the program."""

    def __post_init__(self) -> None:
        if len(self.edges) < 1:
            raise ValueError(f"descriptor {self.name!r}: needs at least one bin edge")
        if list(self.edges) != sorted(self.edges):
            raise ValueError(f"descriptor {self.name!r}: edges must be ascending, got {self.edges!r}")

    @property
    def bins(self) -> int:
        return len(self.edges) + 1

    def bin_of(self, value: float) -> int:
        """Which of `self.bins` bins `value` falls into, by linear scan.

        `edges` has at most a handful of entries by design, so bisect would be
        premature -- this is never the hot path.
        """
        for i, edge in enumerate(self.edges):
            if value < edge:
                return i
        return len(self.edges)


@dataclasses.dataclass(frozen=True, slots=True)
class StageSpec:
    """One step of a task's evaluation cascade.

    Stages run in declaration order; the cascade (M1) kills a candidate at
    the first stage it fails rather than running every stage regardless.
    """

    name: str
    timeout_s: float
    mode: EvalMode = EvalMode.THROUGHPUT
    repeats: int = 1
    shard_ids: tuple[str, ...] = ("default",)
    memory_limit_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB default
    cpu_seconds: float | None = None  # defaults to timeout_s if unset
    verification: bool = False
    """Whether this stage verifies rather than scores.

    A held-out stage exists to check that a candidate generalizes past the
    instance the search optimized against. If its score were fed back as the
    objective, the search would optimize against it directly and the stage
    would be verifying nothing -- the held-out data would be held out from
    the *prompt* and not from the *selection pressure*, which is the half
    that matters. So a verification stage is run, recorded, and never used to
    choose a parent or shown as feedback."""

    depends_on_shard: bool = True
    depends_on_seed: bool = True
    """Whether this stage's *result* can differ by shard or seed. A stage 0
    that only parses and imports the candidate depends on neither, so both are
    declared False and the memo key substitutes a wildcard — one stage-0
    evaluation then serves every shard and every seed. That is the cheapest
    and highest-frequency cache hit in the system. Defaults are True because
    assuming independence when it doesn't hold serves a wrong cached result,
    which is the worst failure mode available here."""

    max_coefficient_of_variation: float = 0.20
    """Measurement mode only. If the stddev/mean across repeats exceeds
    this fraction for any metric, the result is rejected as untrustworthy
    (FailureKind.INFRA_ERROR — this is the harness's measurement
    infrastructure failing to produce a trustworthy number, not the
    candidate's fault) rather than reported as a noisy number. See the
    plan's "reject the sample if variance exceeds a threshold" guidance."""

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError(f"stage {self.name!r}: timeout_s must be > 0")
        if self.mode is EvalMode.MEASUREMENT and self.repeats < 3:
            raise ValueError(
                f"stage {self.name!r}: measurement mode needs repeats >= 3 to compute a meaningful variance"
            )
        if self.mode is EvalMode.THROUGHPUT and self.repeats != 1:
            raise ValueError(
                f"stage {self.name!r}: throughput mode does not support "
                "repeats > 1 (that's what measurement mode is for)"
            )
        if self.max_coefficient_of_variation <= 0:
            raise ValueError(f"stage {self.name!r}: max_coefficient_of_variation must be > 0")

    @property
    def effective_cpu_seconds(self) -> float:
        return self.cpu_seconds if self.cpu_seconds is not None else self.timeout_s


@dataclasses.dataclass(frozen=True, slots=True)
class TaskSpec:
    """A complete task definition: what to measure and how."""

    name: str
    description: str
    evaluator_path: pathlib.Path
    metrics: tuple[MetricSpec, ...]
    stages: tuple[StageSpec, ...]
    deterministic: bool = True
    evaluator_version: str = "1"
    required_symbols: tuple[str, ...] = ()
    """Top-level names a candidate must define. Checked by the gate before
    any subprocess is spawned -- a candidate missing `pack` entirely is a
    parse-level mistake, and paying a sandbox spawn to discover that is the
    kind of waste the cascade exists to avoid."""
    normalization: str = "ast"
    """How candidate programs are canonicalized before hashing for dedup.
    "ast" ignores comments, docstrings, and formatting; "exact" hashes the
    bytes. The escape hatch exists because AST normalization discards
    docstrings, which a candidate could in principle read via __doc__ — rare,
    but a task that does so must be able to opt out rather than silently
    share a memo row with a semantically different program."""
    descriptors: tuple[DescriptorSpec, ...] = ()
    """The axes of a MAP-Elites grid over this task's candidates. Empty means
    no grid -- a task opts in by declaring these, and nothing about M1's
    best-so-far behaviour changes for a task that doesn't."""
    promotion_repeats: int = 1
    """Fresh scoring-stage evaluations required before a would-be global best
    can become a selectable parent. One preserves the inexpensive default."""
    max_promotion_score_spread: float | None = None
    """Maximum absolute range across promotion repeats. None disables the
    stability gate; a task that sets it must request at least two repeats."""

    def __post_init__(self) -> None:
        if self.normalization not in ("ast", "exact"):
            raise ValueError(f"task {self.name!r}: normalization must be 'ast' or 'exact', got {self.normalization!r}")
        if not self.metrics:
            raise ValueError(f"task {self.name!r}: must declare at least one metric")
        if not self.stages:
            raise ValueError(f"task {self.name!r}: must declare at least one stage")
        names = [m.name for m in self.metrics]
        if len(names) != len(set(names)):
            raise ValueError(f"task {self.name!r}: duplicate metric names in {names}")
        stage_names = [s.name for s in self.stages]
        if len(stage_names) != len(set(stage_names)):
            raise ValueError(f"task {self.name!r}: duplicate stage names in {stage_names}")
        if not self.evaluator_path.exists():
            raise ValueError(f"task {self.name!r}: evaluator_path does not exist: {self.evaluator_path}")
        descriptor_names = [d.name for d in self.descriptors]
        if len(descriptor_names) != len(set(descriptor_names)):
            raise ValueError(f"task {self.name!r}: duplicate descriptor names in {descriptor_names}")
        for d in self.descriptors:
            if d.stage is not None:
                self.stage(d.stage)  # raises KeyError with a useful message if unknown
        if self.promotion_repeats < 1:
            raise ValueError(f"task {self.name!r}: promotion_repeats must be >= 1")
        if self.max_promotion_score_spread is not None:
            if self.max_promotion_score_spread < 0:
                raise ValueError(f"task {self.name!r}: max_promotion_score_spread must be >= 0")
            if self.promotion_repeats < 2:
                raise ValueError(f"task {self.name!r}: a promotion spread requires promotion_repeats >= 2")

    def metric_direction(self, name: str) -> MetricDirection:
        for m in self.metrics:
            if m.name == name:
                return m.direction
        raise KeyError(f"task {self.name!r} declares no metric named {name!r}")

    def stage(self, name: str) -> StageSpec:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"task {self.name!r} declares no stage named {name!r}")

    @property
    def stage_names_in_order(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.stages)

    @property
    def scoring_stage(self) -> str:
        """The deepest stage whose score the search may optimize against.

        Deliberately not "the last stage": the last stage is usually the
        held-out one, and selecting on it would make it verify nothing.
        """
        scoring = [s.name for s in self.stages if not s.verification]
        if not scoring:
            raise ValueError(f"task {self.name!r}: every stage is verification-only, so nothing can be scored")
        return scoring[-1]


# --------------------------------------------------------------------------
# The evaluator contract.
#
# A task's evaluator module (the file at TaskSpec.evaluator_path) must
# define exactly one top-level function:
#
#     def evaluate(candidate, stage: str, shard_id: str, seed: int) -> EvalOutcome
#
# `candidate` is the already-imported candidate module — import failures are
# caught by the driver *before* evaluate() is ever called and turned into
# NO_PARSE/NO_COMPILE outcomes, so evaluator authors can assume `candidate`
# imported cleanly and just call into it.
#
# evaluate() may raise; the driver catches any exception and converts it to
# a CRASH outcome with the exception's repr as the failure signature.
# evaluate() must NOT catch its own timeouts or resource limits — the
# harness enforces those at the process level from outside the sandbox.
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class EvalOutcome:
    """What evaluate() returns. Constructed by evaluator code (which runs
    inside the sandbox); turned into JSON by the driver; turned back into a
    full EvalResult by the runner (which runs outside the sandbox and adds
    fields — duration, exit code, captured stdout/stderr — that only the
    outer process can observe)."""

    ok: bool
    metrics: tuple[tuple[str, float], ...] = ()
    failure_kind: FailureKind | None = None
    failure_signature: str | None = None

    def __post_init__(self) -> None:
        if self.ok and self.failure_kind is not None:
            raise ValueError("a successful EvalOutcome must not carry a failure_kind")
        if not self.ok and self.failure_kind is None:
            raise ValueError("a failed EvalOutcome must carry a failure_kind")
        if self.failure_kind in INFRA_FAILURE_KINDS:
            # Evaluators score candidates; they don't get to claim our own
            # harness broke. INFRA_ERROR is reserved for the runner, which
            # assigns it when the driver itself fails to run (crashed before
            # producing a result, wrote malformed JSON, etc).
            raise ValueError(
                "evaluators must not report INFRA_ERROR — that outcome is reserved for harness-detected failures"
            )

    @classmethod
    def success(cls, **metrics: float) -> EvalOutcome:
        if not metrics:
            raise ValueError("success() requires at least one metric=value")
        return cls(ok=True, metrics=tuple(metrics.items()))

    @classmethod
    def failure(cls, kind: FailureKind, signature: str = "") -> EvalOutcome:
        return cls(ok=False, failure_kind=kind, failure_signature=signature or None)

    def to_json_dict(self) -> dict:
        return {
            "ok": self.ok,
            "metrics": list(self.metrics),
            "failure_kind": self.failure_kind.value if self.failure_kind else None,
            "failure_signature": self.failure_signature,
        }

    @classmethod
    def from_json_dict(cls, d: dict) -> EvalOutcome:
        return cls(
            ok=d["ok"],
            metrics=tuple((name, value) for name, value in d.get("metrics", [])),
            failure_kind=FailureKind(d["failure_kind"]) if d.get("failure_kind") else None,
            failure_signature=d.get("failure_signature"),
        )
