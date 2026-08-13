"""The evaluation cache key.

Memoized evaluation is the cheapest mechanism in the system and the one whose
failure mode is worst: a key missing a component silently serves a result
computed under different conditions, and a wrong score in the archive is
indistinguishable from progress. Everything here is shaped around making that
class of mistake hard to commit.

The key covers, per the plan's "Cache correctness" plus three components the
plan's own written key omits:

    normalized program      the thing we are deduping on
    task_name               [added] tasks default to evaluator_version "1",
                            so without this two tasks whose candidates
                            normalize identically share a memo row
    normalizer_version      what "normalized" meant when the row was written
    evaluator_version       editing the evaluator starts a new epoch
    stage                   a stage-1 score is not a stage-3 score
    stage_spec_hash         [added] a cached TIMEOUT is a function of
                            timeout_s; an OOM of memory_limit_bytes. Change
                            the stage and every cached *failure* is wrong
    shard_id, seed          unless the stage declares independence
    runtime_image           interpreter + platform + locked dependencies
    machine_class           an H100 timing is not an M4 timing
    harness_version         [added] how a missing response file maps to a
                            FailureKind is our own versioned logic

`CacheKeyInputs` is a dataclass and `cache_key()` iterates its fields, so a
component added later is in the key automatically. Forgetting to include one
requires deleting it from the dataclass, which the test suite catches.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import pathlib
import platform
import sys

from frontier.spec import StageSpec, TaskSpec

HARNESS_VERSION = "4"
"""Bump whenever LocalRunner's result synthesis changes -- the mapping from
(response, timed_out, oom, returncode) to a FailureKind is versioned logic,
and cached rows written under the old mapping are stale, not merely old.

Bumped to 2 when the sandbox began exporting FRONTIER_TIME_BUDGET_S. That
changes what the *same program* does: a candidate that reads it scales its
work to the stage and now passes screening where it previously ran for 25s
against a 5s limit and was killed. Every timeout cached under version 1 was
recorded in an environment where the variable did not exist, so reusing them
would re-apply the old verdict to a program the fix was meant to rescue.

Bumped to 3 when the driver began reporting the budget *remaining* after
module loads rather than the stage's nominal limit. Same argument one level
down: under version 2 a candidate was told 5s but only had 4.24s once its
scipy import was paid for, so it budgeted 90% of the wrong number and
overran. 33 of 108 candidates in one run read the variable, scaled correctly
against it, and were killed anyway. Their cached timeouts describe arithmetic
that no longer happens.

Bumped to 4 when candidate import/execution moved into a separate Seatbelt
worker behind framed IPC. Candidate code can no longer inspect evaluator or
holdout modules, and stage-zero screening is import/symbol validation only;
version-3 results were produced across a different trust boundary."""

_WILDCARD = "*"


@dataclasses.dataclass(frozen=True, slots=True)
class CacheKeyInputs:
    """Every dimension a cached evaluation result depends on.

    Field order is part of the serialization, so reordering fields
    invalidates existing keys. That is intentional: it is a schema change.
    """

    cache_namespace: str
    task_name: str
    normalizer_version: str
    norm_hash: str
    evaluator_version: str
    stage: str
    stage_spec_hash: str
    shard_id: str
    seed: str
    runtime_image: str
    machine_class: str
    harness_version: str


def stage_spec_hash(stage: StageSpec) -> str:
    """Digest of every `StageSpec` field that can change a result.

    Excludes `name` and `shard_ids`, which are separate key components.
    """
    payload = "|".join(
        str(v)
        for v in (
            stage.mode.value,
            stage.timeout_s,
            stage.repeats,
            stage.memory_limit_bytes,
            stage.effective_cpu_seconds,
            stage.max_coefficient_of_variation,
            stage.depends_on_shard,
            stage.depends_on_seed,
        )
    )
    return "ss1:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@functools.cache
def runtime_image() -> str:
    """Fingerprint of the environment a result was produced in.

    `uv.lock` is the honest dependency fingerprint: a numpy bump changes it,
    and every numeric and timing result computed under the old resolution is
    correctly invalidated. When the lock is absent (installed as a wheel
    rather than editable) we record that fact rather than substituting an
    empty string, so the two states cannot hash alike.
    """
    lock = pathlib.Path(__file__).resolve().parents[2] / "uv.lock"
    try:
        lock_bytes = lock.read_bytes()
        lock_state = "lock"
    except OSError:
        lock_bytes = b""
        lock_state = "no-lock"

    h = hashlib.sha256()
    h.update(sys.version.encode("utf-8"))
    h.update(platform.machine().encode("utf-8"))
    h.update(platform.system().encode("utf-8"))
    h.update(platform.release().encode("utf-8"))
    h.update(lock_state.encode("utf-8"))
    h.update(lock_bytes)
    return f"local:{h.hexdigest()[:16]}"


def cache_key(inputs: CacheKeyInputs) -> str:
    """Digest of every field of `inputs`, in declared order.

    Values are length-prefixed so no combination of field values can collide
    across a boundary -- `("a", "bc")` and `("ab", "c")` must not produce the
    same key. Field names are included, so renaming a field is also a change.
    """
    parts = []
    for f in dataclasses.fields(inputs):
        value = str(getattr(inputs, f.name))
        parts.append(f"{f.name}={len(value)}:{value}")
    payload = "\n".join(parts).encode("utf-8")
    return "ek1:" + hashlib.sha256(payload).hexdigest()


def inputs_for(
    *,
    task: TaskSpec,
    stage: StageSpec,
    norm_hash: str,
    shard_id: str,
    seed: int,
    machine_class: str,
    cache_namespace: str = "",
    normalizer_version: str,
) -> CacheKeyInputs:
    """Build key inputs for one (program, stage, shard, seed).

    This is the single place the stage-independence wildcard is applied, so
    the substitution cannot drift between callers.
    """
    return CacheKeyInputs(
        cache_namespace=cache_namespace,
        task_name=task.name,
        normalizer_version=normalizer_version,
        norm_hash=norm_hash,
        evaluator_version=task.evaluator_version,
        stage=stage.name,
        stage_spec_hash=stage_spec_hash(stage),
        shard_id=shard_id if stage.depends_on_shard else _WILDCARD,
        seed=str(seed) if stage.depends_on_seed else _WILDCARD,
        runtime_image=runtime_image(),
        machine_class=machine_class,
        harness_version=HARNESS_VERSION,
    )


def memo_readable(task: TaskSpec) -> bool:
    """Whether cached results may be *served* for this task.

    A nondeterministic evaluator is read-disabled, not seed-keyed. Keying on
    seed is not sufficient -- an evaluator that reads the clock produces
    different results at the same seed -- so refusing to read is the only
    safe policy. Writes continue regardless, as an audit trail and as
    variance samples.
    """
    return task.deterministic
