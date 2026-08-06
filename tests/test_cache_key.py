"""Cache-key correctness.

The failure this file exists to catch is silent: a key that omits a component
serves a result computed under different conditions, with no error and no
symptom other than a wrong number in the archive. There is no runtime signal
to assert on, so the assertion has to be structural.
"""

import dataclasses
import pathlib

import pytest

from frontier.eval.key import (
    HARNESS_VERSION,
    CacheKeyInputs,
    cache_key,
    inputs_for,
    memo_readable,
    runtime_image,
    stage_spec_hash,
)
from frontier.spec import MetricSpec, StageSpec, TaskSpec
from frontier.types import MetricDirection

_EVALUATOR = pathlib.Path(__file__).parent.parent / "bench" / "tasks" / "circle_packing" / "evaluator.py"


def _task(**overrides) -> TaskSpec:
    kwargs = {
        "name": "circle_packing",
        "description": "d",
        "evaluator_path": _EVALUATOR,
        "metrics": (MetricSpec("total_radius", MetricDirection.MAXIMIZE),),
        "stages": (StageSpec(name="full", timeout_s=10.0),),
    }
    kwargs.update(overrides)
    return TaskSpec(**kwargs)


def _inputs(**overrides) -> CacheKeyInputs:
    kwargs = {
        "cache_namespace": "",
        "task_name": "circle_packing",
        "normalizer_version": "1",
        "norm_hash": "ast1:" + "a" * 64,
        "evaluator_version": "1",
        "stage": "full",
        "stage_spec_hash": "ss1:" + "b" * 32,
        "shard_id": "default",
        "seed": "0",
        "runtime_image": "local:cafebabe",
        "machine_class": "local-dev",
        "harness_version": HARNESS_VERSION,
    }
    kwargs.update(overrides)
    return CacheKeyInputs(**kwargs)


# -- the structural test ---------------------------------------------------


def test_every_cache_key_field_is_load_bearing():
    """Perturbing any single field must change the key.

    Because cache_key() iterates dataclasses.fields(), a field added later is
    covered here automatically. The way to break this test is to remove a
    field from CacheKeyInputs -- which is exactly the mistake worth catching.
    """
    base = _inputs()
    base_key = cache_key(base)
    for f in dataclasses.fields(CacheKeyInputs):
        perturbed = dataclasses.replace(base, **{f.name: str(getattr(base, f.name)) + "X"})
        assert cache_key(perturbed) != base_key, f"{f.name} is not part of the cache key"


def test_the_key_covers_the_components_the_plan_omitted():
    """F1/F2: task_name, stage_spec_hash, and harness_version are the three
    the design doc's written key was missing. Named explicitly so a future
    refactor that drops one fails with a readable message."""
    fields = {f.name for f in dataclasses.fields(CacheKeyInputs)}
    assert {"task_name", "stage_spec_hash", "harness_version"} <= fields


def test_field_values_cannot_collide_across_boundaries():
    """Length-prefixing: ("a","bc") and ("ab","c") must not hash alike."""
    a = cache_key(_inputs(task_name="a", stage="bc"))
    b = cache_key(_inputs(task_name="ab", stage="c"))
    assert a != b


def test_key_is_deterministic():
    assert cache_key(_inputs()) == cache_key(_inputs())


def test_key_is_prefixed_for_future_format_changes():
    assert cache_key(_inputs()).startswith("ek1:")


# -- stage_spec_hash -------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout_s", 30.0),
        ("memory_limit_bytes", 512 * 1024 * 1024),
        ("cpu_seconds", 3.0),
        ("max_coefficient_of_variation", 0.05),
        ("depends_on_shard", False),
        ("depends_on_seed", False),
    ],
)
def test_stage_spec_hash_covers_every_result_affecting_field(field, value):
    base = StageSpec(name="full", timeout_s=10.0)
    changed = dataclasses.replace(base, **{field: value})
    assert stage_spec_hash(changed) != stage_spec_hash(base), f"{field} is not in stage_spec_hash"


def test_stage_spec_hash_ignores_the_stage_name():
    """The name is a separate key component; hashing it twice is noise."""
    a = StageSpec(name="full", timeout_s=10.0)
    b = StageSpec(name="smoke", timeout_s=10.0)
    assert stage_spec_hash(a) == stage_spec_hash(b)


def test_stage_timeout_change_invalidates_the_key():
    """The concrete case F2 exists for: a candidate that TIMEOUTs at
    timeout_s=1 must not have that failure served back when the stage is
    re-declared at 30 seconds."""
    task = _task()
    common = {
        "task": task,
        "norm_hash": "ast1:x",
        "shard_id": "default",
        "seed": 0,
        "machine_class": "m",
        "normalizer_version": "1",
    }
    tight = cache_key(inputs_for(stage=StageSpec(name="full", timeout_s=1.0), **common))
    loose = cache_key(inputs_for(stage=StageSpec(name="full", timeout_s=30.0), **common))
    assert tight != loose


def test_evaluator_version_change_invalidates_the_key():
    common = {
        "stage": StageSpec(name="full", timeout_s=10.0),
        "norm_hash": "ast1:x",
        "shard_id": "default",
        "seed": 0,
        "machine_class": "m",
        "normalizer_version": "1",
    }
    v1 = cache_key(inputs_for(task=_task(evaluator_version="1"), **common))
    v2 = cache_key(inputs_for(task=_task(evaluator_version="2"), **common))
    assert v1 != v2


def test_different_tasks_do_not_share_a_memo_row():
    """F1. Both tasks default to evaluator_version='1', so without task_name
    in the key these differ in nothing at all."""
    common = {
        "stage": StageSpec(name="full", timeout_s=10.0),
        "norm_hash": "ast1:identical",
        "shard_id": "default",
        "seed": 0,
        "machine_class": "m",
        "normalizer_version": "1",
    }
    a = cache_key(inputs_for(task=_task(name="circle_packing"), **common))
    b = cache_key(inputs_for(task=_task(name="bin_packing"), **common))
    assert a != b


# -- stage independence ----------------------------------------------------


def test_independent_stage_shares_one_key_across_shards_and_seeds():
    stage = StageSpec(name="s0_import", timeout_s=5.0, depends_on_shard=False, depends_on_seed=False)
    common = {"task": _task(), "stage": stage, "norm_hash": "ast1:x", "machine_class": "m", "normalizer_version": "1"}
    a = cache_key(inputs_for(shard_id="n2", seed=0, **common))
    b = cache_key(inputs_for(shard_id="n26", seed=7, **common))
    assert a == b


def test_dependent_stage_does_not_share_across_shards_or_seeds():
    stage = StageSpec(name="s2_full", timeout_s=30.0)
    common = {"task": _task(), "stage": stage, "norm_hash": "ast1:x", "machine_class": "m", "normalizer_version": "1"}
    base = cache_key(inputs_for(shard_id="n26", seed=0, **common))
    assert cache_key(inputs_for(shard_id="n21", seed=0, **common)) != base
    assert cache_key(inputs_for(shard_id="n26", seed=1, **common)) != base


def test_cache_namespace_isolates_ablation_arms():
    common = {
        "task": _task(),
        "stage": StageSpec(name="full", timeout_s=10.0),
        "norm_hash": "ast1:x",
        "shard_id": "default",
        "seed": 0,
        "machine_class": "m",
        "normalizer_version": "1",
    }
    assert cache_key(inputs_for(cache_namespace="arm-b", **common)) != cache_key(inputs_for(**common))


# -- determinism gating ----------------------------------------------------


def test_nondeterministic_task_is_read_disabled():
    assert memo_readable(_task(deterministic=True))
    assert not memo_readable(_task(deterministic=False))


# -- runtime image ---------------------------------------------------------


def test_runtime_image_is_stable_within_a_process():
    assert runtime_image() == runtime_image()
    assert runtime_image().startswith("local:")
