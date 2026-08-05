import pathlib

import pytest

from frontier.spec import EvalMode, EvalOutcome, MetricSpec, StageSpec, TaskSpec
from frontier.types import FailureKind, MetricDirection


def test_eval_outcome_success_and_json_roundtrip():
    outcome = EvalOutcome.success(score=1.5, count=3.0)
    d = outcome.to_json_dict()
    back = EvalOutcome.from_json_dict(d)
    assert back == outcome


def test_eval_outcome_failure_and_json_roundtrip():
    outcome = EvalOutcome.failure(FailureKind.WRONG_ANSWER, "shape mismatch")
    back = EvalOutcome.from_json_dict(outcome.to_json_dict())
    assert back == outcome


def test_eval_outcome_cannot_claim_infra_error():
    with pytest.raises(ValueError):
        EvalOutcome.failure(FailureKind.INFRA_ERROR, "nope")


def test_eval_outcome_success_requires_metrics():
    with pytest.raises(ValueError):
        EvalOutcome.success()


def test_stage_measurement_mode_requires_repeats():
    with pytest.raises(ValueError):
        StageSpec(name="timing", timeout_s=5.0, mode=EvalMode.MEASUREMENT, repeats=1)


def test_stage_throughput_mode_rejects_repeats():
    with pytest.raises(ValueError):
        StageSpec(name="check", timeout_s=5.0, mode=EvalMode.THROUGHPUT, repeats=2)


def test_task_spec_requires_existing_evaluator(tmp_path):
    with pytest.raises(ValueError):
        TaskSpec(
            name="t",
            description="d",
            evaluator_path=tmp_path / "missing.py",
            metrics=(MetricSpec("score", MetricDirection.MAXIMIZE),),
            stages=(StageSpec(name="s0", timeout_s=1.0),),
        )


def test_task_spec_metric_and_stage_lookup(tmp_path):
    ev = tmp_path / "evaluator.py"
    ev.write_text("def evaluate(candidate, stage, shard_id, seed): ...\n")
    spec = TaskSpec(
        name="t",
        description="d",
        evaluator_path=ev,
        metrics=(MetricSpec("score", MetricDirection.MAXIMIZE),),
        stages=(StageSpec(name="s0", timeout_s=1.0), StageSpec(name="s1", timeout_s=2.0)),
    )
    assert spec.metric_direction("score") is MetricDirection.MAXIMIZE
    assert spec.stage("s1").timeout_s == 2.0
    assert spec.stage_names_in_order == ("s0", "s1")
    with pytest.raises(KeyError):
        spec.metric_direction("nope")


def test_task_spec_rejects_duplicate_metric_names(tmp_path):
    ev = tmp_path / "evaluator.py"
    ev.write_text("def evaluate(candidate, stage, shard_id, seed): ...\n")
    with pytest.raises(ValueError):
        TaskSpec(
            name="t",
            description="d",
            evaluator_path=ev,
            metrics=(
                MetricSpec("score", MetricDirection.MAXIMIZE),
                MetricSpec("score", MetricDirection.MINIMIZE),
            ),
            stages=(StageSpec(name="s0", timeout_s=1.0),),
        )
