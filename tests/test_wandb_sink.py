"""wandb is not installed in this environment (it's an optional dependency,
`pip install '.[wandb]'`), which is exactly the case the sink has to
degrade gracefully for -- so these tests exercise the real ImportError
path rather than mocking it.
"""

import decimal
import uuid

import pytest

from frontier.control.loop import RunSummary, StopReason
from frontier.report.wandb_sink import _scalar_metrics, log_run
from frontier.run import RunReport


def _report() -> RunReport:
    summary = RunSummary(
        stop_reason=StopReason.MAX_CANDIDATES, candidates_evaluated=5, spent_usd=decimal.Decimal("1.25")
    )
    return RunReport(
        run_id=uuid.uuid4(),
        summary=summary,
        gate_rejections={"exact_duplicate": 2},
        admitted=3,
        best_score=0.5,
        best_stage="s2_full",
        cache_hits=1,
        subprocess_count=4,
        generate_failures=0,
        prefix_tokens={},
        spent_at_target=decimal.Decimal("0.75"),
    )


def test_scalar_metrics_flattens_report_and_summary_numeric_fields():
    metrics = _scalar_metrics(_report())
    assert metrics["admitted"] == 3.0
    assert metrics["best_score"] == 0.5
    assert metrics["spent_at_target"] == 0.75
    assert metrics["summary_candidates_evaluated"] == 5.0
    assert metrics["summary_spent_usd"] == 1.25


def test_scalar_metrics_excludes_non_numeric_fields():
    metrics = _scalar_metrics(_report())
    assert "gate_rejections" not in metrics  # dict, not a scalar series
    assert "run_id" not in metrics  # identity, not a metric
    assert "best_stage" not in metrics  # string
    assert "summary_stop_reason" not in metrics  # enum


def test_log_run_without_wandb_installed_warns_and_does_not_raise():
    with pytest.warns(UserWarning, match="wandb is not installed"):
        log_run(_report(), task_name="circle_packing", ablation_label="A", seed=0)
