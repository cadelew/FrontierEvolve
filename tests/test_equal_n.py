"""Equal-N verification: the fix for M5's sampling confound.

A `--scheduler static` run verifies every candidate it evaluates; a bandit
run verifies only what its VerifyPolicy admits. Comparing their raw
`best_verified_score` therefore compares a max over ~50 samples against a
max over ~5, which extreme-value statistics separate even when the
underlying quality is identical. These cover the two pieces that fix it:
selecting a fixed N per run, and scoring those N honestly across shards.
"""

from frontier.ablation import held_out_score
from frontier.eval.cascade import CascadeResult, StageOutcome
from frontier.types import EvalResult, EvalStatus, Metric


def _outcome(stage: str, shard_id: str, value: float | None) -> StageOutcome:
    metrics = () if value is None else (Metric(name="total_radius", mean=value, variance=0.0, n=1),)
    return StageOutcome(
        stage=stage,
        shard_id=shard_id,
        result=EvalResult(
            status=EvalStatus.OK,
            stage=stage,
            duration_s=0.1,
            metrics=metrics,
            machine_class="local-dev",
            evaluator_version="3",
        ),
        from_cache=False,
        cache_key=f"k:{stage}:{shard_id}",
    )


def _result(*outcomes: StageOutcome) -> CascadeResult:
    return CascadeResult(
        stages=outcomes,
        reached=outcomes[-1].stage if outcomes else None,
        ok=True,
        terminal_failure=None,
        subprocess_count=len(outcomes),
        cache_hits=0,
        wall_s=0.1,
    )


def test_held_out_score_averages_across_every_shard_of_the_stage():
    """The regression this exists for: s3_holdout runs two independent
    held-out instances of different difficulty. Reading one shard reports
    that instance, not the candidate's held-out quality."""
    result = _result(
        _outcome("s3_holdout", "holdout_a", 2.0),
        _outcome("s3_holdout", "holdout_b", 3.0),
    )
    assert held_out_score(result, metric="total_radius", stage="s3_holdout") == 2.5


def test_held_out_score_is_neither_the_first_shard_nor_the_best_one():
    """Pins the two wrong answers explicitly. `CascadeResult.metric` with no
    shard_id returns the first (2.0); a max across shards returns the
    easier instance (3.5). Both are what this function exists to avoid."""
    result = _result(
        _outcome("s3_holdout", "holdout_a", 2.0),
        _outcome("s3_holdout", "holdout_b", 3.5),
    )
    score = held_out_score(result, metric="total_radius", stage="s3_holdout")
    assert score != 2.0
    assert score != 3.5
    assert score == 2.75


def test_held_out_score_ignores_other_stages():
    result = _result(
        _outcome("s2_full", "n26", 9.0),  # scoring stage -- a different instance entirely
        _outcome("s3_holdout", "holdout_a", 2.0),
        _outcome("s3_holdout", "holdout_b", 3.0),
    )
    assert held_out_score(result, metric="total_radius", stage="s3_holdout") == 2.5


def test_held_out_score_is_none_when_the_stage_produced_no_metric():
    result = _result(_outcome("s3_holdout", "holdout_a", None))
    assert held_out_score(result, metric="total_radius", stage="s3_holdout") is None


def test_held_out_score_tolerates_a_partially_measured_stage():
    """One shard produced the metric and one did not -- score the shard that
    did rather than discarding the candidate outright."""
    result = _result(
        _outcome("s3_holdout", "holdout_a", 2.0),
        _outcome("s3_holdout", "holdout_b", None),
    )
    assert held_out_score(result, metric="total_radius", stage="s3_holdout") == 2.0
