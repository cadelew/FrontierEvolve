import json

import pytest

from frontier.approach import (
    ApproachCredit,
    ApproachParseError,
    deduplicate,
    missing_module,
    parse_approaches,
    transformation_effect,
)
from frontier.types import MetricDirection


def _payload(title: str = "Plan", mechanism: str = "Change representation") -> dict[str, object]:
    return {
        "title": title,
        "hypothesis": "The measured result should change for a falsifiable reason.",
        "mechanism": mechanism,
        "implementation_steps": ["Change the producer.", "Update its consumer."],
        "required_capabilities": ["numeric computation"],
        "risks": ["The change may regress."],
    }


def test_approaches_are_strict_raw_json():
    parsed = parse_approaches(json.dumps([_payload()]), expected=1)
    assert parsed[0].title == "Plan"
    with pytest.raises(ApproachParseError):
        parse_approaches("```json\n[]\n```")
    with pytest.raises(ApproachParseError):
        parse_approaches(json.dumps([{**_payload(), "extra": "no"}]))


def test_shingle_dedup_preserves_distinct_mechanisms():
    first = parse_approaches(json.dumps([_payload()]))[0]
    duplicate = parse_approaches(json.dumps([_payload("Plan!", "Change representation")]))[0]
    distinct = parse_approaches(json.dumps([_payload("Other", "Allocate work using measured residuals")]))[0]
    assert deduplicate((duplicate, distinct), (first,)) == (distinct,)


def test_parent_relative_credit_is_directional_scaled_and_clipped():
    assert transformation_effect(
        parent_score=2.0,
        child_score=2.1,
        direction=MetricDirection.MAXIMIZE,
        archive_span=0.2,
        seed_score=2.0,
    ) == pytest.approx(0.5)
    assert (
        transformation_effect(
            parent_score=2.0,
            child_score=None,
            direction=MetricDirection.MAXIMIZE,
            archive_span=0.2,
            seed_score=2.0,
        )
        == -1
    )
    assert (
        transformation_effect(
            parent_score=2.0,
            child_score=0.0,
            direction=MetricDirection.MINIMIZE,
            archive_span=0.1,
            seed_score=2.0,
        )
        == 1
    )


def test_credit_needs_two_attempts_and_has_two_zero_prior_observations():
    one = ApproachCredit(attempts=1, successes=1, effect_sum=1.0)
    two = ApproachCredit(attempts=2, successes=2, effect_sum=1.0)
    assert not one.trusted
    assert two.trusted
    assert two.mean_effect == 0.25


def test_missing_import_extraction_is_top_level_and_never_installs():
    assert missing_module("ModuleNotFoundError: No module named 'some_pkg.child'") == "some_pkg"
    assert missing_module("ordinary crash") is None
