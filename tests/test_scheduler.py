"""The frontier scheduler: `Arm`, `reward_for`, `CostTracker`, `DiscountedUCB`.

Pure logic -- no database, no network, no sandbox -- so it stays fast and
runs on every commit. Convergence against a real task (the milestone's stated
exit criterion) belongs to PR7's `ModeBiasedAdapter`; this file covers the
bandit mechanism in isolation: cold start, propensity, discounting, and the
reward formula's cost normalization (R3).
"""

import decimal
import random

import pytest

from frontier.archive import Admission, AdmissionKind
from frontier.control.sched import (
    NOVELTY_CREDIT,
    ArchiveAdmissionVerifyPolicy,
    Arm,
    CostTracker,
    DiscountedUCB,
    quality_gain,
    reward_for,
)
from frontier.eval.cascade import CascadeResult
from frontier.llm.routing import Mode, Tier

A = Arm(Mode.REFINE, Tier.CHEAP)
B = Arm(Mode.EXPLORE, Tier.STRONG)
C = Arm(Mode.RECOMBINE, Tier.MID)


# -- reward_for (R3: cost normalization) -------------------------------------


_REJECTED = Admission(AdmissionKind.REJECTED)
_BEST = Admission(AdmissionKind.NEW_BEST, delta=1.0, span=2.0)


def test_reward_is_zero_when_not_admitted():
    assert (
        reward_for(admission=_REJECTED, action_cost=decimal.Decimal("0.01"), reference_cost=decimal.Decimal("0.01"))
        == 0.0
    )


def test_a_new_best_at_the_reference_cost_scores_one():
    assert (
        reward_for(admission=_BEST, action_cost=decimal.Decimal("0.02"), reference_cost=decimal.Decimal("0.02")) == 1.0
    )


def test_an_arm_costing_four_times_the_reference_scores_a_quarter():
    """The plan's stated ratio: a 4x-cost arm must deliver 4x the gain to earn
    the same expected reward as the reference arm."""
    reward = reward_for(admission=_BEST, action_cost=decimal.Decimal("0.04"), reference_cost=decimal.Decimal("0.01"))
    assert reward == pytest.approx(0.25)


def test_reward_is_zero_with_no_reference_cost_yet():
    assert reward_for(admission=_BEST, action_cost=decimal.Decimal("0.01"), reference_cost=None) == 0.0


@pytest.mark.parametrize(
    "action_cost,reference_cost",
    [(decimal.Decimal("0"), decimal.Decimal("0.01")), (decimal.Decimal("0.01"), decimal.Decimal("0"))],
)
def test_reward_is_zero_for_non_positive_costs(action_cost, reference_cost):
    assert reward_for(admission=_BEST, action_cost=action_cost, reference_cost=reference_cost) == 0.0


# -- graded reward (M5 follow-up) ---------------------------------------------


def test_opening_an_empty_cell_scores_below_a_new_best():
    """The flaw this grading exists to fix: these two were identical, so a
    poor program landing in unexplored territory paid exactly what the best
    program in the run paid."""
    novel = quality_gain(Admission(AdmissionKind.NEW_CELL))
    best = quality_gain(_BEST)
    assert 0.0 < novel < best
    assert best == 1.0


def test_a_cell_improvement_scales_with_how_far_it_moved():
    small = quality_gain(Admission(AdmissionKind.IMPROVED_CELL, delta=0.1, span=10.0))
    large = quality_gain(Admission(AdmissionKind.IMPROVED_CELL, delta=5.0, span=10.0))
    assert small < large
    assert large == pytest.approx(0.5)


def test_a_cell_improvement_cannot_exceed_a_new_best():
    """A delta wider than the whole spread still tops out at 1.0 rather than
    outscoring the outcome the run exists for."""
    assert quality_gain(Admission(AdmissionKind.IMPROVED_CELL, delta=99.0, span=1.0)) == 1.0


def test_a_tiny_improvement_still_beats_nothing():
    gain = quality_gain(Admission(AdmissionKind.IMPROVED_CELL, delta=1e-9, span=1000.0))
    assert gain > 0.0


def test_an_improvement_with_no_scale_yet_takes_full_credit():
    """Span is zero with fewer than two elites -- no scale to judge against,
    so the delta is not divided by nothing."""
    assert quality_gain(Admission(AdmissionKind.IMPROVED_CELL, delta=0.4, span=0.0)) == 1.0


def test_reward_multiplies_gain_by_cost_efficiency():
    """Both halves are live: a novelty admission on a reference-cost arm earns
    the novelty credit, not full marks."""
    reward = reward_for(
        admission=Admission(AdmissionKind.NEW_CELL),
        action_cost=decimal.Decimal("0.01"),
        reference_cost=decimal.Decimal("0.01"),
    )
    assert reward == pytest.approx(NOVELTY_CREDIT)


# -- CostTracker --------------------------------------------------------------


def test_cost_tracker_mean_is_none_before_any_record():
    tracker = CostTracker()
    assert tracker.mean(A) is None
    assert tracker.reference() is None


def test_cost_tracker_computes_a_running_mean():
    tracker = CostTracker()
    tracker.record(A, decimal.Decimal("0.02"))
    tracker.record(A, decimal.Decimal("0.04"))
    assert tracker.mean(A) == decimal.Decimal("0.03")


def test_cost_tracker_reference_is_the_cheapest_arms_mean():
    tracker = CostTracker()
    tracker.record(A, decimal.Decimal("0.02"))
    tracker.record(B, decimal.Decimal("0.10"))
    tracker.record(C, decimal.Decimal("0.05"))
    assert tracker.reference() == decimal.Decimal("0.02")


def test_cost_tracker_does_not_decay():
    """Unlike the bandit's own count/reward state, cost is a fact about the
    world -- pulling other arms afterward must not move an arm's mean."""
    tracker = CostTracker()
    tracker.record(A, decimal.Decimal("0.02"))
    for _ in range(50):
        tracker.record(B, decimal.Decimal("0.10"))
    assert tracker.mean(A) == decimal.Decimal("0.02")


def test_cost_tracker_total_sums_every_arm():
    tracker = CostTracker()
    tracker.record(A, decimal.Decimal("0.02"))
    tracker.record(B, decimal.Decimal("0.10"))
    tracker.record(A, decimal.Decimal("0.01"))
    assert tracker.total() == decimal.Decimal("0.13")


def test_cost_tracker_total_for_mode_sums_only_that_modes_arms():
    """A = REFINE/CHEAP, B = EXPLORE/STRONG, C = RECOMBINE/MID -- distinct
    modes, so total_for_mode isolates exactly one of them."""
    tracker = CostTracker()
    tracker.record(A, decimal.Decimal("0.02"))
    tracker.record(B, decimal.Decimal("0.10"))
    tracker.record(C, decimal.Decimal("0.05"))
    assert tracker.total_for_mode(Mode.EXPLORE) == decimal.Decimal("0.10")
    assert tracker.total_for_mode(Mode.REFINE) == decimal.Decimal("0.02")


def test_cost_tracker_total_is_zero_before_anything_recorded():
    tracker = CostTracker()
    assert tracker.total() == decimal.Decimal(0)
    assert tracker.total_for_mode(Mode.EXPLORE) == decimal.Decimal(0)


# -- DiscountedUCB: construction ----------------------------------------------


def test_at_least_one_arm_is_required():
    with pytest.raises(ValueError):
        DiscountedUCB(())


@pytest.mark.parametrize("gamma", [0.0, 1.1, -0.1])
def test_gamma_must_be_in_zero_one_range(gamma):
    with pytest.raises(ValueError):
        DiscountedUCB((A, B), gamma=gamma)


@pytest.mark.parametrize("epsilon", [-0.1, 1.0, 1.5])
def test_epsilon_must_be_in_zero_one_half_open_range(epsilon):
    with pytest.raises(ValueError):
        DiscountedUCB((A, B), epsilon=epsilon)


def test_warmup_rounds_must_be_non_negative():
    with pytest.raises(ValueError):
        DiscountedUCB((A, B), warmup_rounds=-1)


# -- DiscountedUCB: cold start -------------------------------------------------


def test_cold_start_cycles_every_arm_before_using_the_index():
    bandit = DiscountedUCB((A, B, C), warmup_rounds=2)
    rng = random.Random(0)
    picks = [bandit.select(rng)[0] for _ in range(6)]
    assert sorted(picks, key=str) == sorted([A, B, C, A, B, C], key=str)
    assert picks[:3] == [A, B, C] and picks[3:] == [A, B, C]


def test_cold_start_propensity_is_uniform_over_the_arms():
    bandit = DiscountedUCB((A, B, C), warmup_rounds=1)
    rng = random.Random(0)
    for _ in range(3):
        _, propensity = bandit.select(rng)
        assert propensity == pytest.approx(1 / 3)


def test_zero_warmup_rounds_goes_straight_to_the_index():
    """With no observations yet, every arm's index is +inf (n <= 0) -- `max`
    breaks the tie deterministically by taking the first arm in `arms`
    order, so the very first pick is well-defined even with no warmup."""
    bandit = DiscountedUCB((A, B), warmup_rounds=0, epsilon=0.0)
    rng = random.Random(0)
    arm, propensity = bandit.select(rng)
    assert arm == A
    assert propensity == pytest.approx(1.0)


# -- DiscountedUCB: propensity -------------------------------------------------


def test_propensity_of_the_greedy_arm_is_epsilon_floor_plus_the_rest():
    bandit = DiscountedUCB((A, B), epsilon=0.2, warmup_rounds=1)
    rng = random.Random(0)
    for _ in range(2):  # burn the warmup
        bandit.select(rng)
    bandit.update(A, reward=1.0)
    bandit.update(B, reward=0.0)

    class _AlwaysExploit(random.Random):
        def random(self):
            return 0.99  # never below epsilon

    arm, propensity = bandit.select(_AlwaysExploit())
    assert arm == A  # A has the only positive reward, so it's greedy
    assert propensity == pytest.approx(0.2 / 2 + 0.8)


def test_every_arm_has_a_nonzero_propensity_even_the_non_greedy_one():
    """The entire reason for epsilon: a pure-UCB policy would give the
    non-greedy arm propensity 0, which off-policy evaluation cannot use."""
    bandit = DiscountedUCB((A, B), epsilon=0.2, warmup_rounds=1)
    rng = random.Random(0)
    for _ in range(2):
        bandit.select(rng)
    bandit.update(A, reward=1.0)
    bandit.update(B, reward=0.0)

    class _AlwaysExplore(random.Random):
        def random(self):
            return 0.0  # always below epsilon

        def choice(self, seq):
            return seq[-1]  # deterministic: pick B

    arm, propensity = bandit.select(_AlwaysExplore())
    assert arm == B
    assert propensity == pytest.approx(0.2 / 2)


# -- DiscountedUCB: select_for_mode (the anti-collapse floors) ----------------


def test_select_for_mode_returns_an_arm_of_that_mode():
    bandit = DiscountedUCB((A, B, C), warmup_rounds=0)
    arm = bandit.select_for_mode(Mode.EXPLORE)
    assert arm.mode is Mode.EXPLORE
    assert arm == B  # the only EXPLORE arm in this fixture


def test_select_for_mode_prefers_the_better_of_two_arms_sharing_a_mode():
    x = Arm(Mode.EXPLORE, Tier.CHEAP)
    y = Arm(Mode.EXPLORE, Tier.STRONG)
    bandit = DiscountedUCB((x, y, A), warmup_rounds=0)
    for _ in range(20):
        bandit.update(x, reward=1.0)
        bandit.update(y, reward=0.0)
    assert bandit.select_for_mode(Mode.EXPLORE) == x


def test_select_for_mode_raises_for_a_mode_with_no_arm():
    bandit = DiscountedUCB((A,), warmup_rounds=0)  # REFINE only
    with pytest.raises(ValueError, match="EXPLORE"):
        bandit.select_for_mode(Mode.EXPLORE)


def test_select_for_mode_does_not_disturb_ordinary_select():
    """Restricting the candidate set for one call must not corrupt state
    ordinary `select` reads afterward."""
    bandit = DiscountedUCB((A, B, C), warmup_rounds=0, epsilon=0.0)
    bandit.select_for_mode(Mode.EXPLORE)
    rng = random.Random(0)
    arm, _ = bandit.select(rng)
    assert arm in (A, B, C)


# -- DiscountedUCB: learning ----------------------------------------------------


def test_the_bandit_converges_toward_the_higher_reward_arm():
    """Over many trials, an arm that always pays off must be selected far
    more often than one that never does -- the statistical property the
    milestone's exit criterion checks on a real task."""
    bandit = DiscountedUCB((A, B), epsilon=0.1, warmup_rounds=2)
    rng = random.Random(42)
    picks = {A: 0, B: 0}
    for _ in range(500):
        arm, _ = bandit.select(rng)
        picks[arm] += 1
        bandit.update(arm, reward=1.0 if arm is A else 0.0)

    assert picks[A] > picks[B] * 3


def test_discounting_lets_a_stale_preference_shift():
    """Nonstationarity (docs/plan.md:386): the best arm changes mid-run, and
    a discounted bandit must be able to follow that -- not stay anchored to
    whichever arm won early."""
    bandit = DiscountedUCB((A, B), gamma=0.8, epsilon=0.0, warmup_rounds=1)
    rng = random.Random(0)
    for _ in range(2):
        bandit.select(rng)

    # A wins heavily for a while...
    for _ in range(30):
        bandit.update(A, reward=1.0)
        bandit.update(B, reward=0.0)
    assert bandit.select(rng)[0] == A

    # ...then B starts winning instead, for long enough that A's decayed
    # evidence no longer dominates.
    for _ in range(60):
        bandit.update(A, reward=0.0)
        bandit.update(B, reward=1.0)
    assert bandit.select(rng)[0] == B


def test_distribution_counts_every_update_undiscounted():
    """`distribution()` reflects completed pulls (`update` calls), not mere
    selections -- a `select` whose reward is never reported is not yet a
    pull the statistics can use."""
    bandit = DiscountedUCB((A, B), warmup_rounds=1)
    rng = random.Random(0)
    for _ in range(2):
        bandit.select(rng)
    bandit.update(A, reward=1.0)
    bandit.update(A, reward=1.0)
    bandit.update(B, reward=0.0)
    assert bandit.distribution() == {A: 2, B: 1}


def test_distribution_is_uniform_over_a_uniformly_rewarded_pair():
    """A sanity check the milestone's own exit criterion inverts: if both
    arms genuinely pay off equally, the distribution should be roughly even
    -- non-uniformity in --assert-m3 has to come from a real difference."""
    bandit = DiscountedUCB((A, B), epsilon=0.1, warmup_rounds=2)
    rng = random.Random(7)
    picks = {A: 0, B: 0}
    for _ in range(400):
        arm, _ = bandit.select(rng)
        picks[arm] += 1
        bandit.update(arm, reward=1.0)  # every pull pays off equally

    ratio = picks[A] / picks[B]
    assert 0.5 < ratio < 2.0


# -- ArchiveAdmissionVerifyPolicy ---------------------------------------------

_RESULT = CascadeResult(
    stages=(), reached=None, ok=True, terminal_failure=None, subprocess_count=0, cache_hits=0, wall_s=0.0
)
_FAILED_RESULT = CascadeResult(
    stages=(), reached=None, ok=False, terminal_failure=None, subprocess_count=0, cache_hits=0, wall_s=0.0
)


def test_verify_policy_verifies_an_admitted_candidate():
    assert ArchiveAdmissionVerifyPolicy().should_verify(admitted=True, result=_RESULT) is True


def test_verify_policy_skips_a_candidate_that_was_not_admitted():
    assert ArchiveAdmissionVerifyPolicy().should_verify(admitted=False, result=_RESULT) is False


def test_verify_policy_reads_only_admitted_not_the_result():
    """The policy's whole point is to reuse the archive's own admission
    signal rather than re-deriving one from the result -- a failed result
    that somehow got admitted should still verify, and vice versa."""
    assert ArchiveAdmissionVerifyPolicy().should_verify(admitted=True, result=_FAILED_RESULT) is True
    assert ArchiveAdmissionVerifyPolicy().should_verify(admitted=False, result=_RESULT) is False
