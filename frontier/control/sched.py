"""The frontier scheduler: a discounted, epsilon-greedy UCB bandit over
`(mode, tier)` arms.

M1 and M2 hardcoded both halves of this decision -- `_COLD_START_MODES` is a
fixed round-robin, `StaticRouter` is a fixed table. Neither adapts to what a
run has actually learned. This is the mechanism the milestone is named after:
[docs/plan.md:67](docs/plan.md:67) calls a real priority decision over
heterogeneous actions the strongest claimed difference from a loop-shaped
system, and [docs/plan.md:68](docs/plan.md:68) is explicit that credit
assignment has to target the *transformation* (mode, tier), not the program.

Arms are `(mode, tier)` jointly rather than mode alone, because a mode's
worth cannot be judged without what it costs to run -- picking them
separately would be optimizing two things that trade off against each other.
Under a single-tier run this degrades to a clean mode-only bandit, which is
exactly the milestone's stated validation case
([docs/plan.md:498](docs/plan.md:498)): *"bandit converges to a non-uniform
arm distribution on a task with a known-best mode."*

Two pieces, kept apart because they decay on different timescales. `CostTracker`
accumulates an arm's real dollar cost and never forgets it -- a tier's price
does not drift with how the search is going. `DiscountedUCB` decays its
count/reward estimate on every pull, because *which arm is best* does drift:
explore pays off early, refine pays off late
([docs/plan.md:386](docs/plan.md:386)), and a vanilla (undiscounted) UCB1
would average that shift away instead of tracking it.
"""

from __future__ import annotations

import dataclasses
import decimal
import itertools
import math
import random
from typing import Protocol

from frontier.archive import Admission, AdmissionKind
from frontier.eval.cascade import CascadeResult
from frontier.llm.routing import Mode, Tier


@dataclasses.dataclass(frozen=True, slots=True)
class Arm:
    mode: Mode
    tier: Tier


# What opening a previously-empty cell is worth relative to advancing the
# global best. Deliberately well below 1.0 and deliberately above 0: novelty
# is the reason a MAP-Elites archive exists, but a poor program landing in
# unexplored territory is not the equal of the best program found so far.
NOVELTY_CREDIT = 0.25
# Floor for a real but proportionally tiny improvement, so it still outranks
# having done nothing.
MIN_IMPROVEMENT_CREDIT = 0.05


def quality_gain(admission: Admission) -> float:
    """How much the search actually gained, in [0, 1].

    M5's ablation could not detect any benefit from cost-aware routing, and
    this is a strong candidate for why: reward used to be a *boolean*
    admission scaled by cost, so filling an empty cell with a program scoring
    0.31 paid exactly what advancing the frontier to 2.36 paid. An arm that
    reliably produced mediocre-but-novel programs looked as good as one that
    produced the best program in the run, and the bandit had no way to prefer
    the second.

    Grading it:

      * advancing the global best -- the outcome the run exists for -- is 1.0
      * opening an empty cell earns `NOVELTY_CREDIT`
      * improving a cell's occupant scores in proportion to how far it moved,
        measured against the archive's own score spread rather than an
        absolute, since what counts as a large delta is task-dependent
      * anything not admitted is 0.0

    A span of zero means fewer than two elites exist, so there is no scale to
    judge against yet; an improvement then takes full credit rather than
    being divided by nothing.
    """
    if not admission.admitted:
        return 0.0
    if admission.kind is AdmissionKind.NEW_BEST:
        return 1.0
    if admission.kind is AdmissionKind.NEW_CELL:
        return NOVELTY_CREDIT
    if admission.span <= 0:
        return 1.0
    return max(MIN_IMPROVEMENT_CREDIT, min(1.0, admission.delta / admission.span))


def reward_for(*, admission: Admission, action_cost: decimal.Decimal, reference_cost: decimal.Decimal | None) -> float:
    """Reward is the gain achieved, scaled by relative cost efficiency.

    The cost half is unchanged and is still the economic argument of
    [docs/plan.md:263](docs/plan.md:263): the cheapest arm scores full marks
    for a given gain, and an arm costing 4x the reference must deliver 4x the
    gain to look equally good. What changed is the other factor -- it used to
    be a bare 0-or-1 on admission, and is now `quality_gain`.

    Zero when nothing was gained, or when cost information is unavailable or
    non-positive (nothing has been spent yet, or a bug upstream): money spent
    producing nothing should never score positively, and an arm that only
    ever produces duplicates should look bad.
    """
    gain = quality_gain(admission)
    if gain <= 0 or reference_cost is None:
        return 0.0
    if action_cost <= 0 or reference_cost <= 0:
        return 0.0
    return gain * float(reference_cost / action_cost)


class CostTracker:
    """Running mean cost per arm, undiscounted.

    Separate from `DiscountedUCB`'s own state on purpose: an arm's real
    dollar cost is a fact about the world, not a belief about which arm is
    currently best, so it must not decay the way the bandit's ranking
    estimate does.
    """

    def __init__(self) -> None:
        self._total: dict[Arm, decimal.Decimal] = {}
        self._n: dict[Arm, int] = {}

    def record(self, arm: Arm, cost: decimal.Decimal) -> None:
        self._total[arm] = self._total.get(arm, decimal.Decimal(0)) + cost
        self._n[arm] = self._n.get(arm, 0) + 1

    def mean(self, arm: Arm) -> decimal.Decimal | None:
        n = self._n.get(arm, 0)
        if n == 0:
            return None
        return self._total[arm] / n

    def reference(self) -> decimal.Decimal | None:
        """The cheapest observed arm's running mean cost, or `None` before
        anything has been recorded."""
        means = [m for arm in self._total for m in (self.mean(arm),) if m is not None]
        return min(means) if means else None

    def total(self) -> decimal.Decimal:
        """All spend recorded so far, across every arm."""
        return sum(self._total.values(), decimal.Decimal(0))

    def total_for_mode(self, mode: Mode) -> decimal.Decimal:
        """Spend recorded so far on arms of one mode -- the numerator the
        explore floor checks against `total()`."""
        return sum((v for arm, v in self._total.items() if arm.mode is mode), decimal.Decimal(0))


class DiscountedUCB:
    """Discounted-UCB1 with an epsilon-greedy floor for non-degenerate
    propensity.

    UCB's own arm choice is a deterministic argmax -- logging it as the
    selection probability would claim propensity 1.0, which makes off-policy
    evaluation impossible ([docs/plan.md:394](docs/plan.md:394) asks for
    propensity logging precisely so this stays possible). Mixing in epsilon
    gives every arm a known, non-zero probability of being chosen regardless
    of the index, and `select` reports the true two-branch propensity for
    whichever arm actually gets returned -- including the case where the
    epsilon-branch's random draw happens to land on the same arm UCB would
    have picked anyway.

    `c=0.05`, not UCB1's textbook `c=1.0` -- measured twice, not assumed.

    `reward_for`'s reward is 0 on every pull that isn't admitted, so an arm's
    discounted mean tracks its admission rate, which R2 already found runs a
    few percent on real tasks (docs/plan.md's R2, and PR4's measured 3-4%).
    At `c=1.0`, the exploration bonus `c*sqrt(log(N)/n)` (order ~0.1-0.2 at
    the pull counts a real run reaches) dwarfs mean-reward gaps that size and
    the index stops discriminating -- confirmed against ModeBiasedAdapter,
    where `c=1.0` picked the actual best mode in roughly half of repeated
    trials (barely better than chance among three arms) and `c=0.2` in the
    large majority. That set `c=0.2` at M3.

    Grading the reward then moved the scale again. A boolean admission paid
    1.0; a graded one pays `NOVELTY_CREDIT` (0.25) for the common
    empty-cell case, so typical rewards shrank roughly fourfold while the
    exploration bonus did not -- and the M3 convergence criterion started
    failing, at 37.3% for the busiest arm against a 38.3% bar. Re-swept
    against the same ModeBiasedAdapter harness (both known-best directions,
    120 candidates): c=0.2 concentrated the winner at 44%/43%, c=0.1 at
    48%/46%, c=0.05 at 53%/51%, c=0.02 at 68%/61%, all four picking the
    correct mode. `c=0.05` is 0.2 scaled by the same factor the reward
    scale moved, and it restores a comfortable margin without the
    near-greedy behaviour of 0.02.
    """

    def __init__(
        self,
        arms: tuple[Arm, ...],
        *,
        gamma: float = 0.97,
        c: float = 0.05,
        epsilon: float = 0.1,
        warmup_rounds: int = 2,
    ) -> None:
        if not arms:
            raise ValueError("at least one arm is required")
        if not (0.0 < gamma <= 1.0):
            raise ValueError("gamma must be in (0, 1]")
        if not (0.0 <= epsilon < 1.0):
            raise ValueError("epsilon must be in [0, 1)")
        if warmup_rounds < 0:
            raise ValueError("warmup_rounds must be >= 0")

        self.arms = arms
        self.gamma = gamma
        self.c = c
        self.epsilon = epsilon
        self._warmup_pulls_remaining = warmup_rounds * len(arms)
        self._counts: dict[Arm, float] = dict.fromkeys(arms, 0.0)
        self._rewards: dict[Arm, float] = dict.fromkeys(arms, 0.0)
        self._pulls: dict[Arm, int] = dict.fromkeys(arms, 0)
        self._cold_start = itertools.cycle(arms)

    def select(self, rng: random.Random) -> tuple[Arm, float]:
        """The next arm to pull, and the probability it was selected under
        this policy at the moment of selection."""
        n = len(self.arms)

        if self._warmup_pulls_remaining > 0:
            # Every arm gets pulled `warmup_rounds` times before the index
            # means anything at all -- an index computed from zero or one
            # sample is noise, not a ranking (docs/plan.md:384).
            self._warmup_pulls_remaining -= 1
            return next(self._cold_start), 1.0 / n

        greedy = self._argmax_ucb()
        arm = rng.choice(self.arms) if rng.random() < self.epsilon else greedy
        propensity = self.epsilon / n + (1.0 - self.epsilon if arm is greedy else 0.0)
        return arm, propensity

    def update(self, arm: Arm, *, reward: float) -> None:
        # Decay every arm's estimate before adding this pull -- this is what
        # lets the index track a moving best arm instead of settling into
        # the whole run's average, which a vanilla UCB1 would do.
        for a in self.arms:
            self._counts[a] *= self.gamma
            self._rewards[a] *= self.gamma
        self._counts[arm] += 1.0
        self._rewards[arm] += reward
        self._pulls[arm] += 1

    def distribution(self) -> dict[Arm, int]:
        """Raw (undiscounted) pull counts per arm, for reporting and for the
        milestone's non-uniformity check."""
        return dict(self._pulls)

    def select_for_mode(self, mode: Mode) -> Arm:
        """Force a pull toward `mode`, choosing the tier via the same UCB
        index restricted to that mode's arms -- still an informed choice,
        just constrained rather than free.

        For the anti-collapse floors (`RunHarness`'s explore-spend and
        diversity-action reservations, docs/plan.md:387): reward-per-dollar
        structurally favours cheap micro-refinements forever, so a floor has
        to be able to override the bandit's own preference outright. The
        caller reports propensity 1.0 for the result -- correct for the
        policy that actually ran (bandit *plus* floors), which picks
        deterministically once a floor has triggered, even though the
        bandit's own unconstrained preference might have differed.
        """
        candidates = tuple(a for a in self.arms if a.mode is mode)
        if not candidates:
            raise ValueError(f"no arm for mode {mode!r} in this bandit's arm set")
        return self._argmax_ucb(candidates)

    def _argmax_ucb(self, candidates: tuple[Arm, ...] | None = None) -> Arm:
        candidates = candidates if candidates is not None else self.arms
        total = sum(self._counts.values())
        log_total = math.log(total) if total > 0 else 0.0

        def index(arm: Arm) -> float:
            n = self._counts[arm]
            if n <= 0:
                return math.inf
            mean = self._rewards[arm] / n
            return mean + self.c * math.sqrt(log_total / n)

        return max(candidates, key=index)


@dataclasses.dataclass(frozen=True, slots=True)
class ScheduledPick:
    """One `DiscountedUCB.select()` result, carried from `RunHarness.next_job`
    to `RunHarness.generate` as a `ControllerJob` payload.

    A bare `Arm` would lose the propensity by the time `generate` runs;
    bundling them is simpler than a second, order-matched channel between
    the two, and each `next_job` call's result is consumed by exactly one
    `generate` call.
    """

    arm: Arm
    propensity: float
    # True when the explore-spend floor overrode ordinary selection
    # (RunHarness._explore_floor_triggered), so generate() can record that
    # this pick was forced rather than the bandit's free choice.
    forced: bool = False
    # True when the *plateau* override produced this pick. Implies `forced`,
    # but kept separate: a floor pick is routine budget shaping, while an
    # escalation says the search has stalled and generate() widens the
    # context recipe on the strength of it.
    escalated: bool = False


def build_scheduler(name: str, *, allowed_tiers: frozenset[Tier]) -> DiscountedUCB | None:
    """`None` for `"static"` -- the M1/M2 control arm, where `RunHarness`
    falls back to the cold-start mode rotation and `StaticRouter` exactly as
    before this milestone. `DiscountedUCB` never picks a tier the run isn't
    allowed to use: the arm set is every `(mode, tier)` pair within
    `allowed_tiers`, which is also what makes a single-tier run degrade to a
    clean mode-only bandit -- the milestone's own stated validation case.

    DEBUG is excluded from the arm set for the same reason it's excluded from
    `_COLD_START_MODES`: it needs the failure-retry loop, which is M4.
    """
    if name == "static":
        return None
    if name == "bandit":
        arms = tuple(
            Arm(mode, tier)
            for mode in (Mode.REFINE, Mode.EXPLORE, Mode.RECOMBINE)
            for tier in sorted(allowed_tiers, key=lambda t: t.value)
        )
        return DiscountedUCB(arms)
    raise KeyError(f"unknown scheduler {name!r}; known: ['static', 'bandit']")


class VerifyPolicy(Protocol):
    """Whether a candidate's held-out verification stages are worth their
    cost, once its scoring-stage outcome is known.

    `Cascade.__init__`'s own docstring names this gap: "Which candidates
    deserve held-out verification is a scheduler question, and the
    scheduler is M3." Ranking generate-more against verify-this-one is
    exactly the heterogeneous-actions decision the milestone's scheduler
    exists for -- not a special case bolted onto evaluation.
    """

    def should_verify(self, *, admitted: bool, result: CascadeResult) -> bool: ...


class ArchiveAdmissionVerifyPolicy:
    """Verify iff the candidate entered the archive -- the same signal the
    bandit is rewarded on, so what the scheduler values and what it pays to
    confirm stay one decision rather than two independent thresholds that
    could quietly disagree."""

    def should_verify(self, *, admitted: bool, result: CascadeResult) -> bool:
        return admitted
