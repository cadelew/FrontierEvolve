"""Tier selection.

M1 routes from a fixed table. The learned version -- a discounted bandit over
(mode, tier) -- is M3, and `Router` is the seam it slots into. Building the
seam now costs a protocol and an enum; retrofitting one later would mean
touching every call site.

Routing is deliberately coarse. Prompt caches are model-scoped, so every tier
in play is another cache domain paying its own write premium. Fine-grained
per-node-type routing would fragment the cache badly enough to cost more than
the cheaper tokens save.
"""

from __future__ import annotations

import enum
import time
from typing import Protocol


class Mode(enum.Enum):
    """What kind of edit the Generator is being asked for. These are the arms
    M3's bandit selects over, not separate processes."""

    IDEATE = "ideate"
    EXPLORE = "explore"
    REFINE = "refine"
    RECOMBINE = "recombine"
    DEBUG = "debug"


class Tier(enum.Enum):
    CHEAP = "cheap"
    MID = "mid"
    STRONG = "strong"


TIER_MODELS: dict[Tier, str] = {
    Tier.CHEAP: "claude-haiku-4-5",
    Tier.MID: "claude-sonnet-5",
    Tier.STRONG: "claude-opus-5",
}

# (mode, attempt) -> tier. Small mechanical edits go cheap and high-volume;
# structural rewrites are where capability actually converts into score.
STATIC_ROUTES: dict[tuple[Mode, int], Tier] = {
    (Mode.IDEATE, 0): Tier.CHEAP,
    (Mode.REFINE, 0): Tier.CHEAP,
    (Mode.DEBUG, 0): Tier.CHEAP,
    (Mode.DEBUG, 1): Tier.CHEAP,
    (Mode.DEBUG, 2): Tier.MID,
    (Mode.RECOMBINE, 0): Tier.MID,
    (Mode.EXPLORE, 0): Tier.STRONG,
}


class Router(Protocol):
    def select(self, *, mode: Mode, attempt: int = 0) -> Tier: ...


class StaticRouter:
    """The M1 router.

    `allowed` exists because tier choice is a spending decision. A run can be
    pinned to the cheap tier without rewriting the routing table, which keeps
    the table describing the *design* while the run describes the budget.
    """

    def __init__(self, *, allowed: frozenset[Tier] | None = None) -> None:
        self.allowed = allowed or frozenset(Tier)
        if not self.allowed:
            raise ValueError("at least one tier must be allowed")

    def select(self, *, mode: Mode, attempt: int = 0) -> Tier:
        tier = STATIC_ROUTES.get((mode, attempt))
        if tier is None:
            # Unrouted (mode, attempt) falls back to the mode's attempt-0 tier
            # rather than to a default, so a new attempt index cannot silently
            # promote a cheap mode to the strong tier.
            tier = STATIC_ROUTES.get((mode, 0), Tier.CHEAP)
        return self._downgrade(tier)

    def _downgrade(self, tier: Tier) -> Tier:
        """Pick the most capable allowed tier at or below `tier`."""
        for candidate in (tier, Tier.MID, Tier.CHEAP):
            if candidate in self.allowed:
                return candidate
        return next(iter(self.allowed))


class CircuitBreaker:
    """Sheds a tier that is failing, per the plan's "a stalled sampler pool is
    a throughput bug, not just an error".

    Deliberately trips on consecutive failures rather than a rate: a rate
    needs a window long enough to be statistically meaningful, and by then the
    sampler has been stalled for that whole window.
    """

    def __init__(self, *, threshold: int = 3, cooldown_s: float = 30.0) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._consecutive: dict[Tier, int] = {}
        self._opened_at: dict[Tier, float] = {}

    def record(self, tier: Tier, *, ok: bool) -> None:
        if ok:
            self._consecutive.pop(tier, None)
            self._opened_at.pop(tier, None)
            return
        count = self._consecutive.get(tier, 0) + 1
        self._consecutive[tier] = count
        if count >= self.threshold:
            self._opened_at[tier] = time.monotonic()

    def is_open(self, tier: Tier) -> bool:
        opened = self._opened_at.get(tier)
        if opened is None:
            return False
        if time.monotonic() - opened >= self.cooldown_s:
            # Half-open: let one request through to test the water.
            del self._opened_at[tier]
            self._consecutive[tier] = self.threshold - 1
            return False
        return True

    def shed(self, tier: Tier, *, allowed: frozenset[Tier]) -> Tier | None:
        """A working tier to use instead, or None if everything is open."""
        order = [tier] + [t for t in (Tier.MID, Tier.CHEAP, Tier.STRONG) if t is not tier]
        for candidate in order:
            if candidate in allowed and not self.is_open(candidate):
                return candidate
        return None
