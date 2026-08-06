"""The minimum cacheable prefix, and the preflight that enforces it.

A prefix shorter than its model's minimum does not cache, and says nothing
about it: no error, no warning, just `cache_creation_input_tokens: 0` and
full price on every request forever. The milestone's own criterion
(`cache_read_input_tokens > 0` from the second sample onward) would fail with
no diagnostic pointing at the cause.

Worse, the minimums are not monotonic with model capability -- Haiku 4.5,
the highest-volume and cheapest tier, has the *strictest* floor of the three.
The intuition that a smaller model is more forgiving is exactly backwards.

So this is checked before a run starts rather than asserted in a test after
one. A run that cannot cache should refuse to begin, not discover it at the
end of a hundred uncached samples.
"""

from __future__ import annotations

import dataclasses

from frontier.llm.routing import TIER_MODELS, Tier

MIN_CACHEABLE_PREFIX: dict[str, int] = {
    "claude-opus-5": 512,
    "claude-sonnet-5": 1024,
    "claude-haiku-4-5": 4096,
}


@dataclasses.dataclass(frozen=True, slots=True)
class PrefixCheck:
    tier: Tier
    model: str
    tokens: int
    minimum: int

    @property
    def ok(self) -> bool:
        return self.tokens >= self.minimum

    def describe(self) -> str:
        verdict = "ok" if self.ok else f"TOO SHORT by {self.minimum - self.tokens}"
        return f"  {self.model:<20} prefix={self.tokens:>6} min={self.minimum:>6}  {verdict}"


class PrefixTooShortError(RuntimeError):
    """Raised at startup, before any spend."""


def minimum_for(tier: Tier) -> int:
    model = TIER_MODELS[tier]
    try:
        return MIN_CACHEABLE_PREFIX[model]
    except KeyError:
        raise KeyError(
            f"no cache minimum recorded for {model!r}; add it rather than assuming the prefix caches"
        ) from None


def evaluate_checks(checks: list[PrefixCheck]) -> None:
    failing = [c for c in checks if not c.ok]
    if not failing:
        return
    detail = "\n".join(c.describe() for c in checks)
    worst = min(failing, key=lambda c: c.tokens - c.minimum)
    raise PrefixTooShortError(
        "the cacheable prefix is below the minimum for at least one routed tier, "
        "so those requests would silently never cache:\n"
        f"{detail}\n\n"
        f"Either lengthen the stable prefix by at least {worst.minimum - worst.tokens} tokens, "
        f"or stop routing to {worst.model}."
    )
