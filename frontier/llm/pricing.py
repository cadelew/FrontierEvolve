"""Token pricing.

Cost is computed from the API's own `usage` fields and never from a local
tokenizer estimate -- tiktoken is OpenAI's tokenizer and is simply wrong for
Claude, and even a correct estimate would drift from what is billed.

The raw usage dict is stored on the `action` row next to
`PRICE_TABLE_VERSION`, so if this table turns out to be wrong every
historical cost can be recomputed from durable data rather than lost.
"""

from __future__ import annotations

import dataclasses
import decimal
import re

PRICE_TABLE_VERSION = "2026-08-05"

_MILLION = decimal.Decimal(1_000_000)

# Cache writes cost more than fresh input and cache reads cost far less.
# 5-minute TTL is what we use; the 1-hour TTL writes at 2x instead.
_CACHE_WRITE_MULTIPLIER = decimal.Decimal("1.25")
_CACHE_READ_MULTIPLIER = decimal.Decimal("0.10")


@dataclasses.dataclass(frozen=True, slots=True)
class Prices:
    """USD per million tokens."""

    input: decimal.Decimal
    output: decimal.Decimal


PRICES: dict[str, Prices] = {
    "claude-opus-5": Prices(input=decimal.Decimal("5.00"), output=decimal.Decimal("25.00")),
    # Sonnet 5 has introductory pricing of $2/$10 through 2026-08-31. The
    # standard rate is used here deliberately: for a budget governor,
    # over-estimating spend fails safe and under-estimating does not.
    "claude-sonnet-5": Prices(input=decimal.Decimal("3.00"), output=decimal.Decimal("15.00")),
    "claude-haiku-4-5": Prices(input=decimal.Decimal("1.00"), output=decimal.Decimal("5.00")),
}


@dataclasses.dataclass(frozen=True, slots=True)
class Usage:
    """Token counts exactly as the API reports them."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def to_json_dict(self) -> dict[str, int]:
        return dataclasses.asdict(self)

    @classmethod
    def from_api(cls, usage: object) -> Usage:
        """Read an SDK usage object without assuming every field is present.

        Cache fields are absent on responses that did not involve the cache,
        and `getattr` with a default is the difference between a missing
        attribute and a crash mid-run.
        """
        return cls(
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cache_creation_input_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        )


class UnknownModelError(KeyError):
    """Raised rather than guessing. A silently-zero cost would let a run
    exceed its budget without the governor ever noticing."""


# Requests name an alias (`claude-haiku-4-5`) but responses come back with the
# dated snapshot it resolved to (`claude-haiku-4-5-20251001`). Pricing is per
# alias, so the suffix is stripped before lookup -- otherwise every real
# response would price as an unknown model.
_DATE_SUFFIX = re.compile(r"-\d{8}$")


def canonical_model(model: str) -> str:
    return _DATE_SUFFIX.sub("", model)


def cost_of(model: str, usage: Usage) -> decimal.Decimal:
    try:
        prices = PRICES[canonical_model(model)]
    except KeyError:
        raise UnknownModelError(
            f"no price for model {model!r}; add it to PRICES rather than letting its cost read as zero"
        ) from None

    fresh_input = decimal.Decimal(usage.input_tokens) * prices.input
    cache_write = decimal.Decimal(usage.cache_creation_input_tokens) * prices.input * _CACHE_WRITE_MULTIPLIER
    cache_read = decimal.Decimal(usage.cache_read_input_tokens) * prices.input * _CACHE_READ_MULTIPLIER
    output = decimal.Decimal(usage.output_tokens) * prices.output

    return ((fresh_input + cache_write + cache_read + output) / _MILLION).quantize(decimal.Decimal("0.000001"))
