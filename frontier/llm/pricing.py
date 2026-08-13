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
    # What a cache read costs as a fraction of the fresh input price.
    # Anthropic's 0.10 is the default; other providers differ and quoting
    # their number here is the difference between a budget governor that
    # tracks reality and one that flatters it.
    cache_read_multiplier: decimal.Decimal = _CACHE_READ_MULTIPLIER
    # Some providers charge more above a context threshold (xAI doubles at
    # 200k). `cost_of` refuses rather than silently under-counting when a
    # request crosses it. None means no such tier.
    long_context_threshold: int | None = None


PRICES: dict[str, Prices] = {
    "claude-opus-5": Prices(input=decimal.Decimal("5.00"), output=decimal.Decimal("25.00")),
    # Sonnet 5 has introductory pricing of $2/$10 through 2026-08-31. The
    # standard rate is used here deliberately: for a budget governor,
    # over-estimating spend fails safe and under-estimating does not.
    "claude-sonnet-5": Prices(input=decimal.Decimal("3.00"), output=decimal.Decimal("15.00")),
    "claude-haiku-4-5": Prices(input=decimal.Decimal("1.00"), output=decimal.Decimal("5.00")),
    # xAI, from https://docs.x.ai/docs/models. Cached input is $0.50 against
    # $2.00 fresh, so the cache-read multiplier is 0.25 rather than
    # Anthropic's 0.10. Both prices double at 200k tokens, which this table
    # cannot express -- hence the threshold, which makes the run fail loudly
    # instead of under-reporting.
    "grok-4.5": Prices(
        input=decimal.Decimal("2.00"),
        output=decimal.Decimal("6.00"),
        cache_read_multiplier=decimal.Decimal("0.25"),
        long_context_threshold=200_000,
    ),
    # DeepSeek, from their published model table. `input` is the cache-MISS
    # rate, which is what an uncached token actually bills at; the cache-hit
    # rate is expressed as the multiplier, the same convention as above.
    #
    # Their cache discount is far steeper than anyone else's -- $0.0028
    # against $0.14 is 1/50, where Anthropic is 1/10 -- which makes the
    # stable-prefix layout worth proportionally more here than it was on
    # Claude. No long-context tier: the table quotes one rate across the
    # full 1M window, so there is no threshold to refuse at.
    #
    # Both models default to *thinking* mode, and reasoning tokens bill as
    # output. `usage_from_openai` already folds `reasoning_tokens` into
    # output, so that is counted rather than silently free.
    "deepseek-v4-flash": Prices(
        input=decimal.Decimal("0.14"),
        output=decimal.Decimal("0.28"),
        cache_read_multiplier=decimal.Decimal("0.02"),
    ),
    # 0.003625/0.435 is 1/120; rounded up in the sixth place because for a
    # budget governor over-estimating fails safe and under-estimating does not.
    "deepseek-v4-pro": Prices(
        input=decimal.Decimal("0.435"),
        output=decimal.Decimal("0.87"),
        cache_read_multiplier=decimal.Decimal("0.008334"),
    ),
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

    if prices.long_context_threshold is not None:
        billed_input = usage.input_tokens + usage.cache_creation_input_tokens + usage.cache_read_input_tokens
        if billed_input >= prices.long_context_threshold:
            raise UnknownModelError(
                f"{model!r} prices differ above {prices.long_context_threshold} input tokens and this "
                f"request used {billed_input}; add the long-context rate to PRICES rather than "
                "billing it at the short-context one"
            )

    fresh_input = decimal.Decimal(usage.input_tokens) * prices.input
    cache_write = decimal.Decimal(usage.cache_creation_input_tokens) * prices.input * _CACHE_WRITE_MULTIPLIER
    cache_read = decimal.Decimal(usage.cache_read_input_tokens) * prices.input * prices.cache_read_multiplier
    output = decimal.Decimal(usage.output_tokens) * prices.output

    return ((fresh_input + cache_write + cache_read + output) / _MILLION).quantize(decimal.Decimal("0.000001"))
