"""Provider-agnostic sampling, with one Anthropic implementation.

The three tiers do not accept the same request shape, and this is the module
that knows it. A single shared kwargs dict would 400 on at least one of them:

  claude-haiku-4-5   `effort` is rejected outright. Thinking, if used at all,
                     takes the older `budget_tokens` form. 64K max output.
  claude-sonnet-5    Adaptive thinking on by default; `effort` low..max.
  claude-opus-5      Adaptive thinking on by default; `effort` low..max.
                     `thinking: disabled` is accepted only at effort `high`
                     or below -- and is avoided here anyway, because with
                     thinking off this model sometimes leaks `<thinking>`
                     tags into the visible response, and a leaked tag inside
                     a SEARCH/REPLACE reply corrupts the patch.

`temperature`, `top_p`, and `top_k` are rejected by Opus 5 and Sonnet 5 and
are never sent to any tier. Steering is prompt-side and via `effort`.
"""

from __future__ import annotations

import dataclasses
import decimal
import time
from typing import Any, Protocol

from frontier.llm.pricing import PRICE_TABLE_VERSION, Usage, cost_of
from frontier.llm.prompt import PromptParts
from frontier.llm.routing import TIER_MODELS, Mode, Tier
from frontier.store import content_hash


@dataclasses.dataclass(frozen=True, slots=True)
class Proposal:
    text: str
    model: str
    usage: Usage
    cost_usd: decimal.Decimal
    price_table_version: str
    stop_reason: str | None
    request_id: str | None
    latency_s: float
    prompt_hash: str
    response_hash: str

    @property
    def cache_read_tokens(self) -> int:
        return self.usage.cache_read_input_tokens


class AdapterError(Exception):
    pass


class RefusalError(AdapterError):
    """`stop_reason: "refusal"` -- an HTTP 200 with empty content.

    Its own type because it must not be counted as a candidate and must not
    be retried on the same tier: the classifier will decide the same way
    again.
    """


class RateLimited(AdapterError):
    pass


class TruncatedResponse(AdapterError):
    """The reply hit `max_tokens` and stopped mid-sentence.

    Its own type because it is neither a provider fault nor a usable reply,
    and because it was silently expensive: a truncated SEARCH/REPLACE block
    has no closing marker, so the patcher rejects it as malformed and the
    call is written off. On a real grok-4.5 run that was 36 of 115 samples
    -- and the truncated ones were the *long* ones, so roughly half the
    run's spend bought nothing.

    Not retryable on the same settings: the identical request will truncate
    identically. Raising it surfaces the cause (max_tokens too low for a
    model that rewrites whole files) instead of leaving it to look like a
    model that cannot follow the patch format.
    """


class Adapter(Protocol):
    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal: ...

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int: ...


def _request_body(*, model: str, parts: PromptParts, max_tokens: int) -> dict[str, Any]:
    """The shared skeleton. Per-tier differences are applied by the shaper."""
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [
            {
                "type": "text",
                "text": parts.stable_text,
                # The one breakpoint. Everything before it is byte-identical
                # across every request for this task; everything after varies.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": parts.volatile_text}],
    }


def shape_request(*, tier: Tier, parts: PromptParts, max_tokens: int, effort: str = "medium") -> dict[str, Any]:
    """Build a request body valid for this specific tier.

    Kept as a pure function so the per-tier differences can be asserted
    without a network call -- a 400 discovered in a live run is an expensive
    way to learn that `effort` is not accepted on Haiku.
    """
    model = TIER_MODELS[tier]
    body = _request_body(model=model, parts=parts, max_tokens=max_tokens)

    if tier is Tier.CHEAP:
        # No `effort` (400 on Haiku 4.5) and no thinking config: a mechanical
        # SEARCH/REPLACE edit is not what thinking budget buys.
        return body

    # Sonnet 5 and Opus 5: adaptive thinking is on by default and is left on.
    # `effort` is the knob that actually controls spend here, and it does not
    # cross a cache boundary the way switching models would.
    body["output_config"] = {"effort": effort}
    return body


class AnthropicAdapter:
    """One concrete provider. Multi-provider is a second implementation of
    `Adapter`, not more design here -- and each provider added is another
    prompt-cache domain, which cuts against the cache hit rate M1 has to
    demonstrate."""

    def __init__(
        self,
        *,
        client: Any = None,
        max_tokens: int = 2048,
        effort: str = "medium",
        api_key: str | None = None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()
        self.client = client
        # Small on purpose. A SEARCH/REPLACE edit is a few hundred tokens, and
        # output is the dominant cost on every tier -- a generous ceiling here
        # buys nothing and invites rambling.
        self.max_tokens = max_tokens
        self.effort = effort

    def model_for(self, tier: Tier) -> str:
        return TIER_MODELS[tier]

    def maximum_request_cost(self, parts: PromptParts, tier: Tier) -> decimal.Decimal:
        # One character per token is deliberately conservative for input;
        # output is bounded mechanically by max_tokens.
        return cost_of(
            self.model_for(tier),
            Usage(input_tokens=len(parts.stable_text) + len(parts.volatile_text), output_tokens=self.max_tokens),
        )

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        body = shape_request(tier=tier, parts=parts, max_tokens=self.max_tokens, effort=self.effort)
        started = time.monotonic()

        try:
            response = await self.client.messages.create(**body)
        except Exception as exc:
            if type(exc).__name__ in {"RateLimitError", "InternalServerError", "APIConnectionError"}:
                raise RateLimited(str(exc)) from exc
            raise AdapterError(f"{type(exc).__name__}: {exc}") from exc

        latency = time.monotonic() - started
        stop_reason = getattr(response, "stop_reason", None)

        # Check stop_reason before touching content: a refusal is an HTTP 200
        # whose content list is empty, so indexing it first would crash.
        if stop_reason == "refusal":
            raise RefusalError(f"{response.model} declined this request")
        if stop_reason == "max_tokens":
            raise TruncatedResponse(f"reply hit max_tokens={self.max_tokens} and stopped mid-reply; raise --max-tokens")

        text = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
        usage = Usage.from_api(response.usage)

        return Proposal(
            text=text,
            model=response.model,
            usage=usage,
            cost_usd=cost_of(response.model, usage),
            price_table_version=PRICE_TABLE_VERSION,
            stop_reason=stop_reason,
            request_id=getattr(response, "_request_id", None),
            latency_s=latency,
            prompt_hash=content_hash(parts.stable_text.encode() + parts.volatile_text.encode()),
            response_hash=content_hash(text.encode()),
        )

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        """Measure the cacheable prefix. Free, and the basis of the preflight.

        Never estimated locally: tiktoken is the wrong tokenizer for Claude,
        and the number this preflight gates on has to be the real one.
        """
        response = await self.client.messages.count_tokens(
            model=TIER_MODELS[tier],
            system=[{"type": "text", "text": parts.stable_text}],
            messages=[{"role": "user", "content": "x"}],
        )
        return int(response.input_tokens)
