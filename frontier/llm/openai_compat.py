"""A second `Adapter` implementation, for OpenAI-compatible providers.

`frontier.llm.adapter` said multi-provider would be "a second implementation
of `Adapter`, not more design here". This is that: xAI, Moonshot, DeepSeek,
Together, Groq and OpenRouter all expose the same `/chat/completions` shape,
so one client covers them by varying `base_url` and `model`.

Two things differ from Anthropic in ways that matter to correctness rather
than style, and both are handled here rather than pushed onto callers:

**Cached tokens are already inside `prompt_tokens`.** Anthropic reports
`input_tokens` and `cache_read_input_tokens` as disjoint counts; the OpenAI
shape reports one `prompt_tokens` total with `prompt_tokens_details.cached_tokens`
as a *subset* of it. Passing that through unchanged would bill the cached
portion twice -- once at the fresh rate and once at the cached rate -- so it
is subtracted out when building `Usage`.

**There is no cache breakpoint to place.** Anthropic caching is explicit
(`cache_control` on the stable prefix, which is what M1's 95.9% hit rate was
built on); these providers cache automatically or not at all. The prefix is
still sent first so an automatic cache has the best chance of hitting, but
nothing here claims a cacheable prefix, and `count_prefix_tokens` says so.
"""

from __future__ import annotations

import decimal
import os
import time
from typing import Any

from frontier.llm.adapter import AdapterError, Proposal, RateLimited, RefusalError, TruncatedResponse
from frontier.llm.pricing import PRICE_TABLE_VERSION, Usage, cost_of
from frontier.llm.prompt import PromptParts
from frontier.llm.routing import Mode, Tier
from frontier.store import content_hash

# Providers this has been given a base URL for. Anything else can still be
# used by passing `base_url` explicitly -- this is a convenience, not a
# whitelist.
PROVIDER_BASE_URLS: dict[str, str] = {
    "xai": "https://api.x.ai/v1",
    "moonshot": "https://api.moonshot.ai/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

PROVIDER_KEY_ENVS: dict[str, str] = {
    "xai": "XAI_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

# HTTP statuses worth another attempt on a different tier or later, as
# distinct from a malformed request that will fail identically every time.
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def usage_from_openai(payload: dict[str, Any]) -> Usage:
    """Map an OpenAI-shaped `usage` object onto our Anthropic-shaped one.

    Two subset/superset traps, both silent if got wrong:

    `cached_tokens` is a *subset* of `prompt_tokens`, so the fresh count is
    the difference. Clamped at zero -- a provider reporting more cached than
    total is wrong, but a negative token count would flow into `cost_of` and
    produce a negative cost, which is worse than being slightly off.

    `reasoning_tokens` is billed as output, but whether it is already inside
    `completion_tokens` differs by provider -- and guessing wrong is a 2x
    error on the term that dominates cost. Both were measured, not assumed:

        grok-4.5    prompt=235 completion=60  reasoning=96  total=391
        deepseek    prompt=25  completion=119 reasoning=110 total=144

    On xAI 235+60+96 == 391, so the three are disjoint and reasoning must be
    added. On DeepSeek 25+119 == 144 already, so reasoning is a *subset* of
    completion and adding it would double-count.

    So `total_tokens` decides it rather than a table of provider names: the
    payload states its own convention, and a provider that changes theirs is
    followed automatically instead of silently mis-billed. When the total is
    missing or reconciles with neither, reasoning is added -- over-reporting
    stops a run early, under-reporting overruns the budget.
    """
    prompt_tokens = int(payload.get("prompt_tokens") or 0)
    completion_tokens = int(payload.get("completion_tokens") or 0)
    total_tokens = int(payload.get("total_tokens") or 0)
    prompt_details = payload.get("prompt_tokens_details") or {}
    completion_details = payload.get("completion_tokens_details") or {}
    # DeepSeek also reports the cache split as top-level
    # `prompt_cache_hit_tokens`, and its docs define prompt_tokens as
    # hit + miss, so the same subtraction holds either way. Reading only the
    # nested field on a provider that omits it would score every request as a
    # total cache miss and bill a 1/50 discount at full price.
    cached = int(prompt_details.get("cached_tokens") or payload.get("prompt_cache_hit_tokens") or 0)
    reasoning = int(completion_details.get("reasoning_tokens") or 0)

    reasoning_already_counted = bool(reasoning) and total_tokens == prompt_tokens + completion_tokens
    output_tokens = completion_tokens if reasoning_already_counted else completion_tokens + reasoning

    return Usage(
        input_tokens=max(0, prompt_tokens - cached),
        output_tokens=output_tokens,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=min(cached, prompt_tokens),
    )


# xAI reports `cost_in_usd_ticks` alongside usage. Calibrated against our own
# price table on two requests of very different shapes: the implied rate came
# out at 1.081e-10 and 1.013e-10 USD per tick, and the closer agreement on the
# larger, output-dominated sample is the one to trust. So one tick is 1e-10 USD.
_USD_PER_TICK = decimal.Decimal(1) / decimal.Decimal(10**10)


def provider_reported_cost(usage_payload: dict[str, Any]) -> decimal.Decimal | None:
    """The provider's own figure for what a request cost, if it gave one.

    Preferred over `cost_of` wherever available: it is authoritative, it
    cannot drift out of date the way a hand-maintained price table does, and
    it sidesteps having to model each provider's cache and long-context
    tiering exactly. `None` when the provider says nothing, which is when
    the price table earns its keep.
    """
    ticks = usage_payload.get("cost_in_usd_ticks")
    if ticks is None:
        return None
    try:
        return (decimal.Decimal(int(ticks)) * _USD_PER_TICK).quantize(decimal.Decimal("0.000001"))
    except (TypeError, ValueError, ArithmeticError):
        return None


class OpenAICompatibleAdapter:
    """One client for every provider speaking `/chat/completions`.

    `models` maps each tier to a model id. Passing a single `model` points
    every tier at it, which is not a degenerate case: it turns the bandit
    into a pure *mode* selector, which is a cleaner experiment than varying
    model and mode together.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        models: dict[Tier, str] | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 2048,
        timeout_s: float = 300.0,
        client: Any = None,
    ) -> None:
        if models is None:
            if model is None:
                raise ValueError("OpenAICompatibleAdapter needs either `model` or `models`")
            models = dict.fromkeys(Tier, model)
        self.models = models

        if base_url is None:
            if provider is None:
                raise ValueError("OpenAICompatibleAdapter needs either `base_url` or a known `provider`")
            try:
                base_url = PROVIDER_BASE_URLS[provider]
            except KeyError:
                raise ValueError(
                    f"unknown provider {provider!r}; pass base_url explicitly, "
                    f"or use one of: {', '.join(sorted(PROVIDER_BASE_URLS))}"
                ) from None
        self.base_url = base_url.rstrip("/")

        if api_key is None and provider is not None:
            api_key = os.environ.get(PROVIDER_KEY_ENVS.get(provider, ""))
        if not api_key and client is None:
            env = PROVIDER_KEY_ENVS.get(provider or "", "the provider's API key variable")
            raise ValueError(f"no API key for {provider or base_url}; set {env}")
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self._client = client

    def _http(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    def model_for(self, tier: Tier) -> str:
        """Which model this adapter uses for `tier`. Read by `run.py` when
        recording an action, so a non-Anthropic run does not record an
        Anthropic model name."""
        return self.models[tier]

    def maximum_request_cost(self, parts: PromptParts, tier: Tier) -> decimal.Decimal:
        return cost_of(
            self.model_for(tier),
            Usage(input_tokens=len(parts.stable_text) + len(parts.volatile_text), output_tokens=self.max_tokens),
        )

    def body_for(self, *, parts: PromptParts, tier: Tier) -> dict[str, Any]:
        """Pure, so the request shape can be asserted without a network call.

        The stable prefix goes in the system message and the volatile part in
        the user message -- the same split Anthropic caching uses, kept even
        though nothing here marks a breakpoint, because providers that cache
        automatically do it on a longest-common-prefix basis.
        """
        return {
            "model": self.models[tier],
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": parts.stable_text},
                {"role": "user", "content": parts.volatile_text},
            ],
        }

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        body = self.body_for(parts=parts, tier=tier)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        started = time.monotonic()

        try:
            response = await self._http().post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        except Exception as exc:
            # Connection-level failures are all retryable by nature: nothing
            # about the request has been shown to be wrong.
            raise RateLimited(f"{type(exc).__name__}: {exc}") from exc

        if response.status_code in _RETRYABLE_STATUS:
            raise RateLimited(f"HTTP {response.status_code}: {response.text[:200]}")
        if response.status_code >= 400:
            raise AdapterError(f"HTTP {response.status_code}: {response.text[:200]}")

        latency = time.monotonic() - started
        try:
            payload = response.json()
        except Exception as exc:
            raise AdapterError(f"response was not JSON: {response.text[:200]}") from exc

        choices = payload.get("choices") or []
        if not choices:
            raise AdapterError(f"response carried no choices: {str(payload)[:200]}")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        text = (choice.get("message") or {}).get("content") or ""

        if finish_reason == "content_filter":
            # The provider declined. Same handling as an Anthropic refusal:
            # its own type, so it is neither counted as a candidate nor
            # retried on a tier that will decide identically.
            raise RefusalError(f"{payload.get('model', self.models[tier])} declined this request")
        if finish_reason == "length":
            # Caught here rather than left for the patcher: a truncated
            # SEARCH/REPLACE block is unusable, and discovering that at the
            # gate makes it look like a formatting failure by the model
            # instead of a max_tokens setting that is too low.
            raise TruncatedResponse(
                f"reply hit max_tokens={self.max_tokens} and stopped mid-reply; raise --max-tokens "
                f"(models that rewrite whole files need roughly 2x the program length)"
            )
        if not text.strip():
            raise AdapterError(f"response carried no text (finish_reason={finish_reason!r})")

        model = payload.get("model") or self.models[tier]
        usage_payload = payload.get("usage") or {}
        usage = usage_from_openai(usage_payload)
        # The provider's own number wins when it gives one; the price table
        # is the fallback for providers that report tokens only.
        cost = provider_reported_cost(usage_payload)
        if cost is None:
            cost = cost_of(model, usage)

        return Proposal(
            text=text,
            model=model,
            usage=usage,
            cost_usd=cost,
            price_table_version=PRICE_TABLE_VERSION,
            stop_reason=finish_reason,
            request_id=response.headers.get("x-request-id"),
            latency_s=latency,
            prompt_hash=content_hash(parts.stable_text.encode() + parts.volatile_text.encode()),
            response_hash=content_hash(text.encode()),
        )

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        """Zero, meaning "no cacheable prefix is claimed".

        Anthropic exposes a free token-counting endpoint and an explicit
        cache breakpoint, which is what makes M1's preflight meaningful.
        Neither is available here, and returning an estimate would put a
        made-up number into a report whose whole purpose is measurement.
        """
        return 0

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()
