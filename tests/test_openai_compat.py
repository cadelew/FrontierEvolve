"""The OpenAI-compatible adapter, against a fake transport.

No network: `client=` takes anything with an async `post`, so the request
shape, the usage mapping and the error classification are all assertable
without a key or a provider. The usage mapping is the part most worth
pinning -- getting it wrong bills silently rather than failing.
"""

import decimal

import pytest

from frontier.llm.adapter import AdapterError, RateLimited, RefusalError, TruncatedResponse
from frontier.llm.openai_compat import OpenAICompatibleAdapter, provider_reported_cost, usage_from_openai
from frontier.llm.pricing import UnknownModelError, cost_of
from frontier.llm.prompt import PromptParts
from frontier.llm.routing import Mode, Tier

PARTS = PromptParts(stable=("system rules",), volatile=("the program",))


class _FakeResponse:
    def __init__(self, payload, status_code=200, text="", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class _FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def post(self, url, json, headers):
        self.calls.append({"url": url, "json": json, "headers": headers})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _ok_payload(**overrides):
    payload = {
        "model": "grok-4.5",
        "choices": [{"finish_reason": "stop", "message": {"content": "SEARCH/REPLACE block"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    }
    payload.update(overrides)
    return payload


def _adapter(response, **kw):
    return OpenAICompatibleAdapter(model="grok-4.5", provider="xai", client=_FakeClient(response), **kw)


# -- usage mapping: the double-billing trap ------------------------------------


def test_cached_tokens_are_subtracted_from_the_fresh_input_count():
    """`cached_tokens` is a *subset* of `prompt_tokens` in the OpenAI shape,
    unlike Anthropic's disjoint counts. Passing it through unchanged would
    bill the cached portion twice."""
    usage = usage_from_openai(
        {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 800}}
    )
    assert usage.input_tokens == 200
    assert usage.cache_read_input_tokens == 800
    assert usage.input_tokens + usage.cache_read_input_tokens == 1000


def test_usage_maps_cleanly_with_no_cache_details():
    usage = usage_from_openai({"prompt_tokens": 300, "completion_tokens": 40})
    assert usage.input_tokens == 300
    assert usage.cache_read_input_tokens == 0
    assert usage.output_tokens == 40


def test_usage_never_goes_negative_on_an_inconsistent_provider():
    """More cached than total is the provider being wrong; a negative token
    count would flow into cost_of and produce a negative cost, which is a
    worse failure than being slightly off."""
    usage = usage_from_openai(
        {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 500}}
    )
    assert usage.input_tokens == 0
    assert usage.cache_read_input_tokens == 100


def test_a_cached_request_costs_less_than_an_uncached_one():
    fresh = usage_from_openai({"prompt_tokens": 1000, "completion_tokens": 100})
    cached = usage_from_openai(
        {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 900}}
    )
    assert cost_of("grok-4.5", cached) < cost_of("grok-4.5", fresh)


# -- pricing guards ------------------------------------------------------------


def test_grok_uses_its_own_cache_read_multiplier_not_anthropics():
    """xAI charges $0.50 against $2.00 fresh (0.25), where Anthropic charges
    0.10. Using Anthropic's number here would under-report every cached
    request."""
    usage = usage_from_openai(
        {"prompt_tokens": 100_000, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 100_000}}
    )
    # 100k * $2.00 * 0.25 / 1e6. At Anthropic's 0.10 this would read $0.02,
    # so the assertion distinguishes the two multipliers rather than merely
    # confirming a number.
    assert cost_of("grok-4.5", usage) == decimal.Decimal("0.050000")


def test_a_long_context_request_refuses_rather_than_underbilling():
    """xAI doubles both rates at 200k tokens and PRICES cannot express that,
    so the run must fail loudly instead of quietly billing at half rate."""
    usage = usage_from_openai({"prompt_tokens": 250_000, "completion_tokens": 10})
    with pytest.raises(UnknownModelError, match="differ above"):
        cost_of("grok-4.5", usage)


# -- request shape -------------------------------------------------------------


def test_the_stable_prefix_leads_so_automatic_caching_can_hit():
    adapter = _adapter(_FakeResponse(_ok_payload()))
    body = adapter.body_for(parts=PARTS, tier=Tier.CHEAP)
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"] == "system rules"
    assert body["messages"][1]["content"] == "the program"
    assert body["model"] == "grok-4.5"


def test_a_single_model_covers_every_tier():
    """Not a degenerate case: it turns the bandit into a pure mode selector."""
    adapter = _adapter(_FakeResponse(_ok_payload()))
    assert {adapter.body_for(parts=PARTS, tier=t)["model"] for t in Tier} == {"grok-4.5"}


async def test_a_successful_proposal_carries_cost_and_hashes():
    client = _FakeClient(_FakeResponse(_ok_payload(), headers={"x-request-id": "req-1"}))
    adapter = OpenAICompatibleAdapter(model="grok-4.5", provider="xai", client=client)
    proposal = await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)

    assert proposal.text == "SEARCH/REPLACE block"
    assert proposal.model == "grok-4.5"
    assert proposal.cost_usd > 0
    assert proposal.request_id == "req-1"
    assert proposal.prompt_hash and proposal.response_hash
    assert client.calls[0]["url"] == "https://api.x.ai/v1/chat/completions"
    assert client.calls[0]["headers"]["Authorization"].startswith("Bearer ")


# -- error classification ------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_retryable_statuses_raise_rate_limited(status):
    adapter = _adapter(_FakeResponse(None, status_code=status, text="slow down"))
    with pytest.raises(RateLimited):
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)


async def test_a_bad_request_is_not_retryable():
    """A 400 will fail identically next time; treating it as rate limiting
    would spin the sampler against a broken request."""
    adapter = _adapter(_FakeResponse(None, status_code=400, text="bad model"))
    with pytest.raises(AdapterError) as excinfo:
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)
    assert not isinstance(excinfo.value, RateLimited)


async def test_a_content_filter_is_a_refusal_not_an_error():
    payload = _ok_payload(choices=[{"finish_reason": "content_filter", "message": {"content": ""}}])
    adapter = _adapter(_FakeResponse(payload))
    with pytest.raises(RefusalError):
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)


async def test_a_connection_failure_is_retryable():
    adapter = _adapter(ConnectionError("dns"))
    with pytest.raises(RateLimited):
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)


async def test_an_empty_completion_is_an_error_not_a_silent_empty_candidate():
    payload = _ok_payload(choices=[{"finish_reason": "length", "message": {"content": "   "}}])
    adapter = _adapter(_FakeResponse(payload))
    with pytest.raises(AdapterError):
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)


# -- construction --------------------------------------------------------------


def test_an_unknown_provider_names_the_known_ones():
    with pytest.raises(ValueError, match="unknown provider"):
        OpenAICompatibleAdapter(model="m", provider="nope", client=object())


def test_a_missing_model_is_refused():
    with pytest.raises(ValueError, match="`model` or `models`"):
        OpenAICompatibleAdapter(provider="xai", client=object())


# -- reasoning tokens and provider-reported cost -------------------------------


def test_reasoning_tokens_are_added_to_output_not_ignored():
    """Measured against a real grok-4.5 reply: prompt=235, completion=60,
    reasoning=96, total=391. 235+60+96 == 391, so reasoning sits *outside*
    completion_tokens and is billed. Reading completion_tokens alone
    undercounts output on exactly the models where output dominates cost."""
    usage = usage_from_openai(
        {
            "prompt_tokens": 235,
            "completion_tokens": 60,
            "total_tokens": 391,
            "prompt_tokens_details": {"cached_tokens": 128},
            "completion_tokens_details": {"reasoning_tokens": 96},
        }
    )
    assert usage.output_tokens == 156
    assert usage.input_tokens == 107
    assert usage.input_tokens + usage.cache_read_input_tokens + usage.output_tokens == 391


def test_reasoning_tokens_are_not_double_counted_when_the_provider_includes_them():
    """Measured against a real deepseek-v4-pro reply: prompt=25,
    completion=119, reasoning=110, total=144. Here 25+119 == 144 *already*,
    so reasoning is a subset of completion and adding it would bill 229
    output tokens where DeepSeek charges for 119 -- a 2x error on the term
    that dominates cost. The opposite convention from xAI, on the same
    OpenAI-shaped field."""
    usage = usage_from_openai(
        {
            "prompt_tokens": 25,
            "completion_tokens": 119,
            "total_tokens": 144,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 110},
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 25,
        }
    )
    assert usage.output_tokens == 119
    assert usage.input_tokens == 25


def test_an_absent_total_falls_back_to_over_reporting():
    """Without `total_tokens` the convention cannot be determined. Adding
    reasoning stops a run early; omitting it overruns the budget."""
    usage = usage_from_openai(
        {
            "prompt_tokens": 25,
            "completion_tokens": 119,
            "completion_tokens_details": {"reasoning_tokens": 110},
        }
    )
    assert usage.output_tokens == 229


def test_the_cache_split_is_read_from_deepseeks_top_level_field():
    """A provider that reports only `prompt_cache_hit_tokens` and omits the
    nested `cached_tokens` would otherwise score as a total cache miss, and
    DeepSeek's cache costs 1/50 of fresh input."""
    usage = usage_from_openai(
        {"prompt_tokens": 6000, "completion_tokens": 100, "prompt_cache_hit_tokens": 5800}
    )
    assert usage.cache_read_input_tokens == 5800
    assert usage.input_tokens == 200


def test_a_reasoning_heavy_reply_costs_more_than_its_completion_alone_suggests():
    quiet = usage_from_openai({"prompt_tokens": 100, "completion_tokens": 50})
    thinking = usage_from_openai(
        {"prompt_tokens": 100, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 5000}}
    )
    assert cost_of("grok-4.5", thinking) > cost_of("grok-4.5", quiet) * 10


def test_provider_reported_cost_is_read_in_usd():
    """One tick is 1e-10 USD, calibrated against our price table on two
    real requests."""
    assert provider_reported_cost({"cost_in_usd_ticks": 19604000}) == decimal.Decimal("0.001960")


def test_provider_reported_cost_is_none_when_absent():
    assert provider_reported_cost({"prompt_tokens": 10}) is None


def test_provider_reported_cost_survives_a_junk_value():
    assert provider_reported_cost({"cost_in_usd_ticks": "not-a-number"}) is None


async def test_the_providers_own_cost_wins_over_the_price_table():
    payload = _ok_payload(usage={"prompt_tokens": 1000, "completion_tokens": 500, "cost_in_usd_ticks": 12345000})
    adapter = _adapter(_FakeResponse(payload))
    proposal = await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)
    assert proposal.cost_usd == decimal.Decimal("0.001234")


async def test_the_price_table_is_used_when_the_provider_reports_no_cost():
    payload = _ok_payload(usage={"prompt_tokens": 1000, "completion_tokens": 500})
    adapter = _adapter(_FakeResponse(payload))
    proposal = await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)
    assert proposal.cost_usd == cost_of("grok-4.5", usage_from_openai(payload["usage"]))


def test_model_for_reports_the_providers_model_not_anthropics():
    """run.py records this on every action row; reading Anthropic's
    TIER_MODELS here labelled every xAI action `claude-haiku-4-5`."""
    adapter = _adapter(_FakeResponse(_ok_payload()))
    assert adapter.model_for(Tier.CHEAP) == "grok-4.5"


# -- truncation ----------------------------------------------------------------


async def test_a_truncated_reply_is_its_own_error_not_a_silent_bad_patch():
    """Measured on a real grok-4.5 run: 36 of 115 samples came back with
    `<<<<<<< SEARCH` x1, `=======` x1 and `>>>>>>> REPLACE` x0, ending
    mid-expression. The patcher rejected them as malformed, so the cause
    (max_tokens too low) looked like a model that cannot follow the format,
    and the calls -- the long, expensive ones -- were written off silently."""
    payload = _ok_payload(choices=[{"finish_reason": "length", "message": {"content": "<<<<<<< SEARCH\nhalf a p"}}])
    adapter = _adapter(_FakeResponse(payload))
    with pytest.raises(TruncatedResponse) as excinfo:
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)
    assert "max_tokens" in str(excinfo.value)


async def test_truncation_is_not_treated_as_retryable():
    """The identical request truncates identically; retrying it just spends
    again for the same unusable reply."""
    payload = _ok_payload(choices=[{"finish_reason": "length", "message": {"content": "x"}}])
    adapter = _adapter(_FakeResponse(payload))
    with pytest.raises(AdapterError) as excinfo:
        await adapter.propose(parts=PARTS, mode=Mode.REFINE, tier=Tier.CHEAP)
    assert not isinstance(excinfo.value, RateLimited)
