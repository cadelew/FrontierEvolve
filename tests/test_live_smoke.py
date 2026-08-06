"""The things only the real API can prove.

Marked `live` and excluded from the default run: these cost money. Everything
else about the LLM layer is asserted offline, so this file is deliberately
small and checks only what a fake fundamentally cannot.

Run with:  uv run python -m pytest -m live -q -s
"""

import decimal
import os
import pathlib

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.llm.adapter import AnthropicAdapter
from frontier.llm.cache_policy import minimum_for
from frontier.llm.prompt import Parent, PromptBuilder, PromptParts
from frontier.llm.routing import TIER_MODELS, Mode, Tier

pytestmark = [pytest.mark.live, pytest.mark.timeout(300)]


def _load_dotenv() -> None:
    path = pathlib.Path(__file__).parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@pytest.fixture(scope="module")
def builder() -> PromptBuilder:
    _load_dotenv()
    contract = (SPEC.evaluator_path.parent / "contract.md").read_text()
    return PromptBuilder(task_name=SPEC.name, contract=contract)


@pytest.fixture(scope="module")
def adapter() -> AnthropicAdapter:
    _load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("no ANTHROPIC_API_KEY")
    # Small ceiling: output dominates cost on every tier, and a
    # SEARCH/REPLACE edit is a few hundred tokens.
    return AnthropicAdapter(max_tokens=1500)


@pytest.mark.network
async def test_the_prefix_clears_every_tier_minimum(adapter, builder):
    """Free -- count_tokens is not billed. The startup preflight runs exactly
    this check before any run spends anything."""
    parts = PromptParts(stable=builder.stable_prefix(), volatile=("probe",))
    for tier in Tier:
        tokens = await adapter.count_prefix_tokens(parts, tier)
        minimum = minimum_for(tier)
        print(f"\n  {TIER_MODELS[tier]:<20} prefix={tokens:>5}  min={minimum:>5}  margin={tokens - minimum:+d}")
        assert tokens >= minimum


async def test_the_prefix_actually_caches_on_the_cheap_tier(adapter, builder):
    """The criterion the whole prompt layout exists to satisfy, and the one a
    fake cannot check: `cache_read_input_tokens > 0` from the second sample.

    Haiku is the tier that matters here -- it is the highest volume and has
    the strictest minimum, and under it the failure is silent.
    """
    source = (SPEC.evaluator_path.parent / "candidates" / "grid.py").read_text()

    first = await adapter.propose(
        parts=builder.build(parents=(Parent(source=source),), mode=Mode.REFINE),
        mode=Mode.REFINE,
        tier=Tier.CHEAP,
    )
    # A different volatile suffix, identical stable prefix: exactly the shape
    # every real sample takes.
    second = await adapter.propose(
        parts=builder.build(parents=(Parent(source=source, score=2.1667),), mode=Mode.REFINE),
        mode=Mode.REFINE,
        tier=Tier.CHEAP,
    )

    print(f"\n  first : write={first.usage.cache_creation_input_tokens} read={first.usage.cache_read_input_tokens}")
    print(f"  second: write={second.usage.cache_creation_input_tokens} read={second.usage.cache_read_input_tokens}")
    print(f"  cost  : ${first.cost_usd + second.cost_usd}")

    # Deliberately not "the first call must write". The cache has a 5-minute
    # TTL, so a first call may find it already warm from an earlier run and
    # read instead -- asserting a write would fail for the best possible
    # reason. What must be true is that the prefix is cached *somehow*.
    first_cached = first.usage.cache_creation_input_tokens + first.usage.cache_read_input_tokens
    assert first_cached >= minimum_for(Tier.CHEAP), (
        "the prefix was neither written to nor read from the cache, so it is below the "
        "minimum and every request will pay full price with no error to notice"
    )

    # This is the milestone criterion proper: reading from the second sample on.
    assert second.usage.cache_read_input_tokens > 0, "the second request did not read the cache"
    assert second.usage.cache_read_input_tokens >= minimum_for(Tier.CHEAP)

    # And the uncached remainder is only the volatile suffix, which is what
    # makes the whole layout worth having.
    assert second.usage.input_tokens < 1000, (
        f"{second.usage.input_tokens} uncached input tokens -- more than the volatile "
        "suffix should be, so something run-specific has leaked into the stable prefix"
    )


async def test_a_real_reply_survives_the_patcher(adapter, builder):
    """The patcher's matrix is exhaustive against synthetic input. This checks
    the one thing it cannot: that a real model, given this prompt, emits
    something the patcher accepts."""
    from frontier.agents.gate import Gate, SeenIndex

    source = (SPEC.evaluator_path.parent / "candidates" / "grid.py").read_text()
    proposal = await adapter.propose(
        parts=builder.build(parents=(Parent(source=source, score=2.1667),), mode=Mode.REFINE),
        mode=Mode.REFINE,
        tier=Tier.CHEAP,
    )

    print(f"\n  stop_reason={proposal.stop_reason} output_tokens={proposal.usage.output_tokens}")
    print(f"  reply:\n{proposal.text[:600]}")

    verdict = Gate(SPEC, SeenIndex()).check(
        parent_source=source, diff_text=proposal.text, stop_reason=proposal.stop_reason
    )
    assert verdict.admitted, f"the gate rejected a real reply: {verdict.rejection} -- {verdict.detail}"
    assert verdict.source is not None
    assert "def pack" in verdict.source


async def test_cost_is_read_from_usage_and_is_small(adapter, builder):
    """Guards the budget governor's input. A cost computed from anything other
    than the API's own usage fields would let a run overspend silently."""
    source = (SPEC.evaluator_path.parent / "candidates" / "grid.py").read_text()
    proposal = await adapter.propose(
        parts=builder.build(parents=(Parent(source=source),), mode=Mode.REFINE),
        mode=Mode.REFINE,
        tier=Tier.CHEAP,
    )
    assert proposal.cost_usd > 0
    # One cheap-tier sample against a cached prefix should be well under a cent.
    assert proposal.cost_usd < decimal.Decimal("0.01"), f"a single sample cost {proposal.cost_usd}"
    from frontier.llm.pricing import canonical_model

    # Responses name the dated snapshot the alias resolved to.
    assert canonical_model(proposal.model) == TIER_MODELS[Tier.CHEAP]
