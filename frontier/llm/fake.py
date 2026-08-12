"""Adapters that cost nothing.

Three layers, for three different jobs:

  ScriptedAdapter   fixed replies and injectable failures, for unit tests.
  RecordingAdapter  wraps a real adapter and writes a cassette.
  ReplayAdapter     serves a cassette, keyed by request hash.

The request hash is what makes replay honest. Keying on call order would let
a changed prompt keep replaying an answer to a question it no longer asks --
the test would keep passing while measuring nothing. Keyed by hash, prompt
drift raises instead.
"""

from __future__ import annotations

import decimal
import json
import pathlib
import random
import re
from collections.abc import Callable, Sequence
from typing import Any

from frontier.llm.adapter import AdapterError, Proposal
from frontier.llm.pricing import PRICE_TABLE_VERSION, Usage, cost_of
from frontier.llm.prompt import PromptParts
from frontier.llm.routing import TIER_MODELS, Mode, Tier
from frontier.store import content_hash


def request_fingerprint(parts: PromptParts, tier: Tier) -> str:
    """Identifies a request by what was actually asked."""
    payload = f"{tier.value}\n{parts.stable_text}\n---\n{parts.volatile_text}".encode()
    return content_hash(payload)


def _proposal(
    text: str,
    tier: Tier,
    parts: PromptParts,
    *,
    usage: Usage | None = None,
    stop_reason: str = "end_turn",
) -> Proposal:
    model = TIER_MODELS[tier]
    usage = usage or Usage(input_tokens=100, output_tokens=50, cache_read_input_tokens=4096)
    return Proposal(
        text=text,
        model=model,
        usage=usage,
        cost_usd=cost_of(model, usage),
        price_table_version=PRICE_TABLE_VERSION,
        stop_reason=stop_reason,
        request_id=None,
        latency_s=0.0,
        prompt_hash=content_hash(parts.stable_text.encode() + parts.volatile_text.encode()),
        response_hash=content_hash(text.encode()),
    )


class ScriptedAdapter:
    """Cycles through canned replies.

    `responses` may hold strings, callables taking `PromptParts`, or
    exceptions to raise -- the last is what makes rate limits, refusals, and
    truncation testable without provoking the real API into producing them.
    """

    def __init__(
        self,
        responses: Sequence[str | Callable[[PromptParts], str] | BaseException],
        *,
        usage: Usage | None = None,
        stop_reason: str = "end_turn",
        prefix_tokens: int = 5000,
    ) -> None:
        if not responses:
            raise ValueError("ScriptedAdapter needs at least one response")
        self.responses = list(responses)
        self.usage = usage
        self.stop_reason = stop_reason
        self.prefix_tokens = prefix_tokens
        self.calls: list[tuple[Mode, Tier]] = []

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        entry = self.responses[len(self.calls) % len(self.responses)]
        self.calls.append((mode, tier))
        if isinstance(entry, BaseException):
            raise entry
        text = entry(parts) if callable(entry) else entry
        return _proposal(text, tier, parts, usage=self.usage, stop_reason=self.stop_reason)

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        return self.prefix_tokens

    def maximum_request_cost(self, parts: PromptParts, tier: Tier) -> decimal.Decimal:
        return cost_of(TIER_MODELS[tier], self.usage or Usage(input_tokens=100, output_tokens=50))


class RecordingAdapter:
    """Passes through to a real adapter and captures what came back."""

    def __init__(self, inner: Any, path: pathlib.Path | str) -> None:
        self.inner = inner
        self.path = pathlib.Path(path)
        self.entries: dict[str, dict[str, Any]] = {}

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        proposal = await self.inner.propose(parts=parts, mode=mode, tier=tier)
        self.entries[request_fingerprint(parts, tier)] = {
            "text": proposal.text,
            "model": proposal.model,
            "usage": proposal.usage.to_json_dict(),
            "stop_reason": proposal.stop_reason,
        }
        return proposal

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        return await self.inner.count_prefix_tokens(parts, tier)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Sorted so a re-record produces a reviewable diff rather than a
        # reshuffle.
        self.path.write_text(json.dumps(self.entries, indent=2, sort_keys=True) + "\n")


class CassetteMiss(AdapterError):
    pass


class ReplayAdapter:
    """Serves recorded replies. Raises on anything it has not seen."""

    def __init__(self, path: pathlib.Path | str, *, prefix_tokens: int = 5000) -> None:
        self.path = pathlib.Path(path)
        self.entries: dict[str, dict[str, Any]] = json.loads(self.path.read_text())
        self.prefix_tokens = prefix_tokens
        self.hits = 0

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        fingerprint = request_fingerprint(parts, tier)
        entry = self.entries.get(fingerprint)
        if entry is None:
            raise CassetteMiss(
                f"no recorded response for this request ({fingerprint[:19]}...). "
                "The prompt changed since the cassette was recorded; re-record it rather than "
                "loosening the key, or the replay is answering a question it no longer asks."
            )
        self.hits += 1
        usage = Usage(**entry["usage"])
        model = entry["model"]
        return Proposal(
            text=entry["text"],
            model=model,
            usage=usage,
            # Zero: replay must never move the budget governor, or a cassette
            # run would look like it cost money.
            cost_usd=decimal.Decimal(0),
            price_table_version=PRICE_TABLE_VERSION,
            stop_reason=entry.get("stop_reason"),
            request_id=None,
            latency_s=0.0,
            prompt_hash=content_hash(parts.stable_text.encode() + parts.volatile_text.encode()),
            response_hash=content_hash(entry["text"].encode()),
        )

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        return self.prefix_tokens


_PARENT_BLOCK = re.compile(r"```python\n(.*?)\n```", re.DOTALL)


class MutatingAdapter:
    """Emits mechanically-varied but genuinely applicable diffs.

    Exists so the entire pipeline -- generate, gate, cascade, memo, pools --
    can be exercised at full scale for zero dollars. `ScriptedAdapter` proves
    the plumbing handles a reply; this proves the plumbing handles a *stream*
    of replies that mostly apply, sometimes collide, and produce a real (if
    trivial) optimization landscape.

    It reads the parent program back out of the prompt, so its SEARCH always
    matches whatever the current best program actually is -- a fixed diff
    would stop applying the moment the frontier moved.

    `duplicate_rate` re-emits an earlier edit on purpose. LLMs regenerate
    identical patches constantly, and that is precisely the behaviour
    memoization exists to exploit; a fake that never repeated itself would
    make the dedup path untestable without spending money.
    """

    def __init__(
        self,
        *,
        line_prefix: str = "    r = ",
        duplicate_rate: float = 0.25,
        seed: int = 0,
        prefix_tokens: int = 5000,
    ) -> None:
        self.line_prefix = line_prefix
        self.duplicate_rate = duplicate_rate
        self.rng = random.Random(seed)
        self.prefix_tokens = prefix_tokens
        self.calls = 0
        self.emitted: list[float] = []

    def _next_factor(self) -> float:
        if self.emitted and self.rng.random() < self.duplicate_rate:
            return self.rng.choice(self.emitted)
        factor = round(0.80 + self.rng.random() * 0.20, 4)
        self.emitted.append(factor)
        return factor

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        self.calls += 1
        if mode is Mode.IDEATE:
            payload = [
                {
                    "title": f"Synthetic approach {self.calls}-{i}",
                    "hypothesis": "A mechanically distinct edit can exercise transformation attribution.",
                    "mechanism": f"Apply deterministic synthetic variation {self.calls}-{i}.",
                    "implementation_steps": ["Select the editable expression.", "Apply one bounded variation."],
                    "required_capabilities": ["basic Python"],
                    "risks": ["The synthetic edit may reduce the score."],
                }
                for i in range(3)
            ]
            return _proposal(json.dumps(payload), tier, parts)
        match = _PARENT_BLOCK.search(parts.volatile_text)
        if match is None:
            raise AdapterError("no parent program in the prompt")
        parent = match.group(1)

        target = next((ln for ln in parent.splitlines() if ln.startswith(self.line_prefix)), None)
        if target is None:
            raise AdapterError(f"no line starting {self.line_prefix!r} to edit")

        # Strip any factor a previous edit appended, so edits compose rather
        # than stacking multipliers until every circle is a speck.
        base = target.split("  # scaled")[0]
        factor = self._next_factor()
        replacement = f"{base}  # scaled\n    r = r * {factor}"

        text = f"<<<<<<< SEARCH\n{target}\n=======\n{replacement}\n>>>>>>> REPLACE"
        usage = Usage(
            input_tokens=180,
            output_tokens=90,
            # Non-zero from the first call so a fake run still exercises the
            # code paths that read cache statistics.
            cache_read_input_tokens=4200,
        )
        return _proposal(text, tier, parts, usage=usage)

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        return self.prefix_tokens

    def maximum_request_cost(self, parts: PromptParts, tier: Tier) -> decimal.Decimal:
        return cost_of(TIER_MODELS[tier], Usage(input_tokens=180, output_tokens=4096, cache_read_input_tokens=4200))


class ModeBiasedAdapter:
    """Like `MutatingAdapter`, but one mode's edits reliably beat every other
    mode's on the same starting point -- a synthetic, known-best-mode
    landscape, for proving the bandit actually discriminates rather than
    merely compiles.

    Both ranges stay strictly below 1.0, same as `MutatingAdapter`'s proven-
    safe [0.80, 1.00): the seed's circles sit at the tightest radius that
    doesn't overlap or cross the boundary (`r = min(1/(2 cols), 1/(2 rows))`
    in grid.py), so *any* growth fails geometry outright on the very first
    edit, regardless of mode -- that path was tried and produces zero valid
    candidates ever, which defeats a convergence test before it starts.
    Instead, `best_mode` shrinks only slightly (`good_range`, close to 1.0)
    while every other mode shrinks hard (`bad_range`); on any given parent,
    `best_mode`'s child always has more `total_radius` left than another
    mode's would from the same starting point, which is a real, valid,
    comparative signal for `Archive.consider` to reward. Ignores `tier`
    entirely: the milestone's validation criterion is stated over modes, and
    under a single-tier run this is what makes the arm set collapse to a
    clean 3-arm mode bandit with one real answer.
    """

    def __init__(
        self,
        best_mode: Mode,
        *,
        line_prefix: str = "    r = ",
        good_range: tuple[float, float] = (0.97, 0.999),
        bad_range: tuple[float, float] = (0.80, 0.90),
        seed: int = 0,
        prefix_tokens: int = 5000,
    ) -> None:
        self.best_mode = best_mode
        self.line_prefix = line_prefix
        self.good_range = good_range
        self.bad_range = bad_range
        self.rng = random.Random(seed)
        self.prefix_tokens = prefix_tokens
        self.calls = 0

    async def propose(self, *, parts: PromptParts, mode: Mode, tier: Tier) -> Proposal:
        self.calls += 1
        if mode is Mode.IDEATE:
            payload = [
                {
                    "title": f"Mode test approach {self.calls}-{i}",
                    "hypothesis": "A distinct test edit may improve the synthetic objective.",
                    "mechanism": f"Exercise mode-test variation {self.calls}-{i}.",
                    "implementation_steps": ["Choose a parent.", "Apply the variation."],
                    "required_capabilities": ["basic Python"],
                    "risks": ["The variation may be inferior."],
                }
                for i in range(3)
            ]
            return _proposal(json.dumps(payload), tier, parts)
        match = _PARENT_BLOCK.search(parts.volatile_text)
        if match is None:
            raise AdapterError("no parent program in the prompt")
        parent = match.group(1)

        target = next((ln for ln in parent.splitlines() if ln.startswith(self.line_prefix)), None)
        if target is None:
            raise AdapterError(f"no line starting {self.line_prefix!r} to edit")

        base = target.split("  # scaled")[0]
        lo, hi = self.good_range if mode is self.best_mode else self.bad_range
        factor = round(lo + self.rng.random() * (hi - lo), 4)
        replacement = f"{base}  # scaled\n    r = r * {factor}"

        text = f"<<<<<<< SEARCH\n{target}\n=======\n{replacement}\n>>>>>>> REPLACE"
        usage = Usage(input_tokens=180, output_tokens=90, cache_read_input_tokens=4200)
        return _proposal(text, tier, parts, usage=usage)

    async def count_prefix_tokens(self, parts: PromptParts, tier: Tier) -> int:
        return self.prefix_tokens

    def maximum_request_cost(self, parts: PromptParts, tier: Tier) -> decimal.Decimal:
        return cost_of(TIER_MODELS[tier], Usage(input_tokens=180, output_tokens=4096, cache_read_input_tokens=4200))
