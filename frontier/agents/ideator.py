"""Dedicated planning calls that produce approach artifacts, not code."""

from __future__ import annotations

import dataclasses
import decimal
from collections.abc import Iterable

from frontier.approach import Approach, deduplicate, ideation_prompt, parse_approaches
from frontier.llm.adapter import Adapter, Proposal
from frontier.llm.prompt import PromptParts
from frontier.llm.routing import Mode, Router, Tier


@dataclasses.dataclass(frozen=True, slots=True)
class IdeationOutcome:
    approaches: tuple[Approach, ...]
    proposal: Proposal
    tier: Tier


class Ideator:
    def __init__(self, *, adapter: Adapter, router: Router, contract: str) -> None:
        self.adapter = adapter
        self.router = router
        self.contract = contract

    async def ideate(
        self,
        *,
        existing: Iterable[Approach] = (),
        evidence: str | None = None,
        count: int = 3,
        tier: Tier | None = None,
    ) -> IdeationOutcome:
        existing_tuple = tuple(existing)
        stable, volatile = ideation_prompt(
            contract=self.contract, existing=existing_tuple, evidence=evidence, count=count
        )
        parts = PromptParts(stable=(stable,), volatile=(volatile,))
        selected = tier or self.router.select(mode=Mode.IDEATE)
        proposal = await self.adapter.propose(parts=parts, mode=Mode.IDEATE, tier=selected)
        parsed = parse_approaches(proposal.text, expected=count)
        return IdeationOutcome(deduplicate(parsed, existing_tuple), proposal, selected)

    def maximum_cost(
        self,
        *,
        existing: Iterable[Approach] = (),
        evidence: str | None = None,
        count: int = 3,
        tier: Tier,
    ) -> decimal.Decimal:
        """Conservative cap for reserving an ideation request before dispatch."""
        stable, volatile = ideation_prompt(
            contract=self.contract,
            existing=tuple(existing),
            evidence=evidence,
            count=count,
        )
        estimator = getattr(self.adapter, "maximum_request_cost", None)
        if estimator is None:
            return decimal.Decimal(0)
        return estimator(PromptParts(stable=(stable,), volatile=(volatile,)), tier)
