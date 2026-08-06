"""The Generator: one LLM round-trip, and nothing else.

It builds a prompt, picks a tier, calls the adapter, and stores the prompt
and response in the content store. It does not apply the patch (that is the
Gate) and does not decide what to sample next (that is the scheduler). Keeping
those apart is what lets the Gate be tested without an API and the scheduler
be replaced at M3 without touching this.

`shown_candidate_ids` is recorded as `inspired_by` edges even though nothing
reads them until M2. The edges are nearly free, and M2's entire claim --
that context selection is learnable -- depends on having them from the first
run rather than from whenever someone remembers to start collecting.
"""

from __future__ import annotations

import dataclasses
import uuid

from frontier.llm.adapter import Adapter, AdapterError, Proposal, RateLimited, RefusalError
from frontier.llm.prompt import EvalFeedback, Parent, PromptBuilder
from frontier.llm.routing import CircuitBreaker, Mode, Router, Tier
from frontier.store import ContentStore


@dataclasses.dataclass(frozen=True, slots=True)
class GenerateJob:
    parent_ids: tuple[uuid.UUID, ...]
    parents: tuple[Parent, ...]
    mode: Mode
    attempt: int = 0
    feedback: EvalFeedback | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class GenerateOutcome:
    job: GenerateJob
    tier: Tier
    proposal: Proposal | None
    error: AdapterError | None
    shown_candidate_ids: tuple[uuid.UUID, ...]

    @property
    def ok(self) -> bool:
        return self.proposal is not None

    @property
    def diff_text(self) -> str | None:
        return self.proposal.text if self.proposal else None


class Generator:
    def __init__(
        self,
        *,
        adapter: Adapter,
        router: Router,
        builder: PromptBuilder,
        store: ContentStore | None = None,
        breaker: CircuitBreaker | None = None,
        allowed_tiers: frozenset[Tier] | None = None,
    ) -> None:
        self.adapter = adapter
        self.router = router
        self.builder = builder
        self.store = store
        self.breaker = breaker or CircuitBreaker()
        self.allowed_tiers = allowed_tiers or frozenset(Tier)

    async def generate(self, job: GenerateJob) -> GenerateOutcome:
        tier = self.router.select(mode=job.mode, attempt=job.attempt)

        # A blocked provider must not stall the pool: an idle sampler is a
        # throughput bug, not merely an error.
        if self.breaker.is_open(tier):
            shed = self.breaker.shed(tier, allowed=self.allowed_tiers)
            if shed is None:
                return GenerateOutcome(
                    job, tier, None, RateLimited("every allowed tier is circuit-broken"), job.parent_ids
                )
            tier = shed

        parts = self.builder.build(parents=job.parents, mode=job.mode, feedback=job.feedback)

        try:
            proposal = await self.adapter.propose(parts=parts, mode=job.mode, tier=tier)
        except RefusalError as exc:
            # Not a transient failure -- the classifier will decide the same
            # way on a retry -- so the breaker is not tripped and this is not
            # counted as a candidate.
            return GenerateOutcome(job, tier, None, exc, job.parent_ids)
        except AdapterError as exc:
            self.breaker.record(tier, ok=False)
            return GenerateOutcome(job, tier, None, exc, job.parent_ids)

        self.breaker.record(tier, ok=True)

        if self.store is not None:
            # Storing both is what makes a run reproducible and the ablation
            # auditable; content addressing means an identical prompt costs
            # one write, not one per sample.
            self.store.put_text(parts.stable_text + "\n\n" + parts.volatile_text)
            self.store.put_text(proposal.text)

        return GenerateOutcome(job, tier, proposal, None, job.parent_ids)
