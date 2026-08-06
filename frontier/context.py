"""Context recipes: turning an archive into what a Generator sees.

This is the mechanism M2 exists to measure. [docs/plan.md:39] states the
research claim as "select prompt context by graph query (siblings,
near-misses, same-failure-family) instead of top-k-by-score + random" --
`BestOnly` and `TopK` are the loop-shaped and top-k baselines;
`CellNeighbours` and `NearMiss` are the relational recipes under test.

A `Selection` distinguishes the program being **patched** from the programs
merely **shown**. The patcher applies a SEARCH/REPLACE diff to exactly one
program's exact text -- conflating "the base" with "one of the parents" would
let a diff silently apply against the wrong source.

`SameFailureFamily` is deliberately absent. It needs failure-signature
clustering and the `same_failure_as` edge, neither of which exists, and its
natural consumer is the Debugger loop (M4). The `ContextRecipe` protocol is
shaped so it slots in later without changing anything here.

Every recipe returns `None` on an empty archive. The caller falls back to the
task's seed program in that case, so cold start needs no special handling
anywhere in this module.
"""

from __future__ import annotations

import dataclasses
import random
import uuid
from typing import Protocol

from frontier.archive import Archive, Elite
from frontier.llm.prompt import Parent
from frontier.llm.routing import Mode


@dataclasses.dataclass(frozen=True, slots=True)
class Selection:
    base: Elite
    context: tuple[Elite, ...] = ()
    recipe: str = ""

    @property
    def parent_ids(self) -> tuple[uuid.UUID, ...]:
        """Base first, then context -- every program that was shown, in the
        order the prompt shows them. This is what becomes `inspired_by`
        edges, so it must cover all of them, not only the one patched."""
        return (self.base.candidate_id, *(e.candidate_id for e in self.context))

    def to_parents(self) -> tuple[Parent, ...]:
        parents = [Parent(source=self.base.source, score=self.base.score, label="program to edit")]
        for i, elite in enumerate(self.context, start=1):
            parents.append(Parent(source=elite.source, score=elite.score, label=f"related program {i}"))
        return tuple(parents)


class ContextRecipe(Protocol):
    name: str

    def select(self, archive: Archive, *, mode: Mode, rng: random.Random) -> Selection | None: ...


class BestOnly:
    """M1 parity: patch the global best, show nothing else. The control arm
    -- everything M2 measures is relative to this doing no worse."""

    name = "best_only"

    def select(self, archive: Archive, *, mode: Mode, rng: random.Random) -> Selection | None:
        best = archive.best()
        if best is None:
            return None
        return Selection(base=best, context=(), recipe=self.name)


class TopK:
    """The plan's named baseline. Patch the best, show the next k-1 scorers
    as context -- variety by ranking alone, with no relation between the
    programs shown beyond both scoring well."""

    name = "top_k"

    def __init__(self, k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k

    def select(self, archive: Archive, *, mode: Mode, rng: random.Random) -> Selection | None:
        ranked = archive.ranked()
        if not ranked:
            return None
        base, rest = ranked[0], ranked[1 : self.k]
        return Selection(base=base, context=tuple(rest), recipe=self.name)


class CellNeighbours:
    """Siblings. Patch an elite, show the elites of its grid neighbours.

    The base cell is chosen weighted toward sparse regions -- ones whose
    neighbourhood has fewer already-occupied cells -- so selection pressure
    tends toward the edge of what has been explored rather than piling onto
    whatever is already dense. `+1` in the weight keeps a fully isolated
    elite (zero occupied neighbours) pickable rather than assigning it
    infinite weight or excluding it.
    """

    name = "cell_neighbours"

    def __init__(self, *, radius: int = 1) -> None:
        self.radius = radius

    def select(self, archive: Archive, *, mode: Mode, rng: random.Random) -> Selection | None:
        elites = archive.elites()
        if not elites:
            return None
        if len(elites) == 1:
            return Selection(base=elites[0], context=(), recipe=self.name)

        weights = [1.0 / (1 + len(archive.neighbours(e.cell, radius=self.radius))) for e in elites]
        base = rng.choices(elites, weights=weights, k=1)[0]
        context = tuple(archive.neighbours(base.cell, radius=self.radius))
        return Selection(base=base, context=context, recipe=self.name)


class NearMiss:
    """Near misses. Patch the current best, and show the elite whose score
    comes closest to it without matching or beating it -- the strongest
    program from a *different* region of descriptor space, rather than a
    ranking-only runner-up.

    Scoped down from the plan's original two-part description ("the highest
    scorer that failed a later stage, plus the closest scorer below the
    base"). `Archive` holds only successes with a cell: `EvalOutcome.failure`
    carries no metrics at all, so a failed candidate has no descriptor values
    to bin it by, and there is nothing here to build the first half from.
    Surfacing "near misses that failed" needs a genuinely different data
    source -- a query over failed evaluations, keyed by the score they
    reached at whichever earlier stage they did pass -- which is real
    infrastructure beyond a context recipe, and its natural home is the
    Debugger loop (M4), which already reads failure signatures.
    """

    name = "near_miss"

    def select(self, archive: Archive, *, mode: Mode, rng: random.Random) -> Selection | None:
        ranked = archive.ranked()
        if not ranked:
            return None
        base = ranked[0]
        # `Archive` holds exactly one elite per cell, so anything else in
        # `ranked` is automatically from a different region -- no filter
        # needed to guarantee that.
        context = (ranked[1],) if len(ranked) > 1 else ()
        return Selection(base=base, context=context, recipe=self.name)


_RECIPES: dict[str, type[ContextRecipe]] = {
    BestOnly.name: BestOnly,
    TopK.name: TopK,
    CellNeighbours.name: CellNeighbours,
    NearMiss.name: NearMiss,
}


def build_recipe(name: str) -> ContextRecipe:
    try:
        return _RECIPES[name]()
    except KeyError:
        raise KeyError(f"unknown context recipe {name!r}; known: {sorted(_RECIPES)}") from None
