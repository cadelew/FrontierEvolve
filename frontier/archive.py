"""The MAP-Elites grid and the archive built on it.

Two things live here on purpose. `Grid` is pure -- it turns a `CascadeResult`
into a cell coordinate and nothing else, so it can be tested with hand-built
results and no database. `Archive` is the in-memory structure the rest of M2
reads from; it is rebuilt from the database on resume rather than persisted as
its own table, because a second source of truth for "which program is best in
cell (2, 1)" is a consistency bug waiting to happen -- the database already has
everything needed to reconstruct it (`candidate.features` + the metrics on its
`evaluated_by` evaluation).
"""

from __future__ import annotations

import dataclasses
import enum
import uuid
from collections.abc import Iterator

from frontier.eval.cascade import CascadeResult
from frontier.spec import DescriptorSpec, TaskSpec
from frontier.types import MetricDirection


class Grid:
    """Maps a task's declared descriptors to a cell coordinate.

    A candidate with a missing descriptor value has no cell -- this is the
    normal case for a failed candidate, since `EvalOutcome.failure` carries no
    metrics at all. A candidate with no cell is not an archive member: the
    archive holds only programs that ran to a scoreable result.
    """

    def __init__(self, descriptors: tuple[DescriptorSpec, ...], *, scoring_stage: str) -> None:
        self.descriptors = descriptors
        self.scoring_stage = scoring_stage

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(d.bins for d in self.descriptors)

    @property
    def size(self) -> int:
        size = 1
        for n in self.shape:
            size *= n
        return size

    def values_for(self, result: CascadeResult) -> dict[str, float] | None:
        """Raw descriptor values from `result`, or None if any is missing."""
        values: dict[str, float] = {}
        for d in self.descriptors:
            stage = d.stage or self.scoring_stage
            metric = result.metric(d.name, stage=stage)
            if metric is None:
                return None
            values[d.name] = metric.mean
        return values

    def cell_for(self, result: CascadeResult) -> tuple[int, ...] | None:
        values = self.values_for(result)
        if values is None:
            return None
        return tuple(d.bin_of(values[d.name]) for d in self.descriptors)

    def neighbours(self, cell: tuple[int, ...], *, radius: int = 1) -> Iterator[tuple[int, ...]]:
        """Every valid cell within Chebyshev distance `radius`, `cell` itself
        excluded. Chebyshev (not Manhattan) because a grid corner has as many
        immediate neighbours as an edge cell does under it -- diagonal
        adjacency is still adjacency in descriptor space."""
        if len(cell) != len(self.shape):
            raise ValueError(f"cell {cell!r} does not match grid shape {self.shape!r}")
        offsets = _offsets(len(cell), radius)
        for offset in offsets:
            if all(o == 0 for o in offset):
                continue
            candidate = tuple(c + o for c, o in zip(cell, offset, strict=True))
            if all(0 <= c < bins for c, bins in zip(candidate, self.shape, strict=True)):
                yield candidate


def _offsets(dims: int, radius: int) -> Iterator[tuple[int, ...]]:
    """Every integer vector of length `dims` with each component in
    `[-radius, radius]`, via nested ranges rather than itertools.product so
    this has no dependency on argument order."""
    if dims == 0:
        yield ()
        return
    for rest in _offsets(dims - 1, radius):
        for d in range(-radius, radius + 1):
            yield (d, *rest)


@dataclasses.dataclass(frozen=True, slots=True)
class Elite:
    """One archive member: the best program seen in its cell."""

    candidate_id: uuid.UUID
    norm_hash: str
    source: str
    score: float
    cell: tuple[int, ...]
    generation: int
    patch_depth: int


class AdmissionKind(enum.Enum):
    """Why (or whether) a candidate entered the archive.

    Ordered by how much the search actually gained, which is what
    `quality_gain` turns into a number.
    """

    REJECTED = "rejected"
    NEW_CELL = "new_cell"
    IMPROVED_CELL = "improved_cell"
    NEW_BEST = "new_best"


@dataclasses.dataclass(frozen=True, slots=True)
class Admission:
    """The outcome of `Archive.consider`, with the detail the bandit needs.

    Truthy exactly when the candidate entered, so existing boolean call
    sites are unaffected.
    """

    kind: AdmissionKind
    # Improvement over the cell's previous occupant. Zero for a new cell --
    # there was nothing to improve on, which is a different claim from "it
    # improved by nothing".
    delta: float = 0.0
    # The archive's score spread when this was admitted, so `delta` can be
    # read as a fraction of a real scale rather than an absolute.
    span: float = 0.0

    @property
    def admitted(self) -> bool:
        return self.kind is not AdmissionKind.REJECTED

    def __bool__(self) -> bool:
        return self.admitted


class Archive:
    """Best candidate per cell, plus the global best.

    `direction` is taken from `MetricSpec.direction` rather than assumed --
    `RunHarness.on_evaluated` hardcoded `mean.this > self.best_score` before
    M2, which is silently wrong for any MINIMIZE task. Comparisons here go
    through `_better`, so there is exactly one place that can get this wrong.
    """

    def __init__(self, grid: Grid, direction: MetricDirection) -> None:
        self.grid = grid
        self.direction = direction
        self._cells: dict[tuple[int, ...], Elite] = {}
        self._best: Elite | None = None

    def _better(self, a: float, b: float) -> bool:
        return a > b if self.direction is MetricDirection.MAXIMIZE else a < b

    def consider(self, elite: Elite) -> Admission:
        """Admit `elite` if its cell is empty or it beats the incumbent.

        Returns an `Admission` rather than a bool so the caller can tell
        *what kind* of admission happened. It stays truthy exactly when the
        old bool was true, so `if archive.consider(...)` reads the same.

        The distinction is the point: opening an empty cell and advancing
        the global best were previously indistinguishable, which meant the
        bandit scored a poor program landing in unexplored territory exactly
        as highly as the best program found so far. See
        `frontier.control.sched.quality_gain`.
        """
        incumbent = self._cells.get(elite.cell)
        if incumbent is not None and not self._better(elite.score, incumbent.score):
            return Admission(AdmissionKind.REJECTED)

        delta = abs(elite.score - incumbent.score) if incumbent is not None else 0.0
        is_best = self._best is None or self._better(elite.score, self._best.score)

        self._cells[elite.cell] = elite
        if is_best:
            self._best = elite

        if is_best:
            kind = AdmissionKind.NEW_BEST
        elif incumbent is None:
            kind = AdmissionKind.NEW_CELL
        else:
            kind = AdmissionKind.IMPROVED_CELL
        return Admission(kind, delta=delta, span=self.score_span())

    def score_span(self) -> float:
        """Spread between the best and worst elite currently held.

        The scale a per-cell improvement is judged against: a `delta` is only
        large or small relative to how much the archive's scores differ at
        all. Zero with fewer than two elites, which callers must read as
        "no scale available" rather than "no spread".
        """
        scores = [e.score for e in self._cells.values()]
        return max(scores) - min(scores) if len(scores) > 1 else 0.0

    def best(self) -> Elite | None:
        return self._best

    def at(self, cell: tuple[int, ...]) -> Elite | None:
        return self._cells.get(cell)

    def elites(self) -> list[Elite]:
        return list(self._cells.values())

    def ranked(self) -> list[Elite]:
        """Every elite, best-first, honouring `direction`. Shared by any
        recipe that needs a total order over the archive rather than
        per-cell or per-neighbourhood structure (top-k, near-miss)."""
        reverse = self.direction is MetricDirection.MAXIMIZE
        return sorted(self._cells.values(), key=lambda e: e.score, reverse=reverse)

    def neighbours(self, cell: tuple[int, ...], *, radius: int = 1) -> list[Elite]:
        out = []
        for n in self.grid.neighbours(cell, radius=radius):
            elite = self._cells.get(n)
            if elite is not None:
                out.append(elite)
        return out

    def occupancy(self) -> float:
        total = self.grid.size
        if total == 0:
            return 0.0
        return len(self._cells) / total

    def underfilled(self) -> list[tuple[int, ...]]:
        """Empty cells. Unused in M2 -- reserved for M3's diversity quota
        ("reserved budget for under-filled MAP-Elites cells")."""
        filled = set(self._cells)
        return [cell for cell in _all_cells(self.grid.shape) if cell not in filled]

    def __len__(self) -> int:
        return len(self._cells)


def _all_cells(shape: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    if not shape:
        yield ()
        return
    for rest in _all_cells(shape[1:]):
        for i in range(shape[0]):
            yield (i, *rest)


def build_grid(task: TaskSpec) -> Grid:
    return Grid(task.descriptors, scoring_stage=task.scoring_stage)
