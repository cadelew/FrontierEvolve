"""Circle packing: place n non-overlapping circles inside the unit square,
maximizing the sum of radii. Same objective AlphaEvolve's paper used for its
published circle-packing result (n=26, sum ~2.635), so stage 2's score is
directly comparable to a published number.

Candidate contract: a module defining

    def pack(n: int) -> list[tuple[float, float, float]]

returning exactly n (x, y, r) tuples. The prompt-facing statement of this
lives in contract.md -- this file is never shown to a model.

The instance size comes from the shard, not the stage name, so the cascade's
shape can change without touching the scoring logic.

Two behavioural descriptors ride alongside the objective, for M2's MAP-Elites
grid (see task.py's `descriptors=`). Both are computed from `parsed`, which is
already fully validated and in hand at the point of a successful return, so
they cost nothing beyond what the constraint checks already paid:

  radius_cv    coefficient of variation of the radii. 0 for a uniform grid
               (every circle the same size); higher for packings that mix
               large interior circles with small ones filling the gaps.
  wall_contact fraction of circles touching a wall of the unit square. High
               for corner-first layouts that anchor on the boundary; low for
               packings that stay interior.

Only computed on success -- `EvalOutcome.failure` carries no metrics, so a
failed candidate has no cell. That is correct: the archive holds programs that
ran to a scoreable result, not attempts.
"""

from __future__ import annotations

import importlib.util
import pathlib
import statistics

from frontier.spec import EvalOutcome
from frontier.types import FailureKind

_EPS = 1e-9
_WALL_CONTACT_TOL = 1e-6

# Shard -> instance size. Stage 0 uses the trivial one purely to prove the
# module imports and `pack` is callable; stage 2 uses the paper's n.
VISIBLE_N: dict[str, int] = {
    "tiny": 2,
    "n10": 10,
    "n26": 26,
}


def _holdout_n() -> dict[str, int]:
    """Load the held-out shard sizes from their own module.

    By path rather than by name: the driver loads this evaluator with
    `spec_from_file_location`, so it has no package context and a plain
    `import holdout` would not resolve.
    """
    path = pathlib.Path(__file__).with_name("holdout.py")
    spec = importlib.util.spec_from_file_location("_circle_packing_holdout", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load held-out shard parameters from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.HOLDOUT_N)


def shard_size(shard_id: str) -> int:
    sizes = {**VISIBLE_N, **_holdout_n()}
    try:
        return sizes[shard_id]
    except KeyError:
        raise KeyError(f"unknown shard {shard_id!r}; known: {sorted(sizes)}") from None


def evaluate(candidate, stage, shard_id, seed):
    # The driver has already imported the candidate and checked the task's
    # required symbols. Stage zero is intentionally import-only; calling the
    # expensive function here selected against programs that correctly used
    # their full scoring-stage budget.
    if stage == "s0_import":
        return EvalOutcome.success(imported=1.0)

    n = shard_size(shard_id)

    circles = candidate.pack(n)  # may raise; the driver classifies that as CRASH

    if not isinstance(circles, (list, tuple)) or len(circles) != n:
        return EvalOutcome.failure(FailureKind.WRONG_ANSWER, f"expected {n} circles, got {circles!r}")

    parsed: list[tuple[float, float, float]] = []
    for c in circles:
        try:
            x, y, r = (float(v) for v in c)
        except (TypeError, ValueError):
            return EvalOutcome.failure(FailureKind.WRONG_ANSWER, f"circle is not a 3-tuple of numbers: {c!r}")
        parsed.append((x, y, r))

    for x, y, r in parsed:
        if r <= 0:
            return EvalOutcome.failure(FailureKind.CONSTRAINT_VIOLATION, f"non-positive radius: {r}")
        if x - r < -_EPS or x + r > 1 + _EPS or y - r < -_EPS or y + r > 1 + _EPS:
            return EvalOutcome.failure(
                FailureKind.CONSTRAINT_VIOLATION,
                f"circle at ({x:.4f}, {y:.4f}) r={r:.4f} extends outside the unit square",
            )

    for i in range(len(parsed)):
        xi, yi, ri = parsed[i]
        for j in range(i + 1, len(parsed)):
            xj, yj, rj = parsed[j]
            dist = ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5
            if dist < ri + rj - _EPS:
                return EvalOutcome.failure(
                    FailureKind.CONSTRAINT_VIOLATION,
                    f"circles {i} and {j} overlap: dist={dist:.6f} < r_i+r_j={ri + rj:.6f}",
                )

    radii = [r for _, _, r in parsed]
    total_radius = sum(radii)

    mean_r = statistics.fmean(radii)
    radius_cv = (statistics.pstdev(radii, mu=mean_r) / mean_r) if mean_r > 0 else 0.0

    touching_wall = sum(
        1
        for x, y, r in parsed
        if x - r <= _WALL_CONTACT_TOL
        or y - r <= _WALL_CONTACT_TOL
        or (1 - x) - r <= _WALL_CONTACT_TOL
        or (1 - y) - r <= _WALL_CONTACT_TOL
    )
    wall_contact = touching_wall / len(parsed)

    return EvalOutcome.success(total_radius=total_radius, radius_cv=radius_cv, wall_contact=wall_contact)
