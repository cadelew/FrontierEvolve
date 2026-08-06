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
"""

from __future__ import annotations

import importlib.util
import pathlib

from frontier.spec import EvalOutcome
from frontier.types import FailureKind

_EPS = 1e-9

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

    return EvalOutcome.success(total_radius=sum(r for _, _, r in parsed))
