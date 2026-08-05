"""Circle packing: place n non-overlapping circles inside the unit square,
maximizing the sum of radii. Same objective AlphaEvolve's paper used for
its published circle-packing result (n=26, sum ~2.635) — chosen as
FrontierEvolve's first benchmark task for direct comparability, though M0
runs it at a much smaller n for a fast smoke test, not as a real search.

Candidate contract: a module defining

    def pack(n: int) -> list[tuple[float, float, float]]

returning exactly n (x, y, r) tuples.
"""

from __future__ import annotations

from frontier.spec import EvalOutcome
from frontier.types import FailureKind

FULL_N = 10
PARSE_CHECK_N = 3
_EPS = 1e-9


def evaluate(candidate, stage, shard_id, seed):
    n = PARSE_CHECK_N if stage == "parse_check" else FULL_N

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
