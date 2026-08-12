# Circle packing

Place `n` circles inside the unit square `[0, 1] x [0, 1]` so that no two
overlap, maximizing the sum of their radii.

## What you must define

```python
def pack(n: int) -> list[tuple[float, float, float]]: ...
```

Return exactly `n` tuples of `(x, y, r)`, where `(x, y)` is the centre and
`r` is the radius.

## Scoring and validity

A result is rejected if it does not contain exactly `n` numeric triples, if
any radius is non-positive, if any circle leaves the unit square, or if any
two circles overlap. Boundary contact is allowed. Comparisons use a tolerance
of `1e-9`.

Every valid result scores `sum(r)`. Higher is better.

## Runtime contract

The sandbox denies network access, filesystem access outside the candidate
runtime, and subprocess creation. Third-party modules may be present; an
unavailable import is reported as an ordinary candidate failure.

The time remaining for each call is available as
`FRONTIER_TIME_BUDGET_S`, in seconds. The value differs between calls and
already excludes interpreter and import startup. A candidate that exceeds it
is rejected.

The same source and input must return the same packing on repeated
evaluation. Any randomness must therefore be reproducible; a candidate whose
score depends on process IDs, wall-clock time, or operating-system entropy is
not eligible for promotion.
