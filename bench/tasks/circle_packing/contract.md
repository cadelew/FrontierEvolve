# Circle packing

Place `n` circles inside the unit square `[0, 1] x [0, 1]` so that no two
overlap, maximizing the sum of their radii.

## What you must define

```python
def pack(n: int) -> list[tuple[float, float, float]]: ...
```

Return exactly `n` tuples of `(x, y, r)`: centre coordinates and radius.

## How a submission is scored

A submission is rejected outright, with no score, if any of these hold:

- `pack` returns something other than exactly `n` items
- any item is not three numbers
- any radius is zero or negative
- any circle extends outside the unit square
- any two circles overlap

Two circles `i` and `j` overlap when the distance between their centres is
less than `r_i + r_j`. Boundary contact is allowed: circles may touch each
other and the walls of the square. Comparisons use a tolerance of `1e-9`, so
exact tangency is safe and does not need a defensive margin.

Otherwise the score is `sum(r)`, and higher is better.

## Known reference points

A regular grid gives roughly `n / (2 * ceil(sqrt(n)))`. For `n = 26` that is
about 2.17. The best published result for `n = 26` is about 2.635, so there
is substantial room above a grid — the good packings are irregular, mix
radii, and press circles into the corners.

## Constraints

Pure Python plus the standard library. No network, no filesystem, no
subprocesses; the evaluation sandbox denies all three. `pack` must return
within the stage's time limit.
