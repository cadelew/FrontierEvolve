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

## What good packings look like

The score is the sum of radii, so many circles of moderate size beat a few
large ones plus a scattering of specks. Some structure worth knowing:

**A uniform grid is weak.** It wastes the space between circles and forces
every radius down to the same value. It is the obvious first answer and it is
roughly 18% short of the best known result at `n = 26`.

**Hexagonal packing is denser than square packing.** Offsetting alternate
rows by half a cell and reducing the row pitch to `sqrt(3)/2` of the column
pitch fits the same circles into less height, which means every radius can
grow. This is the single largest structural improvement over a grid.

**Radii do not have to be equal.** The best known packings mix sizes: large
circles in the interior, smaller ones filling the gaps at the edges and
corners. A solution that insists on one radius is leaving score on the table,
because the binding constraint is usually one awkward circle near a wall.

**Corners and edges are cheap real estate.** A circle tangent to two walls is
constrained on only two sides. Placing circles into all four corners first
and filling inward often beats filling outward from the centre.

**Tangency is where the score is.** In an optimal packing almost every circle
touches either a wall or another circle. If your circles have visible gaps,
there is a larger radius available. The tolerance is `1e-9`, so you can place
circles exactly tangent without a safety margin — and a safety margin applied
to every circle is a large amount of score given away.

## Improving an existing solution

Two approaches that work, in rough order of payoff:

1. **Change the structure.** Move from a grid to a hexagonal arrangement, or
   to a corner-first layout, or to a mixed-radius scheme. This is where the
   large gains are.
2. **Grow the radii to contact.** Given fixed centres, each radius can be
   raised until it touches its nearest neighbour or a wall. Computing that
   directly is far more effective than guessing a global scale factor.

A physical way to think about the second: repeatedly move each circle away
from whatever it overlaps most and grow it until it makes contact. A few
dozen iterations of that converges to something respectable.

## Common mistakes

- Returning fewer or more than `n` circles. The count is checked first.
- Returning a radius of exactly `0` for circles you could not place. Zero and
  negative radii are rejected outright; a tiny positive radius scores.
- Forgetting that the square is `[0, 1]`, not `[-1, 1]`.
- Applying a global safety factor like `r * 0.99` to avoid overlap. This
  costs 1% of the total score. Compute exact contact instead.
- Using `random` without a fixed seed. The evaluation is repeated, and a
  solution that scores well only sometimes is not a solution.
