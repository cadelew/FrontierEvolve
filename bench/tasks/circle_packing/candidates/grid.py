"""A naive grid packing: equal-radius circles on a regular grid. Valid
(non-overlapping, in-bounds) but far from optimal -- representative of
what a first LLM attempt might produce, and a stand-in for a real
candidate until the Generator (M1+) exists."""

import math


def pack(n):
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    r = min(1.0 / (2 * cols), 1.0 / (2 * rows))

    circles = []
    idx = 0
    for row in range(rows):
        for col in range(cols):
            if idx >= n:
                break
            x = (col + 0.5) / cols
            y = (row + 0.5) / rows
            circles.append((x, y, r))
            idx += 1
    return circles
