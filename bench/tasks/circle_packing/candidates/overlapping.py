"""Deliberately invalid: every circle is identical and overlapping. Exists
to prove the evaluator's constraint checking actually rejects bad output,
not just to demonstrate a passing case."""


def pack(n):
    return [(0.5, 0.5, 0.3) for _ in range(n)]
