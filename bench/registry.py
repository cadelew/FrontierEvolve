"""Named benchmark tasks.

The mapping lives here rather than in `frontier` so the engine stays
independent of which benchmarks happen to exist.
"""

from __future__ import annotations

TASKS: dict[str, str] = {
    "circle_packing": "bench.tasks.circle_packing.task:SPEC",
    # Test infrastructure, not a benchmark -- see its evaluator docstring.
    "sleep_probe": "bench.tasks.sleep_probe.task:SPEC",
}


def resolve(name_or_ref: str) -> str:
    """A registry name, or a `module:ATTR` reference passed straight through."""
    if ":" in name_or_ref:
        return name_or_ref
    try:
        return TASKS[name_or_ref]
    except KeyError:
        raise KeyError(f"unknown task {name_or_ref!r}; known: {', '.join(sorted(TASKS))}") from None
