"""Loading a TaskSpec by reference.

`frontier` must not import `bench`: the engine has no business knowing which
benchmarks exist, and a dependency that direction would make the package
un-installable without them.
"""

from __future__ import annotations

import importlib

from frontier.spec import TaskSpec


def load_spec(ref: str) -> TaskSpec:
    """Load a TaskSpec from a `package.module:ATTRIBUTE` reference."""
    if ":" not in ref:
        raise ValueError(f"task reference must look like 'package.module:ATTR', got {ref!r}")
    module_name, _, attr = ref.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"cannot import {module_name!r} for task {ref!r}: {exc}") from exc
    try:
        spec = getattr(module, attr)
    except AttributeError:
        raise ValueError(f"{module_name!r} has no attribute {attr!r}") from None
    if not isinstance(spec, TaskSpec):
        raise TypeError(f"{ref} is a {type(spec).__name__}, not a TaskSpec")
    return spec
