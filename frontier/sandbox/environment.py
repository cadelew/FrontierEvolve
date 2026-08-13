"""Facts about the candidate runtime.

The prompt intentionally does not enumerate installed packages. Availability
is discoverable by attempting an import and reading typed failure feedback;
listing packages ahead of time would turn the environment into a menu and
make a claimed algorithmic discovery dependent on an authored hint.

`importable_packages` remains useful to the sandbox allow-list and diagnostics
but is never rendered into model context.
"""

from __future__ import annotations

import functools
import importlib.metadata
import sys

_SELF = "frontier-evolve"
_OWN_MODULES = frozenset({"frontier", "bench"})
# Binary sub-packages whose parent distribution is already excluded.
_SUBPACKAGE_PREFIXES = ("psycopg",)
# Extras whose packages exist to build and test the engine, not to be
# imported by candidates.
_ENGINE_EXTRAS = ("dev", "wandb")


def _normalize(name: str) -> str:
    return name.lower().replace("_", "-")


def _requirement_names(requires: list[str] | None, *, extra: str | None) -> set[str]:
    """Distribution names from a `requires` list, filtered to one extra.

    `extra=None` selects the base dependencies -- the ones with no
    `extra == "..."` marker, which is what the engine needs merely to run.
    """
    names: set[str] = set()
    for spec in requires or []:
        head, _, marker = spec.partition(";")
        if extra is None:
            if "extra ==" in marker:
                continue
        else:
            # Metadata quotes the extra with either style depending on the
            # build backend -- hatchling emits `extra == 'dev'`, others emit
            # double quotes. Matching only one silently excluded nothing.
            if f"extra == '{extra}'" not in marker and f'extra == "{extra}"' not in marker:
                continue
        name = head.strip().split("[")[0]
        for sep in ("<", ">", "=", "!", "~", " ", "("):
            name = name.split(sep)[0]
        if name:
            names.add(_normalize(name))
    return names


def _engine_closure() -> set[str]:
    """Every distribution the engine itself pulls in, transitively.

    Excluded from what candidates are told about: `anthropic`, `psycopg` and
    `httpx` are installed, but they are the engine's plumbing. Listing them
    invites a candidate to import a database driver inside a sandbox with no
    network, which can only waste a call.

    Computed rather than denylisted so it stays correct as dependencies
    change -- a hand-maintained list is wrong the first time someone adds a
    package and forgets.
    """
    try:
        direct = importlib.metadata.requires(_SELF)
    except importlib.metadata.PackageNotFoundError:
        return set()

    frontier_set = _requirement_names(direct, extra=None)
    for extra in _ENGINE_EXTRAS:
        frontier_set |= _requirement_names(direct, extra=extra)

    closure: set[str] = set()
    while frontier_set:
        name = frontier_set.pop()
        if name in closure:
            continue
        closure.add(name)
        try:
            deps = importlib.metadata.requires(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        frontier_set |= _requirement_names(deps, extra=None) - closure
    return closure


@functools.lru_cache(maxsize=1)
def importable_packages() -> tuple[tuple[str, str], ...]:
    """Third-party top-level modules a candidate can import, with versions.

    Sorted, deduplicated, and cached for diagnostics. The inventory is never
    included in model prompts: candidates learn about unavailable imports only
    from exact evaluation failures.

    Read from installed distribution metadata rather than by attempting
    imports -- importing arbitrary packages here would execute their
    top-level code inside the engine, which is exactly what the sandbox
    exists to avoid doing.
    """
    excluded = _engine_closure() | {_normalize(_SELF)}
    found: dict[str, str] = {}
    for module, distributions in importlib.metadata.packages_distributions().items():
        if module in _OWN_MODULES or module.startswith("_"):
            continue
        if module.startswith(_SUBPACKAGE_PREFIXES):
            continue
        for dist in distributions:
            if _normalize(dist) in excluded:
                continue
            try:
                found[module] = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                continue
            break
    return tuple(sorted(found.items()))


def describe_environment() -> str:
    """Stable, capability-neutral facts shown to every candidate author."""
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        "## Runtime environment\n\n"
        f"Candidate programs run on Python {version}. Third-party modules may be present, but their names are not "
        "listed: choose imports from your own plan. An unavailable import is reported with its exact error.\n\n"
        "The sandbox has no network access, cannot create subprocesses, and cannot read project or evaluator files."
    )
