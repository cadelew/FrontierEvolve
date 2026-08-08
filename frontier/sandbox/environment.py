"""What a candidate program can import.

A model writing a candidate has no way to know what is installed. It can
guess, and a wrong guess costs a whole call: the import fails, the driver
reports `candidate_import_error`, and the candidate scores nothing.

The circle-packing task made that concrete and expensive. Its contract said
"Pure Python plus the standard library", so no candidate ever tried
`scipy.optimize` -- and posing the packing as a constrained optimization
with SLSQP is precisely what both AlphaEvolve and OpenEvolve used to reach
2.635. Three runs plateaued at 2.62 against a ceiling the task itself had
imposed.

The fix is not to name scipy in that task's prose, which would only move
the hardcoding somewhere else and teach the system nothing. It is to tell
every model, on every task, what is actually importable -- read from the
environment rather than curated by hand. Install a package and the next
prompt knows about it.

This is the *proactive* half. The reactive half already worked: a failed
import surfaces as a typed failure whose signature carries the
`ModuleNotFoundError` verbatim, so a model that guesses wrong is told
exactly what was missing and can adapt on the next attempt.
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

    Sorted, deduplicated, and cached: this goes into the prompt's *stable*
    prefix, so it must be byte-identical across every call of a run or it
    would invalidate the prompt cache on every request.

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
    """The prompt-facing statement of what is available.

    Deliberately says nothing about *when* to use any of it. Which library
    suits a problem is the search's job to discover; this only removes the
    excuse that it could not have known the library was there.
    """
    packages = importable_packages()
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if not packages:
        return f"## Available to import\n\nPython {version} and its standard library. No third-party packages."
    listed = ", ".join(f"`{name}` ({ver})" for name, ver in packages)
    return (
        f"## Available to import\n\n"
        f"Python {version} and its standard library, plus these installed packages: {listed}.\n\n"
        "Importing anything not listed fails the candidate outright, so check this list rather than guessing."
    )
