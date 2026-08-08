"""What candidates are told they can import.

The circle-packing task spent three runs and roughly $11 plateaued against
a ceiling its own contract imposed: "Pure Python plus the standard library"
meant no candidate ever tried `scipy.optimize`, which is exactly what both
AlphaEvolve and OpenEvolve used to reach 2.635. These pin the mechanism
that replaced that hardcoded prose.
"""

from frontier.llm.prompt import PromptBuilder
from frontier.sandbox.environment import (
    _requirement_names,
    describe_environment,
    importable_packages,
)


def test_engine_plumbing_is_not_offered_to_candidates():
    """anthropic, psycopg and httpx are installed, but they are the engine's
    dependencies. Listing them invites a candidate to import a database
    driver inside a sandbox with no network, which can only waste a call."""
    names = {name for name, _ in importable_packages()}
    assert "anthropic" not in names
    assert "httpx" not in names
    assert not any(n.startswith("psycopg") for n in names)


def test_test_tooling_is_not_offered_either():
    names = {name for name, _ in importable_packages()}
    for tool in ("pytest", "mypy", "ruff", "pluggy"):
        assert tool not in names, f"{tool} is dev tooling, not a candidate library"


def test_libraries_meant_for_candidates_are_offered():
    names = {name for name, _ in importable_packages()}
    assert "numpy" in names
    assert "scipy" in names


def test_versions_are_reported():
    """A model choosing an API needs to know which version it is writing
    against."""
    versions = dict(importable_packages())
    assert versions["scipy"][0].isdigit()


def test_the_listing_is_stable_across_calls():
    """It sits in the prompt's cached prefix. A listing that reordered
    between calls would invalidate the cache on every request."""
    assert importable_packages() == importable_packages()
    assert describe_environment() == describe_environment()


def test_an_extra_is_matched_whichever_way_the_backend_quotes_it():
    """hatchling writes `extra == 'dev'`; other backends use double quotes.
    Matching only one silently excluded nothing, and dev tooling leaked into
    the candidate-facing list."""
    single = ["pytest>=8.0; extra == 'dev'"]
    double = ['pytest>=8.0; extra == "dev"']
    assert _requirement_names(single, extra="dev") == {"pytest"}
    assert _requirement_names(double, extra="dev") == {"pytest"}


def test_base_dependencies_exclude_anything_behind_an_extra():
    specs = ["anthropic>=0.40", "numpy>=1.26; extra == 'numpy'"]
    assert _requirement_names(specs, extra=None) == {"anthropic"}


def test_version_specifiers_are_stripped_from_names():
    specs = ["psycopg[binary]>=3.2", "zstandard>=0.22", "types-psutil>=6"]
    assert _requirement_names(specs, extra=None) == {"psycopg", "zstandard", "types-psutil"}


def test_the_environment_reaches_the_cached_prefix_not_the_volatile_part():
    """Byte-identical on every call of a run, so it belongs in the half that
    is cached rather than re-sent."""
    builder = PromptBuilder(task_name="circle_packing", contract="(contract)")
    stable = "\n".join(builder.stable_prefix())
    assert "Available to import" in stable
    assert "scipy" in stable


def test_a_task_no_longer_has_to_name_its_libraries():
    """The point of the mechanism: the listing comes from the environment,
    so a contract that says nothing about libraries still gets an accurate
    one, and installing a package updates every task at once."""
    builder = PromptBuilder(task_name="anything", contract="a contract mentioning no libraries at all")
    stable = "\n".join(builder.stable_prefix())
    assert "numpy" in stable
