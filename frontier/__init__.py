"""FrontierEvolve: a graph-directed evolutionary coding agent.

Deliberately empty. `frontier` is a regular package rather than an implicit
namespace package so that `frontier.types` is unambiguously ours -- without
this file, tooling resolves it as the standard library's `types`. Keeping the
file empty also means importing anything under `frontier` inside the sandbox
costs nothing and adds no attack surface.
"""
