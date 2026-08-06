"""Program canonicalization for dedup.

LLMs regenerate semantically identical programs constantly -- reindented,
recommented, with a rewritten docstring. Hashing raw bytes would treat each
as new work and pay a full evaluation for it. This module reduces a program
to a canonical form so those collapse into one memo entry.

What is normalized away, and what is deliberately kept:

    removed                          kept
    -------                          ----
    comments (ast.parse drops them)  ALL identifier names
    docstrings                       every literal value
    indentation, blank lines,        statement and import order
    line wrapping, quote style,      decorators, default arguments
    parenthesization, trailing       type annotations
    commas (via ast.unparse)

**Identifier names are never renamed.** Alpha-renaming looks like a bigger
win and is a trap: it collapses `def solve(a, b)` and `def solve(b, a)` into
one hash, and those differ under any positional call site. A dedup collision
does not merely waste work -- it writes one program's score onto another,
which enters the archive and looks exactly like progress. The only safe
direction to err is toward too few hits.

Docstring stripping is the one semantic risk taken here (a program could read
its own `__doc__`). It is worth it because models rewrite docstrings on
almost every edit, and it is opt-out per task via `TaskSpec.normalization`.
"""

from __future__ import annotations

import ast
import hashlib

from frontier.store import content_hash

NORMALIZER_VERSION = "1"
"""Bump on any change to what normalization does. It is a component of the
evaluation cache key, so a bump starts a fresh memo namespace by construction
rather than silently reinterpreting existing rows."""

_DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _DOCSTRING_OWNERS):
            continue
        body = node.body
        if not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            del body[0]
            # A function whose entire body was a docstring still needs one
            # statement to remain unparseable-to-valid-Python.
            if not body and not isinstance(node, ast.Module):
                body.append(ast.Pass())


def normalized_source(source: str) -> str | None:
    """Canonical form of `source`, or None if it cannot be canonicalized.

    None means "hash the bytes instead" -- it is not an error. A candidate
    that does not parse is still a real candidate (it evaluates to NO_PARSE),
    and two different syntax errors must not collide.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        # ValueError covers source containing null bytes, which ast.parse
        # rejects separately from ordinary syntax errors.
        return None
    except RecursionError:
        return None

    _strip_docstrings(tree)
    try:
        return ast.unparse(tree)
    except (RecursionError, ValueError):
        return None


def program_hashes(source_bytes: bytes, *, mode: str = "ast") -> tuple[str, str]:
    """Return `(exact_hash, norm_hash)` for a candidate program.

    Both are recorded on every candidate so we can report how much dedup came
    from normalization *beyond* byte-identity. If that margin turns out to be
    negligible, the whole normalizer is risk with no payoff and should be
    deleted -- which is a question we can only answer by measuring it.
    """
    exact = content_hash(source_bytes)
    if mode == "exact":
        return exact, f"raw:{exact}"

    try:
        text = source_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return exact, f"raw:{exact}"

    normalized = normalized_source(text)
    if normalized is None:
        return exact, f"raw:{exact}"

    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return exact, f"ast{NORMALIZER_VERSION}:{digest}"
