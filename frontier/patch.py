"""SEARCH/REPLACE diff parsing and application.

The Generator returns diffs, never full rewrites: output tokens dominate LLM
cost, so keeping edits small is what makes cheap-tier routing pay (see the
plan's "Cost & routing design"). This module turns a model's raw response
text into a new program, or into a *typed* reason why it couldn't.

Format (git conflict markers, prior art named in the AlphaEvolve paper --
implemented here from the paper and first principles, not from OpenEvolve;
see PROVENANCE.md):

    <<<<<<< SEARCH
    text to find
    =======
    text to put there instead
    >>>>>>> REPLACE

Matching is deliberately strict: two tiers, both requiring a *unique* match
that begins at a line boundary.

  1. Exact substring, line-aligned.
  2. Whitespace-tolerant line match (CRLF normalized, trailing whitespace
     ignored per line). Leading indentation is NOT ignored -- it is
     semantic in Python.

There is no third fuzzy/difflib tier, and ambiguity never resolves to "first
match". Silently patching the wrong site produces a candidate that parses,
runs, and gets scored -- a wrong number recorded as fact, which is the same
class of failure as a missing cache-key component. Rejecting the diff and
letting the scheduler spend another cheap sample is strictly better.

Line alignment is what makes tier 1 safe, and it is free: the block format is
inherently line-oriented, so a parsed SEARCH always consists of whole lines.
Without it, a SEARCH indented four spaces would happily match the tail of a
line indented eight -- the same characters, the wrong site, and a plausible
enough result to be scored rather than caught.
"""

from __future__ import annotations

import dataclasses
import enum
import itertools
import re
from collections.abc import Sequence

# Markers. SEARCH/REPLACE carry a disambiguating keyword so a shorter run of
# angle brackets is safe to accept; the divider does not, so it demands the
# canonical seven `=` to avoid mistaking a line of source for a divider.
_SEARCH_RE = re.compile(r"^<{5,}\s*SEARCH\s*$")
_DIVIDER_RE = re.compile(r"^={7,}\s*$")
_REPLACE_RE = re.compile(r"^>{5,}\s*REPLACE\s*$")

# Models habitually wrap diffs in markdown fences. Stripped only *between*
# blocks -- a fence inside a SEARCH or REPLACE body is candidate source.
_FENCE_RE = re.compile(r"^\s*`{3,}\s*[\w+-]*\s*$")

_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")


class PatchFailure(enum.Enum):
    """Closed set of ways a model response can fail to become a program.

    Kept closed for the same reason as `FailureKind`: these drive different
    responses (a SEARCH_NOT_FOUND is worth another sample; a NO_OP means the
    model had nothing to say and must not be counted as a candidate).
    """

    NO_BLOCKS = "no_blocks"  # response contained no diff at all
    MALFORMED = "malformed"  # markers present but out of order or unterminated
    TRUNCATED = "truncated"  # unterminated *and* the API told us why
    EMPTY_SEARCH = "empty_search"
    SEARCH_NOT_FOUND = "search_not_found"  # the most common failure by far
    AMBIGUOUS_MATCH = "ambiguous_match"  # appears more than once
    OVERLAPPING_EDITS = "overlapping_edits"
    NO_OP = "no_op"  # changes nothing


@dataclasses.dataclass(frozen=True, slots=True)
class Edit:
    """One SEARCH/REPLACE block."""

    search: str
    replace: str
    ordinal: int  # 0-based position in the response; used only in messages


@dataclasses.dataclass(frozen=True, slots=True)
class PatchResult:
    ok: bool
    text: str | None  # the patched program; None iff not ok
    edits_applied: int
    failure: PatchFailure | None
    detail: str = ""
    """Human- and LLM-readable explanation. Fed back to the Debugger (M4) and
    recorded on the gate rejection, so it must say enough to act on."""
    matched_loosely: int = 0
    """How many edits needed the whitespace-tolerant tier. A persistently high
    ratio means the prompt is not showing the model exact source text."""

    def __post_init__(self) -> None:
        if self.ok and (self.failure is not None or self.text is None):
            raise ValueError("a successful PatchResult must carry text and no failure")
        if not self.ok and (self.failure is None or self.text is not None):
            raise ValueError("a failed PatchResult must carry a failure and no text")


@dataclasses.dataclass(frozen=True, slots=True)
class _Line:
    content: str  # without the line terminator
    start: int  # offset of the first character
    content_end: int  # offset just past `content`
    full_end: int  # offset just past the terminator (== content_end at EOF)


def _split_lines(text: str) -> list[_Line]:
    """Split on line breaks, keeping exact offsets into `text`.

    Deliberately not `str.splitlines()`, which also breaks on form feed and
    the exotic Unicode separators -- those are ordinary characters in source
    code and splitting on them would corrupt offsets.
    """
    lines: list[_Line] = []
    pos = 0
    for m in _LINE_BREAK_RE.finditer(text):
        lines.append(_Line(text[pos : m.start()], pos, m.start(), m.end()))
        pos = m.end()
    lines.append(_Line(text[pos:], pos, len(text), len(text)))
    return lines


def _norm(content: str) -> str:
    return content.rstrip()


def parse_blocks(response_text: str) -> tuple[tuple[Edit, ...], PatchFailure | None]:
    """Extract SEARCH/REPLACE blocks. Returns (edits, failure); on failure the
    edits parsed so far are still returned, for diagnostics."""
    edits: list[Edit] = []
    search_buf: list[str] = []
    replace_buf: list[str] = []
    state = "idle"

    for raw in _split_lines(response_text):
        line = raw.content
        stripped = line.strip()

        if state == "idle":
            if _SEARCH_RE.match(stripped):
                state = "search"
                search_buf = []
                continue
            # A stray divider or terminator outside any block means the model
            # emitted markers in the wrong order.
            if _DIVIDER_RE.match(stripped) or _REPLACE_RE.match(stripped):
                return tuple(edits), PatchFailure.MALFORMED
            continue  # prose, fences, blank lines between blocks

        if state == "search":
            if _DIVIDER_RE.match(stripped):
                state = "replace"
                replace_buf = []
                continue
            if _SEARCH_RE.match(stripped) or _REPLACE_RE.match(stripped):
                return tuple(edits), PatchFailure.MALFORMED
            search_buf.append(line)
            continue

        # state == "replace"
        if _REPLACE_RE.match(stripped):
            edits.append(Edit(search=_join(search_buf), replace=_join(replace_buf), ordinal=len(edits)))
            state = "idle"
            continue
        if _SEARCH_RE.match(stripped) or _DIVIDER_RE.match(stripped):
            return tuple(edits), PatchFailure.MALFORMED
        replace_buf.append(line)

    if state != "idle":
        # Unterminated. `max_tokens` is the API telling us the response was cut
        # off, which is a different problem (retry with more budget) from the
        # model simply emitting broken markers (retry with a better prompt).
        return tuple(edits), PatchFailure.MALFORMED

    if not edits:
        return (), PatchFailure.NO_BLOCKS
    return tuple(edits), None


def _join(buf: list[str]) -> str:
    """Body lines back into text. Blocks always represent whole lines, so a
    non-empty body ends with a newline -- which is what lets a match consume
    the source's own line terminator."""
    if not buf:
        return ""
    return "\n".join(buf) + "\n"


def _resolve(source: str, src_lines: list[_Line], edit: Edit) -> tuple[int, int] | PatchFailure:
    """Find the unique span of `source` that `edit.search` refers to."""
    if not edit.search:
        return PatchFailure.EMPTY_SEARCH

    # Tier 1: exact, but only at a line boundary. See the module docstring for
    # why the alignment check is load-bearing rather than cosmetic.
    exact: list[int] = []
    at = source.find(edit.search)
    while at != -1:
        if at == 0 or source[at - 1] in "\n\r":
            exact.append(at)
        at = source.find(edit.search, at + 1)
    if len(exact) > 1:
        return PatchFailure.AMBIGUOUS_MATCH
    if len(exact) == 1:
        return (exact[0], exact[0] + len(edit.search))

    # Tier 2: whitespace-tolerant, line-aligned.
    ends_with_break = edit.search.endswith(("\n", "\r"))
    needle_lines = _split_lines(edit.search)
    if ends_with_break:
        needle_lines = needle_lines[:-1]  # drop the empty trailing segment
    if not needle_lines:
        return PatchFailure.EMPTY_SEARCH

    needle = [_norm(line.content) for line in needle_lines]
    hay = [_norm(line.content) for line in src_lines]

    hits = [i for i in range(len(hay) - len(needle) + 1) if hay[i : i + len(needle)] == needle]
    if not hits:
        return PatchFailure.SEARCH_NOT_FOUND
    if len(hits) > 1:
        return PatchFailure.AMBIGUOUS_MATCH

    i = hits[0]
    last = src_lines[i + len(needle) - 1]
    return (src_lines[i].start, last.full_end if ends_with_break else last.content_end)


def apply_edits(source: str, edits: Sequence[Edit]) -> PatchResult:
    """Apply every edit, or none.

    All spans are resolved against the *original* source and applied as a
    single splice, so edit N's SEARCH can never be affected by edit N-1's
    REPLACE -- order-dependence there would make the result depend on the
    order the model happened to emit blocks in.
    """
    if not edits:
        return PatchResult(False, None, 0, PatchFailure.NO_BLOCKS, "no SEARCH/REPLACE blocks to apply")

    src_lines = _split_lines(source)
    spans: list[tuple[int, int, Edit]] = []
    loose = 0

    for edit in edits:
        resolved = _resolve(source, src_lines, edit)
        if isinstance(resolved, PatchFailure):
            return PatchResult(False, None, 0, resolved, _explain(resolved, edit))
        start, end = resolved
        if source[start:end] != edit.search:
            loose += 1
        spans.append((start, end, edit))

    # No-op blocks are rejected even when other blocks in the same response do
    # real work: a block that changes nothing is a degenerate proposal, and the
    # plan requires no-ops not be counted as candidates.
    for _start, _end, edit in spans:
        if edit.search == edit.replace:
            return PatchResult(
                False, None, 0, PatchFailure.NO_OP, f"block #{edit.ordinal + 1}: SEARCH and REPLACE are identical"
            )

    ordered = sorted(spans, key=lambda s: s[0])
    for (a_start, a_end, a_edit), (b_start, _b_end, b_edit) in itertools.pairwise(ordered):
        if b_start < a_end:
            return PatchResult(
                False,
                None,
                0,
                PatchFailure.OVERLAPPING_EDITS,
                f"blocks #{a_edit.ordinal + 1} and #{b_edit.ordinal + 1} edit overlapping regions "
                f"[{a_start}:{a_end}] and [{b_start}:{_b_end}]",
            )

    out: list[str] = []
    cursor = 0
    for start, end, edit in ordered:
        out.append(source[cursor:start])
        out.append(edit.replace)
        cursor = end
    out.append(source[cursor:])
    text = "".join(out)

    if text == source:
        # Reachable without any per-edit no-op: a loose match can span text that
        # differs from SEARCH only in trailing whitespace, which REPLACE then
        # restores verbatim.
        return PatchResult(False, None, 0, PatchFailure.NO_OP, "the patched program is identical to the original")

    return PatchResult(True, text, len(edits), None, "", loose)


def apply_response(source: str, response_text: str, *, stop_reason: str | None = None) -> PatchResult:
    """Parse a raw model response and apply it to `source`.

    `stop_reason` comes straight from the API. It is the only way to tell a
    response the model truncated at `max_tokens` from one where it simply
    wrote broken markers -- the text looks identical.
    """
    edits, failure = parse_blocks(response_text)
    if failure is PatchFailure.MALFORMED and stop_reason == "max_tokens":
        return PatchResult(
            False,
            None,
            0,
            PatchFailure.TRUNCATED,
            f"response was cut off at max_tokens with an unterminated block ({len(edits)} complete blocks parsed)",
        )
    if failure is not None:
        return PatchResult(False, None, 0, failure, _explain(failure, None))
    return apply_edits(source, edits)


def _explain(failure: PatchFailure, edit: Edit | None) -> str:
    where = f"block #{edit.ordinal + 1}: " if edit is not None else ""
    preview = _preview(edit.search) if edit is not None else ""
    match failure:
        case PatchFailure.NO_BLOCKS:
            return "response contained no SEARCH/REPLACE blocks"
        case PatchFailure.MALFORMED:
            return "SEARCH/REPLACE markers are out of order or a block was never terminated"
        case PatchFailure.EMPTY_SEARCH:
            return f"{where}SEARCH section is empty"
        case PatchFailure.SEARCH_NOT_FOUND:
            return f"{where}SEARCH text does not appear in the program: {preview}"
        case PatchFailure.AMBIGUOUS_MATCH:
            return f"{where}SEARCH text appears more than once; include surrounding lines to disambiguate: {preview}"
        case _:
            return f"{where}{failure.value}"


def _preview(text: str, limit: int = 200) -> str:
    flat = text.strip()
    if len(flat) > limit:
        flat = flat[:limit] + "..."
    return repr(flat)
