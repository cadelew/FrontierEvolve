"""The SEARCH/REPLACE patcher's failure matrix.

Every member of `PatchFailure` gets a case here, because the patcher's job is
not really "apply diffs" -- it is "refuse, with a typed reason, every diff
that would produce a program the model did not intend". A mis-application
parses, runs, and gets scored, so it is indistinguishable from progress.

The negative cases matter more than the positive ones and are written to fail
loudly if someone later adds a fuzzy-matching tier or a first-match fallback.
"""

import random

import pytest

from frontier.patch import Edit, PatchFailure, apply_edits, apply_response, parse_blocks

SOURCE = """\
def pack(n):
    circles = []
    for i in range(n):
        circles.append((0.5, 0.5, 0.1))
    return circles
"""


def block(search: str, replace: str) -> str:
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


# -- happy paths -----------------------------------------------------------


def test_single_exact_edit():
    r = apply_response(SOURCE, block("    return circles", "    return sorted(circles)"))
    assert r.ok
    assert "return sorted(circles)" in r.text
    assert r.edits_applied == 1
    assert r.matched_loosely == 0
    # Everything else is untouched.
    assert r.text.replace("sorted(circles)", "circles") == SOURCE


def test_two_non_overlapping_edits():
    response = "\n".join(
        [
            block("    circles = []", "    circles = list()"),
            block("    return circles", "    return tuple(circles)"),
        ]
    )
    r = apply_response(SOURCE, response)
    assert r.ok
    assert r.edits_applied == 2
    assert "list()" in r.text and "tuple(circles)" in r.text


def test_second_edit_matches_against_original_not_the_first_result():
    """Edit N's SEARCH must never see edit N-1's REPLACE."""
    response = "\n".join([block("    circles = []", "    return circles"), block("    return circles", "    pass")])
    r = apply_response(SOURCE, response)
    # `    return circles` is unique in the ORIGINAL, so both resolve cleanly.
    assert r.ok
    assert r.text.count("return circles") == 1  # the one edit 1 introduced


def test_markdown_fenced_blocks_are_accepted():
    response = "Here is the change:\n\n```python\n" + block("    return circles", "    return circles[::-1]") + "\n```"
    r = apply_response(SOURCE, response)
    assert r.ok
    assert "circles[::-1]" in r.text


def test_crlf_source_with_lf_diff():
    crlf = SOURCE.replace("\n", "\r\n")
    r = apply_response(
        crlf, block("    circles = []\n    for i in range(n):", "    circles = []\n    for _ in range(n):")
    )
    assert r.ok, r.detail
    assert r.matched_loosely == 1
    assert "for _ in range(n)" in r.text


def test_trailing_whitespace_difference_matches_loosely():
    dirty = SOURCE.replace("    circles = []", "    circles = []   ")
    r = apply_response(
        dirty, block("    circles = []\n    for i in range(n):", "    circles = []\n    for j in range(n):")
    )
    assert r.ok, r.detail
    assert r.matched_loosely == 1


# -- the failure matrix ----------------------------------------------------


def test_search_not_found():
    r = apply_response(SOURCE, block("    return squares", "    return cubes"))
    assert not r.ok
    assert r.failure is PatchFailure.SEARCH_NOT_FOUND
    assert "squares" in r.detail


def test_ambiguous_match_never_falls_back_to_first():
    source = "x = 1\ny = 2\nx = 1\n"
    r = apply_response(source, block("x = 1", "x = 99"))
    assert not r.ok
    assert r.failure is PatchFailure.AMBIGUOUS_MATCH
    # The load-bearing assertion: no text is produced. A "first match wins"
    # fallback would silently patch the wrong site.
    assert r.text is None


def test_leading_indentation_difference_is_not_tolerated():
    """Indentation is semantic in Python, so it is never normalized away --
    unlike trailing whitespace, which the loose tier does forgive."""
    # Under-indented: the characters DO occur inside the source's deeper
    # indentation, so only the line-alignment rule rejects this. Without it,
    # the patch would apply at the wrong column and look plausible.
    under = "    circles.append((0.5, 0.5, 0.1))\n    return circles"  # source uses 8 spaces
    r = apply_response(SOURCE, block(under, "    pass"))
    assert not r.ok
    assert r.failure is PatchFailure.SEARCH_NOT_FOUND

    # Over-indented: rejected by both tiers.
    over = "        return circles"  # source uses 4
    r2 = apply_response(SOURCE, block(over, "        return []"))
    assert not r2.ok
    assert r2.failure is PatchFailure.SEARCH_NOT_FOUND


def test_unindented_fragment_does_not_match_mid_line():
    """The substring hazard the line-alignment rule exists to close."""
    r = apply_response(SOURCE, block("return circles", "return circles[::-1]"))
    assert not r.ok
    assert r.failure is PatchFailure.SEARCH_NOT_FOUND


def test_missing_divider_is_malformed():
    response = "<<<<<<< SEARCH\n    return circles\n>>>>>>> REPLACE"
    r = apply_response(SOURCE, response)
    assert not r.ok
    assert r.failure is PatchFailure.MALFORMED


def test_unterminated_block_at_max_tokens_is_truncated():
    response = "<<<<<<< SEARCH\n    return circles\n=======\n    return sorted("
    r = apply_response(SOURCE, response, stop_reason="max_tokens")
    assert not r.ok
    assert r.failure is PatchFailure.TRUNCATED


def test_unterminated_block_at_end_turn_is_malformed():
    """Same bytes, different diagnosis -- only the API can tell us which."""
    response = "<<<<<<< SEARCH\n    return circles\n=======\n    return sorted("
    r = apply_response(SOURCE, response, stop_reason="end_turn")
    assert not r.ok
    assert r.failure is PatchFailure.MALFORMED


def test_identical_search_and_replace_is_a_no_op():
    r = apply_response(SOURCE, block("    return circles", "    return circles"))
    assert not r.ok
    assert r.failure is PatchFailure.NO_OP


def test_whole_result_no_op_via_loose_match():
    """Not a per-edit no-op: SEARCH differs from the source by trailing
    whitespace, and REPLACE restores exactly what was there."""
    dirty = SOURCE.replace("    circles = []", "    circles = []   ")
    search = "    circles = []\n    for i in range(n):"
    replace = "    circles = []   \n    for i in range(n):"
    r = apply_response(dirty, block(search, replace))
    assert not r.ok
    assert r.failure is PatchFailure.NO_OP


def test_overlapping_edits():
    response = "\n".join(
        [
            block("    circles = []\n    for i in range(n):", "    circles = []"),
            block("    for i in range(n):\n        circles.append((0.5, 0.5, 0.1))", "    pass"),
        ]
    )
    r = apply_response(SOURCE, response)
    assert not r.ok
    assert r.failure is PatchFailure.OVERLAPPING_EDITS


def test_empty_search():
    r = apply_edits(SOURCE, [Edit(search="", replace="x = 1\n", ordinal=0)])
    assert not r.ok
    assert r.failure is PatchFailure.EMPTY_SEARCH


def test_prose_with_no_markers():
    r = apply_response(SOURCE, "I think the packing could be improved by using a hexagonal lattice.")
    assert not r.ok
    assert r.failure is PatchFailure.NO_BLOCKS


def test_markers_out_of_order():
    response = "=======\n    return circles\n>>>>>>> REPLACE"
    r = apply_response(SOURCE, response)
    assert not r.ok
    assert r.failure is PatchFailure.MALFORMED


def test_nested_search_marker_is_malformed():
    response = "<<<<<<< SEARCH\n<<<<<<< SEARCH\n=======\nx\n>>>>>>> REPLACE"
    r = apply_response(SOURCE, response)
    assert not r.ok
    assert r.failure is PatchFailure.MALFORMED


# -- structural invariants -------------------------------------------------


def test_every_failure_kind_has_a_case():
    """Guards against adding a PatchFailure member with no test."""
    covered = {
        PatchFailure.NO_BLOCKS,
        PatchFailure.MALFORMED,
        PatchFailure.TRUNCATED,
        PatchFailure.EMPTY_SEARCH,
        PatchFailure.SEARCH_NOT_FOUND,
        PatchFailure.AMBIGUOUS_MATCH,
        PatchFailure.OVERLAPPING_EDITS,
        PatchFailure.NO_OP,
    }
    assert covered == set(PatchFailure)


def test_parse_blocks_reports_ordinals_in_response_order():
    response = "\n".join([block("a", "b"), block("c", "d"), block("e", "f")])
    edits, failure = parse_blocks(response)
    assert failure is None
    assert [e.ordinal for e in edits] == [0, 1, 2]
    assert [e.search for e in edits] == ["a\n", "c\n", "e\n"]


@pytest.mark.parametrize("seed", range(25))
def test_randomized_round_trip(seed):
    """Replace a random contiguous line span with a marker and assert the
    marker lands in the right place and nothing else moved."""
    rng = random.Random(seed)
    lines = SOURCE.splitlines(keepends=True)
    start = rng.randrange(len(lines))
    end = rng.randrange(start + 1, len(lines) + 1)
    search = "".join(lines[start:end])
    marker = f"# MARKER-{seed}\n"

    r = apply_response(SOURCE, block(search.rstrip("\n"), marker.rstrip("\n")))
    assert r.ok, f"{r.failure}: {r.detail}"
    expected = "".join(lines[:start]) + marker + "".join(lines[end:])
    assert r.text == expected
