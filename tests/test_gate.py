"""The gate's rejection taxonomy.

Every member of `GateRejection` gets a case, for the same reason the patcher's
matrix is exhaustive: the M1 criterion is "zero *unhandled* patch failures",
which is only meaningful if every handled one carries a typed reason.

The gate's restraint is as important as its checks. It makes no quality
judgement, so there is deliberately no test here for rejecting an "implausible"
or "unoriginal" program -- an LLM critic gating on taste homogenizes the
population and kills the diversity the search runs on.
"""

import pytest

from bench.tasks.circle_packing.task import SPEC
from frontier.agents.gate import Gate, GateRejection, SeenIndex

SOURCE = """\
import math


def pack(n):
    cols = math.ceil(math.sqrt(n))
    r = 1.0 / (2 * cols)
    return [((i % cols + 0.5) / cols, (i // cols + 0.5) / cols, r) for i in range(n)]
"""


def block(search: str, replace: str) -> str:
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


@pytest.fixture
def gate():
    return Gate(SPEC, SeenIndex())


def test_a_clean_edit_is_admitted(gate):
    verdict = gate.check(parent_source=SOURCE, diff_text=block("    r = 1.0 / (2 * cols)", "    r = 0.9 / (2 * cols)"))
    assert verdict.admitted
    assert verdict.source is not None
    assert verdict.norm_hash and verdict.exact_hash
    assert not gate.rejections


def test_a_patch_that_does_not_apply_is_rejected_before_any_subprocess(gate):
    verdict = gate.check(parent_source=SOURCE, diff_text=block("nonexistent line", "whatever"))
    assert not verdict.admitted
    assert verdict.rejection is GateRejection.PATCH_FAILED
    assert "search_not_found" in verdict.detail


def test_a_no_op_reply_is_not_counted_as_a_candidate(gate):
    """Counting it would inflate every rate the milestone reports."""
    verdict = gate.check(parent_source=SOURCE, diff_text=block("    r = 1.0 / (2 * cols)", "    r = 1.0 / (2 * cols)"))
    assert not verdict.admitted
    assert verdict.rejection is GateRejection.PATCH_FAILED
    assert "no_op" in verdict.detail


def test_a_patch_producing_invalid_python_is_rejected(gate):
    verdict = gate.check(parent_source=SOURCE, diff_text=block("    r = 1.0 / (2 * cols)", "    r = ((("))
    assert not verdict.admitted
    assert verdict.rejection is GateRejection.NO_PARSE


def test_a_program_missing_the_required_symbol_is_rejected(gate):
    """Paying a sandbox spawn to discover the function is not there is the
    kind of waste the cascade exists to avoid."""
    verdict = gate.check(parent_source=SOURCE, diff_text=block("def pack(n):", "def solve(n):"))
    assert not verdict.admitted
    assert verdict.rejection is GateRejection.MISSING_SYMBOL
    assert "pack" in verdict.detail


def test_a_denied_import_is_filtered(gate):
    verdict = gate.check(parent_source=SOURCE, diff_text=block("import math", "import math\nimport socket"))
    assert not verdict.admitted
    assert verdict.rejection is GateRejection.DENIED_IMPORT
    assert "socket" in verdict.detail


def test_the_import_filter_is_not_the_security_boundary(gate):
    """It only saves a spawn. A candidate that reaches the sandbox with a
    denied import is contained there, which is what the adversarial suite
    proves -- so this list can be incomplete without being unsafe."""
    verdict = gate.check(parent_source=SOURCE, diff_text=block("import math", "import math\nimport os"))
    assert verdict.admitted  # `os` is not on the list, and that is fine


def test_an_oversized_program_is_rejected(gate):
    gate.max_source_bytes = 200
    verdict = gate.check(
        parent_source=SOURCE, diff_text=block("    r = 1.0 / (2 * cols)", "    r = 1.0\n" + "    # pad\n" * 50)
    )
    assert not verdict.admitted
    assert verdict.rejection is GateRejection.TOO_LARGE


def test_a_byte_identical_reproposal_is_rejected(gate):
    diff = block("    r = 1.0 / (2 * cols)", "    r = 0.9 / (2 * cols)")
    assert gate.check(parent_source=SOURCE, diff_text=diff).admitted
    second = gate.check(parent_source=SOURCE, diff_text=diff)
    assert not second.admitted
    assert second.rejection is GateRejection.DUPLICATE_EXACT


def test_a_reproposal_differing_only_in_comments_is_rejected(gate):
    """The case byte-hashing misses. Models rewrite comments constantly, and
    each rewrite would otherwise buy a full cascade."""
    assert gate.check(
        parent_source=SOURCE, diff_text=block("    r = 1.0 / (2 * cols)", "    r = 0.9 / (2 * cols)")
    ).admitted
    second = gate.check(
        parent_source=SOURCE,
        diff_text=block("    r = 1.0 / (2 * cols)", "    r = 0.9 / (2 * cols)  # tightened"),
    )
    assert not second.admitted
    assert second.rejection is GateRejection.DUPLICATE_NORMALIZED


def test_every_rejection_kind_is_reachable(gate):
    """Guards against adding a GateRejection member with no path to it."""
    covered = {
        GateRejection.PATCH_FAILED,
        GateRejection.NO_PARSE,
        GateRejection.MISSING_SYMBOL,
        GateRejection.DENIED_IMPORT,
        GateRejection.TOO_LARGE,
        GateRejection.DUPLICATE_EXACT,
        GateRejection.DUPLICATE_NORMALIZED,
    }
    assert covered == set(GateRejection)


def test_rejections_are_counted_by_kind(gate):
    gate.check(parent_source=SOURCE, diff_text=block("missing", "x"))
    gate.check(parent_source=SOURCE, diff_text=block("also missing", "x"))
    assert gate.rejections[GateRejection.PATCH_FAILED] == 2


def test_checks_run_cheapest_first(gate):
    """A program that both fails to patch and would not parse is reported as
    a patch failure -- the cheaper diagnosis, and the accurate one."""
    verdict = gate.check(parent_source=SOURCE, diff_text=block("not present", "((("))
    assert verdict.rejection is GateRejection.PATCH_FAILED


def test_the_seen_index_is_shared_so_dedup_spans_gates():
    """Two gates over one run must not each admit the same program."""
    seen = SeenIndex()
    a, b = Gate(SPEC, seen), Gate(SPEC, seen)
    diff = block("    r = 1.0 / (2 * cols)", "    r = 0.9 / (2 * cols)")
    assert a.check(parent_source=SOURCE, diff_text=diff).admitted
    assert not b.check(parent_source=SOURCE, diff_text=diff).admitted
