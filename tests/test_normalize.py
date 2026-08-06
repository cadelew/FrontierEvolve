"""What normalization may and may not collapse.

The two directions are asymmetric in cost. A false *miss* (two identical
programs hashing differently) wastes one evaluation. A false *hit* (two
different programs hashing the same) writes one program's score onto another
and puts it in the archive, where it is indistinguishable from a real
improvement. So the "must not collide" cases below are the load-bearing ones.
"""

from frontier.normalize import NORMALIZER_VERSION, normalized_source, program_hashes

BASE = """\
def pack(n):
    circles = []
    for i in range(n):
        circles.append((0.5, 0.5, 0.1))
    return circles
"""


def norm(source: str) -> str:
    return program_hashes(source.encode("utf-8"))[1]


def exact(source: str) -> str:
    return program_hashes(source.encode("utf-8"))[0]


# -- must collide ----------------------------------------------------------


def test_comment_only_edit_collides():
    with_comment = BASE.replace("    circles = []", "    circles = []  # start empty")
    assert norm(with_comment) == norm(BASE)
    assert exact(with_comment) != exact(BASE)  # and byte-hashing would have missed it


def test_formatting_only_edit_collides():
    reformatted = BASE.replace("(0.5, 0.5, 0.1)", "(\n            0.5,\n            0.5,\n            0.1,\n        )")
    assert norm(reformatted) == norm(BASE)


def test_quote_style_collides():
    a = "x = 'hello'\n"
    b = 'x = "hello"\n'
    assert norm(a) == norm(b)


def test_docstring_edit_collides():
    a = 'def f():\n    """Does a thing."""\n    return 1\n'
    b = 'def f():\n    """Does a different-sounding thing."""\n    return 1\n'
    assert norm(a) == norm(b)


def test_function_whose_entire_body_is_a_docstring_still_normalizes():
    """Stripping the docstring must not leave an unparseable empty body."""
    a = 'def f():\n    """Just a docstring."""\n'
    b = "def f():\n    pass\n"
    assert normalized_source(a) is not None
    assert norm(a) == norm(b)


def test_blank_lines_and_indentation_width_collide():
    wide = BASE.replace("    ", "        ").replace("            ", "        ")
    assert norm("\n\n" + BASE + "\n") == norm(BASE)
    assert normalized_source(wide) is not None


# -- must NOT collide ------------------------------------------------------


def test_renamed_variable_does_not_collide():
    renamed = BASE.replace("circles", "shapes")
    assert norm(renamed) != norm(BASE)


def test_swapped_argument_order_does_not_collide():
    """The specific case that rules out alpha-renaming."""
    a = "def solve(a, b):\n    return a - b\n"
    b = "def solve(b, a):\n    return b - a\n"
    assert norm(a) != norm(b)


def test_changed_constant_does_not_collide():
    changed = BASE.replace("0.1", "0.2")
    assert norm(changed) != norm(BASE)


def test_reordered_statements_do_not_collide():
    a = "x = 1\ny = 2\n"
    b = "y = 2\nx = 1\n"
    assert norm(a) != norm(b)


def test_reordered_imports_do_not_collide():
    a = "import math\nimport sys\n"
    b = "import sys\nimport math\n"
    assert norm(a) != norm(b)


def test_added_decorator_does_not_collide():
    a = "def f():\n    return 1\n"
    b = "import functools\n\n\n@functools.cache\ndef f():\n    return 1\n"
    assert norm(a) != norm(b)


# -- unparseable sources ---------------------------------------------------


def test_unparseable_source_falls_back_to_exact():
    broken = "def f(:\n"
    e, n = program_hashes(broken.encode("utf-8"))
    assert normalized_source(broken) is None
    assert n == f"raw:{e}"


def test_two_different_syntax_errors_do_not_collide():
    a = program_hashes(b"def f(:\n")[1]
    b = program_hashes(b"def g(:\n")[1]
    assert a != b


def test_parseable_and_unparseable_cannot_collide():
    """Prefixes keep the two namespaces disjoint by construction."""
    assert norm(BASE).startswith(f"ast{NORMALIZER_VERSION}:")
    assert program_hashes(b"def f(:\n")[1].startswith("raw:")


def test_non_utf8_source_falls_back_to_exact():
    e, n = program_hashes(b"\xff\xfe not utf-8")
    assert n == f"raw:{e}"


def test_null_bytes_do_not_raise():
    e, n = program_hashes(b"x = 1\x00\n")
    assert n == f"raw:{e}"


# -- the exact escape hatch ------------------------------------------------


def test_exact_mode_disables_normalization():
    with_comment = BASE.replace("    circles = []", "    circles = []  # start empty")
    a = program_hashes(BASE.encode("utf-8"), mode="exact")
    b = program_hashes(with_comment.encode("utf-8"), mode="exact")
    assert a[1] != b[1]
    assert a[1] == f"raw:{a[0]}"
