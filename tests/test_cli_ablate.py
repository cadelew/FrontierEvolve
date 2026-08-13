"""`frontier ablate`: the spend guard, resumability, and Postgres-backed
summary, driven through the real CLI parser and orchestration function
rather than the query layer directly (that's covered in test_graph.py).
"""

import pytest

from frontier.cli import _ablate, build_parser

pytestmark = [pytest.mark.db, pytest.mark.sandbox, pytest.mark.timeout(120)]


def _ablate_args(argv, *, dsn=None):
    prefix = ["--dsn", dsn] if dsn is not None else []
    return build_parser().parse_args([*prefix, "ablate", *argv])


async def test_a_live_adapter_without_yes_is_refused_before_anything_runs():
    args = _ablate_args(["--task", "circle_packing", "--configs", "A", "--seeds", "1", "--adapter", "anthropic"])
    with pytest.raises(SystemExit):
        await _ablate(args)


async def test_fake_adapter_needs_no_confirmation(dsn, graph):
    # `graph` is requested only for its truncate-before-test side effect --
    # a leftover finished cell from another test would make this test's own
    # cell look already-resumed. Would also raise SystemExit if the spend
    # guard mis-fired for the default (fake) adapter.
    args = _ablate_args(
        [
            "--task",
            "circle_packing",
            "--configs",
            "A",
            "--seeds",
            "1",
            "--adapter",
            "fake",
            "--max-candidates",
            "4",
            "--budget-usd",
            "0.05",
        ],
        dsn=dsn,
    )
    assert await _ablate(args) == 0


async def test_a_second_invocation_skips_already_finished_cells(dsn, graph, capsys):
    argv = [
        "--task",
        "circle_packing",
        "--configs",
        "A",
        "B",
        "--seeds",
        "1",
        "--adapter",
        "fake",
        "--max-candidates",
        "4",
        "--budget-usd",
        "0.05",
    ]
    await _ablate(_ablate_args(argv, dsn=dsn))
    capsys.readouterr()

    await _ablate(_ablate_args(argv, dsn=dsn))
    out = capsys.readouterr().out
    assert "[A seed=0] skip" in out
    assert "[B seed=0] skip" in out
    assert "done --" not in out  # the second invocation must not re-run and re-bill either cell
