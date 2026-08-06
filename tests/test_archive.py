"""DescriptorSpec, Grid, and Archive.

Grid is pure -- tested against hand-built CascadeResults, no database, no
sandbox. Archive is tested against hand-built Elites. Both stay fast because
neither needs anything real to run.
"""

import uuid

import pytest

from frontier.archive import Archive, Elite, Grid, build_grid
from frontier.eval.cascade import CascadeResult, StageOutcome
from frontier.spec import DescriptorSpec, MetricSpec, StageSpec, TaskSpec
from frontier.types import EvalResult, EvalStatus, Metric, MetricDirection

_EVALUATOR = __file__  # any existing file; TaskSpec only checks existence


def _task(descriptors=(), **overrides) -> TaskSpec:
    import pathlib

    kwargs = {
        "name": "t",
        "description": "d",
        "evaluator_path": pathlib.Path(_EVALUATOR),
        "metrics": (MetricSpec("score", MetricDirection.MAXIMIZE),),
        "stages": (StageSpec(name="full", timeout_s=10.0),),
        "descriptors": descriptors,
    }
    kwargs.update(overrides)
    return TaskSpec(**kwargs)


def _result(**metrics: float) -> CascadeResult:
    m = tuple(Metric(name=k, mean=v) for k, v in metrics.items())
    r = EvalResult(status=EvalStatus.OK, stage="full", duration_s=0.1, metrics=m)
    outcome = StageOutcome(stage="full", shard_id="default", result=r, from_cache=False, cache_key="x")
    return CascadeResult(
        stages=(outcome,), reached="full", ok=True, terminal_failure=None, subprocess_count=1, cache_hits=0, wall_s=0.1
    )


def _failed_result() -> CascadeResult:
    r = EvalResult(
        status=EvalStatus.FAILED,
        stage="full",
        duration_s=0.1,
        failure_kind=__import__("frontier.types", fromlist=["FailureKind"]).FailureKind.CONSTRAINT_VIOLATION,
        failure_signature="bad",
    )
    outcome = StageOutcome(stage="full", shard_id="default", result=r, from_cache=False, cache_key="x")
    return CascadeResult(
        stages=(outcome,), reached="full", ok=False, terminal_failure=r, subprocess_count=1, cache_hits=0, wall_s=0.1
    )


# -- DescriptorSpec ---------------------------------------------------------


def test_edges_must_be_ascending():
    with pytest.raises(ValueError, match="ascending"):
        DescriptorSpec("x", edges=(0.5, 0.1))


def test_needs_at_least_one_edge():
    with pytest.raises(ValueError, match="at least one"):
        DescriptorSpec("x", edges=())


def test_bins_is_one_more_than_edges():
    assert DescriptorSpec("x", edges=(0.5,)).bins == 2
    assert DescriptorSpec("x", edges=(0.1, 0.5, 0.9)).bins == 4


@pytest.mark.parametrize(
    # Bins are right-open: a value exactly at an edge belongs to the bin above it.
    "value,expected",
    [(-1.0, 0), (0.0, 1), (0.05, 1), (0.1, 2), (0.15, 2), (0.5, 2), (0.9, 3), (5.0, 3)],
)
def test_bin_of_boundaries(value, expected):
    d = DescriptorSpec("x", edges=(0.0, 0.1, 0.9))
    assert d.bin_of(value) == expected


def test_a_descriptor_referencing_an_unknown_stage_is_rejected():
    with pytest.raises(KeyError):
        _task(descriptors=(DescriptorSpec("x", edges=(0.5,), stage="nonexistent"),))


def test_duplicate_descriptor_names_are_rejected():
    with pytest.raises(ValueError, match="duplicate descriptor"):
        _task(descriptors=(DescriptorSpec("x", edges=(0.5,)), DescriptorSpec("x", edges=(0.1,))))


def test_a_task_with_no_descriptors_is_unaffected():
    """Opt-in: a task that declares none behaves exactly as M1 did."""
    task = _task()
    assert task.descriptors == ()


# -- Grid --------------------------------------------------------------------


def test_cell_for_a_single_axis():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    assert grid.cell_for(_result(x=0.1)) == (0,)
    assert grid.cell_for(_result(x=0.9)) == (1,)


def test_cell_for_two_axes():
    grid = Grid(
        (DescriptorSpec("x", edges=(0.5,)), DescriptorSpec("y", edges=(0.3, 0.7))),
        scoring_stage="full",
    )
    assert grid.cell_for(_result(x=0.1, y=0.1)) == (0, 0)
    assert grid.cell_for(_result(x=0.9, y=0.5)) == (1, 1)
    assert grid.cell_for(_result(x=0.9, y=0.9)) == (1, 2)


def test_a_missing_descriptor_has_no_cell():
    """The normal case for a failed candidate -- EvalOutcome.failure carries
    no metrics at all."""
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    assert grid.cell_for(_result(y=0.1)) is None  # wrong metric name present
    assert grid.cell_for(_failed_result()) is None


def test_shape_and_size():
    grid = Grid(
        (DescriptorSpec("x", edges=(0.02, 0.10, 0.25)), DescriptorSpec("y", edges=(0.25, 0.50, 0.75))),
        scoring_stage="full",
    )
    assert grid.shape == (4, 4)
    assert grid.size == 16


def test_no_descriptors_gives_a_single_cell():
    grid = Grid((), scoring_stage="full")
    assert grid.shape == ()
    assert grid.size == 1
    assert grid.cell_for(_result(anything=1.0)) == ()


def test_build_grid_reads_the_tasks_scoring_stage():
    task = _task(
        descriptors=(DescriptorSpec("x", edges=(0.5,)),),
        stages=(StageSpec(name="a", timeout_s=1.0), StageSpec(name="b", timeout_s=1.0, verification=True)),
    )
    grid = build_grid(task)
    assert grid.scoring_stage == "a"


# -- neighbours ---------------------------------------------------------------


def test_neighbours_excludes_the_cell_itself():
    grid = Grid((DescriptorSpec("x", edges=(0.3, 0.6)),), scoring_stage="full")
    assert (1,) not in list(grid.neighbours((1,)))


def test_neighbours_1d_interior():
    grid = Grid((DescriptorSpec("x", edges=(0.3, 0.6)),), scoring_stage="full")  # 3 bins: 0,1,2
    assert sorted(grid.neighbours((1,))) == [(0,), (2,)]


def test_neighbours_1d_edge_does_not_go_out_of_bounds():
    grid = Grid((DescriptorSpec("x", edges=(0.3, 0.6)),), scoring_stage="full")
    assert sorted(grid.neighbours((0,))) == [(1,)]
    assert sorted(grid.neighbours((2,))) == [(1,)]


def test_neighbours_2d_uses_chebyshev_distance():
    """A corner has as many immediate neighbours as an edge cell -- diagonal
    adjacency counts."""
    grid = Grid(
        (DescriptorSpec("x", edges=(0.5,)), DescriptorSpec("y", edges=(0.5,))),  # 2x2
        scoring_stage="full",
    )
    # Corner (0,0) should see all 3 other cells in a 2x2 grid at radius 1.
    assert sorted(grid.neighbours((0, 0))) == [(0, 1), (1, 0), (1, 1)]


def test_neighbours_radius_2():
    grid = Grid((DescriptorSpec("x", edges=(0.2, 0.4, 0.6, 0.8)),), scoring_stage="full")  # 5 bins
    assert sorted(grid.neighbours((2,), radius=2)) == [(0,), (1,), (3,), (4,)]


def test_neighbours_rejects_wrong_dimensionality():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    with pytest.raises(ValueError, match="does not match"):
        list(grid.neighbours((1, 2)))


# -- Archive ------------------------------------------------------------------


def _elite(cell, score, **kw) -> Elite:
    defaults = {"candidate_id": uuid.uuid4(), "norm_hash": "ast1:x", "source": "x", "generation": 0, "patch_depth": 0}
    defaults.update(kw)
    return Elite(cell=cell, score=score, **defaults)


def test_consider_admits_an_empty_cell():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    e = _elite((0,), 1.0)
    assert archive.consider(e) is True
    assert archive.at((0,)) is e
    assert len(archive) == 1


def test_consider_replaces_a_worse_incumbent_when_maximizing():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    archive.consider(_elite((0,), 1.0))
    better = _elite((0,), 2.0)
    assert archive.consider(better) is True
    assert archive.at((0,)) is better


def test_consider_rejects_a_worse_challenger_when_maximizing():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    incumbent = _elite((0,), 2.0)
    archive.consider(incumbent)
    assert archive.consider(_elite((0,), 1.0)) is False
    assert archive.at((0,)) is incumbent


def test_minimize_direction_is_honoured():
    """The latent bug this replaces: on_evaluated hardcoded `>`, which is
    wrong for any MINIMIZE task."""
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MINIMIZE)
    archive.consider(_elite((0,), 5.0))
    lower = _elite((0,), 1.0)
    assert archive.consider(lower) is True
    assert archive.at((0,)) is lower
    assert archive.consider(_elite((0,), 3.0)) is False


def test_best_tracks_the_global_optimum_across_cells():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    archive.consider(_elite((0,), 1.0))
    top = _elite((1,), 9.0)
    archive.consider(top)
    archive.consider(_elite((0,), 2.0))  # improves cell 0 but not the global best
    assert archive.best() is top


def test_best_is_none_for_an_empty_archive():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    assert Archive(grid, MetricDirection.MAXIMIZE).best() is None


def test_occupancy():
    grid = Grid((DescriptorSpec("x", edges=(0.25, 0.5, 0.75)),), scoring_stage="full")  # 4 cells
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    assert archive.occupancy() == 0.0
    archive.consider(_elite((0,), 1.0))
    archive.consider(_elite((1,), 1.0))
    assert archive.occupancy() == 0.5


def test_underfilled_lists_every_empty_cell():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")  # 2 cells
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    archive.consider(_elite((0,), 1.0))
    assert archive.underfilled() == [(1,)]


def test_archive_neighbours_returns_only_occupied_ones():
    grid = Grid((DescriptorSpec("x", edges=(0.2, 0.4, 0.6, 0.8)),), scoring_stage="full")  # 5 bins
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    left = _elite((1,), 1.0)
    archive.consider(left)
    # (3,) stays empty
    got = archive.neighbours((2,))
    assert got == [left]


def test_elites_returns_every_cell():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    a, b = _elite((0,), 1.0), _elite((1,), 1.0)
    archive.consider(a)
    archive.consider(b)
    assert {e.candidate_id for e in archive.elites()} == {a.candidate_id, b.candidate_id}


def test_ranked_orders_best_first_when_maximizing():
    grid = Grid((DescriptorSpec("x", edges=(0.25, 0.5, 0.75)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MAXIMIZE)
    low, mid, high = _elite((0,), 1.0), _elite((1,), 5.0), _elite((2,), 3.0)
    for e in (low, mid, high):
        archive.consider(e)
    assert [e.candidate_id for e in archive.ranked()] == [mid.candidate_id, high.candidate_id, low.candidate_id]


def test_ranked_orders_best_first_when_minimizing():
    grid = Grid((DescriptorSpec("x", edges=(0.25, 0.5, 0.75)),), scoring_stage="full")
    archive = Archive(grid, MetricDirection.MINIMIZE)
    low, mid, high = _elite((0,), 1.0), _elite((1,), 5.0), _elite((2,), 3.0)
    for e in (low, mid, high):
        archive.consider(e)
    assert [e.candidate_id for e in archive.ranked()] == [low.candidate_id, high.candidate_id, mid.candidate_id]


def test_ranked_is_empty_for_an_empty_archive():
    grid = Grid((DescriptorSpec("x", edges=(0.5,)),), scoring_stage="full")
    assert Archive(grid, MetricDirection.MAXIMIZE).ranked() == []
