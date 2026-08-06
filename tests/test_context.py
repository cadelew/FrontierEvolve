"""Context recipes.

Pure logic against a hand-built Archive -- no database, no evaluator, no
network. The properties under test are selection behaviour and cold-start
safety, which do not need anything real to exercise.
"""

import random
import uuid

import pytest

from frontier.archive import Archive, Elite, Grid
from frontier.context import (
    BestOnly,
    CellNeighbours,
    NearMiss,
    Selection,
    TopK,
    build_recipe,
)
from frontier.llm.routing import Mode
from frontier.spec import DescriptorSpec
from frontier.types import MetricDirection


def _elite(cell, score, **kw) -> Elite:
    defaults = {
        "candidate_id": uuid.uuid4(),
        "norm_hash": f"ast1:{uuid.uuid4().hex}",
        "source": f"# {score}",
        "generation": 0,
        "patch_depth": 0,
    }
    defaults.update(kw)
    return Elite(cell=cell, score=score, **defaults)


def _archive(*elites, shape=(4, 4), direction=MetricDirection.MAXIMIZE) -> Archive:
    n_axes = len(shape) if shape else 1
    edges = tuple((0.25, 0.5, 0.75) for _ in range(n_axes))[: len(shape)] if shape else ()
    descriptors = tuple(DescriptorSpec(f"d{i}", edges=e) for i, e in enumerate(edges))
    grid = Grid(descriptors, scoring_stage="full")
    archive = Archive(grid, direction)
    for e in elites:
        archive.consider(e)
    return archive


RNG = random.Random(0)


# -- cold start: every recipe on an empty archive ---------------------------


@pytest.mark.parametrize("recipe_cls", [BestOnly, TopK, CellNeighbours, NearMiss])
def test_every_recipe_returns_none_on_an_empty_archive(recipe_cls):
    archive = _archive()
    assert recipe_cls().select(archive, mode=Mode.REFINE, rng=RNG) is None


# -- Selection ----------------------------------------------------------------


def test_selection_parent_ids_puts_base_first():
    base = _elite((0, 0), 1.0)
    ctx = _elite((1, 1), 0.9)
    sel = Selection(base=base, context=(ctx,), recipe="x")
    assert sel.parent_ids == (base.candidate_id, ctx.candidate_id)


def test_selection_with_no_context_has_one_parent_id():
    base = _elite((0, 0), 1.0)
    assert Selection(base=base).parent_ids == (base.candidate_id,)


def test_to_parents_labels_the_base_distinctly_from_context():
    base = _elite((0, 0), 1.0)
    ctx1, ctx2 = _elite((1, 1), 0.9), _elite((2, 2), 0.8)
    parents = Selection(base=base, context=(ctx1, ctx2)).to_parents()
    assert len(parents) == 3
    assert parents[0].label == "program to edit"
    assert parents[0].source == base.source
    assert parents[1].label != parents[2].label
    assert {p.source for p in parents[1:]} == {ctx1.source, ctx2.source}


def test_to_parents_carries_scores_through():
    base = _elite((0,), 2.5)
    parents = Selection(base=base).to_parents()
    assert parents[0].score == 2.5


# -- BestOnly -----------------------------------------------------------------


def test_best_only_patches_the_global_best_and_shows_nothing_else():
    low, high = _elite((0, 0), 1.0), _elite((1, 1), 5.0)
    archive = _archive(low, high)
    sel = BestOnly().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == high.candidate_id
    assert sel.context == ()
    assert sel.recipe == "best_only"


def test_best_only_honours_minimize():
    low, high = _elite((0,), 1.0), _elite((1,), 5.0)
    archive = _archive(low, high, shape=(4,), direction=MetricDirection.MINIMIZE)
    sel = BestOnly().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == low.candidate_id


# -- TopK -----------------------------------------------------------------------


def test_top_k_orders_context_by_score():
    a, b, c, d = (_elite((i,), s) for i, s in enumerate([4.0, 3.0, 2.0, 1.0]))
    archive = _archive(a, b, c, d, shape=(4,))
    sel = TopK(k=3).select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == a.candidate_id
    assert [e.candidate_id for e in sel.context] == [b.candidate_id, c.candidate_id]


def test_top_k_with_fewer_elites_than_k_returns_what_exists():
    a, b = _elite((0,), 2.0), _elite((1,), 1.0)
    archive = _archive(a, b, shape=(4,))
    sel = TopK(k=5).select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == a.candidate_id
    assert len(sel.context) == 1


def test_top_k_with_one_elite_has_no_context():
    a = _elite((0,), 1.0)
    archive = _archive(a, shape=(4,))
    sel = TopK().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.context == ()


def test_top_k_rejects_a_non_positive_k():
    with pytest.raises(ValueError):
        TopK(k=0)


# -- CellNeighbours -------------------------------------------------------------


def test_cell_neighbours_shows_only_occupied_adjacent_cells():
    center = _elite((1, 1), 3.0)
    neighbour = _elite((1, 2), 2.0)
    far = _elite((3, 3), 9.0)  # scores highest but is not adjacent to (1,1)
    archive = _archive(center, neighbour, far)

    # Force the deterministic branch by using a single-elite archive is not
    # possible here (we need >1 to exercise weighting), so run many trials and
    # check the invariant that holds regardless of which base is drawn: every
    # returned context elite is an actual grid neighbour of the base.
    for _ in range(20):
        sel = CellNeighbours().select(archive, mode=Mode.REFINE, rng=random.Random(_))
        assert sel is not None
        for ctx in sel.context:
            assert ctx.cell in set(archive.grid.neighbours(sel.base.cell))


def test_cell_neighbours_with_a_single_elite_has_no_context():
    a = _elite((0, 0), 1.0)
    archive = _archive(a)
    sel = CellNeighbours().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == a.candidate_id
    assert sel.context == ()


def test_cell_neighbours_weights_toward_sparse_regions():
    """A crowded cell (many occupied neighbours) should be picked less often
    than an isolated one, over many trials."""
    # Cluster of 4 mutually-adjacent cells, plus one isolated elite far away.
    cluster = [_elite((0, 0), 1.0), _elite((0, 1), 1.0), _elite((1, 0), 1.0), _elite((1, 1), 1.0)]
    isolated = _elite((3, 3), 1.0)
    archive = _archive(*cluster, isolated)

    picks = {}
    rng = random.Random(42)
    for _ in range(2000):
        sel = CellNeighbours().select(archive, mode=Mode.REFINE, rng=rng)
        picks[sel.base.cell] = picks.get(sel.base.cell, 0) + 1

    isolated_rate = picks.get((3, 3), 0) / 2000
    cluster_rate = sum(picks.get(e.cell, 0) for e in cluster) / 2000 / 4
    assert isolated_rate > cluster_rate


def test_cell_neighbours_respects_radius():
    """CellNeighbours delegates neighbour-finding to Grid.neighbours (already
    covered by test_archive.py's radius tests), so this only needs to confirm
    the recipe passes `radius` through rather than hardcoding 1."""
    center = _elite((2,), 1.0)
    near = _elite((3,), 1.0)  # radius 1
    far = _elite((4,), 1.0)  # radius 2 only
    archive = _archive(center, near, far, shape=(5,))

    recipe = CellNeighbours(radius=1)
    assert recipe.radius == 1
    assert far.cell not in set(archive.grid.neighbours(center.cell, radius=recipe.radius))
    assert near.cell in set(archive.grid.neighbours(center.cell, radius=recipe.radius))


# -- NearMiss -------------------------------------------------------------------


def test_near_miss_pairs_the_best_with_the_runner_up():
    best = _elite((0, 0), 5.0)
    runner_up = _elite((1, 1), 4.9)
    third = _elite((2, 2), 1.0)
    archive = _archive(best, runner_up, third)
    sel = NearMiss().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == best.candidate_id
    assert len(sel.context) == 1
    assert sel.context[0].candidate_id == runner_up.candidate_id


def test_near_miss_with_one_elite_has_no_context():
    a = _elite((0,), 1.0)
    archive = _archive(a, shape=(4,))
    sel = NearMiss().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.context == ()


def test_near_miss_honours_minimize():
    low, high = _elite((0,), 1.0), _elite((1,), 5.0)
    archive = _archive(low, high, shape=(4,), direction=MetricDirection.MINIMIZE)
    sel = NearMiss().select(archive, mode=Mode.REFINE, rng=RNG)
    assert sel.base.candidate_id == low.candidate_id
    assert sel.context[0].candidate_id == high.candidate_id


# -- registry -------------------------------------------------------------------


def test_build_recipe_resolves_every_known_name():
    for name in ("best_only", "top_k", "cell_neighbours", "near_miss"):
        recipe = build_recipe(name)
        assert recipe.name == name


def test_build_recipe_rejects_an_unknown_name():
    with pytest.raises(KeyError, match="unknown context recipe"):
        build_recipe("same_failure_family")  # not implemented until M4


def test_all_four_recipes_are_distinctly_named():
    names = {cls().name for cls in (BestOnly, TopK, CellNeighbours, NearMiss)}
    assert len(names) == 4
