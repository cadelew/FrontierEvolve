"""Unit tests for plateau search-control (frontier.plateau + cold-start modes)."""

from __future__ import annotations

import json
import uuid

import pytest

from frontier.approach import ApproachCredit
from frontier.llm.routing import Mode
from frontier.plateau import (
    CLONE_COUNT_THRESHOLD,
    ReviewDecision,
    ReviewDecisionError,
    champion_approach_ids,
    clone_demoted_approach_ids,
    diversify_priority,
    eligible_approaches,
    parse_review_decision,
    pick_diversify_approach,
    plateau_paths,
    read_decision_file,
    resolve_escape_mode,
    validate_review_decision,
    write_applied_marker,
    write_plateau_card,
)
from frontier.run import _COLD_START_MODES


def test_cold_start_modes_include_recombine():
    assert _COLD_START_MODES == (Mode.REFINE, Mode.REFINE, Mode.EXPLORE, Mode.RECOMBINE)


def test_champion_ties_demote_both_owners():
    a, b = uuid.uuid4(), uuid.uuid4()
    c1, c2, c3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    approach_of = {c1: a, c2: b, c3: a}
    scores = {c1: 2.5, c2: 2.5, c3: 2.4}
    champs = champion_approach_ids(approach_of=approach_of, scores=scores, best_score=2.5, maximize=True)
    assert champs == frozenset({a, b})


def test_clone_demotion_is_per_approach():
    a, b = uuid.uuid4(), uuid.uuid4()
    scores = {}
    approach_of = {}
    for _ in range(CLONE_COUNT_THRESHOLD):
        cid = uuid.uuid4()
        approach_of[cid] = a
        scores[cid] = 2.621473
    # Two clones on B must not demote B
    for _ in range(2):
        cid = uuid.uuid4()
        approach_of[cid] = b
        scores[cid] = 2.621473
    demoted = clone_demoted_approach_ids(approach_of=approach_of, scores=scores, best_score=2.621473)
    assert a in demoted
    assert b not in demoted


def test_eligible_falls_back_when_exclusion_empties_but_honours_kill():
    a, b = uuid.uuid4(), uuid.uuid4()
    living = eligible_approaches((a, b), killed=frozenset(), excluded=frozenset({a, b}))
    assert set(living) == {a, b}
    living = eligible_approaches((a, b), killed=frozenset({a}), excluded=frozenset({a, b}))
    assert living == (b,)


def test_resolve_escape_mode_never_refine():
    assert resolve_escape_mode(secondary=uuid.uuid4()) is Mode.RECOMBINE
    assert resolve_escape_mode(secondary=None) is Mode.EXPLORE


def test_diversify_prefers_undertried_over_catastrophic():
    under = diversify_priority(
        uuid.uuid4(),
        credit=ApproachCredit(0, 0, 0.0),
        effective_attempts=1,
        owns_global_best=False,
        best_improvements=0,
    )
    bad = diversify_priority(
        uuid.uuid4(),
        credit=ApproachCredit(10, 0, -8.0),
        effective_attempts=10,
        owns_global_best=False,
        best_improvements=0,
    )
    assert under[0] < bad[0]


def test_pick_diversify_approach_uses_ucb_only_for_last_tier():
    a, b = uuid.uuid4(), uuid.uuid4()
    credits = {
        a: ApproachCredit(5, 2, 0.5),
        b: ApproachCredit(5, 2, 0.1),
    }
    seen: list[list[uuid.UUID]] = []

    def ucb(pool: list[uuid.UUID]) -> uuid.UUID:
        seen.append(list(pool))
        return pool[0]

    chosen = pick_diversify_approach(
        (a, b),
        credits=credits,
        reserved={},
        owns_global_best={a: False, b: False},
        best_improvements={a: 0, b: 0},
        ucb_fallback=ucb,
    )
    # Both trusted, non-champion, non-catastrophic → tier 1, no UCB
    assert chosen in {a, b}
    assert seen == []


def test_validate_rejects_kill_last_and_unknown_and_boost_killed():
    only = uuid.uuid4()
    other = uuid.uuid4()
    with pytest.raises(ReviewDecisionError, match="final eligible"):
        validate_review_decision(
            ReviewDecision(action="kill", approach_id=only),
            known_approaches=frozenset({only}),
            killed=frozenset(),
        )
    with pytest.raises(ReviewDecisionError, match="unknown"):
        validate_review_decision(
            ReviewDecision(action="kill", approach_id=other),
            known_approaches=frozenset({only}),
            killed=frozenset(),
        )
    with pytest.raises(ReviewDecisionError, match="boost killed"):
        validate_review_decision(
            ReviewDecision(action="boost", approach_id=only),
            known_approaches=frozenset({only, other}),
            killed=frozenset({only}),
        )


def test_parse_review_decision_dict_and_string():
    aid = uuid.uuid4()
    d = parse_review_decision({"action": "kill", "approach_id": str(aid)})
    assert d.action == "kill" and d.approach_id == aid
    d = parse_review_decision(f"boost {aid}")
    assert d.action == "boost" and d.approach_id == aid
    d = parse_review_decision("continue")
    assert d.action == "continue" and d.approach_id is None


def test_plateau_card_decision_applied_roundtrip(tmp_path):
    paths = write_plateau_card(
        tmp_path,
        1,
        {
            "best_score": 2.621473,
            "candidates_since_best": 15,
            "in_flight_generates": 2,
            "approaches": [
                {
                    "id": "x",
                    "title": "linprog",
                    "attempts": 5,
                    "mean_effect": 0.1,
                    "best_score": 2.621473,
                    "clone_count": 5,
                }
            ],
            "wishlist": [],
        },
    )
    assert paths["json"].exists() and paths["md"].exists()
    paths["decision"].write_text(json.dumps({"action": "continue"}) + "\n")
    decision = read_decision_file(paths["decision"])
    assert decision.action == "continue"
    write_applied_marker(paths["applied"], decision)
    assert paths["applied"].exists()
    assert plateau_paths(tmp_path, 1)["decision"] == paths["decision"]


def test_linprog_slsqp_regression_demotion_shape():
    """Smoke failure shape: many exact clones on linprog, SLSQP near-miss."""
    linprog, slsqp = uuid.uuid4(), uuid.uuid4()
    approach_of: dict[uuid.UUID, uuid.UUID] = {}
    scores: dict[uuid.UUID, float] = {}
    for _ in range(5):
        cid = uuid.uuid4()
        approach_of[cid] = linprog
        scores[cid] = 2.621473
    near = uuid.uuid4()
    approach_of[near] = slsqp
    scores[near] = 2.610526
    best = 2.621473
    champs = champion_approach_ids(approach_of=approach_of, scores=scores, best_score=best, maximize=True)
    clones = clone_demoted_approach_ids(approach_of=approach_of, scores=scores, best_score=best)
    assert champs == frozenset({linprog})
    assert linprog in clones
    assert slsqp not in champs and slsqp not in clones
    living = eligible_approaches(
        (linprog, slsqp),
        killed=frozenset(),
        excluded=champs | clones,
    )
    assert living == (slsqp,)
    # Champion may still be a recombination secondary at the mode layer.
    assert resolve_escape_mode(secondary=linprog) is Mode.RECOMBINE


def test_harness_next_job_emits_plateau_escape(tmp_path):
    """Approaches + patience must fire PlateauEscapePick (not skip / forever REFINE)."""
    import collections
    import itertools
    from typing import ClassVar

    from frontier.approach import Approach
    from frontier.archive import Elite
    from frontier.llm.routing import StaticRouter, Tier
    from frontier.plateau import PlateauPhase
    from frontier.run import PlateauEscapePick, RunHarness
    from frontier.types import MetricDirection

    h = RunHarness.__new__(RunHarness)
    h.approaches = {}
    h.approach_credits = {}
    h._approach_reserved = {}
    h._approach_of = {}
    h._candidate_scores = {}
    h._approach_best_improvements = {}
    h._killed_approaches = set()
    h._boost_quota = {}
    h._debug_queue = collections.deque()
    h._pending_escape = None
    h._plateau_phase = PlateauPhase.NORMAL
    h._plateau_seq = 0
    h.plateau_patience = 2
    h.plateau_policy = "auto"
    h.plateau_escalations = 0
    h._since_escalation = 2
    h.candidates_since_best = 2
    h.scheduler = None
    h.router = StaticRouter(allowed=frozenset({Tier.CHEAP}))
    h._modes = itertools.cycle((Mode.REFINE, Mode.REFINE, Mode.EXPLORE, Mode.RECOMBINE))
    h._reideation_due = False
    h.work_root = tmp_path
    h.import_wishlist = set()
    h._in_flight_generates = 0

    linprog = uuid.uuid4()
    slsqp = uuid.uuid4()
    for aid, title in ((linprog, "linprog"), (slsqp, "slsqp")):
        h.approaches[aid] = Approach(
            title=title,
            hypothesis="h",
            mechanism="m",
            implementation_steps=("a", "b"),
            required_capabilities=(),
            risks=(),
        )
    h.approach_credits[linprog] = ApproachCredit(5, 5, 1.0)
    h.approach_credits[slsqp] = ApproachCredit(2, 2, 0.2)
    for _ in range(3):
        cid = uuid.uuid4()
        h._approach_of[cid] = linprog
        h._candidate_scores[cid] = 2.621473
    near = uuid.uuid4()
    h._approach_of[near] = slsqp
    h._candidate_scores[near] = 2.610

    metric = type("M", (), {"name": "total_radius"})()

    class _Task:
        metrics: ClassVar[list] = [metric]

        def metric_direction(self, name):
            return MetricDirection.MAXIMIZE

    h.task = _Task()
    h._candidate_elites = {
        cid: Elite(
            candidate_id=cid,
            norm_hash=f"n-{cid}",
            source="x=1\n",
            score=score,
            cell=(0, 0),
            generation=1,
            patch_depth=1,
        )
        for cid, score in h._candidate_scores.items()
    }
    champ_elite = next(e for e in h._candidate_elites.values() if e.score == 2.621473)
    h.archive = type("A", (), {"best": lambda self: champ_elite})()
    h.parents = {}

    job = h.next_job()
    assert job is not None
    assert isinstance(job.payload, PlateauEscapePick)
    assert h.plateau_escalations == 1
    assert h._reideation_due is True
    pick = h._resolve_escape_pick(job.payload.override)
    assert pick is not None
    assert pick.approach_id == slsqp
    assert pick.mode in {Mode.EXPLORE, Mode.RECOMBINE}


def _bare_harness(tmp_path, *, patience=2, policy="auto"):
    import collections
    import itertools
    from typing import ClassVar

    from frontier.approach import Approach
    from frontier.archive import Elite
    from frontier.llm.routing import StaticRouter, Tier
    from frontier.plateau import PlateauPhase
    from frontier.run import RunHarness
    from frontier.types import MetricDirection

    h = RunHarness.__new__(RunHarness)
    h.approaches = {}
    h.approach_credits = {}
    h._approach_reserved = {}
    h._approach_of = {}
    h._candidate_scores = {}
    h._approach_best_improvements = {}
    h._killed_approaches = set()
    h._boost_quota = {}
    h._debug_queue = collections.deque()
    h._pending_escape = None
    h._plateau_phase = PlateauPhase.NORMAL
    h._plateau_seq = 0
    h.plateau_patience = patience
    h.plateau_policy = policy
    h.plateau_escalations = 0
    h._since_escalation = patience
    h.candidates_since_best = patience
    h.scheduler = None
    h.router = StaticRouter(allowed=frozenset({Tier.CHEAP}))
    h._modes = itertools.cycle((Mode.REFINE, Mode.REFINE, Mode.EXPLORE, Mode.RECOMBINE))
    h._reideation_due = False
    h.work_root = tmp_path
    h.import_wishlist = set()
    h._in_flight_generates = 0
    h.parents = {}
    h.on_plateau_stop = None
    metric = type("M", (), {"name": "total_radius"})()

    class _Task:
        metrics: ClassVar[list] = [metric]

        def metric_direction(self, name):
            return MetricDirection.MAXIMIZE

    h.task = _Task()
    h._candidate_elites = {}
    return h, Approach, Elite


def test_boost_cannot_defeat_plateau_demotion(tmp_path):
    from frontier.run import PlateauEscapePick

    h, Approach, Elite = _bare_harness(tmp_path)
    champ, alt = uuid.uuid4(), uuid.uuid4()
    for aid, title in ((champ, "champ"), (alt, "alt")):
        h.approaches[aid] = Approach(
            title=title,
            hypothesis="h",
            mechanism="m",
            implementation_steps=("a",),
            required_capabilities=(),
            risks=(),
        )
    h.approach_credits[champ] = ApproachCredit(5, 5, 1.0)
    h.approach_credits[alt] = ApproachCredit(3, 3, 0.2)
    for _ in range(3):
        cid = uuid.uuid4()
        h._approach_of[cid] = champ
        h._candidate_scores[cid] = 1.0
        h._candidate_elites[cid] = Elite(
            candidate_id=cid,
            norm_hash=f"n-{cid}",
            source="x=1\n",
            score=1.0,
            cell=(0, 0),
            generation=1,
            patch_depth=1,
        )
    near = uuid.uuid4()
    h._approach_of[near] = alt
    h._candidate_scores[near] = 0.9
    h._candidate_elites[near] = Elite(
        candidate_id=near,
        norm_hash=f"n-{near}",
        source="x=2\n",
        score=0.9,
        cell=(0, 0),
        generation=1,
        patch_depth=1,
    )
    h.archive = type("A", (), {"best": lambda self: next(iter(h._candidate_elites.values()))})()
    h._boost_quota[champ] = 2

    job = h.next_job()
    assert isinstance(job.payload, PlateauEscapePick)
    pick = h._resolve_escape_pick(job.payload.override)
    assert pick is not None
    assert pick.approach_id == alt


def test_review_blocks_then_continue_applies_once(tmp_path):
    from frontier.plateau import PlateauPhase, plateau_paths
    from frontier.run import PlateauEscapePick

    h, Approach, Elite = _bare_harness(tmp_path, policy="review")
    a, b = uuid.uuid4(), uuid.uuid4()
    for aid in (a, b):
        h.approaches[aid] = Approach(
            title=str(aid)[:8],
            hypothesis="h",
            mechanism="m",
            implementation_steps=("a",),
            required_capabilities=(),
            risks=(),
        )
        h.approach_credits[aid] = ApproachCredit(2, 2, 0.1)
    cid = uuid.uuid4()
    h._approach_of[cid] = a
    h._candidate_scores[cid] = 1.0
    h._candidate_elites[cid] = Elite(
        candidate_id=cid,
        norm_hash="n",
        source="x=1\n",
        score=1.0,
        cell=(0, 0),
        generation=1,
        patch_depth=1,
    )
    h.archive = type("A", (), {"best": lambda self: h._candidate_elites[cid]})()

    assert h.next_job() is None
    assert h._plateau_phase is PlateauPhase.REVIEW_PENDING
    assert h.next_job() is None  # still blocked

    paths = plateau_paths(tmp_path, 1)
    assert paths["json"].exists()
    paths["decision"].write_text(json.dumps({"action": "continue"}) + "\n")
    job = h.next_job()
    assert job is not None
    assert isinstance(job.payload, PlateauEscapePick)
    assert paths["applied"].exists()
    assert h.plateau_escalations == 1

    # Already-applied decision must not re-apply (boost must not refresh).
    h._plateau_phase = PlateauPhase.REVIEW_PENDING
    paths["decision"].write_text(json.dumps({"action": "boost", "approach_id": str(b)}) + "\n")
    assert h.next_job() is None
    assert b not in h._boost_quota


def test_single_eligible_survivor_forces_explore(tmp_path):
    from frontier.run import PlateauEscapePick

    h, Approach, Elite = _bare_harness(tmp_path)
    only = uuid.uuid4()
    h.approaches[only] = Approach(
        title="only",
        hypothesis="h",
        mechanism="m",
        implementation_steps=("a",),
        required_capabilities=(),
        risks=(),
    )
    h.approach_credits[only] = ApproachCredit(5, 5, 1.0)
    for _ in range(3):
        cid = uuid.uuid4()
        h._approach_of[cid] = only
        h._candidate_scores[cid] = 2.0
        h._candidate_elites[cid] = Elite(
            candidate_id=cid,
            norm_hash=f"n-{cid}",
            source="x=1\n",
            score=2.0,
            cell=(0, 0),
            generation=1,
            patch_depth=1,
        )
    h.archive = type("A", (), {"best": lambda self: next(iter(h._candidate_elites.values()))})()
    job = h.next_job()
    assert isinstance(job.payload, PlateauEscapePick)
    pick = h._resolve_escape_pick(job.payload.override)
    assert pick is not None
    assert pick.approach_id == only
    assert pick.mode is Mode.EXPLORE
