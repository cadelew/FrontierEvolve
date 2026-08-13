"""Plateau search-control: one-cycle overrides, not scheduler nudges.

Domain-neutral anti-collapse. A plateau is a control event that demotes the
champion basin(s), prefers neglected approaches, and forces RECOMBINE or
EXPLORE for a single admission — then returns to normal selection.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import pathlib
import uuid
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from frontier.approach import ApproachCredit
from frontier.llm.routing import Mode

# Approaches with mean_effect at or below this are treated as known-bad for
# diversification priority (step 2), not as "flat basins worth revisiting".
CATASTROPHIC_EFFECT_FLOOR = -0.5

# Per-approach clone smell from the cold-smoke failure: many exact copies of
# the global best score inside one approach.
CLONE_COUNT_THRESHOLD = 3


class PlateauPhase(enum.Enum):
    NORMAL = "normal"
    ESCALATING = "escalating"
    REVIEW_PENDING = "review_pending"


@dataclasses.dataclass(frozen=True, slots=True)
class SearchOverride:
    """One-cycle control override for the next approach-path admission."""

    approach_id: uuid.UUID | None = None
    excluded_approaches: frozenset[uuid.UUID] = frozenset()
    mode: Mode | None = None
    force_reideate: bool = False
    reason: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewDecision:
    action: str  # continue | stop | reideate | kill | boost
    approach_id: uuid.UUID | None = None


class ReviewDecisionError(ValueError):
    """Invalid review command; review stays paused."""


def champion_approach_ids(
    *,
    approach_of: Mapping[uuid.UUID, uuid.UUID],
    scores: Mapping[uuid.UUID, float],
    best_score: float | None,
    maximize: bool,
) -> frozenset[uuid.UUID]:
    """Approaches that own a candidate tied for the global best score."""
    if best_score is None or not scores:
        return frozenset()
    tied = [cid for cid, score in scores.items() if score == best_score]
    return frozenset(approach_of[cid] for cid in tied if cid in approach_of)


def clone_demoted_approach_ids(
    *,
    approach_of: Mapping[uuid.UUID, uuid.UUID],
    scores: Mapping[uuid.UUID, float],
    best_score: float | None,
    threshold: int = CLONE_COUNT_THRESHOLD,
) -> frozenset[uuid.UUID]:
    """Approaches with >= threshold own candidates at the exact global best."""
    if best_score is None:
        return frozenset()
    counts: dict[uuid.UUID, int] = {}
    for candidate_id, score in scores.items():
        if score != best_score:
            continue
        owner = approach_of.get(candidate_id)
        if owner is None:
            continue
        counts[owner] = counts.get(owner, 0) + 1
    return frozenset(aid for aid, n in counts.items() if n >= threshold)


def eligible_approaches(
    approach_ids: Iterable[uuid.UUID],
    *,
    killed: frozenset[uuid.UUID],
    excluded: frozenset[uuid.UUID],
) -> tuple[uuid.UUID, ...]:
    """Eligible = not killed and not excluded, unless that empties the set.

    When exclusion would leave nobody, fall back to not-killed only (the
    sole-survivor / only-eligible exception). Kill still always applies.
    """
    living = tuple(aid for aid in approach_ids if aid not in killed)
    if not living:
        return ()
    filtered = tuple(aid for aid in living if aid not in excluded)
    return filtered if filtered else living


def diversify_priority(
    approach_id: uuid.UUID,
    *,
    credit: ApproachCredit,
    effective_attempts: int,
    owns_global_best: bool,
    best_improvements: int,
) -> tuple:
    """Sort key for plateau escape (lower is better).

    1. Under-tried (<2 effective attempts)
    2. Trusted, non-champion, non-catastrophic effect, fewer improvements / attempts
    3. Everyone else last (caller falls back to UCB among these)
    """
    if effective_attempts < 2:
        return (0, effective_attempts, str(approach_id))
    catastrophic = credit.mean_effect <= CATASTROPHIC_EFFECT_FLOOR
    if credit.trusted and not owns_global_best and not catastrophic:
        return (1, best_improvements, effective_attempts, -credit.mean_effect, str(approach_id))
    return (2, str(approach_id))


def pick_diversify_approach(
    candidates: Iterable[uuid.UUID],
    *,
    credits: Mapping[uuid.UUID, ApproachCredit],
    reserved: Mapping[uuid.UUID, int],
    owns_global_best: Mapping[uuid.UUID, bool],
    best_improvements: Mapping[uuid.UUID, int],
    ucb_fallback: Callable[[list[uuid.UUID]], uuid.UUID],
) -> uuid.UUID | None:
    pool = list(candidates)
    if not pool:
        return None
    keys = {
        aid: diversify_priority(
            aid,
            credit=credits.get(aid, ApproachCredit(0, 0, 0.0)),
            effective_attempts=credits.get(aid, ApproachCredit(0, 0, 0.0)).attempts + reserved.get(aid, 0),
            owns_global_best=owns_global_best.get(aid, False),
            best_improvements=best_improvements.get(aid, 0),
        )
        for aid in pool
    }
    best_tier = min(keys[aid][0] for aid in pool)
    tier_pool = [aid for aid in pool if keys[aid][0] == best_tier]
    if best_tier < 2:
        return min(tier_pool, key=lambda aid: keys[aid])
    return ucb_fallback(tier_pool)


def resolve_escape_mode(*, secondary: uuid.UUID | None) -> Mode:
    """RECOMBINE if possible, else EXPLORE. Never REFINE."""
    return Mode.RECOMBINE if secondary is not None else Mode.EXPLORE


def parse_review_decision(payload: Mapping[str, Any] | str) -> ReviewDecision:
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            raise ReviewDecisionError("empty decision")
        if text.startswith("{"):
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ReviewDecisionError(f"decision JSON is invalid: {exc}") from exc
        else:
            parts = text.split()
            action = parts[0].lower()
            approach_id = None
            if action in {"kill", "boost"}:
                if len(parts) != 2:
                    raise ReviewDecisionError(f"{action} requires an approach id")
                try:
                    approach_id = uuid.UUID(parts[1])
                except ValueError as exc:
                    raise ReviewDecisionError(f"invalid approach id: {parts[1]}") from exc
            elif len(parts) != 1:
                raise ReviewDecisionError(f"unexpected tokens in decision: {text!r}")
            return ReviewDecision(action=action, approach_id=approach_id)

    if not isinstance(payload, Mapping):
        raise ReviewDecisionError("decision must be an object or command string")
    action = str(payload.get("action", "")).strip().lower()
    if action not in {"continue", "stop", "reideate", "kill", "boost"}:
        raise ReviewDecisionError(f"unknown action {action!r}")
    raw_id = payload.get("approach_id")
    approach_id = None
    if action in {"kill", "boost"}:
        if raw_id is None:
            raise ReviewDecisionError(f"{action} requires approach_id")
        try:
            approach_id = uuid.UUID(str(raw_id))
        except ValueError as exc:
            raise ReviewDecisionError(f"invalid approach_id: {raw_id}") from exc
    return ReviewDecision(action=action, approach_id=approach_id)


def validate_review_decision(
    decision: ReviewDecision,
    *,
    known_approaches: frozenset[uuid.UUID],
    killed: frozenset[uuid.UUID],
) -> None:
    if decision.action in {"kill", "boost"}:
        assert decision.approach_id is not None
        if decision.approach_id not in known_approaches:
            raise ReviewDecisionError(f"unknown approach {decision.approach_id}")
        if decision.action == "boost" and decision.approach_id in killed:
            raise ReviewDecisionError(f"cannot boost killed approach {decision.approach_id}")
        if decision.action == "kill":
            living = known_approaches - killed
            if decision.approach_id in living and len(living) <= 1:
                raise ReviewDecisionError("cannot kill final eligible approach")


def plateau_dir(work_root: pathlib.Path) -> pathlib.Path:
    path = work_root / "plateau"
    path.mkdir(parents=True, exist_ok=True)
    return path


def plateau_paths(work_root: pathlib.Path, seq: int) -> dict[str, pathlib.Path]:
    root = plateau_dir(work_root)
    stem = f"{seq:06d}"
    return {
        "md": root / f"{stem}.md",
        "json": root / f"{stem}.json",
        "decision": root / f"{stem}.decision.json",
        "applied": root / f"{stem}.applied.json",
    }


def write_plateau_card(work_root: pathlib.Path, seq: int, card: Mapping[str, Any]) -> dict[str, pathlib.Path]:
    paths = plateau_paths(work_root, seq)
    paths["json"].write_text(json.dumps(card, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [
        f"# Plateau {seq}",
        "",
        f"best_score: {card.get('best_score')}",
        f"candidates_since_best: {card.get('candidates_since_best')}",
        f"in_flight_generates: {card.get('in_flight_generates')}",
        "",
        "## Approaches",
    ]
    for row in card.get("approaches", []):
        lines.append(
            f"- {row.get('id')} {row.get('title')}: best={row.get('best_score')} "
            f"tries={row.get('attempts')} effect={row.get('mean_effect')} clones={row.get('clone_count')}"
        )
    paths["md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths


def read_decision_file(path: pathlib.Path) -> ReviewDecision:
    if not path.exists():
        raise ReviewDecisionError("decision file missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReviewDecisionError(f"decision JSON is invalid: {exc}") from exc
    return parse_review_decision(payload)


def write_applied_marker(path: pathlib.Path, decision: ReviewDecision) -> None:
    path.write_text(
        json.dumps(
            {"action": decision.action, "approach_id": str(decision.approach_id) if decision.approach_id else None}
        )
        + "\n",
        encoding="utf-8",
    )
