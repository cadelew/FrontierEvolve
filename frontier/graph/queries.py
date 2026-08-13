"""Every SQL statement in the system, as typed async functions.

Kept in one module rather than scattered across callers so the queries M2
(relational context assembly) and M3 (the frontier scheduler) are built on
are all in one place and can be read as a set.

Each function takes an open connection rather than a store, so a caller can
compose several into one transaction -- which is the point of GraphStore.tx().
"""

from __future__ import annotations

import dataclasses
import decimal
import statistics
import uuid
from collections.abc import Sequence
from typing import Any

import psycopg
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from frontier.approach import Approach, ApproachCredit
from frontier.eval.key import CacheKeyInputs
from frontier.types import EvalResult, EvalStatus, Metric, MetricDirection

# -- runs ------------------------------------------------------------------


async def insert_run(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    task_name: str,
    config: dict[str, Any],
    runtime_image: str,
    machine_class: str,
    harness_version: str,
    normalizer_version: str,
    cache_namespace: str,
    seed: int,
    budget_usd: decimal.Decimal,
    campaign_id: uuid.UUID | None = None,
) -> uuid.UUID:
    run_id = uuid.uuid4()
    await cx.execute(
        """
        INSERT INTO run (id, task_name, config, runtime_image, machine_class, harness_version,
                         normalizer_version, cache_namespace, seed, budget_usd, campaign_id, status)
        VALUES (%(id)s, %(task_name)s, %(config)s, %(runtime_image)s, %(machine_class)s,
                %(harness_version)s, %(normalizer_version)s, %(cache_namespace)s, %(seed)s,
                %(budget_usd)s, %(campaign_id)s, 'running')
        """,
        {
            "id": run_id,
            "task_name": task_name,
            "config": Jsonb(config),
            "runtime_image": runtime_image,
            "machine_class": machine_class,
            "harness_version": harness_version,
            "normalizer_version": normalizer_version,
            "cache_namespace": cache_namespace,
            "seed": seed,
            "budget_usd": budget_usd,
            "campaign_id": campaign_id,
        },
    )
    return run_id


async def finish_run(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID, *, status: str, stop_reason: str) -> None:
    await cx.execute(
        "UPDATE run SET status = %s, stop_reason = %s, ended_at = now() WHERE id = %s",
        (status, stop_reason, run_id),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class RunRow:
    id: uuid.UUID
    task_name: str
    runtime_image: str
    harness_version: str
    normalizer_version: str
    cache_namespace: str
    status: str
    # Both are cache-key components. Anything re-evaluating a finished run's
    # candidates (post-hoc verification, say) has to reproduce them exactly
    # or every memo lookup misses and the work is redone from scratch.
    machine_class: str
    seed: int
    campaign_id: uuid.UUID | None


async def get_run(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> RunRow | None:
    """The run row's identity and provenance fields -- what `--resume` checks
    before continuing, and the cache namespace it continues under."""
    row = await (
        await cx.execute(
            """
            SELECT id, task_name, runtime_image, harness_version, normalizer_version, cache_namespace,
                   status, machine_class, seed, campaign_id
              FROM run WHERE id = %s
            """,
            (run_id,),
        )
    ).fetchone()
    return RunRow(**row) if row is not None else None


async def get_or_create_campaign(cx: psycopg.AsyncConnection[DictRow], *, task_name: str, name: str) -> uuid.UUID:
    campaign_id = uuid.uuid4()
    row = await (
        await cx.execute(
            """
            INSERT INTO campaign (id, task_name, name)
            VALUES (%s, %s, %s)
            ON CONFLICT (task_name, name) DO UPDATE SET name = EXCLUDED.name
            RETURNING id
            """,
            (campaign_id, task_name, name),
        )
    ).fetchone()
    assert row is not None
    return row["id"]


# -- approaches and campaigns ----------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class ApproachRow:
    id: uuid.UUID
    origin_run_id: uuid.UUID
    campaign_id: uuid.UUID | None
    title: str
    hypothesis: str
    mechanism: str
    implementation_steps: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    risks: tuple[str, ...]
    inherited: bool

    def to_approach(self) -> Approach:
        return Approach(
            id=self.id,
            title=self.title,
            hypothesis=self.hypothesis,
            mechanism=self.mechanism,
            implementation_steps=self.implementation_steps,
            required_capabilities=self.required_capabilities,
            risks=self.risks,
            inherited=self.inherited,
        )


async def insert_approach(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID,
    campaign_id: uuid.UUID | None,
    task_name: str,
    approach: Approach,
    inherited: bool = False,
) -> uuid.UUID | None:
    approach_id = approach.id or uuid.uuid4()
    row = await (
        await cx.execute(
            """
            INSERT INTO approach (
                id, origin_run_id, campaign_id, task_name, norm_hash, title, hypothesis,
                mechanism, implementation_steps, required_capabilities, risks, inherited)
            VALUES (%(id)s, %(run_id)s, %(campaign_id)s, %(task_name)s, %(norm_hash)s,
                    %(title)s, %(hypothesis)s, %(mechanism)s, %(steps)s, %(capabilities)s,
                    %(risks)s, %(inherited)s)
            ON CONFLICT (origin_run_id, norm_hash) DO NOTHING
            RETURNING id
            """,
            {
                "id": approach_id,
                "run_id": run_id,
                "campaign_id": campaign_id,
                "task_name": task_name,
                "norm_hash": approach.norm_hash,
                "title": approach.title,
                "hypothesis": approach.hypothesis,
                "mechanism": approach.mechanism,
                "steps": Jsonb(list(approach.implementation_steps)),
                "capabilities": Jsonb(list(approach.required_capabilities)),
                "risks": Jsonb(list(approach.risks)),
                "inherited": inherited,
            },
        )
    ).fetchone()
    return row["id"] if row is not None else None


async def approaches_for_run(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> list[ApproachRow]:
    rows = await (
        await cx.execute(
            """
            SELECT id, origin_run_id, campaign_id, title, hypothesis, mechanism,
                   implementation_steps, required_capabilities, risks, inherited
              FROM approach WHERE origin_run_id = %s ORDER BY created_at, id
            """,
            (run_id,),
        )
    ).fetchall()
    return [
        ApproachRow(
            **{
                **row,
                "implementation_steps": tuple(row["implementation_steps"]),
                "required_capabilities": tuple(row["required_capabilities"]),
                "risks": tuple(row["risks"]),
            }
        )
        for row in rows
    ]


async def campaign_approaches(
    cx: psycopg.AsyncConnection[DictRow], campaign_id: uuid.UUID, *, limit: int = 12
) -> list[ApproachRow]:
    rows = await (
        await cx.execute(
            """
            SELECT a.id, a.origin_run_id, a.campaign_id, a.title, a.hypothesis, a.mechanism,
                   a.implementation_steps, a.required_capabilities, a.risks, a.inherited,
                   COALESCE(sum(at.effect), 0) / (count(at.effect) + 2) AS credit
              FROM approach a
              LEFT JOIN approach_attempt at ON at.approach_id = a.id AND at.effect IS NOT NULL
             WHERE a.campaign_id = %s
             GROUP BY a.id
             ORDER BY (count(at.effect) >= 2) DESC, credit DESC, a.created_at DESC
             LIMIT %s
            """,
            (campaign_id, limit),
        )
    ).fetchall()
    return [
        ApproachRow(
            id=row["id"],
            origin_run_id=row["origin_run_id"],
            campaign_id=row["campaign_id"],
            title=row["title"],
            hypothesis=row["hypothesis"],
            mechanism=row["mechanism"],
            implementation_steps=tuple(row["implementation_steps"]),
            required_capabilities=tuple(row["required_capabilities"]),
            risks=tuple(row["risks"]),
            inherited=row["inherited"],
        )
        for row in rows
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class CampaignCandidateRow:
    candidate_id: uuid.UUID
    norm_hash: str
    cell: tuple[int, ...]
    score: float
    generation: int
    patch_depth: int
    approach_id: uuid.UUID | None


async def campaign_candidates(
    cx: psycopg.AsyncConnection[DictRow],
    campaign_id: uuid.UUID,
    *,
    current_run_id: uuid.UUID,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection,
    promotion_repeats: int,
) -> list[CampaignCandidateRow]:
    """Previously promotion-confirmed campaign programs, best first.

    These rows only choose roots. Every selected source is copied into the
    new run and evaluated again before it can become a parent.
    """
    order = "DESC" if direction is MetricDirection.MAXIMIZE else "ASC"
    rows = await (
        await cx.execute(
            f"""
            SELECT c.id AS candidate_id, c.norm_hash,
                   c.features -> 'cell' AS cell, c.generation, c.patch_depth,
                   COALESCE(
                       (c.features #>> '{{descriptors,promotion_mean}}')::float8,
                       (e.metrics -> %(metric)s ->> 'mean')::float8
                   ) AS score,
                   (array_agg(impl.dst_id ORDER BY impl.dst_id) FILTER (WHERE impl.dst_id IS NOT NULL))[1]
                       AS approach_id
              FROM candidate c
              JOIN run r ON r.id = c.run_id
              JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
              JOIN evaluation e ON e.id = ev.dst_id
              LEFT JOIN edge impl ON impl.src_id = c.id AND impl.kind = 'implements'
             WHERE r.campaign_id = %(campaign_id)s
               AND r.id <> %(current_run_id)s
               AND e.task_name = %(task_name)s
               AND e.stage = %(stage)s
               AND e.status = 'ok'
               AND e.metrics ? %(metric)s
               AND c.features ? 'cell'
               AND COALESCE((c.features #>> '{{descriptors,promotion_n}}')::float8, 0) >= %(promotion_repeats)s
             GROUP BY c.id, e.id
             ORDER BY score {order}, c.created_at DESC
            """,
            {
                "campaign_id": campaign_id,
                "current_run_id": current_run_id,
                "task_name": task_name,
                "stage": stage,
                "metric": metric,
                "promotion_repeats": promotion_repeats,
            },
        )
    ).fetchall()
    return [
        CampaignCandidateRow(
            candidate_id=row["candidate_id"],
            norm_hash=row["norm_hash"],
            cell=tuple(row["cell"]),
            score=float(row["score"]),
            generation=row["generation"],
            patch_depth=row["patch_depth"],
            approach_id=row["approach_id"],
        )
        for row in rows
    ]


async def candidate_passed_verification(
    cx: psycopg.AsyncConnection[DictRow],
    candidate_id: uuid.UUID,
    requirements: Sequence[tuple[str, int]],
) -> bool:
    """True only when every held-out stage recorded all declared shards."""
    for stage, shard_count in requirements:
        row = await (
            await cx.execute(
                """
                SELECT count(DISTINCT e.shard_id) AS passed
                  FROM edge ev
                  JOIN evaluation e ON e.id = ev.dst_id
                 WHERE ev.src_id = %s AND ev.kind = 'evaluated_by'
                   AND e.stage = %s AND e.status = 'ok'
                """,
                (candidate_id, stage),
            )
        ).fetchone()
        if row is None or int(row["passed"]) < shard_count:
            return False
    return True


@dataclasses.dataclass(frozen=True, slots=True)
class ApproachStats:
    approach_id: uuid.UUID
    title: str
    attempts: int
    successes: int
    effect: float
    confidence: float
    cost_usd: decimal.Decimal
    inherited_usage: int
    required_capabilities: tuple[str, ...]

    @property
    def pass_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0


async def approach_stats(
    cx: psycopg.AsyncConnection[DictRow], *, task_name: str, run_id: uuid.UUID | None = None
) -> list[ApproachStats]:
    rows = await (
        await cx.execute(
            """
            SELECT a.id AS approach_id, a.title, a.required_capabilities,
                   stats.attempts, stats.successes,
                   stats.effect_sum / (stats.attempts + 2) AS effect,
                   stats.attempts::float8 / (stats.attempts + 2) AS confidence,
                   stats.cost_usd, inherited.inherited_usage
              FROM approach a
              CROSS JOIN LATERAL (
                   SELECT count(effect) AS attempts,
                          count(effect) FILTER (WHERE evaluated_ok) AS successes,
                          COALESCE(sum(effect), 0) AS effect_sum,
                          COALESCE(sum(cost_usd), 0) AS cost_usd
                     FROM approach_attempt
                    WHERE approach_id = a.id
                      AND (%(run_id)s::uuid IS NULL OR run_id = %(run_id)s)
              ) stats
              CROSS JOIN LATERAL (
                   SELECT count(DISTINCT inherited_edge.src_id) AS inherited_usage
                     FROM edge impl
                     JOIN edge inherited_edge ON inherited_edge.kind = 'inherited_from'
                                              AND inherited_edge.src_id = impl.src_id
                     JOIN candidate inherited_candidate ON inherited_candidate.id = impl.src_id
                    WHERE impl.kind = 'implements' AND impl.dst_id = a.id
                      AND (%(run_id)s::uuid IS NULL OR inherited_candidate.run_id = %(run_id)s)
              ) inherited
             WHERE a.task_name = %(task_name)s
               AND (%(run_id)s::uuid IS NULL OR a.origin_run_id = %(run_id)s OR stats.attempts > 0)
             ORDER BY (stats.attempts >= 2) DESC, effect DESC, stats.attempts DESC, a.title
            """,
            {"task_name": task_name, "run_id": run_id},
        )
    ).fetchall()
    return [
        ApproachStats(
            approach_id=row["approach_id"],
            title=row["title"],
            attempts=int(row["attempts"]),
            successes=int(row["successes"]),
            effect=float(row["effect"]),
            confidence=float(row["confidence"]),
            cost_usd=row["cost_usd"],
            inherited_usage=int(row["inherited_usage"]),
            required_capabilities=tuple(row["required_capabilities"]),
        )
        for row in rows
    ]


async def import_failure_signatures(
    cx: psycopg.AsyncConnection[DictRow], *, task_name: str, run_id: uuid.UUID | None = None
) -> list[str]:
    rows = await (
        await cx.execute(
            """
            SELECT e.failure_signature
              FROM evaluation e
             WHERE e.task_name = %(task_name)s
               AND e.failure_signature IS NOT NULL
               AND (%(run_id)s::uuid IS NULL OR EXISTS (
                    SELECT 1 FROM edge ev
                    JOIN candidate c ON c.id = ev.src_id
                    WHERE ev.kind = 'evaluated_by' AND ev.dst_id = e.id AND c.run_id = %(run_id)s))
            """,
            {"task_name": task_name, "run_id": run_id},
        )
    ).fetchall()
    return [row["failure_signature"] for row in rows]


async def create_approach_attempt(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID,
    approach_id: uuid.UUID,
    action_id: uuid.UUID | None,
    parent_candidate_id: uuid.UUID | None,
    parent_score: float | None,
    cost_usd: decimal.Decimal = decimal.Decimal(0),
    inherited: bool = False,
) -> uuid.UUID:
    attempt_id = uuid.uuid4()
    await cx.execute(
        """
        INSERT INTO approach_attempt (
            id, run_id, approach_id, action_id, parent_candidate_id, parent_score, cost_usd, inherited)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (attempt_id, run_id, approach_id, action_id, parent_candidate_id, parent_score, cost_usd, inherited),
    )
    return attempt_id


async def link_approach_attempt_candidate(
    cx: psycopg.AsyncConnection[DictRow], attempt_id: uuid.UUID, candidate_id: uuid.UUID
) -> None:
    await cx.execute("UPDATE approach_attempt SET candidate_id = %s WHERE id = %s", (candidate_id, attempt_id))


async def finish_approach_attempt(
    cx: psycopg.AsyncConnection[DictRow],
    attempt_id: uuid.UUID,
    *,
    child_score: float | None,
    effect: float,
    evaluated_ok: bool,
    failure_kind: str | None = None,
) -> None:
    await cx.execute(
        """
        UPDATE approach_attempt
           SET child_score = %s, effect = %s, evaluated_ok = %s,
               failure_kind = %s, finished_at = now()
         WHERE id = %s
        """,
        (child_score, effect, evaluated_ok, failure_kind, attempt_id),
    )


async def approach_credits(
    cx: psycopg.AsyncConnection[DictRow], approach_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, ApproachCredit]:
    if not approach_ids:
        return {}
    rows = await (
        await cx.execute(
            """
            SELECT approach_id, count(effect) AS attempts,
                   count(*) FILTER (WHERE evaluated_ok) AS successes,
                   COALESCE(sum(effect), 0) AS effect_sum
              FROM approach_attempt
             WHERE approach_id = ANY(%s) AND effect IS NOT NULL
             GROUP BY approach_id
            """,
            (list(approach_ids),),
        )
    ).fetchall()
    out = {
        row["approach_id"]: ApproachCredit(
            attempts=int(row["attempts"]), successes=int(row["successes"]), effect_sum=float(row["effect_sum"])
        )
        for row in rows
    }
    for approach_id in approach_ids:
        out.setdefault(approach_id, ApproachCredit(0, 0, 0.0))
    return out


async def find_finished_ablation_run(
    cx: psycopg.AsyncConnection[DictRow], *, task_name: str, ablation_label: str, seed: int, machine_class: str
) -> uuid.UUID | None:
    """Resume support for `frontier ablate`: a (config, seed) cell that
    already completed should not be re-run and re-billed. `status =
    'finished'` is set exactly once, by `finish_run`, regardless of which
    `stop_reason` ended the run -- a run interrupted mid-flight (crash,
    kill -9) never reaches it and is correctly treated as not done.

    Also scoped by `machine_class`: a free harness-validation matrix on the
    fake adapter and a live matrix on the real one use the same task,
    labels, and seed range on purpose (so the same command validates and
    then runs for real). Without this, a live run would see the free
    matrix's already-finished cells and silently skip every one of them --
    spending nothing and reporting fake data as if it were real. `frontier
    ablate` gives fake and live matrices distinct machine_class values for
    exactly this reason.
    """
    row = await (
        await cx.execute(
            """
            SELECT id FROM run
             WHERE task_name = %(task_name)s AND seed = %(seed)s
               AND config ->> 'ablation_label' = %(ablation_label)s
               AND machine_class = %(machine_class)s
               AND status = 'finished'
             ORDER BY started_at DESC
             LIMIT 1
            """,
            {"task_name": task_name, "seed": seed, "ablation_label": ablation_label, "machine_class": machine_class},
        )
    ).fetchone()
    return row["id"] if row is not None else None


async def add_spend(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID, usd: decimal.Decimal) -> decimal.Decimal:
    """Accumulate spend and return the new total.

    Returning the post-update total from the database rather than tracking it
    in memory keeps the budget governor correct across a resume.
    """
    row = await (
        await cx.execute(
            "UPDATE run SET spent_usd = spent_usd + %s WHERE id = %s RETURNING spent_usd",
            (usd, run_id),
        )
    ).fetchone()
    assert row is not None
    return row["spent_usd"]


# -- candidates ------------------------------------------------------------


async def next_generation(
    cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID, parent_ids: Sequence[uuid.UUID]
) -> int:
    """One past the deepest parent. This is what makes the DAG acyclic by
    construction rather than by check."""
    if not parent_ids:
        return 0
    row = await (
        await cx.execute(
            "SELECT COALESCE(MAX(generation), -1) AS g FROM candidate WHERE run_id = %s AND id = ANY(%s)",
            (run_id, list(parent_ids)),
        )
    ).fetchone()
    assert row is not None
    return int(row["g"]) + 1


async def insert_candidate(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID,
    generation: int,
    exact_hash: str,
    norm_hash: str,
    status: str = "admitted",
    base_ref: uuid.UUID | None = None,
    patch_depth: int = 0,
    source_hash: str | None = None,
    patch_hash: str | None = None,
    features: dict[str, Any] | None = None,
) -> uuid.UUID:
    candidate_id = uuid.uuid4()
    await cx.execute(
        """
        INSERT INTO candidate (id, run_id, generation, base_ref, patch_depth, source_hash,
                               patch_hash, exact_hash, norm_hash, status, features)
        VALUES (%(id)s, %(run_id)s, %(generation)s, %(base_ref)s, %(patch_depth)s, %(source_hash)s,
                %(patch_hash)s, %(exact_hash)s, %(norm_hash)s, %(status)s, %(features)s)
        """,
        {
            "id": candidate_id,
            "run_id": run_id,
            "generation": generation,
            "base_ref": base_ref,
            "patch_depth": patch_depth,
            "source_hash": source_hash,
            "patch_hash": patch_hash,
            "exact_hash": exact_hash,
            "norm_hash": norm_hash,
            "status": status,
            "features": Jsonb(features or {}),
        },
    )
    return candidate_id


async def find_candidate_by_norm_hash(
    cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID, norm_hash: str
) -> uuid.UUID | None:
    row = await (
        await cx.execute(
            "SELECT id FROM candidate WHERE run_id = %s AND norm_hash = %s",
            (run_id, norm_hash),
        )
    ).fetchone()
    return row["id"] if row else None


# -- actions ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class ActionRow:
    id: uuid.UUID
    seq: int
    kind: str
    mode: str | None
    tier: str | None
    parent_candidate_id: uuid.UUID | None


async def insert_action(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID,
    seq: int,
    kind: str,
    status: str = "ready",
    mode: str | None = None,
    tier: str | None = None,
    model: str | None = None,
    priority: float = 0.0,
    parent_candidate_id: uuid.UUID | None = None,
    propensity: float | None = None,
    context_recipe: str | None = None,
) -> uuid.UUID:
    action_id = uuid.uuid4()
    await cx.execute(
        """
        INSERT INTO action (id, run_id, seq, kind, status, mode, tier, model, priority,
                            parent_candidate_id, propensity, context_recipe)
        VALUES (%(id)s, %(run_id)s, %(seq)s, %(kind)s, %(status)s, %(mode)s, %(tier)s, %(model)s,
                %(priority)s, %(parent_candidate_id)s, %(propensity)s, %(context_recipe)s)
        """,
        {
            "id": action_id,
            "run_id": run_id,
            "seq": seq,
            "kind": kind,
            "status": status,
            "mode": mode,
            "tier": tier,
            "model": model,
            "priority": priority,
            "parent_candidate_id": parent_candidate_id,
            "propensity": propensity,
            "context_recipe": context_recipe,
        },
    )
    return action_id


async def claim_ready_actions(
    cx: psycopg.AsyncConnection[DictRow],
    run_id: uuid.UUID,
    *,
    owner: str,
    limit: int,
    lease_s: float = 300.0,
) -> list[ActionRow]:
    """Claim up to `limit` ready actions, highest priority first.

    SKIP LOCKED even though M1 runs a single controller: it costs six lines,
    it exercises the partial index M3's multi-worker scheduler needs, and it
    means turning on workers is a config change rather than a rewrite.
    """
    rows = await (
        await cx.execute(
            """
            WITH claimed AS (
                SELECT id FROM action
                 WHERE run_id = %(run_id)s AND status = 'ready'
                 ORDER BY priority DESC, seq
                 FOR UPDATE SKIP LOCKED
                 LIMIT %(limit)s
            )
            UPDATE action a
               SET status = 'running',
                   lease_owner = %(owner)s,
                   lease_expires_at = now() + make_interval(secs => %(lease_s)s),
                   started_at = COALESCE(a.started_at, now())
              FROM claimed
             WHERE a.id = claimed.id
         RETURNING a.id, a.seq, a.kind, a.mode, a.tier, a.parent_candidate_id
            """,
            {"run_id": run_id, "owner": owner, "limit": limit, "lease_s": lease_s},
        )
    ).fetchall()
    return [ActionRow(**row) for row in rows]


async def complete_action(
    cx: psycopg.AsyncConnection[DictRow],
    action_id: uuid.UUID,
    *,
    status: str = "done",
    candidate_id: uuid.UUID | None = None,
    usage: dict[str, Any] | None = None,
    cost_usd: decimal.Decimal = decimal.Decimal(0),
    price_table_version: str | None = None,
    prompt_hash: str | None = None,
    response_hash: str | None = None,
    error: dict[str, Any] | None = None,
) -> None:
    await cx.execute(
        """
        UPDATE action
           SET status = %(status)s, candidate_id = %(candidate_id)s, usage = %(usage)s,
               cost_usd = %(cost_usd)s, price_table_version = %(ptv)s, prompt_hash = %(prompt_hash)s,
               response_hash = %(response_hash)s, error = %(error)s,
               lease_owner = NULL, lease_expires_at = NULL, finished_at = now()
         WHERE id = %(id)s
        """,
        {
            "id": action_id,
            "status": status,
            "candidate_id": candidate_id,
            "usage": Jsonb(usage) if usage is not None else None,
            "cost_usd": cost_usd,
            "ptv": price_table_version,
            "prompt_hash": prompt_hash,
            "response_hash": response_hash,
            "error": Jsonb(error) if error is not None else None,
        },
    )


async def reclaim_expired_leases(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> int:
    """Return work whose worker died back to the queue.

    This is M1's crash-recovery path -- reconciliation, not event replay.
    """
    rows = await (
        await cx.execute(
            """
            UPDATE action SET status = 'ready', lease_owner = NULL, lease_expires_at = NULL
             WHERE run_id = %s AND status = 'running' AND lease_expires_at < now()
         RETURNING id
            """,
            (run_id,),
        )
    ).fetchall()
    return len(rows)


# -- evaluations (the memoized unit) ---------------------------------------


def _metrics_to_json(metrics: Sequence[Metric]) -> dict[str, dict[str, float | int]]:
    return {m.name: {"mean": m.mean, "variance": m.variance, "n": m.n} for m in metrics}


def metrics_from_json(payload: dict[str, Any]) -> tuple[Metric, ...]:
    return tuple(
        Metric(name=name, mean=float(v["mean"]), variance=float(v["variance"]), n=int(v["n"]))
        for name, v in payload.items()
    )


async def lookup_evaluation(cx: psycopg.AsyncConnection[DictRow], cache_key: str) -> dict[str, Any] | None:
    """Read a memoized evaluation. Does NOT count the hit -- see bump_hit."""
    return await (await cx.execute("SELECT * FROM evaluation WHERE cache_key = %s", (cache_key,))).fetchone()


async def bump_hit(cx: psycopg.AsyncConnection[DictRow], evaluation_id: uuid.UUID) -> None:
    await cx.execute("UPDATE evaluation SET hit_count = hit_count + 1 WHERE id = %s", (evaluation_id,))


async def upsert_evaluation(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    key: str,
    inputs: CacheKeyInputs,
    run_id: uuid.UUID,
    result: EvalResult,
) -> tuple[uuid.UUID, bool]:
    """Record an evaluation, returning `(id, was_insert)`.

    Takes the `CacheKeyInputs` the key was computed from rather than loose
    arguments, so the stored columns and the key cannot drift apart -- a row
    whose columns describe different conditions than its key is exactly the
    silent-wrong-result failure the key exists to prevent.

    `was_insert` is what keeps credit assignment honest: an action that hit
    the memo must record zero cost and link to the *existing* evaluation, not
    write a duplicate. Otherwise M3's strategy table credits one evaluation N
    times and the bandit learns from phantom data.
    """
    evaluation_id = uuid.uuid4()
    row = await (
        await cx.execute(
            """
            INSERT INTO evaluation (
                id, cache_key, first_run_id, task_name, stage, shard_id, seed, norm_hash,
                normalizer_version, evaluator_version, stage_spec_hash, runtime_image, machine_class,
                harness_version, status, failure_kind, failure_signature, metrics, duration_s,
                exit_code, timed_out, stdout_hash, stderr_hash)
            VALUES (
                %(id)s, %(cache_key)s, %(run_id)s, %(task_name)s, %(stage)s, %(shard_id)s, %(seed)s,
                %(norm_hash)s, %(normalizer_version)s, %(evaluator_version)s, %(stage_spec_hash)s,
                %(runtime_image)s, %(machine_class)s, %(harness_version)s, %(status)s, %(failure_kind)s,
                %(failure_signature)s, %(metrics)s, %(duration_s)s, %(exit_code)s, %(timed_out)s,
                %(stdout_hash)s, %(stderr_hash)s)
            ON CONFLICT (cache_key) DO NOTHING
         RETURNING id
            """,
            {
                "id": evaluation_id,
                "cache_key": key,
                "run_id": run_id,
                "task_name": inputs.task_name,
                "stage": inputs.stage,
                "shard_id": inputs.shard_id,
                "seed": inputs.seed,
                "norm_hash": inputs.norm_hash,
                "normalizer_version": inputs.normalizer_version,
                "evaluator_version": inputs.evaluator_version,
                "stage_spec_hash": inputs.stage_spec_hash,
                "runtime_image": inputs.runtime_image,
                "machine_class": inputs.machine_class,
                "harness_version": inputs.harness_version,
                "status": "ok" if result.status is EvalStatus.OK else "failed",
                "failure_kind": result.failure_kind.value if result.failure_kind else None,
                "failure_signature": result.failure_signature,
                "metrics": Jsonb(_metrics_to_json(result.metrics)),
                "duration_s": result.duration_s,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "stdout_hash": result.stdout_hash,
                "stderr_hash": result.stderr_hash,
            },
        )
    ).fetchone()

    if row is not None:
        return row["id"], True

    existing = await lookup_evaluation(cx, key)
    assert existing is not None
    return existing["id"], False


# -- edges and events ------------------------------------------------------


async def add_edge(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID,
    kind: str,
    src_type: str,
    src_id: uuid.UUID,
    dst_type: str,
    dst_id: uuid.UUID,
    payload: dict[str, Any] | None = None,
) -> None:
    """Idempotent: re-adding the same edge is a no-op, which matters because
    at-least-once delivery means a commit can be replayed."""
    await cx.execute(
        """
        INSERT INTO edge (run_id, kind, src_type, src_id, dst_type, dst_id, payload)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (kind, src_id, dst_id) DO NOTHING
        """,
        (run_id, kind, src_type, src_id, dst_type, dst_id, Jsonb(payload or {})),
    )


async def append_event(
    cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID, kind: str, payload: dict[str, Any] | None = None
) -> int:
    row = await (
        await cx.execute(
            "INSERT INTO event (run_id, kind, payload) VALUES (%s, %s, %s) RETURNING seq",
            (run_id, kind, Jsonb(payload or {})),
        )
    ).fetchone()
    assert row is not None
    return int(row["seq"])


async def register_artifact(cx: psycopg.AsyncConnection[DictRow], *, hash: str, kind: str, size_bytes: int) -> None:
    await cx.execute(
        "INSERT INTO artifact (hash, kind, size_bytes) VALUES (%s, %s, %s) ON CONFLICT (hash) DO NOTHING",
        (hash, kind, size_bytes),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class SamplingStats:
    """What the generate actions of a run actually cost and cached."""

    samples: int
    samples_reading_cache: int
    samples_after_first_reading_cache: int
    median_cache_read_tokens: int
    median_fresh_input_tokens: int
    median_output_tokens: int
    total_cost_usd: decimal.Decimal
    cached_input_fraction: float


async def sampling_stats(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> SamplingStats:
    rows = await (
        await cx.execute(
            "SELECT usage, cost_usd FROM action "
            " WHERE run_id = %s AND kind = 'generate' AND status = 'done' AND usage IS NOT NULL"
            " ORDER BY seq",
            (run_id,),
        )
    ).fetchall()
    if not rows:
        return SamplingStats(0, 0, 0, 0, 0, 0, decimal.Decimal(0), 0.0)

    reads = [int(r["usage"].get("cache_read_input_tokens", 0)) for r in rows]
    fresh = [int(r["usage"].get("input_tokens", 0)) for r in rows]
    out = [int(r["usage"].get("output_tokens", 0)) for r in rows]
    total_in = sum(reads) + sum(fresh)

    return SamplingStats(
        samples=len(rows),
        samples_reading_cache=sum(1 for x in reads if x > 0),
        samples_after_first_reading_cache=sum(1 for x in reads[1:] if x > 0),
        median_cache_read_tokens=int(statistics.median(reads)),
        median_fresh_input_tokens=int(statistics.median(fresh)),
        median_output_tokens=int(statistics.median(out)),
        total_cost_usd=sum((r["cost_usd"] for r in rows), decimal.Decimal(0)),
        cached_input_fraction=(sum(reads) / total_in) if total_in else 0.0,
    )


async def mean_evaluation_seconds(cx: psycopg.AsyncConnection[DictRow], task_name: str) -> float:
    row = await (
        await cx.execute("SELECT avg(duration_s) AS s FROM evaluation WHERE task_name = %s", (task_name,))
    ).fetchone()
    return float(row["s"]) if row and row["s"] is not None else 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateRow:
    id: uuid.UUID
    generation: int
    base_ref: uuid.UUID | None
    patch_depth: int
    source_hash: str | None
    patch_hash: str | None
    exact_hash: str
    norm_hash: str


async def get_candidate(cx: psycopg.AsyncConnection[DictRow], candidate_id: uuid.UUID) -> CandidateRow | None:
    row = await (
        await cx.execute(
            "SELECT id, generation, base_ref, patch_depth, source_hash, patch_hash, exact_hash, norm_hash"
            "  FROM candidate WHERE id = %s",
            (candidate_id,),
        )
    ).fetchone()
    return CandidateRow(**row) if row else None


async def candidate_chain(cx: psycopg.AsyncConnection[DictRow], candidate_id: uuid.UUID) -> list[CandidateRow]:
    """The candidate's ancestry back to its nearest snapshot, oldest first.

    Walks `base_ref` rather than the `derived_from` edges: the column is the
    storage relationship and is guaranteed to terminate at a snapshot, while
    the edge is the lineage relationship and exists for querying. Conflating
    them would make materialization depend on the graph being well-formed.
    """
    chain: list[CandidateRow] = []
    current: uuid.UUID | None = candidate_id
    # patch_depth is bounded at 20 by a CHECK, so this cannot run away -- but
    # a corrupt base_ref cycle would, and silently.
    for _ in range(64):
        if current is None:
            break
        row = await get_candidate(cx, current)
        if row is None:
            raise LookupError(f"candidate {current} referenced but missing")
        chain.append(row)
        if row.source_hash is not None:
            break
        current = row.base_ref
    else:
        raise RuntimeError(f"candidate {candidate_id} has a base_ref chain longer than any legal patch depth")

    if chain[-1].source_hash is None:
        raise LookupError(f"candidate {candidate_id} has no snapshot at the root of its chain")
    chain.reverse()
    return chain


# -- the archive (M2) -------------------------------------------------------


async def set_candidate_features(
    cx: psycopg.AsyncConnection[DictRow], candidate_id: uuid.UUID, features: dict[str, Any]
) -> None:
    """Persist a candidate's grid cell and descriptor values.

    Called from `RunHarness.evaluate`, not `on_evaluated` -- `on_evaluated` is
    synchronous (the Controller calls it inline from its completion handler),
    so it cannot reach the database. `evaluate` is already async and already
    holds both the result and the candidate id.
    """
    await cx.execute("UPDATE candidate SET features = %s WHERE id = %s", (Jsonb(features), candidate_id))


@dataclasses.dataclass(frozen=True, slots=True)
class ArchiveRow:
    candidate_id: uuid.UUID
    norm_hash: str
    cell: tuple[int, ...]
    score: float
    generation: int
    patch_depth: int


async def archive_rows(
    cx: psycopg.AsyncConnection[DictRow],
    run_id: uuid.UUID,
    *,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection,
) -> list[ArchiveRow]:
    """One row per occupied cell: the best-scoring candidate in it, for
    rebuilding an `Archive` on `--resume` without re-deriving it candidate by
    candidate in Python.

    `DISTINCT ON` picks the winner per cell directly in SQL, which needs the
    tiebreak direction in the `ORDER BY`. Postgres has no way to parametrize
    ASC/DESC, so it is interpolated as a literal -- safe here because it comes
    from a closed two-value branch on `MetricDirection`, never from anything
    resembling external input.

    Assumes one evaluation per candidate at `stage`, which holds for every
    task in this codebase today (a scoring stage with more than one shard
    would need a shard to be chosen here the same way `CascadeResult.metric`
    chooses one when called without a `shard_id` -- deliberately not solved
    until a task actually needs it).
    """
    order = "DESC" if direction is MetricDirection.MAXIMIZE else "ASC"
    rows = await (
        await cx.execute(
            f"""
            SELECT DISTINCT ON (c.features ->> 'cell')
                   c.id AS candidate_id, c.norm_hash, c.features -> 'cell' AS cell,
                   c.generation, c.patch_depth,
                   COALESCE(
                       (c.features #>> '{{descriptors,promotion_mean}}')::float8,
                       (e.metrics -> %(metric)s ->> 'mean')::float8
                   ) AS score
              FROM candidate c
              JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
              JOIN evaluation e ON e.id = ev.dst_id
             WHERE c.run_id = %(run_id)s
               AND e.task_name = %(task_name)s
               AND e.stage = %(stage)s
               AND c.features ? 'cell'
               AND e.metrics ? %(metric)s
             ORDER BY c.features ->> 'cell', score {order}
            """,
            {"run_id": run_id, "task_name": task_name, "stage": stage, "metric": metric},
        )
    ).fetchall()
    return [
        ArchiveRow(
            candidate_id=r["candidate_id"],
            norm_hash=r["norm_hash"],
            cell=tuple(r["cell"]),
            score=r["score"],
            generation=r["generation"],
            patch_depth=r["patch_depth"],
        )
        for r in rows
    ]


async def candidate_hashes(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> list[tuple[str, str]]:
    """Every (exact_hash, norm_hash) pair proposed so far in this run, for
    rebuilding the gate's dedup index on `--resume` -- without it, a resumed
    run would re-admit programs the gate had already rejected as duplicates
    before the process restarted."""
    rows = await (
        await cx.execute("SELECT exact_hash, norm_hash FROM candidate WHERE run_id = %s", (run_id,))
    ).fetchall()
    return [(r["exact_hash"], r["norm_hash"]) for r in rows]


async def implemented_approaches(cx: psycopg.AsyncConnection[DictRow], candidate_id: uuid.UUID) -> set[uuid.UUID]:
    rows = await (
        await cx.execute(
            "SELECT dst_id FROM edge WHERE src_id = %s AND kind = 'implements'",
            (candidate_id,),
        )
    ).fetchall()
    return {row["dst_id"] for row in rows}


@dataclasses.dataclass(frozen=True, slots=True)
class ApproachCandidateRow:
    candidate_id: uuid.UUID
    approach_id: uuid.UUID
    norm_hash: str
    generation: int
    patch_depth: int
    cell: tuple[int, ...] | None
    score: float | None
    failure_kind: str | None
    failure_signature: str | None
    failure_stage: str | None


async def approach_candidates_for_resume(
    cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID
) -> list[ApproachCandidateRow]:
    rows = await (
        await cx.execute(
            """
            SELECT at.candidate_id, at.approach_id, c.norm_hash, c.generation, c.patch_depth,
                   c.features -> 'cell' AS cell, at.child_score AS score, at.failure_kind,
                   failed.failure_signature, failed.stage AS failure_stage
              FROM approach_attempt at
              JOIN candidate c ON c.id = at.candidate_id
              LEFT JOIN LATERAL (
                   SELECT e.failure_signature, e.stage
                     FROM edge ev
                     JOIN evaluation e ON e.id = ev.dst_id
                    WHERE ev.kind = 'evaluated_by' AND ev.src_id = c.id AND e.status = 'failed'
                    ORDER BY e.created_at DESC LIMIT 1
              ) failed ON true
             WHERE at.run_id = %s AND at.candidate_id IS NOT NULL
             ORDER BY at.created_at, at.id
            """,
            (run_id,),
        )
    ).fetchall()
    return [
        ApproachCandidateRow(
            candidate_id=row["candidate_id"],
            approach_id=row["approach_id"],
            norm_hash=row["norm_hash"],
            generation=row["generation"],
            patch_depth=row["patch_depth"],
            cell=tuple(row["cell"]) if row["cell"] is not None else None,
            score=float(row["score"]) if row["score"] is not None else None,
            failure_kind=row["failure_kind"],
            failure_signature=row["failure_signature"],
            failure_stage=row["failure_stage"],
        )
        for row in rows
    ]


async def inspired_by(cx: psycopg.AsyncConnection[DictRow], candidate_id: uuid.UUID) -> list[uuid.UUID]:
    """Which candidates were shown in the prompt that produced `candidate_id`.

    The first edge-*read* in the codebase; `add_edge` was previously the only
    edge function. Backed by `edge_outgoing_idx (src_id, kind)`, added
    alongside this query -- 0001 only indexed the incoming direction.
    """
    rows = await (
        await cx.execute(
            "SELECT dst_id FROM edge WHERE src_id = %s AND kind = 'inspired_by' ORDER BY id",
            (candidate_id,),
        )
    ).fetchall()
    return [r["dst_id"] for r in rows]


async def link_action_candidate(
    cx: psycopg.AsyncConnection[DictRow], action_id: uuid.UUID, candidate_id: uuid.UUID
) -> None:
    """Point a `generate` action at the candidate it produced.

    The column has existed on `action` since M1's schema; nothing ever wrote
    to it, because `complete_action` fires right after the LLM reply (so
    cost is recorded whether or not the gate later admits it), before the
    candidate exists. This is the second write, once the gate has admitted
    one -- and it is what lets `recipe_attribution` walk from a candidate
    back to the recipe that produced it.
    """
    await cx.execute("UPDATE action SET candidate_id = %s WHERE id = %s", (candidate_id, action_id))


@dataclasses.dataclass(frozen=True, slots=True)
class RecipeStats:
    """Per-recipe attribution: whether the programs a recipe produced beat
    the programs they were patched from, and at what cost.

    `mean_delta` and `improved` are both oriented positive-is-better
    regardless of `MetricDirection` -- `recipe_attribution` flips the sign
    for MINIMIZE tasks so a caller never has to re-derive which direction is
    good for this particular metric.
    """

    recipe: str
    children: int
    improved: int
    mean_delta: float
    cost_usd: decimal.Decimal
    duplicates: int

    @property
    def improvement_rate(self) -> float:
        return self.improved / self.children if self.children else 0.0

    @property
    def improvement_per_dollar(self) -> float:
        """The plan's primary metric: improvements bought per dollar spent
        attempting them, in either mode or duplicate work."""
        return self.improved / float(self.cost_usd) if self.cost_usd else 0.0


async def recipe_attribution(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID | None = None,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection = MetricDirection.MAXIMIZE,
) -> list[RecipeStats]:
    """The measurement M2 exists to make possible: which context recipe
    actually produced improvements, and at what cost.

    Three passes over `action`, joined differently each time, because they
    answer different questions that do not share a `GROUP BY`: total spend
    per recipe (every `generate` action, whether or not it was admitted),
    duplicate rejections per recipe (via the harness's own per-run `seq`,
    the only thing that links a `gate_rejected` event back to the action
    that produced the rejected proposal), and improvement per recipe (the
    graph traversal this whole milestone is for: candidate -> its
    `derived_from` parent -> both parties' `evaluated_by` evaluations).
    Aggregated in Python rather than a fourth SQL layer over the first
    three, matching `sampling_stats`'s style elsewhere in this module.

    Scoped to one run when `run_id` is given, or across every run of
    `task_name` otherwise -- attribution is only informative compared
    across recipes, and a single run only ever exercises one.
    """
    scope = "AND a.run_id = %(run_id)s" if run_id is not None else ""
    params: dict[str, Any] = {"task_name": task_name, "metric": metric, "stage": stage}
    if run_id is not None:
        params["run_id"] = run_id

    cost_rows = await (
        await cx.execute(
            f"""
            SELECT a.context_recipe AS recipe, sum(a.cost_usd) AS cost_usd
              FROM action a
              JOIN run r ON r.id = a.run_id
             WHERE a.kind = 'generate' AND a.context_recipe IS NOT NULL AND r.task_name = %(task_name)s {scope}
             GROUP BY a.context_recipe
            """,
            params,
        )
    ).fetchall()

    rejection_rows = await (
        await cx.execute(
            f"""
            SELECT a.context_recipe AS recipe, count(*) AS n
              FROM event e
              JOIN action a ON a.run_id = e.run_id AND a.seq = (e.payload ->> 'seq')::bigint
              JOIN run r ON r.id = a.run_id
             WHERE e.kind = 'gate_rejected'
               AND e.payload ->> 'reason' IN ('duplicate_exact', 'duplicate_normalized')
               AND a.context_recipe IS NOT NULL AND r.task_name = %(task_name)s {scope}
             GROUP BY a.context_recipe
            """,
            params,
        )
    ).fetchall()

    child_rows = await (
        await cx.execute(
            f"""
            SELECT a.context_recipe AS recipe,
                   (ce.metrics -> %(metric)s ->> 'mean')::float8 AS child_score,
                   (pe.metrics -> %(metric)s ->> 'mean')::float8 AS parent_score
              FROM action a
              JOIN run r ON r.id = a.run_id
              JOIN candidate c ON c.id = a.candidate_id
              JOIN edge df ON df.src_id = c.id AND df.kind = 'derived_from'
              JOIN edge cev ON cev.src_id = c.id AND cev.kind = 'evaluated_by'
              JOIN evaluation ce ON ce.id = cev.dst_id AND ce.task_name = %(task_name)s AND ce.stage = %(stage)s
              JOIN edge pev ON pev.src_id = df.dst_id AND pev.kind = 'evaluated_by'
              JOIN evaluation pe ON pe.id = pev.dst_id AND pe.task_name = %(task_name)s AND pe.stage = %(stage)s
             WHERE a.kind = 'generate' AND a.context_recipe IS NOT NULL AND r.task_name = %(task_name)s {scope}
               AND ce.metrics ? %(metric)s AND pe.metrics ? %(metric)s
            """,
            params,
        )
    ).fetchall()

    costs: dict[str, decimal.Decimal] = {r["recipe"]: r["cost_usd"] for r in cost_rows}
    duplicates: dict[str, int] = {r["recipe"]: r["n"] for r in rejection_rows}
    by_recipe: dict[str, list[float]] = {}
    for r in child_rows:
        delta = r["child_score"] - r["parent_score"]
        if direction is MetricDirection.MINIMIZE:
            delta = -delta
        by_recipe.setdefault(r["recipe"], []).append(delta)

    names = set(costs) | set(duplicates) | set(by_recipe)
    return [
        RecipeStats(
            recipe=name,
            children=len(by_recipe.get(name, [])),
            improved=sum(1 for d in by_recipe.get(name, []) if d > 0),
            mean_delta=statistics.fmean(by_recipe[name]) if by_recipe.get(name) else 0.0,
            cost_usd=costs.get(name, decimal.Decimal(0)),
            duplicates=duplicates.get(name, 0),
        )
        for name in sorted(names)
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class ArchiveHealth:
    """The wiring `--assert-m2` checks: every *successfully evaluated*
    admitted candidate traceable to a cell and the recipe that produced it,
    and the `inspired_by` edges that make context assembly attributable at
    all."""

    candidates_missing_cell_or_recipe: int
    inspired_by_edges: int


async def archive_health(
    cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID, *, task_name: str, stage: str
) -> ArchiveHealth:
    """`missing` is scoped to candidates with an `ok` evaluation at `stage` --
    not every admitted candidate.

    A candidate that failed evaluation partway through the cascade (not a
    gate rejection, which never produces a candidate at all, but a genuine
    runtime failure in code that passed the gate's syntax/symbol checks) has
    no cell by design: `Grid.cell_for` needs `stage`'s metrics, and a failed
    result carries none. `MutatingAdapter`'s diffs are deterministic enough
    to rarely produce code that runs but crashes, so this distinction is
    invisible against the fake adapter and only surfaces against a real
    model -- which is exactly what PR8's live run is for. Not scoping this
    would flag every ordinary evaluation failure as a wiring bug.
    """
    row = await (
        await cx.execute(
            """
            SELECT
                (SELECT count(*)
                   FROM action a
                   JOIN candidate c ON c.id = a.candidate_id
                   JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
                   JOIN evaluation e ON e.id = ev.dst_id
                        AND e.task_name = %(task_name)s AND e.stage = %(stage)s AND e.status = 'ok'
                  WHERE a.run_id = %(run_id)s AND a.kind = 'generate' AND a.candidate_id IS NOT NULL
                    AND (a.context_recipe IS NULL OR NOT (c.features ? 'cell'))
                ) AS missing,
                (SELECT count(*) FROM edge WHERE run_id = %(run_id)s AND kind = 'inspired_by') AS inspired
            """,
            {"run_id": run_id, "task_name": task_name, "stage": stage},
        )
    ).fetchone()
    assert row is not None
    return ArchiveHealth(candidates_missing_cell_or_recipe=row["missing"], inspired_by_edges=row["inspired"])


# -- the scheduler (M3) ------------------------------------------------------


async def set_action_reward(cx: psycopg.AsyncConnection[DictRow], action_id: uuid.UUID, reward: float) -> None:
    """Record the bandit's observed reward for a `generate` action.

    Written separately from `complete_action`, and later: `complete_action`
    fires right after the LLM reply, before the gate has run and long before
    the candidate (if any) has been evaluated. The direction-aware score
    effect versus its direct parent can only be known once
    `RunHarness._register_result` has the evaluation result.
    """
    await cx.execute("UPDATE action SET reward = %s WHERE id = %s", (reward, action_id))


@dataclasses.dataclass(frozen=True, slots=True)
class StrategyStats:
    """`recipe_attribution` generalized to the full `(mode, tier,
    context_recipe)` tuple -- the credit-assignment table
    [docs/plan.md:160] names as the `strategy` node type: `(mode, model,
    context_recipe, feature_region) -> outcome stats`.

    `mean_reward` is the bandit's own signal (`action.reward`, written by
    `set_action_reward`); `mean_delta`/`improved` are the score-based
    signal `recipe_attribution` already reports. Carrying both lets a
    caller check whether the bandit's signal (parent effect, cost-normalized)
    agrees with the ground truth (did the score actually improve) --
    they are not required to move together, and a strategy that diverges
    is itself worth seeing.
    """

    mode: str
    tier: str
    recipe: str
    children: int
    improved: int
    mean_delta: float
    mean_reward: float | None
    cost_usd: decimal.Decimal
    duplicates: int

    @property
    def improvement_rate(self) -> float:
        return self.improved / self.children if self.children else 0.0

    @property
    def improvement_per_dollar(self) -> float:
        return self.improved / float(self.cost_usd) if self.cost_usd else 0.0


async def strategy_stats(
    cx: psycopg.AsyncConnection[DictRow],
    *,
    run_id: uuid.UUID | None = None,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection = MetricDirection.MAXIMIZE,
) -> list[StrategyStats]:
    """The scheduler's own credit-assignment table, read back out.

    Same three-pass shape as `recipe_attribution` (spend, duplicates,
    improvement), grouped by `(mode, tier, context_recipe)` instead of
    `context_recipe` alone, plus a fourth signal folded into the spend pass:
    each group's mean observed `reward`. Kept a query rather than a
    materialized table for the same reason as the archive and
    `recipe_attribution` -- a persisted second source of truth for "which
    arm is winning" is a consistency bug waiting to happen, and the live
    bandit state this mirrors is per-run and already decaying in memory.

    Not implemented by refactoring `recipe_attribution` to share SQL: the
    two queries group by different keys and will keep evolving separately
    (this one gains `feature_region` when M4's islands land), so a shared
    helper would be abstracting two things that only look alike today.
    """
    scope = "AND a.run_id = %(run_id)s" if run_id is not None else ""
    params: dict[str, Any] = {"task_name": task_name, "metric": metric, "stage": stage}
    if run_id is not None:
        params["run_id"] = run_id

    cost_rows = await (
        await cx.execute(
            f"""
            SELECT a.mode, a.tier, a.context_recipe AS recipe,
                   sum(a.cost_usd) AS cost_usd, avg(a.reward) AS mean_reward
              FROM action a
              JOIN run r ON r.id = a.run_id
             WHERE a.kind = 'generate' AND a.mode IS NOT NULL AND a.tier IS NOT NULL
               AND a.context_recipe IS NOT NULL AND r.task_name = %(task_name)s {scope}
             GROUP BY a.mode, a.tier, a.context_recipe
            """,
            params,
        )
    ).fetchall()

    rejection_rows = await (
        await cx.execute(
            f"""
            SELECT a.mode, a.tier, a.context_recipe AS recipe, count(*) AS n
              FROM event e
              JOIN action a ON a.run_id = e.run_id AND a.seq = (e.payload ->> 'seq')::bigint
              JOIN run r ON r.id = a.run_id
             WHERE e.kind = 'gate_rejected'
               AND e.payload ->> 'reason' IN ('duplicate_exact', 'duplicate_normalized')
               AND a.mode IS NOT NULL AND a.tier IS NOT NULL AND a.context_recipe IS NOT NULL
               AND r.task_name = %(task_name)s {scope}
             GROUP BY a.mode, a.tier, a.context_recipe
            """,
            params,
        )
    ).fetchall()

    child_rows = await (
        await cx.execute(
            f"""
            SELECT a.mode, a.tier, a.context_recipe AS recipe,
                   (ce.metrics -> %(metric)s ->> 'mean')::float8 AS child_score,
                   (pe.metrics -> %(metric)s ->> 'mean')::float8 AS parent_score
              FROM action a
              JOIN run r ON r.id = a.run_id
              JOIN candidate c ON c.id = a.candidate_id
              JOIN edge df ON df.src_id = c.id AND df.kind = 'derived_from'
              JOIN edge cev ON cev.src_id = c.id AND cev.kind = 'evaluated_by'
              JOIN evaluation ce ON ce.id = cev.dst_id AND ce.task_name = %(task_name)s AND ce.stage = %(stage)s
              JOIN edge pev ON pev.src_id = df.dst_id AND pev.kind = 'evaluated_by'
              JOIN evaluation pe ON pe.id = pev.dst_id AND pe.task_name = %(task_name)s AND pe.stage = %(stage)s
             WHERE a.kind = 'generate' AND a.mode IS NOT NULL AND a.tier IS NOT NULL
               AND a.context_recipe IS NOT NULL AND r.task_name = %(task_name)s {scope}
               AND ce.metrics ? %(metric)s AND pe.metrics ? %(metric)s
            """,
            params,
        )
    ).fetchall()

    costs: dict[tuple[str, str, str], decimal.Decimal] = {}
    mean_rewards: dict[tuple[str, str, str], float | None] = {}
    for r in cost_rows:
        key = (r["mode"], r["tier"], r["recipe"])
        costs[key] = r["cost_usd"]
        mean_rewards[key] = float(r["mean_reward"]) if r["mean_reward"] is not None else None

    duplicates: dict[tuple[str, str, str], int] = {(r["mode"], r["tier"], r["recipe"]): r["n"] for r in rejection_rows}

    by_key: dict[tuple[str, str, str], list[float]] = {}
    for r in child_rows:
        key = (r["mode"], r["tier"], r["recipe"])
        delta = r["child_score"] - r["parent_score"]
        if direction is MetricDirection.MINIMIZE:
            delta = -delta
        by_key.setdefault(key, []).append(delta)

    keys = set(costs) | set(duplicates) | set(by_key)
    return [
        StrategyStats(
            mode=mode,
            tier=tier,
            recipe=recipe,
            children=len(by_key.get((mode, tier, recipe), [])),
            improved=sum(1 for d in by_key.get((mode, tier, recipe), []) if d > 0),
            mean_delta=statistics.fmean(by_key[(mode, tier, recipe)]) if by_key.get((mode, tier, recipe)) else 0.0,
            mean_reward=mean_rewards.get((mode, tier, recipe)),
            cost_usd=costs.get((mode, tier, recipe), decimal.Decimal(0)),
            duplicates=duplicates.get((mode, tier, recipe), 0),
        )
        for mode, tier, recipe in sorted(keys)
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class SchedulerHistoryRow:
    mode: str
    tier: str
    cost_usd: decimal.Decimal
    reward: float


async def scheduler_history(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> list[SchedulerHistoryRow]:
    """Every completed `generate` action's `(mode, tier, cost, reward)`, in
    the order they happened -- for replaying a bandit's state on `--resume`,
    the same way `archive_rows` lets the archive rebuild instead of starting
    over.

    Only rows with a recorded reward are included. `set_action_reward` is
    written exactly once a pull's outcome is known; its absence means either
    the pull never got the chance to observe one (a process crash between
    generating and evaluating) or the row predates M3. Either way, treating
    a missing reward as 0 would invent an observation and corrupt the
    discounted estimate with data that was never actually seen.
    """
    rows = await (
        await cx.execute(
            """
            SELECT mode, tier, cost_usd, reward FROM action
             WHERE run_id = %s AND kind = 'generate' AND mode IS NOT NULL AND tier IS NOT NULL
               AND reward IS NOT NULL
             ORDER BY seq
            """,
            (run_id,),
        )
    ).fetchall()
    return [
        SchedulerHistoryRow(mode=r["mode"], tier=r["tier"], cost_usd=r["cost_usd"], reward=r["reward"]) for r in rows
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class BanditHealth:
    """The logging-contract checks `--assert-m3` reports: every bandit-driven
    action's propensity/reward pair resolved, and explore's real spend
    share -- the ground truth the explore floor exists to guarantee, read
    directly rather than inferred from `RunHarness.explore_floor_triggers`
    (which counts interventions, not the outcome those interventions
    produce)."""

    unresolved: int
    explore_spend_fraction: float | None


async def bandit_health(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> BanditHealth:
    row = await (
        await cx.execute(
            """
            SELECT
                (SELECT count(*) FROM action
                  WHERE run_id = %(run_id)s AND kind = 'generate'
                    AND propensity IS NOT NULL AND reward IS NULL) AS unresolved,
                (SELECT sum(cost_usd) FROM action
                  WHERE run_id = %(run_id)s AND kind = 'generate' AND cost_usd > 0) AS total_cost,
                (SELECT sum(cost_usd) FROM action
                  WHERE run_id = %(run_id)s AND kind = 'generate' AND cost_usd > 0 AND mode = 'explore') AS explore_cost
            """,
            {"run_id": run_id},
        )
    ).fetchone()
    assert row is not None
    total = row["total_cost"]
    fraction = float(row["explore_cost"] or 0) / float(total) if total else None
    return BanditHealth(unresolved=row["unresolved"], explore_spend_fraction=fraction)


# -- M5: the ablation harness's remaining reported metrics -------------------


async def best_verified_score(
    cx: psycopg.AsyncConnection[DictRow],
    run_id: uuid.UUID,
    *,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection,
) -> float | None:
    """The best value of `metric` actually measured at `stage` -- a
    verification (held-out) stage, not the scoring stage `best_score`
    reads. Distinct numbers on purpose: a candidate can score well during
    search and still not hold up against held-out data, which is the whole
    reason `s3_holdout`-style stages exist. `None` if nothing in this run
    was ever verified.
    """
    order = "DESC" if direction is MetricDirection.MAXIMIZE else "ASC"
    row = await (
        await cx.execute(
            f"""
            SELECT (e.metrics -> %(metric)s ->> 'mean')::float8 AS score
              FROM candidate c
              JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
              JOIN evaluation e ON e.id = ev.dst_id
             WHERE c.run_id = %(run_id)s AND e.task_name = %(task_name)s AND e.stage = %(stage)s
               AND e.status = 'ok' AND e.metrics ? %(metric)s
             ORDER BY score {order}
             LIMIT 1
            """,
            {"run_id": run_id, "task_name": task_name, "stage": stage, "metric": metric},
        )
    ).fetchone()
    return row["score"] if row is not None else None


@dataclasses.dataclass(frozen=True, slots=True)
class FailureFamilyStats:
    """How often a failure in this run is a *repeat* of one already seen,
    rather than a new kind -- the plan's "repeated failure-family rate"
    (docs/plan.md:516). `None` rate when nothing failed: 0/0 is not the
    same claim as "every failure was unique."""

    total_failed: int
    distinct_signatures: int
    repeated: int

    @property
    def repeated_rate(self) -> float | None:
        return self.repeated / self.total_failed if self.total_failed else None


async def failure_family_rate(cx: psycopg.AsyncConnection[DictRow], run_id: uuid.UUID) -> FailureFamilyStats:
    """Grouped by `evaluation.failure_signature`, scoped through this run's
    own `evaluated_by` edges rather than `evaluation.first_run_id` -- the
    memo can serve an evaluation first written by a different run, and
    first_run_id would then misattribute it away from every later run that
    actually saw the failure.
    """
    rows = await (
        await cx.execute(
            """
            SELECT e.failure_signature, count(*) AS n
              FROM candidate c
              JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
              JOIN evaluation e ON e.id = ev.dst_id
             WHERE c.run_id = %s AND e.status = 'failed' AND e.failure_signature IS NOT NULL
             GROUP BY e.failure_signature
            """,
            (run_id,),
        )
    ).fetchall()
    total = sum(r["n"] for r in rows)
    repeated = sum(r["n"] - 1 for r in rows if r["n"] > 1)
    return FailureFamilyStats(total_failed=total, distinct_signatures=len(rows), repeated=repeated)


# -- M5: the ablation ladder ------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class TopCandidateRow:
    candidate_id: uuid.UUID
    norm_hash: str
    score: float


async def top_candidates_by_score(
    cx: psycopg.AsyncConnection[DictRow],
    run_id: uuid.UUID,
    *,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection,
    limit: int,
) -> list[TopCandidateRow]:
    """This run's best `limit` candidates by their *scoring*-stage score.

    The entry point for equal-N post-hoc verification. A run under
    `--scheduler static` verifies every candidate it evaluates, while one
    under the M3 bandit verifies only those its `VerifyPolicy` admits -- so
    comparing their `best_verified_score` compares a max over ~50 samples
    against a max over ~5, which extreme-value statistics alone will
    separate even for identical underlying quality. Selecting a fixed N per
    run by scoring rank, then verifying exactly those, removes that.

    `DISTINCT ON` collapses a candidate's several evaluations at the stage
    (a memo re-serve writes another `evaluated_by` edge) to its best one,
    so a candidate cannot occupy two of the N slots.
    """
    order = "DESC" if direction is MetricDirection.MAXIMIZE else "ASC"
    rows = await (
        await cx.execute(
            f"""
            SELECT id, norm_hash, score FROM (
                SELECT DISTINCT ON (c.id) c.id AS id, c.norm_hash AS norm_hash,
                       (e.metrics -> %(metric)s ->> 'mean')::float8 AS score
                  FROM candidate c
                  JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
                  JOIN evaluation e ON e.id = ev.dst_id
                 WHERE c.run_id = %(run_id)s AND e.task_name = %(task_name)s AND e.stage = %(stage)s
                   AND e.status = 'ok' AND e.metrics ? %(metric)s
                 ORDER BY c.id, score {order}
            ) best_per_candidate
             ORDER BY score {order}
             LIMIT %(limit)s
            """,
            {"run_id": run_id, "task_name": task_name, "stage": stage, "metric": metric, "limit": limit},
        )
    ).fetchall()
    return [TopCandidateRow(candidate_id=r["id"], norm_hash=r["norm_hash"], score=r["score"]) for r in rows]


@dataclasses.dataclass(frozen=True, slots=True)
class AblationCellRow:
    """One finished (config, seed) cell of `frontier ablate`'s matrix."""

    run_id: uuid.UUID
    ablation_label: str
    seed: int
    spent_usd: decimal.Decimal
    stop_reason: str | None


async def ablation_cells(
    cx: psycopg.AsyncConnection[DictRow], *, task_name: str, machine_class: str
) -> list[AblationCellRow]:
    """Every finished run of `task_name` tagged with an ablation label,
    identified via `config ->> 'ablation_label'` rather than a dedicated
    column -- the tag is a `frontier ablate` convention, not a property the
    schema needs to know about, the same reasoning as `recipe`/`scheduler`
    already living in `config` JSONB.

    Scoped by `machine_class` for the same reason `find_finished_ablation_run`
    is: a fake-adapter validation matrix and a live one share every other
    identifier on purpose, and averaging them together would silently blend
    free harness-validation data into the real cross-seed comparison.
    """
    rows = await (
        await cx.execute(
            """
            SELECT id, config ->> 'ablation_label' AS ablation_label, seed, spent_usd, stop_reason
              FROM run
             WHERE task_name = %(task_name)s AND machine_class = %(machine_class)s
               AND status = 'finished' AND config ->> 'ablation_label' IS NOT NULL
             ORDER BY (config ->> 'ablation_label'), seed
            """,
            {"task_name": task_name, "machine_class": machine_class},
        )
    ).fetchall()
    return [
        AblationCellRow(
            run_id=r["id"],
            ablation_label=r["ablation_label"],
            seed=r["seed"],
            spent_usd=r["spent_usd"],
            stop_reason=r["stop_reason"],
        )
        for r in rows
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class TimelineRow:
    """One scored candidate of a run, in the order it was produced."""

    candidate_id: uuid.UUID
    ordinal: int
    score: float
    is_new_best: bool
    mode: str | None
    cost_usd: decimal.Decimal | None


async def run_timeline(
    cx: psycopg.AsyncConnection[DictRow],
    run_id: uuid.UUID,
    *,
    task_name: str,
    metric: str,
    stage: str,
    direction: MetricDirection,
) -> list[TimelineRow]:
    """Every scored candidate of a run in creation order, flagged where it
    advanced the best score.

    The retrieval half of keeping a lineage graph at all: the run reports a
    single best number, and reconstructing *when* the search moved -- and
    which program did it -- otherwise meant writing ad-hoc SQL every time.
    """
    running = "MAX" if direction is MetricDirection.MAXIMIZE else "MIN"
    better = ">" if direction is MetricDirection.MAXIMIZE else "<"
    rows = await (
        await cx.execute(
            f"""
            WITH scored AS (
                SELECT DISTINCT ON (c.id) c.id, c.created_at,
                       (e.metrics -> %(metric)s ->> 'mean')::float8 AS score
                  FROM candidate c
                  JOIN edge ev ON ev.src_id = c.id AND ev.kind = 'evaluated_by'
                  JOIN evaluation e ON e.id = ev.dst_id
                 WHERE c.run_id = %(run_id)s AND e.task_name = %(task_name)s AND e.stage = %(stage)s
                   AND e.status = 'ok' AND e.metrics ? %(metric)s
                 ORDER BY c.id, score {"DESC" if direction is MetricDirection.MAXIMIZE else "ASC"}
            ), ranked AS (
                SELECT id, created_at, score,
                       row_number() OVER (ORDER BY created_at) AS ordinal,
                       {running}(score) OVER (ORDER BY created_at
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_best
                  FROM scored
            )
            SELECT r.id, r.ordinal, r.score,
                   (r.prior_best IS NULL OR r.score {better} r.prior_best) AS is_new_best,
                   a.mode, a.cost_usd
              FROM ranked r
              LEFT JOIN action a ON a.candidate_id = r.id AND a.kind = 'generate'
             ORDER BY r.ordinal
            """,
            {"run_id": run_id, "task_name": task_name, "stage": stage, "metric": metric},
        )
    ).fetchall()
    return [
        TimelineRow(
            candidate_id=r["id"],
            ordinal=r["ordinal"],
            score=r["score"],
            is_new_best=bool(r["is_new_best"]),
            mode=r["mode"],
            cost_usd=r["cost_usd"],
        )
        for r in rows
    ]
