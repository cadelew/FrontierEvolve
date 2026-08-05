-- Six node types, one edge table, one append-only event log.
--
-- Relational rather than a graph database on purpose: multi-hop queries here
-- are SQL, and Neo4j is only justified once a profiled query is the
-- bottleneck. The shapes M2 and M3 depend on -- JSONB, a partial index over
-- status, an expression index over a metric, SELECT ... FOR UPDATE SKIP
-- LOCKED -- are all Postgres features, which is why M1 does not start on
-- SQLite and migrate later.

CREATE TABLE run (
    id                  UUID PRIMARY KEY,
    task_name           TEXT NOT NULL,
    config              JSONB NOT NULL DEFAULT '{}',
    -- The cache-key components that are constant for a whole run. Stored so a
    -- run's memo behaviour is reconstructable after the fact.
    runtime_image       TEXT NOT NULL,
    machine_class       TEXT NOT NULL,
    harness_version     TEXT NOT NULL,
    normalizer_version  TEXT NOT NULL,
    cache_namespace     TEXT NOT NULL DEFAULT '',
    seed                BIGINT NOT NULL,
    budget_usd          NUMERIC(12, 6) NOT NULL,
    spent_usd           NUMERIC(12, 6) NOT NULL DEFAULT 0,
    status              TEXT NOT NULL,
    stop_reason         TEXT,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at            TIMESTAMPTZ
);

CREATE TABLE candidate (
    id            UUID PRIMARY KEY,
    run_id        UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,
    generation    INT NOT NULL,
    -- Programs are stored as base + patch chain, never a full copy per
    -- candidate. `source_hash` is non-NULL only on snapshots; everything else
    -- carries a base_ref and the patch that produced it.
    base_ref      UUID REFERENCES candidate (id),
    patch_depth   INT NOT NULL DEFAULT 0,
    source_hash   TEXT,
    patch_hash    TEXT,
    exact_hash    TEXT NOT NULL,
    norm_hash     TEXT NOT NULL,
    status        TEXT NOT NULL,
    features      JSONB NOT NULL DEFAULT '{}',  -- MAP-Elites coords, filled at M2
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT candidate_is_materializable
        CHECK (source_hash IS NOT NULL OR (base_ref IS NOT NULL AND patch_hash IS NOT NULL)),
    -- Re-snapshot every 20 patches so materialization stays O(1) amortized.
    CONSTRAINT candidate_patch_depth_bounded CHECK (patch_depth >= 0 AND patch_depth <= 20)
);

-- Backs gate-level dedup: the same normalized program is never admitted twice
-- within a run.
CREATE UNIQUE INDEX candidate_run_norm_uq ON candidate (run_id, norm_hash);
CREATE INDEX candidate_generation_idx ON candidate (run_id, generation);

CREATE TABLE action (
    id                   UUID PRIMARY KEY,
    run_id               UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,
    -- Monotonic per run, NOT wall-clock: clock skew makes timestamps useless
    -- for ordering, and replay needs a total order it can trust.
    seq                  BIGINT NOT NULL,
    kind                 TEXT NOT NULL,   -- generate | gate | evaluate
    mode                 TEXT,            -- explore | refine | recombine | debug
    tier                 TEXT,
    model                TEXT,
    status               TEXT NOT NULL,   -- ready | running | done | failed
    priority             DOUBLE PRECISION NOT NULL DEFAULT 0,
    lease_owner          TEXT,
    lease_expires_at     TIMESTAMPTZ,
    parent_candidate_id  UUID REFERENCES candidate (id),
    candidate_id         UUID REFERENCES candidate (id),
    -- Cost is recorded from the API's own usage fields, never estimated. The
    -- raw usage dict is kept alongside the price table version so a wrong
    -- price table can be corrected retroactively from durable data.
    usage                JSONB,
    cost_usd             NUMERIC(12, 6) NOT NULL DEFAULT 0,
    price_table_version  TEXT,
    propensity           DOUBLE PRECISION,  -- logged for off-policy evaluation later
    prompt_hash          TEXT,
    response_hash        TEXT,
    error                JSONB,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at           TIMESTAMPTZ,
    finished_at          TIMESTAMPTZ,

    CONSTRAINT action_seq_uq UNIQUE (run_id, seq)
);

-- The partial index SELECT ... FOR UPDATE SKIP LOCKED rides. M1 is
-- single-process and never contends, but this is the index M3's multi-worker
-- scheduler is designed around; exercising it now makes enabling workers a
-- config change rather than a rewrite.
CREATE INDEX action_ready_idx ON action (run_id, priority DESC, seq) WHERE status = 'ready';
CREATE INDEX action_lease_idx ON action (run_id, lease_expires_at) WHERE status = 'running';

-- THE MEMOIZED UNIT.
--
-- Deliberately has no candidate_id: one evaluation is shared by every
-- candidate whose program normalizes the same way, and that relationship
-- lives on the `evaluated_by` edge. This is the case the single edge table
-- exists for.
CREATE TABLE evaluation (
    id                  UUID PRIMARY KEY,
    cache_key           TEXT NOT NULL UNIQUE,
    first_run_id        UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,

    -- Every cache-key component, stored as a column so memo behaviour is
    -- queryable rather than only hashable.
    task_name           TEXT NOT NULL,
    stage               TEXT NOT NULL,
    shard_id            TEXT NOT NULL,
    seed                TEXT NOT NULL,          -- '*' when the stage is seed-independent
    norm_hash           TEXT NOT NULL,
    normalizer_version  TEXT NOT NULL,
    evaluator_version   TEXT NOT NULL,
    stage_spec_hash     TEXT NOT NULL,
    runtime_image       TEXT NOT NULL,
    machine_class       TEXT NOT NULL,
    harness_version     TEXT NOT NULL,

    status              TEXT NOT NULL,          -- ok | failed
    failure_kind        TEXT,
    failure_signature   TEXT,
    metrics             JSONB NOT NULL DEFAULT '{}',  -- {name: {mean, variance, n}}
    duration_s          DOUBLE PRECISION NOT NULL,
    exit_code           INT,
    timed_out           BOOLEAN NOT NULL DEFAULT FALSE,
    stdout_hash         TEXT,
    stderr_hash         TEXT,
    hit_count           INT NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT evaluation_failure_is_typed
        CHECK ((status = 'ok' AND failure_kind IS NULL) OR (status = 'failed' AND failure_kind IS NOT NULL))
);

CREATE INDEX evaluation_program_idx ON evaluation (task_name, norm_hash, stage);
CREATE INDEX evaluation_failure_idx ON evaluation (task_name, failure_kind) WHERE status = 'failed';

CREATE TABLE artifact (
    hash        TEXT PRIMARY KEY,       -- content address into the CAS
    kind        TEXT NOT NULL,          -- source | patch | stdout | stderr | prompt | response
    size_bytes  BIGINT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE edge (
    id          BIGSERIAL PRIMARY KEY,
    run_id      UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,
    src_type    TEXT NOT NULL,
    src_id      UUID NOT NULL,
    dst_type    TEXT NOT NULL,
    dst_id      UUID NOT NULL,
    payload     JSONB NOT NULL DEFAULT '{}',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT edge_kind_known CHECK (kind IN (
        'derived_from', 'inspired_by', 'produced_by', 'evaluated_by',
        'combines', 'near_duplicate_of', 'dominates', 'same_failure_as'
    ))
);

CREATE UNIQUE INDEX edge_uq ON edge (kind, src_id, dst_id);
CREATE INDEX edge_incoming_idx ON edge (dst_id, kind);
CREATE INDEX edge_run_kind_idx ON edge (run_id, kind);

-- Append-only. The audit and deterministic-replay surface for M5 ablations;
-- crash recovery in M1 is lease reconciliation, not replay.
CREATE TABLE event (
    seq      BIGSERIAL PRIMARY KEY,
    run_id   UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,
    kind     TEXT NOT NULL,
    payload  JSONB NOT NULL DEFAULT '{}',
    ts       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX event_run_idx ON event (run_id, seq);

-- DAG-ness by construction: a child's generation must exceed every parent's.
-- Enforced in the database rather than in Python because it is an invariant
-- of the data, and recombination is exactly where an accidental cycle would
-- otherwise be introduced.
CREATE FUNCTION assert_generation_increases() RETURNS trigger AS $$
DECLARE
    child_gen INT;
    parent_gen INT;
BEGIN
    IF NEW.kind NOT IN ('derived_from', 'combines') THEN
        RETURN NEW;
    END IF;
    SELECT generation INTO child_gen FROM candidate WHERE id = NEW.src_id;
    SELECT generation INTO parent_gen FROM candidate WHERE id = NEW.dst_id;
    IF child_gen IS NULL OR parent_gen IS NULL THEN
        RAISE EXCEPTION '% edge references a non-candidate node', NEW.kind;
    END IF;
    IF child_gen <= parent_gen THEN
        RAISE EXCEPTION
            'DAG violation: child generation % must exceed parent generation %', child_gen, parent_gen;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER edge_dag_check
    BEFORE INSERT ON edge
    FOR EACH ROW EXECUTE FUNCTION assert_generation_increases();
