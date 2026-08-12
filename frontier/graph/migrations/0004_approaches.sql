-- Persistent campaigns and transformation-level credit.

CREATE TABLE campaign (
    id          UUID PRIMARY KEY,
    task_name   TEXT NOT NULL,
    name        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT campaign_task_name_uq UNIQUE (task_name, name)
);

ALTER TABLE run ADD COLUMN campaign_id UUID REFERENCES campaign (id);

CREATE TABLE approach (
    id                     UUID PRIMARY KEY,
    origin_run_id          UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,
    campaign_id            UUID REFERENCES campaign (id),
    task_name              TEXT NOT NULL,
    norm_hash              TEXT NOT NULL,
    title                  TEXT NOT NULL,
    hypothesis             TEXT NOT NULL,
    mechanism              TEXT NOT NULL,
    implementation_steps   JSONB NOT NULL,
    required_capabilities  JSONB NOT NULL,
    risks                  JSONB NOT NULL,
    inherited              BOOLEAN NOT NULL DEFAULT FALSE,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX approach_run_norm_uq ON approach (origin_run_id, norm_hash);
CREATE INDEX approach_campaign_idx ON approach (campaign_id, task_name) WHERE campaign_id IS NOT NULL;

CREATE TABLE approach_attempt (
    id                   UUID PRIMARY KEY,
    run_id               UUID NOT NULL REFERENCES run (id) ON DELETE CASCADE,
    approach_id          UUID NOT NULL REFERENCES approach (id) ON DELETE CASCADE,
    action_id            UUID REFERENCES action (id) ON DELETE SET NULL,
    candidate_id         UUID REFERENCES candidate (id) ON DELETE SET NULL,
    parent_candidate_id  UUID REFERENCES candidate (id) ON DELETE SET NULL,
    parent_score         DOUBLE PRECISION,
    child_score          DOUBLE PRECISION,
    effect               DOUBLE PRECISION,
    evaluated_ok         BOOLEAN,
    inherited            BOOLEAN NOT NULL DEFAULT FALSE,
    cost_usd             NUMERIC(12, 6) NOT NULL DEFAULT 0,
    failure_kind         TEXT,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at          TIMESTAMPTZ
);

CREATE INDEX approach_attempt_credit_idx ON approach_attempt (approach_id, finished_at)
    WHERE effect IS NOT NULL;
CREATE UNIQUE INDEX approach_attempt_candidate_uq ON approach_attempt (candidate_id)
    WHERE candidate_id IS NOT NULL;

ALTER TABLE edge DROP CONSTRAINT edge_kind_known;
ALTER TABLE edge ADD CONSTRAINT edge_kind_known CHECK (kind IN (
    'derived_from', 'inspired_by', 'produced_by', 'evaluated_by',
    'combines', 'near_duplicate_of', 'dominates', 'same_failure_as',
    'implements', 'approach_derived_from', 'inherited_from'
));
