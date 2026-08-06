-- M2: the MAP-Elites archive and relational context assembly.
--
-- No new tables. The archive is derivable from candidate.features (already
-- present since 0001, unused until now) plus the metrics on a candidate's
-- evaluated_by evaluation -- a second source of truth for archive membership
-- would be a consistency bug waiting to happen, so this migration is indexes
-- and one column, not a new table.

-- Which context recipe produced a generate action. Lives on `action` rather
-- than only in the `inspired_by` edge payload because the plan's `strategy`
-- table (M3) is specified as (mode, model, context_recipe, feature_region) ->
-- outcome stats -- this is exactly the column that table groups by.
ALTER TABLE action ADD COLUMN context_recipe TEXT;

-- Outgoing edge traversal ("what was this candidate shown?") was unindexed:
-- 0001 only covers incoming (dst_id, kind) and per-run (run_id, kind). M2's
-- attribution query walks derived_from from child to parent, which is an
-- outgoing lookup from the child's perspective.
CREATE INDEX edge_outgoing_idx ON edge (src_id, kind);

-- Archive rebuild (on --resume) filters candidates by whether they have a
-- cell at all, within a run. features is `{}` for every M1-era candidate and
-- for any task that declares no descriptors, so the partial WHERE keeps this
-- index from indexing rows that will never match an archive query.
CREATE INDEX candidate_cell_idx ON candidate (run_id, (features ->> 'cell')) WHERE features ? 'cell';
