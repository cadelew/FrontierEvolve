"""Connection pooling and migrations. No domain knowledge lives here.

psycopg 3 rather than asyncpg, for three reasons that all point the same way:
named parameters (the evaluation insert has twenty columns, and positional
$1..$20 is a bug factory), a native JSONB adapter, and the same driver
working synchronously -- which the migration runner, the report command, and
the pytest fixtures all want. asyncpg's edge is per-query latency, which at
~20 queries against a multi-hundred-millisecond evaluation is noise.

Migrations are raw .sql files plus the runner below. No Alembic: there are no
ORM models to autogenerate from, and the SQL is hand-written by design.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import time
from collections.abc import AsyncIterator

import psycopg
import psycopg_pool
from psycopg.rows import DictRow, dict_row

DEFAULT_DSN = "postgresql://frontier:frontier@localhost:5433/frontier"

_MIGRATIONS_DIR = pathlib.Path(__file__).parent / "migrations"

# Arbitrary but fixed: two processes migrating concurrently must serialize,
# and an advisory lock is the cheapest way to say so.
_MIGRATION_LOCK_ID = 0x4652_4F4E  # "FRON"


def default_dsn() -> str:
    return os.environ.get("FRONTIER_DSN", DEFAULT_DSN)


def _migration_files() -> list[pathlib.Path]:
    return sorted(_MIGRATIONS_DIR.glob("*.sql"))


def apply_migrations(dsn: str | None = None) -> list[str]:
    """Apply every unapplied migration in order. Returns the ones applied.

    Synchronous on purpose -- this runs from the CLI and from test fixtures,
    neither of which has an event loop to hand.
    """
    dsn = dsn or default_dsn()
    applied: list[str] = []

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version TEXT PRIMARY KEY,"
            " applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        # Serialize concurrent migrators; released when the session ends.
        conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK_ID,))
        try:
            done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
            for path in _migration_files():
                version = path.stem
                if version in done:
                    continue
                # Each migration is one transaction: a half-applied schema is
                # far worse than an unapplied one.
                with psycopg.connect(dsn) as mconn:
                    mconn.execute(path.read_text(encoding="utf-8"))
                    mconn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
                    mconn.commit()
                applied.append(version)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_LOCK_ID,))

    return applied


def pending_migrations(dsn: str | None = None) -> list[str]:
    dsn = dsn or default_dsn()
    with psycopg.connect(dsn) as conn:
        exists = conn.execute("SELECT to_regclass('schema_migrations')").fetchone()
        if exists is None or exists[0] is None:
            return [p.stem for p in _migration_files()]
        done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    return [p.stem for p in _migration_files() if p.stem not in done]


class GraphStore:
    """An async connection pool over the graph schema."""

    def __init__(self, pool: psycopg_pool.AsyncConnectionPool[psycopg.AsyncConnection[DictRow]]) -> None:
        self._pool = pool
        # M5's graph-overhead metric: accumulated wall-clock spent inside
        # tx(), for "graph overhead as % of wall-clock" (docs/plan.md:516).
        # A lower bound, not a precise figure -- it includes this counter's
        # own bookkeeping cost, and excludes any DB time that goes through
        # the pool via a path other than tx() (there is none today, but
        # nothing enforces that staying true). Meaningful per-run only when
        # a GraphStore is constructed fresh per run, which is the current
        # convention everywhere it's built (CLI, execute_run's callers,
        # tests) -- a GraphStore shared across multiple runs would mix
        # their overhead into one number.
        self.cumulative_tx_s = 0.0

    @classmethod
    async def connect(cls, dsn: str | None = None, *, min_size: int = 2, max_size: int = 8) -> GraphStore:
        pool: psycopg_pool.AsyncConnectionPool[psycopg.AsyncConnection[DictRow]] = psycopg_pool.AsyncConnectionPool(
            dsn or default_dsn(),
            connection_class=psycopg.AsyncConnection[DictRow],
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": dict_row},
            open=False,
        )
        await pool.open(wait=True, timeout=10.0)
        return cls(pool)

    @contextlib.asynccontextmanager
    async def tx(self) -> AsyncIterator[psycopg.AsyncConnection[DictRow]]:
        """One transaction. Commits on clean exit, rolls back on exception.

        The unit of work is deliberately a whole candidate -- insert, edges,
        action completion, evaluation upsert -- rather than a statement.
        Twenty round-trips per candidate would inflate the very graph-overhead
        number the milestone has to report honestly.
        """
        start = time.monotonic()
        try:
            async with self._pool.connection() as conn, conn.transaction():
                yield conn
        finally:
            self.cumulative_tx_s += time.monotonic() - start

    async def close(self) -> None:
        await self._pool.close()
