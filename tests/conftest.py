"""Shared fixtures.

The `db` fixtures skip rather than fail when no Postgres is reachable, so a
fresh clone's default `pytest` stays fast, offline, and daemon-free. Only
`-m db` needs `docker compose up -d db`.
"""

import pathlib

import pytest

from frontier.store import ContentStore


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.write_text(text)
    return path


@pytest.fixture
def write(tmp_path):
    """Write a source file under tmp_path and return its path."""

    def _inner(name: str, text: str) -> pathlib.Path:
        return _write(tmp_path / name, text)

    return _inner


@pytest.fixture
def content_store(tmp_path) -> ContentStore:
    return ContentStore(tmp_path / "cas")


_TEST_DB_SUFFIX = "_test"


def _derive_test_dsn(base: str) -> str:
    """The working DSN with `_test` appended to the database name.

    Tests truncate every table between cases, so they must never point at the
    database real runs write to. They previously shared it, and a full `pytest`
    run silently destroyed a completed live ablation matrix -- paid-for data
    that no amount of re-running the suite could bring back.
    """
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    params = conninfo_to_dict(base)
    params["dbname"] = f"{params.get('dbname') or 'frontier'}{_TEST_DB_SUFFIX}"
    return make_conninfo(**params)


def _is_test_database(dsn: str) -> bool:
    from psycopg.conninfo import conninfo_to_dict

    return str(conninfo_to_dict(dsn).get("dbname") or "").endswith(_TEST_DB_SUFFIX)


@pytest.fixture(scope="session")
def dsn() -> str:
    """A migrated *test* database, or a skip.

    Session-scoped: migrations run once, not per test. The database is
    created on demand next to the working one, so a fresh clone needs no
    setup beyond `docker compose up -d db`.
    """
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict

    from frontier.graph.store import apply_migrations, default_dsn

    base = default_dsn()
    try:
        with psycopg.connect(base, connect_timeout=2):
            pass
    except Exception as exc:
        pytest.skip(f"no Postgres at {base} ({type(exc).__name__}); run `docker compose up -d db`")

    target = _derive_test_dsn(base)
    name = str(conninfo_to_dict(target)["dbname"])
    # CREATE DATABASE cannot run inside a transaction and cannot be
    # parameterized, hence autocommit plus a quoted identifier.
    with psycopg.connect(base, connect_timeout=2, autocommit=True) as cx:
        if cx.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is None:
            cx.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))

    apply_migrations(target)
    return target


@pytest.fixture
async def graph(dsn):
    """A GraphStore against an empty database.

    Truncated before each test rather than after, so a failing test leaves its
    rows behind to inspect.
    """
    from frontier.graph.store import GraphStore

    # Belt and braces over `dsn` already being the test database: this is the
    # one statement in the suite that can destroy real data, so it refuses to
    # run anywhere but a database whose name says it is disposable.
    if not _is_test_database(dsn):
        pytest.fail(f"refusing to TRUNCATE {dsn!r}: not a *{_TEST_DB_SUFFIX} database")

    store = await GraphStore.connect(dsn)
    async with store.tx() as cx:
        await cx.execute("TRUNCATE run, candidate, action, evaluation, artifact, edge, event RESTART IDENTITY CASCADE")
    try:
        yield store
    finally:
        await store.close()
