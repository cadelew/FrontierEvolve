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


@pytest.fixture(scope="session")
def dsn() -> str:
    """A migrated database, or a skip.

    Session-scoped: migrations run once, not per test.
    """
    import psycopg

    from frontier.graph.store import apply_migrations, default_dsn

    target = default_dsn()
    try:
        with psycopg.connect(target, connect_timeout=2):
            pass
    except Exception as exc:  # noqa: BLE001 -- any connection failure is a skip
        pytest.skip(f"no Postgres at {target} ({type(exc).__name__}); run `docker compose up -d db`")
    apply_migrations(target)
    return target


@pytest.fixture
async def graph(dsn):
    """A GraphStore against an empty database.

    Truncated before each test rather than after, so a failing test leaves its
    rows behind to inspect.
    """
    from frontier.graph.store import GraphStore

    store = await GraphStore.connect(dsn)
    async with store.tx() as cx:
        await cx.execute(
            "TRUNCATE run, candidate, action, evaluation, artifact, edge, event RESTART IDENTITY CASCADE"
        )
    try:
        yield store
    finally:
        await store.close()
