"""The suite must not be able to destroy real run data.

The `graph` fixture truncates every table between tests. It once pointed at
the same database real runs write to, and a routine `pytest` run wiped a
completed live ablation matrix. These pin the isolation that prevents a
repeat -- both the derivation and the guard, so removing either one fails
here rather than silently the next time someone runs the suite.
"""

from tests.conftest import _derive_test_dsn, _is_test_database


def test_the_test_dsn_is_never_the_working_database():
    base = "postgresql://frontier:frontier@localhost:5433/frontier"
    derived = _derive_test_dsn(base)
    assert derived != base
    assert "frontier_test" in derived


def test_the_derived_dsn_keeps_host_port_and_credentials():
    """Only the database name may change -- a derivation that also moved the
    host would skip silently on every machine instead of running."""
    from psycopg.conninfo import conninfo_to_dict

    base = "postgresql://someuser:somepass@db.example:6000/mydb"
    params = conninfo_to_dict(_derive_test_dsn(base))
    assert params["host"] == "db.example"
    assert params["port"] == "6000"
    assert params["user"] == "someuser"
    assert params["dbname"] == "mydb_test"


def test_derivation_is_idempotent_in_effect():
    """Deriving twice must still be a test database, never something that
    escapes the guard."""
    assert _is_test_database(_derive_test_dsn(_derive_test_dsn("postgresql://h/frontier")))


def test_the_guard_rejects_the_working_database():
    assert not _is_test_database("postgresql://frontier:frontier@localhost:5433/frontier")
    assert not _is_test_database("postgresql://h/production")
    # A database merely *containing* the word is still not a test database.
    assert not _is_test_database("postgresql://h/test_frontier")


def test_the_guard_accepts_a_test_database():
    assert _is_test_database("postgresql://frontier:frontier@localhost:5433/frontier_test")


def test_the_live_fixture_actually_hands_out_a_test_database(dsn):
    """Marked `db`-free on purpose: if Postgres is reachable the `dsn`
    fixture runs, and this asserts what it produced."""
    assert _is_test_database(dsn)
