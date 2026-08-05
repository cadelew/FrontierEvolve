"""Command line entry point.

Grows with the milestone: `db` lands with the graph, `run` and `report` with
the controller.
"""

from __future__ import annotations

import argparse
import sys


def _cmd_db(args: argparse.Namespace) -> int:
    from frontier.graph.store import apply_migrations, default_dsn, pending_migrations

    dsn = args.dsn or default_dsn()

    if args.db_action == "status":
        pending = pending_migrations(dsn)
        print(f"database: {dsn}")
        print("pending migrations:", ", ".join(pending) if pending else "none")
        return 0

    applied = apply_migrations(dsn)
    if applied:
        print(f"applied {len(applied)} migration(s): {', '.join(applied)}")
    else:
        print("schema already up to date")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="frontier", description="graph-directed evolutionary coding agent")
    parser.add_argument("--dsn", default=None, help="Postgres DSN (default: $FRONTIER_DSN)")
    sub = parser.add_subparsers(dest="command", required=True)

    db = sub.add_parser("db", help="schema management")
    db.add_argument("db_action", choices=["migrate", "status"], nargs="?", default="migrate")
    db.set_defaults(func=_cmd_db)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
