"""Command line entry point: `python -m yatendi <command>`.

It lives in `bootstrap` because every command is wiring: it needs to know both
the ports and the adapters behind them, and the composition root is the one
place allowed to.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from yatendi.bootstrap.settings import Settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="yatendi", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="apply pending SQL migrations (owner connection)")
    commands.add_parser("serve", help="run the HTTP API: chat, MCP and A2A")

    args = parser.parse_args(argv)
    settings = Settings()  # values come from the environment
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s %(message)s")

    if args.command == "migrate":
        return _migrate(settings)
    if args.command == "serve":
        return _serve(settings)
    parser.error(f"unknown command {args.command!r}")


def _migrate(settings: Settings) -> int:
    from yatendi.adapters.outbound.postgres.migrations import migrate

    if settings.admin_database_url is None or settings.app_db_password is None:
        print("migrate needs ADMIN_DATABASE_URL and APP_DB_PASSWORD", file=sys.stderr)
        return 2
    applied = migrate(
        settings.admin_database_url,
        settings.migrations_dir,
        settings.app_db_password.get_secret_value(),
    )
    print(f"applied: {', '.join(applied)}" if applied else "nothing to apply")
    return 0


def _serve(settings: Settings) -> int:
    import uvicorn

    from yatendi.bootstrap.container import build_app

    uvicorn.run(build_app(settings), host=settings.host, port=settings.port, log_config=None)
    return 0
