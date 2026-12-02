"""Command line entry point: `python -m yatendi <command>`.

It lives in `bootstrap` because every command is wiring: it needs to know both
the ports and the adapters behind them, and the composition root is the one
place allowed to.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from yatendi.bootstrap.settings import Settings
from yatendi.domain.identity import CUSTOMER_SCOPES, READ_ONLY_SCOPES, ActorKind, Scope

_PRESETS = {"customer": CUSTOMER_SCOPES, "read-only": READ_ONLY_SCOPES}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="yatendi", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="apply pending SQL migrations (owner connection)")
    commands.add_parser("serve", help="run the HTTP API: chat, MCP and A2A")
    commands.add_parser("worker", help="run the ingestion worker")
    commands.add_parser("reindex", help="queue a rebuild of the search index (owner connection)")

    session = commands.add_parser("session", help="mint a chat session token for a customer")
    session.add_argument("--tenant", required=True, help="tenant slug")
    session.add_argument("--account", required=True, help="account number, e.g. AC-1001")
    session.add_argument("--ttl", type=int, help="seconds until it expires")

    keys = commands.add_parser("keys", help="manage API keys (owner connection)")
    actions = keys.add_subparsers(dest="action", required=True)
    create = actions.add_parser("create", help="create a key; the token is printed once")
    create.add_argument("--tenant", required=True, help="tenant slug")
    create.add_argument("--account", help="bind the key to one customer account")
    create.add_argument(
        "--scopes",
        required=True,
        type=_scopes,
        help=f"comma-separated scopes, or a preset: {', '.join(_PRESETS)}",
    )
    create.add_argument("--kind", choices=["api_key", "agent"], default="api_key")
    create.add_argument("--label", default="")
    actions.add_parser("list", help="list a tenant's keys").add_argument("--tenant", required=True)
    actions.add_parser("revoke", help="revoke a key").add_argument("key_id")

    args = parser.parse_args(argv)
    settings = Settings()  # values come from the environment

    from yatendi.adapters.outbound.telemetry.logs import configure_logging

    configure_logging(settings.log_level)

    if args.command == "migrate":
        return _migrate(settings)
    if args.command == "serve":
        return _serve(settings)
    if args.command == "worker":
        return asyncio.run(_worker(settings))
    if args.command == "reindex":
        return _reindex(settings)
    if args.command == "session":
        return _session(settings, args)
    if args.command == "keys":
        return _keys(settings, args)
    parser.error(f"unknown command {args.command!r}")


def _scopes(text: str) -> frozenset[Scope]:
    if text in _PRESETS:
        return _PRESETS[text]
    try:
        return frozenset(Scope(value.strip()) for value in text.split(","))
    except ValueError:
        known = ", ".join(scope.value for scope in Scope)
        raise argparse.ArgumentTypeError(f"unknown scope in {text!r}. Scopes: {known}") from None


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


async def _worker(settings: Settings) -> int:
    from yatendi.bootstrap.container import build_services

    services = build_services(settings)
    await services.db.open()
    try:
        await services.worker.run_forever()
    finally:
        await services.db.close()
    return 0


def _reindex(settings: Settings) -> int:
    """Queue every catalog and every source for indexing with the configured model.

    This is how an embedding model is changed without downtime: the new vectors
    are written next to the old ones, and queries move over when the setting does.
    """
    import psycopg

    if settings.admin_database_url is None:
        print("reindex needs ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    with psycopg.connect(settings.admin_database_url) as conn:
        conn.execute(
            "INSERT INTO jobs (tenant_id, agent_id, kind)"
            " SELECT tenant_id, id, 'index_catalog' FROM agents"
        )
        queued = conn.execute(
            "INSERT INTO jobs (tenant_id, agent_id, kind, source_id)"
            " SELECT tenant_id, agent_id, 'ingest_source', id FROM sources"
            " WHERE status = 'active' RETURNING id"
        ).rowcount
    print(f"queued: every catalog and {queued} sources")
    return 0


def _session(settings: Settings, args: argparse.Namespace) -> int:
    """Stand in for the business's own login: sign a token for one customer."""
    import psycopg

    from yatendi.adapters.inbound.http.sessions import SessionTokens
    from yatendi.adapters.outbound.postgres.api_keys import UnknownSubject, find_subject

    if settings.admin_database_url is None:
        print("session needs ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    try:
        with psycopg.connect(settings.admin_database_url) as conn:
            subject = find_subject(conn, args.tenant, args.account)
    except UnknownSubject as error:
        print(error, file=sys.stderr)
        return 1
    assert subject.account_id is not None  # noqa: S101 - --account is required
    tokens = SessionTokens(
        settings.session_signing_key.get_secret_value(), settings.session_ttl_seconds
    )
    print(
        tokens.mint(
            tenant_id=subject.tenant_id,
            agent_id=subject.agent_id,
            account_id=subject.account_id,
            ttl_seconds=args.ttl,
        )
    )
    return 0


def _keys(settings: Settings, args: argparse.Namespace) -> int:
    import psycopg

    from yatendi.adapters.outbound.postgres import api_keys

    if settings.admin_database_url is None:
        print("keys needs ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    with psycopg.connect(settings.admin_database_url) as conn:
        if args.action == "create":
            try:
                subject = api_keys.find_subject(conn, args.tenant, args.account)
            except api_keys.UnknownSubject as error:
                print(error, file=sys.stderr)
                return 1
            token = api_keys.create_key(
                conn, subject, scopes=args.scopes, kind=ActorKind(args.kind), label=args.label
            )
            print(token)  # shown once: only its hash is stored
        elif args.action == "list":
            for key in api_keys.list_keys(conn, args.tenant):
                state = "revoked" if key.revoked_at else "active"
                account = key.account_number or "-"
                print(f"{key.key_id}  {state:7}  {key.kind:7}  {account:8}  {','.join(key.scopes)}")
        elif not api_keys.revoke_key(conn, args.key_id):
            print(f"no active key {args.key_id}", file=sys.stderr)
            return 1
    return 0
