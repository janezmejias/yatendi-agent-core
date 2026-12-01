"""Plain SQL migrations, applied in file-name order.

There is no ORM here, so there is no migration framework either: a migration is
a `.sql` file, and this module is the forty lines that remember which ones ran.

Migrations run as the database owner. The application never does: it connects
as `APP_ROLE`, which owns nothing and cannot bypass row-level security.
"""

from __future__ import annotations

from pathlib import Path

import psycopg
from psycopg import sql

APP_ROLE = "yatendi_app"

# Two instances starting at once must not apply the same file twice.
_ADVISORY_LOCK_KEY = 7_203_114_901


def migrate(admin_url: str, migrations_dir: Path, app_role_password: str) -> list[str]:
    """Apply every pending migration and return the versions that were applied."""
    applied_now: list[str] = []
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_ADVISORY_LOCK_KEY,))
        _ensure_app_role(conn, app_role_password)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version text PRIMARY KEY,"
            " applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
        for path in sorted(migrations_dir.glob("*.sql")):
            if path.stem in done:
                continue
            # One transaction per file: a migration applies whole or not at all.
            with conn.transaction():
                # No parameters, so psycopg sends the file as one multi-statement script.
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
            applied_now.append(path.stem)
    return applied_now


def _ensure_app_role(conn: psycopg.Connection[tuple[object, ...]], password: str) -> None:
    """Create the least-privileged role the application connects as.

    NOSUPERUSER and NOBYPASSRLS are the point: this role cannot opt out of the
    row-level security policies, whatever SQL the application sends.
    """
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,)).fetchone()
    if exists is None:
        conn.execute(
            sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE").format(
                sql.Identifier(APP_ROLE)
            )
        )
    conn.execute(
        sql.SQL("ALTER ROLE {} PASSWORD {}").format(sql.Identifier(APP_ROLE), sql.Literal(password))
    )
