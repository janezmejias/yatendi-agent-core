"""`python -m seed`: load the demo data. Safe to run on every start.

It does nothing when the data is already there, unless `--reset` is given.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date

import psycopg

from seed.load import load


def main() -> int:
    parser = argparse.ArgumentParser(prog="seed", description=__doc__)
    parser.add_argument("--reset", action="store_true", help="wipe and reload the demo data")
    args = parser.parse_args()

    admin_url = os.environ.get("ADMIN_DATABASE_URL")
    if not admin_url:
        print("seed needs ADMIN_DATABASE_URL", file=sys.stderr)
        return 2

    with psycopg.connect(admin_url) as conn:
        seeded = conn.execute("SELECT count(*) FROM tenants").fetchone()
        if seeded and seeded[0] and not args.reset:
            print("already seeded (use --reset to reload)")
            return 0
        tenants = load(conn, date.today())

    for tenant in tenants:
        orders = sum(len(a.orders) for a in tenant.accounts)
        print(
            f"{tenant.name}: {len(tenant.products)} products, "
            f"{sum(len(p.variants) for p in tenant.products)} SKUs, "
            f"{len(tenant.accounts)} accounts, {orders} orders"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
