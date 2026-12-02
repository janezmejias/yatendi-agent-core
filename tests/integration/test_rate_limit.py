"""The budget of tool calls per caller, against the real database."""

from __future__ import annotations

import asyncio

import psycopg

from tests.conftest import World
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.adapters.outbound.postgres.rate_limits import PostgresRateLimiter


async def test_a_caller_over_its_budget_is_refused_until_the_next_minute(
    db: Database, world: World, admin_url: str
) -> None:
    limiter = PostgresRateLimiter(db, calls_per_minute=3)
    alice, bob = world.customer(5), world.customer(6)

    assert [await limiter.allow(alice) for _ in range(5)] == [True, True, True, False, False]
    assert await limiter.allow(bob), "one caller's flood is not another caller's problem"

    with psycopg.connect(admin_url) as conn:  # a minute goes by
        conn.execute("UPDATE rate_limits SET window_start = window_start - interval '1 minute'")
    assert await limiter.allow(alice)


async def test_calls_that_arrive_together_are_each_counted(db: Database, world: World) -> None:
    limiter = PostgresRateLimiter(db, calls_per_minute=4)
    carol = world.customer(8)
    allowed = await asyncio.gather(*(limiter.allow(carol) for _ in range(10)))
    assert sorted(allowed) == [False] * 6 + [True] * 4


async def test_the_same_caller_name_in_two_businesses_is_two_callers(
    db: Database, world: World
) -> None:
    limiter = PostgresRateLimiter(db, calls_per_minute=1)
    here = world.customer(0, world.packaging)
    there = world.customer(0, world.janitorial)
    assert here.subject == there.subject
    assert await limiter.allow(here) and await limiter.allow(there)
    assert not await limiter.allow(here)
