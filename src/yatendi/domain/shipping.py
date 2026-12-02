"""Shipping cost, computed from how a case is packed.

Carriers bill the larger of what a box weighs and the space it takes
(dimensional weight). A case of paper cups is light and bulky, so the second
number is usually the one that matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, ROUND_UP, Decimal

from yatendi.domain.catalog import CasePack

#: Cubic inches per billable pound. 139 is the usual domestic divisor.
DIMENSIONAL_DIVISOR = Decimal(139)

_CENT = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class ZoneRate:
    """What it costs to ship to one zone. Read from the business's rate card."""

    zone: int
    rate_per_lb: Decimal
    minimum_charge: Decimal
    handling_per_case: Decimal
    transit_days: int


@dataclass(frozen=True, slots=True)
class ShippingQuote:
    cases: int
    billable_weight_lb: Decimal
    cost: Decimal
    zone: int
    transit_days: int


def billable_weight_per_case(pack: CasePack) -> Decimal:
    """The heavier of actual and dimensional weight, rounded up to a whole pound."""
    dimensional = pack.length_in * pack.width_in * pack.height_in / DIMENSIONAL_DIVISOR
    return max(pack.weight_lb, dimensional).quantize(Decimal(1), rounding=ROUND_UP)


def quote(pack: CasePack, cases: int, rate: ZoneRate) -> ShippingQuote:
    if cases <= 0:
        raise ValueError("cases must be positive")
    weight = billable_weight_per_case(pack) * cases
    freight = max(rate.minimum_charge, weight * rate.rate_per_lb)
    cost = (freight + rate.handling_per_case * cases).quantize(_CENT, rounding=ROUND_HALF_UP)
    return ShippingQuote(
        cases=cases,
        billable_weight_lb=weight,
        cost=cost,
        zone=rate.zone,
        transit_days=rate.transit_days,
    )
