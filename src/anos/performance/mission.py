"""A Breguet-range mission model with real mass limits and reserves.

**The physics.** In cruise an aircraft burns fuel at a rate proportional to its own
weight, so weight decays exponentially with distance flown:

    W_start / W_end = exp(distance / K),        K = V x (L/D) / TSFC

`K`, the *range factor*, is the one number that summarises how efficient an
airframe-engine combination is. Because the burn is proportional to weight, carrying
fuel costs fuel -- which is exactly why a 14-hour sector burns far more per kilometre
than a 2-hour one, and why a flat "kg per hour" figure cannot be right at both ends.

**The mission.** Working backwards from the gate at destination:

    zero-fuel weight   Z = operating empty weight + payload            (<= MZFW)
    reserves on board    = final hold + diversion to alternate + contingency
    landing weight     L = Z + reserves
    take-off weight    T = L x exp(d / K) / (1 - climb penalty)        (<= MTOW)
    fuel loaded          = T - Z                                       (<= tanks)

Three limits, three regimes of the classic payload-range diagram: structural payload
(MZFW) on short sectors, take-off weight in the middle, tank capacity at the far end.
All of it is closed-form -- see `_growth` -- so the maximum payload for a sector needs
no iteration.

**Calibration.** `K` is solved per type so the model reproduces that type's published
design-range point exactly (`calibrate_range_factor`). That is the only per-type fit;
it is then validated against independent published fuel-burn figures
(`anos.performance.validation`).

**What this is not.** No climb/descent trajectory, no cost-index speed schedule, no
step-climb optimisation, no runway or obstacle-limited take-off weights (so hot-and-
high departures are not penalised). Those refine the answer by a few percent; getting
the mass limits and the fuel-to-carry-fuel effect right is what moves it by tens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

Limit = Literal["none", "mzfw", "mtow", "fuel_capacity"]


@dataclass(frozen=True)
class ReservePolicy:
    """Fuel that must still be on board at destination, and the climb allowance."""

    contingency_fraction: float = 0.05  # of trip fuel
    alternate_km: float = 370.0
    hold_hours: float = 0.5
    climb_penalty_fraction: float = 0.012  # of take-off weight


@dataclass(frozen=True)
class Airframe:
    """Mass limits and cruise efficiency of one aircraft type."""

    code: str
    mtow_kg: float
    mzfw_kg: float
    oew_kg: float
    fuel_capacity_kg: float
    cruise_kmh: float
    range_factor_km: float

    @property
    def max_structural_payload_kg(self) -> float:
        return self.mzfw_kg - self.oew_kg


@dataclass(frozen=True)
class MissionResult:
    """One flown sector: masses, fuel, and which limit (if any) was broken."""

    distance_km: float
    payload_kg: float
    takeoff_weight_kg: float
    landing_weight_kg: float
    trip_fuel_kg: float
    reserve_fuel_kg: float
    feasible: bool
    limit: Limit

    @property
    def fuel_loaded_kg(self) -> float:
        return self.trip_fuel_kg + self.reserve_fuel_kg


def _growth(
    distance_km: float, range_factor_km: float, cruise_kmh: float, policy: ReservePolicy
) -> tuple[float, float]:
    """Take-off and landing weight as multiples of zero-fuel weight.

    Returns `(g_takeoff, g_landing)` with `T = g_takeoff x Z` and `L = g_landing x Z`.

    Hold and diversion fuel are burned (in the planning case) after landing weight
    is reached, so they scale zero-fuel weight up by `rho`. Contingency is a share of
    trip fuel, which itself depends on landing weight -- a linear relation, solved
    directly rather than iterated:

        L = rho x Z + c x (T - L),   T = E x L   =>   L = rho x Z / (1 - c x (E - 1))
    """
    k = range_factor_km
    cruise = math.exp(distance_km / k) / (1.0 - policy.climb_penalty_fraction)
    # The diversion includes a go-around and a second, shorter climb.
    rho = (
        math.exp(policy.hold_hours * cruise_kmh / k)
        * math.exp(policy.alternate_km / k)
        / (1.0 - 0.5 * policy.climb_penalty_fraction)
    )
    denominator = 1.0 - policy.contingency_fraction * (cruise - 1.0)
    if denominator <= 0:
        # Contingency alone would exceed the aircraft: far beyond any real range.
        return math.inf, math.inf
    g_landing = rho / denominator
    return g_landing * cruise, g_landing


def fly_mission(
    airframe: Airframe,
    distance_km: float,
    payload_kg: float,
    policy: ReservePolicy | None = None,
) -> MissionResult:
    """Fuel and masses for flying `payload_kg` over `distance_km` of still air.

    `distance_km` is the *equivalent still-air distance*: wind is accounted for by
    the caller (`anos.performance.winds`), which is what lets this stay a pure
    function of airframe, distance and payload.
    """
    pol = policy or ReservePolicy()
    zfw = airframe.oew_kg + payload_kg
    g_takeoff, g_landing = _growth(distance_km, airframe.range_factor_km, airframe.cruise_kmh, pol)

    takeoff = zfw * g_takeoff
    landing = zfw * g_landing
    trip = takeoff - landing
    reserves = landing - zfw

    limit: Limit = "none"
    if zfw > airframe.mzfw_kg + 1e-6:
        limit = "mzfw"
    elif takeoff > airframe.mtow_kg + 1e-6:
        limit = "mtow"
    elif takeoff - zfw > airframe.fuel_capacity_kg + 1e-6:
        limit = "fuel_capacity"

    return MissionResult(
        distance_km=distance_km,
        payload_kg=payload_kg,
        takeoff_weight_kg=takeoff,
        landing_weight_kg=landing,
        trip_fuel_kg=trip,
        reserve_fuel_kg=reserves,
        feasible=limit == "none",
        limit=limit,
    )


def max_payload_kg(
    airframe: Airframe, distance_km: float, policy: ReservePolicy | None = None
) -> tuple[float, Limit]:
    """The most payload this airframe can lift over `distance_km`, and what caps it.

    Returns `(payload_kg, limit)`; payload is negative when the sector is beyond the
    aircraft's reach even empty, which callers treat as "cannot fly it".
    """
    pol = policy or ReservePolicy()
    g_takeoff, _ = _growth(distance_km, airframe.range_factor_km, airframe.cruise_kmh, pol)
    if not math.isfinite(g_takeoff):
        return -airframe.oew_kg, "fuel_capacity"

    candidates: list[tuple[float, Limit]] = [
        (airframe.mzfw_kg, "mzfw"),
        (airframe.mtow_kg / g_takeoff, "mtow"),
        (airframe.fuel_capacity_kg / (g_takeoff - 1.0), "fuel_capacity"),
    ]
    zfw, limit = min(candidates, key=lambda c: c[0])
    return zfw - airframe.oew_kg, limit


def max_range_km(
    airframe: Airframe, payload_kg: float, policy: ReservePolicy | None = None
) -> float:
    """Still-air range carrying `payload_kg`, with reserves intact on arrival."""
    pol = policy or ReservePolicy()
    zfw = airframe.oew_kg + payload_kg
    if zfw > airframe.mzfw_kg + 1e-6 or zfw >= airframe.mtow_kg:
        return 0.0

    # Take-off weight growth is strictly increasing in distance, so bisect on it.
    allowed = min(airframe.mtow_kg / zfw, 1.0 + airframe.fuel_capacity_kg / zfw)
    lo, hi = 0.0, 40000.0
    if _growth(lo, airframe.range_factor_km, airframe.cruise_kmh, pol)[0] > allowed:
        return 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _growth(mid, airframe.range_factor_km, airframe.cruise_kmh, pol)[0] <= allowed:
            lo = mid
        else:
            hi = mid
    return lo


def calibrate_range_factor(
    airframe: Airframe,
    *,
    design_range_km: float,
    design_payload_kg: float,
    policy: ReservePolicy | None = None,
) -> float:
    """The range factor `K` at which `airframe` reaches exactly its published range.

    `airframe.range_factor_km` is ignored on input. Range rises monotonically with
    `K`, so this is a one-dimensional bisection with a unique answer.
    """
    pol = policy or ReservePolicy()
    lo, hi = 5000.0, 80000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        trial = replace(airframe, range_factor_km=mid)
        if max_range_km(trial, design_payload_kg, pol) < design_range_km:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def payload_range_curve(
    airframe: Airframe,
    policy: ReservePolicy | None = None,
    *,
    step_km: float = 250.0,
) -> list[tuple[float, float, Limit]]:
    """The payload-range diagram as `(distance_km, max_payload_kg, limit)` points,
    from zero distance out to where the aircraft can no longer carry anything."""
    pol = policy or ReservePolicy()
    points: list[tuple[float, float, Limit]] = []
    distance = 0.0
    while distance <= 40000.0:
        payload, limit = max_payload_kg(airframe, distance, pol)
        if payload <= 0:
            break
        points.append((distance, payload, limit))
        distance += step_km
    return points
