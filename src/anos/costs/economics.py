"""Unit economics of one round trip, for every (market, aircraft type) pairing.

Everything expensive or non-linear is computed here, once, before the solve. The
optimiser then only has to pick integer frequencies against precomputed per-trip
costs -- which is what keeps the model a linear MIP rather than something that needs
a global solver.

Cost of a round trip = fuel + crew + allocated ownership + airport/nav charges.
Passenger-driven cost (catering, distribution, commissions) scales with passengers
carried rather than trips flown, so it is applied in the objective instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from anos.config import Params, load_params
from anos.costs.cargo import NO_CARGO, cargo_economics
from anos.data.loaders import load_aircraft_types, load_airports
from anos.models import (
    AircraftType,
    Airport,
    LegEconomics,
    Market,
    NetworkPlan,
    RotationCandidate,
    RotationEconomics,
    great_circle_km,
)

if TYPE_CHECKING:
    from anos.performance.sector import PerformanceModel


@dataclass(frozen=True)
class TripCost:
    """What one trip costs, by component, in USD."""

    fuel: float
    crew: float
    charges: float
    maintenance: float
    ownership: float
    carbon: float

    def in_objective(self, *, fixed_ownership: bool) -> float:
        """The cost the optimiser weighs: everything, less ownership when that is
        treated as a fixed cost of the fleet."""
        avoidable = self.fuel + self.crew + self.charges + self.maintenance + self.carbon
        return avoidable if fixed_ownership else avoidable + self.ownership


@lru_cache(maxsize=1)
def _mtow_by_type() -> dict[str, float]:
    from anos.data.loaders import load_aircraft_performance_config

    return {
        code: float(spec["mtow_kg"])
        for code, spec in load_aircraft_performance_config()["types"].items()
    }


def trip_cost(
    ac: AircraftType,
    sectors: list[tuple[Airport, Airport, float]],
    par: Params,
    *,
    block_hours: float,
    aircraft_hours: float,
    fuel_kg: float,
    carbon_priced: bool = False,
    calibrated_costs: bool = False,
    extra_charges_usd: float = 0.0,
) -> TripCost:
    """Cost of flying `sectors` -- each `(origin, destination, km flown)` -- once.

    One function for round trips and rotation loops, and for both physical models,
    so the two cost bases cannot drift apart. `calibrated_costs` switches every
    input to the benchmark-calibrated block in cost_params.yaml; without it this is
    the original flat build-up, line for line. `extra_charges_usd` carries costs that
    belong to the trip but to no one sector, such as a crew change at a technical
    stop.
    """
    all_domestic = all(a.is_domestic and b.is_domestic for a, b, _ in sectors)

    if calibrated_costs:
        fuel = fuel_kg * par.calibrated_fuel_price(domestic=all_domestic)
        crew = ac.crew_cost_per_block_hour_usd * par.calibrated_crew_cost_factor * block_hours
        mtow = _mtow_by_type()[ac.code]
        charges = sum(
            par.calibrated_charges_per_departure(
                domestic=a.is_domestic and b.is_domestic,
                widebody=ac.is_widebody,
                mtow_kg=mtow,
                sector_km=km,
            )
            for a, b, km in sectors
        )
        maintenance = par.maintenance_cost(
            ac.generation, block_hours=block_hours, cycles=len(sectors)
        )
    else:
        fuel = fuel_kg * par.fuel_price_usd_per_kg
        crew = ac.crew_cost_per_block_hour_usd * block_hours
        charges = sum(
            par.charges_per_departure(
                domestic=a.is_domestic and b.is_domestic, widebody=ac.is_widebody
            )
            + (par.slot_surcharge_usd if a.slot_constrained else 0.0)
            for a, b, _ in sectors
        )
        maintenance = 0.0

    # Ownership is a daily cost; a trip carries the share of the aircraft's planned
    # day it occupies.
    ownership = (
        ac.ownership_cost_per_day_usd / ac.operating_day_h(par.turn_buffer_factor)
    ) * aircraft_hours

    carbon = 0.0
    countries = {port.country for a, b, _ in sectors for port in (a, b)}
    if carbon_priced and countries & par.carbon_priced_countries:
        carbon = (fuel_kg * par.co2_per_kg_fuel) / 1000.0 * par.carbon_price_usd_per_tonne

    return TripCost(
        fuel=fuel, crew=crew, charges=charges + extra_charges_usd, maintenance=maintenance,
        ownership=ownership, carbon=carbon,
    )


def _eligibility(
    market: Market, ac: AircraftType, origin: Airport, dest: Airport, distance_km: float, par: Params
) -> tuple[bool, str]:
    """Whether this type may fly this sector at all.

    Range is checked against a safety factor rather than the published figure: a
    published maximum range assumes a payload and winds you do not get on a revenue
    sector.
    """
    usable_range = ac.range_km * par.range_safety_factor
    if distance_km > usable_range:
        return False, f"sector {distance_km:,.0f} km exceeds usable range {usable_range:,.0f} km"

    if ac.is_widebody and not (origin.widebody_capable and dest.widebody_capable):
        limiting = origin.iata if not origin.widebody_capable else dest.iata
        return False, f"{limiting} cannot handle widebody aircraft"

    return True, ""


def leg_economics(
    market: Market,
    ac: AircraftType,
    *,
    airports: dict[str, Airport] | None = None,
    params: Params | None = None,
    fast_turn: bool = False,
    carbon_priced: bool = False,
    degraded_fuel_burn: dict[str, float] | None = None,
    performance: PerformanceModel | None = None,
    month: int | None = None,
    fixed_ownership: bool = False,
    calibrated_costs: bool = False,
    belly_cargo: bool = False,
) -> LegEconomics:
    """Cost, capacity and time consumed by one daily round trip.

    `fast_turn` swaps in `params.fast_turn_buffer_factor` for `turn_buffer_factor` --
    a minimum-connect-time programme that tightens planned ground time without
    changing the aircraft's technical minimum turn (`ac.min_turn_min`), freeing
    aircraft-hours for more departures at the same service level.

    `carbon_priced` folds a blended EU/UK ETS-style carbon cost into the round trip
    when either endpoint sits in `params.carbon_priced_countries`.

    `degraded_fuel_burn` (opt-in, from `anos.costs.engine_degradation`) overrides
    `ac.fuel_burn_kgh` for this type with an age-adjusted figure when present;
    omitted or missing a key reproduces today's fresh-engine numbers exactly.

    `performance` (opt-in, with `month`) replaces the three flat physical shortcuts
    -- brochure range, cruise-speed block time, hourly burn -- with
    `anos.performance`: eligibility and sellable seats from the payload the type can
    actually lift in each direction that month, block time from the routed track
    through seasonal winds, and fuel from the mission model. Age-related burn is
    then carried inside the `PerformanceModel` (its `fuel_burn_factor`), so
    `degraded_fuel_burn` is not applied a second time here.

    `fixed_ownership` leaves the aircraft's ownership out of the round-trip cost.
    For a fleet that is already on the books the lease is paid whether the aircraft
    flies or not, so charging it per hour flown makes the optimiser park aircraft
    whose flying would cover its real, avoidable cost -- and the fleet-hours
    constraint already rations aircraft time where it is scarce. The share is still
    reported (`LegEconomics.ownership_cost_usd`) for fully-allocated route results.

    `calibrated_costs` builds the trip cost from the benchmark-calibrated inputs in
    cost_params.yaml's `calibrated` block instead of the flat placeholders -- see
    `trip_cost`.

    `belly_cargo` adds what the hold earns (`anos.costs.cargo`). It needs
    `performance`: how much freight a flight can lift is whatever payload the
    mission model says is left once the cabin is full.
    """
    par = params or load_params()
    ports = airports or load_airports()
    origin, dest = ports[market.origin], ports[market.destination]

    distance_km = great_circle_km(origin.lat, origin.lon, dest.lat, dest.lon)
    if belly_cargo and performance is None:
        raise ValueError(
            "belly_cargo needs the mission-performance model: cargo capacity is the "
            "payload left after the cabin, which the flat model does not know"
        )
    if performance is not None:
        if month is None:
            raise ValueError("leg_economics(performance=...) needs the month to fly it in")
        return _leg_economics_from_performance(
            market, ac, origin, dest, distance_km, par, performance, month,
            fast_turn=fast_turn, carbon_priced=carbon_priced, airports=ports,
            fixed_ownership=fixed_ownership, calibrated_costs=calibrated_costs,
            belly_cargo=belly_cargo,
        )

    eligible, reason = _eligibility(market, ac, origin, dest, distance_km, par)

    block_h_one_way = ac.block_hours(distance_km)
    block_h_round_trip = 2 * block_h_one_way

    # An aircraft is unavailable for other work while it sits on the ground, so
    # planned turn time is part of what a round trip costs in fleet capacity.
    buffer_factor = par.fast_turn_buffer_factor if fast_turn else par.turn_buffer_factor
    planned_turn_h = (ac.min_turn_min * buffer_factor) / 60.0
    aircraft_hours = block_h_round_trip + 2 * planned_turn_h

    # Fuel: cruise burn over block time, uplifted for reserves, plus ground burn
    # for each of the two cycles.
    fuel_burn_kgh = (degraded_fuel_burn or {}).get(ac.code, ac.fuel_burn_kgh)
    fuel_kg = (
        fuel_burn_kgh * block_h_round_trip * par.fuel_contingency_factor
        + 2 * par.taxi_burn_kg_per_cycle
    )
    cost = trip_cost(
        ac,
        [(origin, dest, distance_km), (dest, origin, distance_km)],
        par,
        block_hours=block_h_round_trip,
        aircraft_hours=aircraft_hours,
        fuel_kg=fuel_kg,
        carbon_priced=carbon_priced,
        calibrated_costs=calibrated_costs,
    )

    return LegEconomics(
        market_id=market.market_id,
        type_code=ac.code,
        distance_km=distance_km,
        block_hours_round_trip=block_h_round_trip,
        aircraft_hours_consumed=aircraft_hours,
        seats_round_trip=ac.seats,
        cost_per_round_trip_usd=cost.in_objective(fixed_ownership=fixed_ownership),
        eligible=eligible,
        ineligible_reason=reason,
        fuel_kg_round_trip=fuel_kg,
        cost=cost,
    )


def _leg_economics_from_performance(
    market: Market,
    ac: AircraftType,
    origin: Airport,
    dest: Airport,
    distance_km: float,
    par: Params,
    performance: PerformanceModel,
    month: int,
    *,
    fast_turn: bool,
    carbon_priced: bool,
    airports: dict[str, Airport],
    fixed_ownership: bool = False,
    calibrated_costs: bool = False,
    belly_cargo: bool = False,
) -> LegEconomics:
    """`leg_economics` on the mission-performance model.

    The cost build-up is the same as the flat model's, line for line -- only the
    physical inputs change. Reserve fuel is carried, not burned, and its weight is
    already inside the mission's trip fuel, so `fuel_contingency_factor` (the flat
    model's stand-in for exactly that) is not applied on top.
    """
    sector = performance.sector(
        market, ac, month, airports=airports, planned_load_factor=par.target_load_factor
    )

    eligible, reason = sector.eligible, sector.ineligible_reason
    if eligible and ac.is_widebody and not (origin.widebody_capable and dest.widebody_capable):
        limiting = origin.iata if not origin.widebody_capable else dest.iata
        eligible, reason = False, f"{limiting} cannot handle widebody aircraft"

    block_h_round_trip = sector.block_hours_round_trip
    buffer_factor = par.fast_turn_buffer_factor if fast_turn else par.turn_buffer_factor
    planned_turn_h = (ac.min_turn_min * buffer_factor) / 60.0
    aircraft_hours = block_h_round_trip + 2 * planned_turn_h

    fuel_kg = sector.fuel_kg_round_trip
    # Every sector actually flown is a landing, a handling and a maintenance cycle --
    # a direction through a technical stop is two of each.
    flown = [
        (airports[a], airports[b], km)
        for direction in (sector.outbound, sector.inbound)
        for a, b, km in direction.legs
    ]
    cost = trip_cost(
        ac,
        flown,
        par,
        block_hours=block_h_round_trip,
        aircraft_hours=aircraft_hours,
        fuel_kg=fuel_kg,
        carbon_priced=carbon_priced,
        calibrated_costs=calibrated_costs,
        extra_charges_usd=len(sector.technical_stops) * performance.tech_stop_crew_cost_usd,
    )

    cargo = NO_CARGO
    cargo_contribution = 0.0
    if belly_cargo and eligible:
        cargo = cargo_economics(
            type_code=ac.code,
            region=market.region,
            seats=sector.sellable_seats,
            passenger_load_factor=par.target_load_factor,
            weight_capacity_kg=(
                sector.outbound.cargo_weight_capacity_kg,
                sector.inbound.cargo_weight_capacity_kg,
            ),
            marginal_fuel_kg_per_kg=(
                sector.outbound.marginal_fuel_kg_per_kg,
                sector.inbound.marginal_fuel_kg_per_kg,
            ),
        )
        # Priced at whatever this trip pays for fuel.
        fuel_price = cost.fuel / fuel_kg if fuel_kg > 0 else par.fuel_price_usd_per_kg
        cargo_contribution = cargo.contribution_usd(fuel_price)

    return LegEconomics(
        market_id=market.market_id,
        type_code=ac.code,
        distance_km=distance_km,
        block_hours_round_trip=block_h_round_trip,
        aircraft_hours_consumed=aircraft_hours,
        seats_round_trip=sector.sellable_seats,
        cost_per_round_trip_usd=cost.in_objective(fixed_ownership=fixed_ownership),
        eligible=eligible,
        ineligible_reason=reason,
        fuel_kg_round_trip=fuel_kg,
        cost=cost,
        cargo=cargo,
        cargo_contribution_usd=cargo_contribution,
        technical_stops=sector.technical_stops,
        seats_blocked=sector.seats_blocked,
        cargo_capacity_kg=sector.cargo_capacity_kg,
    )


def build_economics(
    markets: list[Market] | None = None,
    *,
    params: Params | None = None,
    fast_turn: bool = False,
    carbon_priced: bool = False,
    degraded_fuel_burn: dict[str, float] | None = None,
    performance: PerformanceModel | None = None,
    month: int | None = None,
    fixed_ownership: bool = False,
    calibrated_costs: bool = False,
    belly_cargo: bool = False,
) -> dict[tuple[str, str], LegEconomics]:
    """Precompute economics for every (market, type) pairing.

    Returns a lookup keyed by (market_id, type_code) covering eligible pairings only;
    ineligible combinations are dropped so the optimiser never has to reason about
    them. `performance` and `month` switch every pairing onto the mission-performance
    model -- see `leg_economics`.
    """
    from anos.data.loaders import load_markets

    par = params or load_params()
    mkts = markets if markets is not None else load_markets()
    types = load_aircraft_types()
    ports = load_airports()

    out: dict[tuple[str, str], LegEconomics] = {}
    for market in mkts:
        for ac in types.values():
            econ = leg_economics(
                market, ac, airports=ports, params=par, fast_turn=fast_turn,
                carbon_priced=carbon_priced, degraded_fuel_burn=degraded_fuel_burn,
                performance=performance, month=month,
                fixed_ownership=fixed_ownership, calibrated_costs=calibrated_costs,
                belly_cargo=belly_cargo,
            )
            if econ.eligible:
                out[(market.market_id, ac.code)] = econ
    return out


def build_performance_model(
    airspace_closures: list[str] | tuple[str, ...] | None = None,
    *,
    degraded_fuel_burn: dict[str, float] | None = None,
) -> PerformanceModel:
    """A `PerformanceModel` for a solve.

    `airspace_closures=None` takes the defaults in data/airspace.yaml. An age-adjusted
    `degraded_fuel_burn` (kg/h by type, from `anos.costs.engine_degradation`) is
    converted to the per-type burn multiplier the mission model understands.
    """
    from anos.performance import airspace
    from anos.performance.sector import PerformanceModel

    factors: dict[str, float] = {}
    if degraded_fuel_burn:
        types = load_aircraft_types()
        factors = {
            code: burn / types[code].fuel_burn_kgh
            for code, burn in degraded_fuel_burn.items()
            if code in types and types[code].fuel_burn_kgh > 0
        }

    # One instance per distinct physical setup, shared across solves: a scenario
    # suite or a multi-year ladder re-solves the same sectors dozens of times, and
    # the model memoises each one.
    closures = (
        airspace.default_closures() if airspace_closures is None else frozenset(airspace_closures)
    )
    key = (closures, tuple(sorted(factors.items())))
    if key not in _PERFORMANCE_MODELS:
        _PERFORMANCE_MODELS[key] = PerformanceModel(closures, fuel_burn_factor=factors or None)
    return _PERFORMANCE_MODELS[key]


_PERFORMANCE_MODELS: dict[tuple[frozenset[str], tuple[tuple[str, float], ...]], PerformanceModel] = {}


def economics_for_plan(
    plan: NetworkPlan, params: Params | None = None, markets: list[Market] | None = None
) -> dict[tuple[str, str], LegEconomics]:
    """Economics on the same physical and cost model a plan was solved with.

    Anything that inspects a solved plan -- the feasibility check, the report --
    has to see the block hours, seats and costs the optimiser saw. `markets` is for
    a plan solved on something other than the reference set.
    """
    performance = (
        build_performance_model(list(plan.airspace_closures)) if plan.mission_performance else None
    )
    return build_economics(
        markets,
        params=params,
        performance=performance,
        month=plan.month,
        fixed_ownership=plan.fixed_ownership,
        calibrated_costs=plan.calibrated_costs,
        belly_cargo=plan.belly_cargo,
    )


def market_distance_km(market: Market) -> float:
    """Great-circle sector length for a market."""
    ports = load_airports()
    o, d = ports[market.origin], ports[market.destination]
    return great_circle_km(o.lat, o.lon, d.lat, d.lon)


def rotation_economics(
    candidate: RotationCandidate,
    ac: AircraftType,
    *,
    airports: dict[str, Airport] | None = None,
    params: Params | None = None,
    degraded_fuel_burn: dict[str, float] | None = None,
    fixed_ownership: bool = False,
    calibrated_costs: bool = False,
) -> RotationEconomics:
    """Cost and aircraft-hours for flying one hub -> stop1 -> stop2 -> hub loop once.

    A loop shares one hub departure and three turns across both leg markets, instead
    of two separate round trips' four sectors and four turns -- it is a cheaper way
    to source the same two markets' frequency, not a new market of its own.

    `degraded_fuel_burn` is the same opt-in age-adjusted fuel-burn override as
    `leg_economics`.
    """
    par = params or load_params()
    ports = airports or load_airports()
    hub = ports[candidate.hub]
    stop1 = ports[candidate.stops[0]]
    stop2 = ports[candidate.stops[1]]

    legs = [(hub, stop1), (stop1, stop2), (stop2, hub)]
    sector_km = [great_circle_km(a.lat, a.lon, b.lat, b.lon) for a, b in legs]

    eligible, reason = True, ""
    usable_range = ac.range_km * par.range_safety_factor
    longest = max(sector_km)
    if longest > usable_range:
        eligible = False
        reason = f"sector {longest:,.0f} km exceeds usable range {usable_range:,.0f} km"
    elif ac.is_widebody and not all(p.widebody_capable for p in (hub, stop1, stop2)):
        incapable = next(p.iata for p in (hub, stop1, stop2) if not p.widebody_capable)
        eligible = False
        reason = f"{incapable} cannot handle widebody aircraft"

    block_h = sum(ac.block_hours(d) for d in sector_km)
    planned_turn_h = (ac.min_turn_min * par.turn_buffer_factor) / 60.0
    aircraft_hours = block_h + 3 * planned_turn_h

    fuel_burn_kgh = (degraded_fuel_burn or {}).get(ac.code, ac.fuel_burn_kgh)
    fuel_kg = fuel_burn_kgh * block_h * par.fuel_contingency_factor + 3 * par.taxi_burn_kg_per_cycle
    cost = trip_cost(
        ac,
        [(a, b, km) for (a, b), km in zip(legs, sector_km, strict=True)],
        par,
        block_hours=block_h,
        aircraft_hours=aircraft_hours,
        fuel_kg=fuel_kg,
        calibrated_costs=calibrated_costs,
    )

    return RotationEconomics(
        rotation_id=candidate.rotation_id,
        type_code=ac.code,
        aircraft_hours_consumed=aircraft_hours,
        cost_usd=cost.in_objective(fixed_ownership=fixed_ownership),
        eligible=eligible,
        ineligible_reason=reason,
    )


def build_rotation_economics(
    candidates: list[RotationCandidate],
    *,
    params: Params | None = None,
    degraded_fuel_burn: dict[str, float] | None = None,
    fixed_ownership: bool = False,
    calibrated_costs: bool = False,
) -> dict[tuple[str, str], RotationEconomics]:
    """Precompute economics for every (rotation, type) pairing, eligible ones only."""
    par = params or load_params()
    types = load_aircraft_types()
    ports = load_airports()

    out: dict[tuple[str, str], RotationEconomics] = {}
    for candidate in candidates:
        for ac in types.values():
            econ = rotation_economics(
                candidate, ac, airports=ports, params=par, degraded_fuel_burn=degraded_fuel_burn,
                fixed_ownership=fixed_ownership, calibrated_costs=calibrated_costs,
            )
            if econ.eligible:
                out[(candidate.rotation_id, ac.code)] = econ
    return out
