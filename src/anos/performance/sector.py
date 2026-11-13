"""The facade the economics layer consumes: what one aircraft type does on one market.

`PerformanceModel.sector(market, aircraft, month)` joins the three physical models --
route (`airspace`), wind (`winds`) and mission (`mission`) -- into the handful of
numbers a network planner needs about a (market, type) pairing:

  * can it carry a commercially sensible load in **both** directions, on a
    bad-wind day, in this month -- and if not, how many seats must be blocked;
  * how long is the scheduled block each way;
  * how much fuel does the round trip burn at the planned load;
  * how much payload is left over for belly cargo.

Two different winds are used on purpose. *Capability* (seats, cargo, eligibility) is
judged against a reliability wind, because a route must be flyable on most days.
*Cost and time* (fuel, block hours) use the mean wind, because that is what the
airline pays for on average.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from anos.models import AircraftType, Airport, Market, great_circle_km
from anos.performance import airspace as airspace_mod
from anos.performance.geodesy import LatLon, route_length_km, sample_route
from anos.performance.mission import (
    Airframe,
    Limit,
    ReservePolicy,
    calibrate_range_factor,
    fly_mission,
    max_payload_kg,
)
from anos.performance.winds import TrackWind, WindField, fly_track, load_wind_field


@dataclass(frozen=True)
class DirectionPerformance:
    """One direction of a sector, flown by one type in one month."""

    origin: str
    destination: str
    track_km: float  # routed ground distance, including terminal-area extension
    esad_km: float  # equivalent still-air distance at the mean wind
    mean_tailwind_kmh: float
    block_hours: float
    max_payload_kg: float  # on a reliability-wind day
    payload_limit: Limit
    liftable_seats: int  # seats that payload allows, capped at the cabin
    trip_fuel_kg: float  # at the planned load and the mean wind
    taxi_fuel_kg: float  # taxi-out at origin plus taxi-in at destination
    cargo_weight_capacity_kg: float = 0.0  # payload left once the liftable cabin is full
    marginal_fuel_kg_per_kg: float = 0.0  # extra trip fuel per extra kg of payload
    technical_stop: str | None = None  # airport landed at to refuel, if any
    # The sectors actually flown, as (origin, destination, track km): one for a
    # nonstop, two through a technical stop.
    legs: tuple[tuple[str, str, float], ...] = ()


@dataclass(frozen=True)
class _Leg:
    """One nonstop sector for one type and month, before a payload is chosen."""

    origin: str
    destination: str
    track_km: float  # routed distance including the terminal-area extension
    esad_km: float  # at the mean wind
    tailwind_kmh: float
    block_hours: float
    taxi_fuel_kg: float
    payload_cap_kg: float  # on a reliability-wind day
    limit: Limit


@dataclass(frozen=True)
class SectorPerformance:
    """Both directions of a market for one type and month, plus what follows from it."""

    market_id: str
    type_code: str
    month: int
    great_circle_km: float
    outbound: DirectionPerformance
    inbound: DirectionPerformance
    sellable_seats: int  # mean of the two directions' liftable seats
    cargo_capacity_kg: float  # payload left after the liftable cabin, limiting direction
    eligible: bool
    ineligible_reason: str = ""
    route_extension_km: float = 0.0  # terminal-area/airway allowance included in track_km
    cabin_seats: int = 0  # the type's full cabin, for reference against sellable_seats

    @property
    def block_hours_round_trip(self) -> float:
        return self.outbound.block_hours + self.inbound.block_hours

    @property
    def trip_fuel_kg_round_trip(self) -> float:
        return self.outbound.trip_fuel_kg + self.inbound.trip_fuel_kg

    @property
    def fuel_kg_round_trip(self) -> float:
        """Everything burned on the round trip: both sectors plus all four taxis."""
        return self.trip_fuel_kg_round_trip + self.outbound.taxi_fuel_kg + self.inbound.taxi_fuel_kg

    @property
    def technical_stops(self) -> tuple[str, ...]:
        """Airports the round trip lands at to refuel, outbound first."""
        return tuple(
            d.technical_stop for d in (self.outbound, self.inbound) if d.technical_stop
        )

    @property
    def seats_blocked(self) -> int:
        """Seats that cannot be sold because of payload, in the worse direction."""
        worst = min(self.outbound.liftable_seats, self.inbound.liftable_seats)
        return max(0, self.cabin_seats - worst)

    @property
    def detour_km(self) -> float:
        """Routed distance beyond the great circle forced by closed airspace
        (terminal-area extension excluded), averaged over the two directions."""
        routed = 0.5 * (self.outbound.track_km + self.inbound.track_km)
        return max(0.0, routed - self.great_circle_km - self.route_extension_km)


def _design_airframe(code: str, spec: dict[str, Any], cruise_kmh: float, density: float) -> tuple[Airframe, float]:
    """The brochure aircraft a type's published range refers to, and its payload."""
    point = spec["design_point"]
    airframe = Airframe(
        code=code,
        mtow_kg=float(point.get("mtow_kg", spec["mtow_kg"])),
        mzfw_kg=math.inf,  # the published range point is never zero-fuel-weight limited
        oew_kg=float(point.get("oew_kg", spec["oew_kg"])),
        fuel_capacity_kg=float(point.get("fuel_capacity_l", spec["fuel_capacity_l"])) * density,
        cruise_kmh=cruise_kmh,
        range_factor_km=1.0,  # placeholder: this is what gets solved for
    )
    return airframe, float(point["pax"]) * float(point["pax_weight_kg"])


@lru_cache(maxsize=1)
def calibrated_range_factors() -> dict[str, float]:
    """Brochure range factor `K` for every type, before any in-service adjustment.

    Types with a `design_point` are fitted to it; types marked `range_factor_from`
    inherit a sibling's.
    """
    from anos.data.loaders import load_aircraft_performance_config, load_aircraft_types

    raw = load_aircraft_performance_config()
    types = load_aircraft_types()
    density = float(raw["fuel_density_kg_per_l"])
    policy = reserve_policy()

    factors: dict[str, float] = {}
    for code, spec in raw["types"].items():
        if "design_point" not in spec:
            continue
        airframe, payload = _design_airframe(code, spec, types[code].cruise_kmh, density)
        factors[code] = calibrate_range_factor(
            airframe,
            design_range_km=float(spec["design_point"]["range_km"]),
            design_payload_kg=payload,
            policy=policy,
        )
    for code, spec in raw["types"].items():
        if "range_factor_from" in spec:
            factors[code] = factors[spec["range_factor_from"]]
    return factors


@lru_cache(maxsize=1)
def reserve_policy() -> ReservePolicy:
    from anos.data.loaders import load_aircraft_performance_config

    m = load_aircraft_performance_config()["mission"]
    return ReservePolicy(
        contingency_fraction=float(m["contingency_fraction"]),
        alternate_km=float(m["alternate_km"]),
        hold_hours=float(m["hold_minutes"]) / 60.0,
        climb_penalty_fraction=float(m["climb_penalty_fraction"]),
    )


@lru_cache(maxsize=1)
def brochure_airframes() -> dict[str, Airframe]:
    """Each type as the manufacturer specifies it: OEM empty weight, new-aircraft burn.

    This is what published fuel-burn figures describe, so it is what
    `anos.performance.validation` checks against them.
    """
    from anos.data.loaders import load_aircraft_performance_config, load_aircraft_types

    raw = load_aircraft_performance_config()
    types = load_aircraft_types()
    density = float(raw["fuel_density_kg_per_l"])
    factors = calibrated_range_factors()
    return {
        code: Airframe(
            code=code,
            mtow_kg=float(spec["mtow_kg"]),
            mzfw_kg=float(spec["mzfw_kg"]),
            oew_kg=float(spec["oew_kg"]),
            fuel_capacity_kg=float(spec["fuel_capacity_l"]) * density,
            cruise_kmh=types[code].cruise_kmh,
            range_factor_km=factors[code],
        )
        for code, spec in raw["types"].items()
    }


@lru_cache(maxsize=1)
def operating_airframes() -> dict[str, Airframe]:
    """Each type as the airline flies it: heavier empty, and burning a little more
    than the brochure. This is what the network is planned on."""
    from anos.data.loaders import load_aircraft_performance_config

    m = load_aircraft_performance_config()["mission"]
    oew_factor = float(m["airline_oew_factor"])
    burn_factor = float(m["in_service_fuel_factor"])
    return {
        code: replace(
            airframe,
            oew_kg=airframe.oew_kg * oew_factor,
            # Burn is inversely proportional to the range factor.
            range_factor_km=airframe.range_factor_km / burn_factor,
        )
        for code, airframe in brochure_airframes().items()
    }


class PerformanceModel:
    """Sector performance for a given set of airspace closures.

    Cheap to construct; results are memoised per (market, type, month), and the
    expensive part -- routing -- is cached process-wide in `airspace.route`.

    Args:
        closures: codes from data/airspace.yaml to treat as closed. `None` uses the
            file's defaults (the real-world state at the last data refresh).
        fuel_burn_factor: optional per-type multiplier on fuel burn, on top of the
            network-wide in-service factor -- the hook `anos.costs.engine_degradation`
            uses for age-related deterioration.
    """

    def __init__(
        self,
        closures: frozenset[str] | set[str] | list[str] | None = None,
        *,
        fuel_burn_factor: dict[str, float] | None = None,
        wind_field: WindField | None = None,
    ) -> None:
        from anos.data.loaders import load_aircraft_performance_config

        self.closures = (
            airspace_mod.default_closures() if closures is None else frozenset(closures)
        )
        unknown = self.closures - set(airspace_mod.load_closures())
        if unknown:
            raise KeyError(f"unknown airspace closure(s): {', '.join(sorted(unknown))}")

        self._raw = load_aircraft_performance_config()
        self._mission = self._raw["mission"]
        self._block = self._raw["block_time"]
        self._policy = reserve_policy()
        self._winds = wind_field or load_wind_field()
        self._airframes = dict(operating_airframes())
        for code, factor in (fuel_burn_factor or {}).items():
            if code in self._airframes:
                af = self._airframes[code]
                self._airframes[code] = replace(af, range_factor_km=af.range_factor_km / factor)
        self._cache: dict[tuple[str, str, int, float], SectorPerformance] = {}
        # The wind a track meets depends on the aircraft only through its cruise
        # speed, and a fleet shares a handful of those -- so tracks are flown once
        # per (direction, month, speed), not once per type.
        self._tracks: dict[tuple[str, str, int, float], tuple[float, TrackWind, TrackWind]] = {}
        self._legs: dict[tuple[str, str, int, str], _Leg] = {}
        self._stops = self._raw.get("technical_stops", {})

    # -- small lookups -------------------------------------------------------
    @property
    def pax_weight_kg(self) -> float:
        return float(self._mission["pax_weight_kg"])

    @property
    def min_pax_load_fraction(self) -> float:
        return float(self._mission["min_pax_load_fraction"])

    @property
    def tech_stop_crew_cost_usd(self) -> float:
        return float(self._stops.get("crew_change_cost_usd", 0.0))

    def airframe(self, type_code: str) -> Airframe:
        return self._airframes[type_code]

    def _route_extension_km(self, great_circle: float) -> float:
        for band in self._mission["route_extension_km"]:
            if great_circle <= float(band["up_to_km"]):
                return float(band["add_km"])
        return 0.0

    def _taxi_min(self, kind: str, iata: str) -> float:
        table = self._block[kind]
        return float(table.get(iata, table["default"]))

    def waypoints(self, origin: Airport, destination: Airport) -> tuple[LatLon, ...]:
        """The routed track between two airports under this model's closures."""
        return airspace_mod.route(
            (origin.lat, origin.lon), (destination.lat, destination.lon), self.closures
        )

    def _fly(
        self, a: Airport, b: Airport, month: int, cruise_kmh: float
    ) -> tuple[float, TrackWind, TrackWind]:
        """Routed length, and the track flown at the mean and the reliability wind."""
        key = (a.iata, b.iata, month, cruise_kmh)
        cached = self._tracks.get(key)
        if cached is None:
            points = list(self.waypoints(a, b))
            segments = sample_route(points)
            cached = (
                route_length_km(points),
                fly_track(segments, month, cruise_kmh, field=self._winds),
                fly_track(
                    segments,
                    month,
                    cruise_kmh,
                    field=self._winds,
                    adverse_bias_ms=self._winds.reliability_headwind_ms,
                ),
            )
            self._tracks[key] = cached
        return cached

    def _leg(self, a: Airport, b: Airport, month: int, aircraft: AircraftType) -> _Leg:
        """One nonstop sector: what it takes to fly and what it can lift."""
        key = (a.iata, b.iata, month, aircraft.code)
        cached = self._legs.get(key)
        if cached is not None:
            return cached

        airframe = self._airframes[aircraft.code]
        routed, mean, adverse = self._fly(a, b, month, aircraft.cruise_kmh)
        extension = self._route_extension_km(great_circle_km(a.lat, a.lon, b.lat, b.lon))
        # Terminal-area and airway extension is flown through the same winds as the
        # rest of the track, so it scales everything proportionally.
        stretch = (routed + extension) / routed if routed > 0 else 1.0
        payload_cap, limit = max_payload_kg(airframe, adverse.esad_km * stretch, self._policy)

        penalty_min = float(self._block["climb_descent_penalty_min"][aircraft.body])
        taxi_min = self._taxi_min("taxi_out_min", a.iata) + self._taxi_min("taxi_in_min", b.iata)
        taxi = self._mission["taxi_fuel"]
        taxi_flow = float(taxi["coefficient"]) * (airframe.mtow_kg / 1000.0) ** float(taxi["exponent"])
        leg = _Leg(
            origin=a.iata,
            destination=b.iata,
            track_km=routed + extension,
            esad_km=mean.esad_km * stretch,
            tailwind_kmh=mean.mean_tailwind_kmh,
            block_hours=(
                mean.air_hours * stretch * float(self._block["schedule_padding_factor"])
                + (penalty_min + taxi_min) / 60.0
            ),
            taxi_fuel_kg=taxi_flow * taxi_min,
            payload_cap_kg=payload_cap,
            limit=limit,
        )
        self._legs[key] = leg
        return leg

    def _direction(
        self, legs: list[_Leg], aircraft: AircraftType, planned_load_factor: float
    ) -> DirectionPerformance:
        """One direction of a market, flown as one sector or as two through a stop.

        The same payload rides every sector, so the direction can lift only what its
        most limiting sector can; fuel is burned afresh on each.
        """
        airframe = self._airframes[aircraft.code]
        limiting = min(legs, key=lambda leg: leg.payload_cap_kg)
        payload_cap = limiting.payload_cap_kg
        liftable = min(aircraft.seats, int(max(payload_cap, 0.0) // self.pax_weight_kg))
        planned = min(aircraft.seats * self.pax_weight_kg, max(payload_cap, 0.0)) * planned_load_factor

        trip_fuel = heavier_fuel = 0.0
        for leg in legs:
            trip_fuel += fly_mission(airframe, leg.esad_km, planned, self._policy).trip_fuel_kg
            # Fuel is linear in zero-fuel weight, so one extra tonne prices every kg.
            heavier_fuel += fly_mission(
                airframe, leg.esad_km, planned + 1000.0, self._policy
            ).trip_fuel_kg

        stops = len(legs) - 1
        track = sum(leg.track_km for leg in legs)
        return DirectionPerformance(
            origin=legs[0].origin,
            destination=legs[-1].destination,
            track_km=track,
            esad_km=sum(leg.esad_km for leg in legs),
            mean_tailwind_kmh=sum(leg.tailwind_kmh * leg.track_km for leg in legs) / track,
            block_hours=(
                sum(leg.block_hours for leg in legs)
                + stops * float(self._stops.get("ground_minutes", 0.0)) / 60.0
            ),
            max_payload_kg=payload_cap,
            payload_limit=limiting.limit,
            liftable_seats=liftable,
            trip_fuel_kg=trip_fuel,
            taxi_fuel_kg=sum(leg.taxi_fuel_kg for leg in legs),
            cargo_weight_capacity_kg=max(0.0, payload_cap - liftable * self.pax_weight_kg),
            marginal_fuel_kg_per_kg=(heavier_fuel - trip_fuel) / 1000.0,
            technical_stop=legs[0].destination if stops else None,
            legs=tuple((leg.origin, leg.destination, leg.track_km) for leg in legs),
        )

    def _through_a_stop(
        self,
        a: Airport,
        b: Airport,
        month: int,
        aircraft: AircraftType,
        airports: dict[str, Airport],
        great_circle: float,
        planned_load_factor: float,
        nonstop: DirectionPerformance,
    ) -> DirectionPerformance:
        """The best technical-stop routing for a direction that cannot go nonstop, or
        `nonstop` unchanged if no stop is allowed or none helps."""
        cfg = self._stops
        if (
            not cfg
            or great_circle < float(cfg.get("min_great_circle_km", 0.0))
            or (cfg.get("widebody_only", False) and not aircraft.is_widebody)
        ):
            return nonstop

        best = nonstop
        for iata in cfg.get("airports", []):
            stop = airports.get(iata)
            if stop is None or iata in (a.iata, b.iata):
                continue
            if aircraft.is_widebody and not stop.widebody_capable:
                continue
            try:
                via = self._direction(
                    [self._leg(a, stop, month, aircraft), self._leg(stop, b, month, aircraft)],
                    aircraft,
                    planned_load_factor,
                )
            except ValueError:
                continue  # no route to or from this stop under the active closures
            # More seats first; between equals, the quicker routing.
            if (via.liftable_seats, -via.block_hours) > (best.liftable_seats, -best.block_hours):
                best = via
        return best

    # -- the main entry point ------------------------------------------------
    def sector(
        self,
        market: Market,
        aircraft: AircraftType,
        month: int,
        *,
        airports: dict[str, Airport] | None = None,
        planned_load_factor: float = 0.82,
    ) -> SectorPerformance:
        """Performance of `aircraft` on `market` in `month` (1-12)."""
        key = (market.market_id, aircraft.code, month, planned_load_factor)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        if airports is None:
            from anos.data.loaders import load_airports

            airports = load_airports()
        origin, destination = airports[market.origin], airports[market.destination]
        great_circle = great_circle_km(origin.lat, origin.lon, destination.lat, destination.lon)
        extension = self._route_extension_km(great_circle)

        def one_way(a: Airport, b: Airport) -> DirectionPerformance:
            nonstop = self._direction([self._leg(a, b, month, aircraft)], aircraft, planned_load_factor)
            if nonstop.liftable_seats >= self.min_pax_load_fraction * aircraft.seats:
                return nonstop
            return self._through_a_stop(a, b, month, aircraft, airports, great_circle,
                                        planned_load_factor, nonstop)

        outbound = one_way(origin, destination)
        inbound = one_way(destination, origin)

        # The solver carries one symmetric passenger figure per market, so a market's
        # capacity is the mean of its two directions: exact when demand fills both or
        # neither, and only mildly generous in between. Eligibility is judged on the
        # worse direction -- that is the one a passenger actually has to be sold.
        worst = outbound if outbound.max_payload_kg <= inbound.max_payload_kg else inbound
        sellable = (outbound.liftable_seats + inbound.liftable_seats) // 2
        cargo = max(0.0, worst.max_payload_kg - worst.liftable_seats * self.pax_weight_kg)

        eligible, reason = True, ""
        if worst.liftable_seats < self.min_pax_load_fraction * aircraft.seats:
            eligible = False
            reason = (
                f"{worst.origin}-{worst.destination} is {worst.esad_km:,.0f} km of still air; "
                f"the {aircraft.code} can lift {worst.liftable_seats} of {aircraft.seats} seats "
                f"({worst.payload_limit.replace('_', ' ')} limited)"
            )

        result = SectorPerformance(
            market_id=market.market_id,
            type_code=aircraft.code,
            month=month,
            great_circle_km=great_circle,
            outbound=outbound,
            inbound=inbound,
            sellable_seats=sellable,
            cargo_capacity_kg=cargo,
            eligible=eligible,
            ineligible_reason=reason,
            route_extension_km=extension,
            cabin_seats=aircraft.seats,
        )
        self._cache[key] = result
        return result
