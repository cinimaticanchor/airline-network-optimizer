"""Load reference data into domain objects.

Every loader is cached: the reference set is small, read-only, and touched by every
stage of the pipeline.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from anos.config import (
    AIRCRAFT_PERFORMANCE_FILE,
    AIRCRAFT_TYPES_FILE,
    AIRPORTS_FILE,
    AIRSPACE_FILE,
    DEMAND_GROWTH_FILE,
    ENGINE_DEGRADATION_FILE,
    EXPANSION_ASSUMPTIONS_FILE,
    FLEET_FILE,
    HUB_TOPOLOGY_FILE,
    MARKETS_FILE,
    TIMESPACE_FILE,
    VALIDATION_DIR,
    WINDS_FILE,
)
from anos.models import AircraftType, Airport, MaintenanceProgramme, Market

# Cabins from the front of the aircraft back. The order matters: a passenger can be
# seated in a higher cabin than they paid for, never a lower one.
CABIN_ORDER = ("first", "business", "premium_economy", "economy")


def _yes(value: str) -> bool:
    return str(value).strip().lower() in {"yes", "true", "1", "y"}


def _as_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value), "%Y-%m-%d").date()


@lru_cache(maxsize=1)
def load_aircraft_types(path: Path | None = None) -> dict[str, AircraftType]:
    """Aircraft specifications, keyed by type code."""
    with open(path or AIRCRAFT_TYPES_FILE, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    out: dict[str, AircraftType] = {}
    for code, spec in raw["types"].items():
        out[code] = AircraftType(
            code=code,
            name=spec["name"],
            body=spec["body"],
            seats=int(spec["seats"]),
            range_km=float(spec["range_km"]),
            cruise_kmh=float(spec["cruise_kmh"]),
            fuel_burn_kgh=float(spec["fuel_burn_kgh"]),
            min_turn_min=int(spec["min_turn_min"]),
            max_daily_util_h=float(spec["max_daily_util_h"]),
            typical_sector_h=float(spec.get("typical_sector_h", 0.0)),
            ownership_cost_per_day_usd=float(spec["ownership_cost_per_day_usd"]),
            crew_cost_per_block_hour_usd=float(spec["crew_cost_per_block_hour_usd"]),
            generation=spec["generation"],
            cabins=tuple(
                (cabin, int(spec["cabins"][cabin]))
                for cabin in CABIN_ORDER
                if cabin in spec.get("cabins", {})
            ),
        )
    return out


@lru_cache(maxsize=1)
def load_maintenance_programmes(
    path: Path | None = None,
) -> dict[str, MaintenanceProgramme]:
    """Maintenance check intervals and downtime, keyed by aircraft type code."""
    with open(path or AIRCRAFT_TYPES_FILE, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    return {
        code: MaintenanceProgramme(
            a_check_interval_fh=float(spec["a_check_interval_fh"]),
            a_check_downtime_h=float(spec["a_check_downtime_h"]),
            c_check_interval_months=int(spec["c_check_interval_months"]),
            c_check_downtime_days=int(spec["c_check_downtime_days"]),
            d_check_interval_years=int(spec["d_check_interval_years"]),
            d_check_downtime_days=int(spec["d_check_downtime_days"]),
        )
        for code, spec in raw["maintenance"].items()
    }


@lru_cache(maxsize=1)
def load_airports(path: Path | None = None) -> dict[str, Airport]:
    """Airport reference data, keyed by IATA code."""
    out: dict[str, Airport] = {}
    with open(path or AIRPORTS_FILE, encoding="utf-8", newline="") as fh:
        rows = (line for line in fh if not line.lstrip().startswith("#"))
        for row in csv.DictReader(rows):
            out[row["iata"]] = Airport(
                iata=row["iata"],
                name=row["name"],
                city=row["city"],
                country=row["country"],
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                widebody_capable=_yes(row["widebody_capable"]),
                slot_constrained=_yes(row["slot_constrained"]),
                daily_slot_cap=int(row["daily_slot_cap"]),
                curfew=_yes(row["curfew"]),
                timezone_offset_h=float(row["timezone_offset_h"]),
            )
    return out


@lru_cache(maxsize=1)
def load_markets(path: Path | None = None) -> list[Market]:
    """Addressable O&D markets."""
    out: list[Market] = []
    with open(path or MARKETS_FILE, encoding="utf-8", newline="") as fh:
        rows = (line for line in fh if not line.lstrip().startswith("#"))
        for row in csv.DictReader(rows):
            out.append(
                Market(
                    market_id=row["market_id"],
                    origin=row["origin"],
                    destination=row["destination"],
                    region=row["region"],
                    base_daily_demand=float(row["base_daily_demand"]),
                    avg_fare_usd=float(row["avg_fare_usd"]),
                    business_mix=float(row["business_mix"]),
                    competition_index=float(row["competition_index"]),
                    min_daily_freq=int(row["min_daily_freq"]),
                    max_daily_freq=int(row["max_daily_freq"]),
                    seasonality_profile=row["seasonality_profile"],
                    strategic=_yes(row["strategic"]),
                    interline_available=_yes(row.get("interline_available", "no")),
                )
            )
    return out


@lru_cache(maxsize=1)
def load_fleet_config(path: Path | None = None) -> dict[str, Any]:
    """Raw fleet and order-book configuration.

    Returned as a dict rather than a domain object because the fleet timeline is
    what actually consumes it, and that module needs the delivery/retirement
    windows in their raw form.
    """
    with open(path or FLEET_FILE, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    raw["as_of"] = _as_date(raw["as_of"])
    for block in ("orders", "retirements", "retrofits"):
        for entry in raw.get(block, []) or []:
            entry["start"] = _as_date(entry["start"])
            entry["end"] = _as_date(entry["end"])
    return raw


@lru_cache(maxsize=1)
def load_hub_topology(path: Path | None = None) -> dict[str, Any]:
    """Hub structure for connection/banking and rotation strategies (opt-in features)."""
    with open(path or HUB_TOPOLOGY_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_timespace_config(path: Path | None = None) -> dict[str, Any]:
    """Bucket count and debugging-anchor config for the time-space fleet-assignment
    core (opt-in, `anos.optimize.timespace_assignment`)."""
    with open(path or TIMESPACE_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_demand_growth_config(path: Path | None = None) -> dict[str, Any]:
    """Long-range demand growth curves and region->bucket map, for
    `anos.forecast.demand_growth` (used by `anos.planning.scenario_ladder`)."""
    with open(path or DEMAND_GROWTH_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_expansion_assumptions_config(path: Path | None = None) -> dict[str, Any]:
    """Discount rate, order lead times and detection/sizing thresholds for
    `anos.planning.fleet_expansion` (opt-in, multi-year expansion planning only)."""
    with open(path or EXPANSION_ASSUMPTIONS_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_engine_degradation_config(path: Path | None = None) -> dict[str, Any]:
    """Fuel-burn-degradation curve and per-type baseline fleet ages for
    `anos.costs.engine_degradation` (opt-in fuel-burn adjustment)."""
    with open(path or ENGINE_DEGRADATION_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_aircraft_performance_config(path: Path | None = None) -> dict[str, Any]:
    """Mass limits, design-range points and mission policy for `anos.performance`
    (opt-in mission-performance model)."""
    with open(path or AIRCRAFT_PERFORMANCE_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_winds_config(path: Path | None = None) -> dict[str, Any]:
    """Upper-wind climatology for `anos.performance.winds`."""
    with open(path or WINDS_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_airspace_config(path: Path | None = None) -> dict[str, Any]:
    """Closed-airspace polygons for `anos.performance.airspace`."""
    with open(path or AIRSPACE_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# The slot-coordinated hubs, where the plan may reallocate the departures the airline
# already has but not add to them. See the header of airports.csv.
COORDINATED_HUBS = ("DEL", "BOM")


def load_airport_departures(path: Path | None = None) -> dict[str, float]:
    """Air India's published domestic departures a day by airport -- the most recent
    figure for each (`data/validation/airport_departures.csv`)."""
    latest: dict[str, tuple[str, float]] = {}
    with open(path or VALIDATION_DIR / "airport_departures.csv", encoding="utf-8", newline="") as fh:
        rows = (line for line in fh if not line.lstrip().startswith("#"))
        for row in csv.DictReader(rows):
            if row["iata"] not in latest or row["as_of"] > latest[row["iata"]][0]:
                latest[row["iata"]] = (row["as_of"], float(row["domestic_daily_departures"]))
    return {iata: departures for iata, (_, departures) in latest.items()}


def scheduled_departures(
    iata: str, markets: list[Market], airports: dict[str, Airport]
) -> tuple[float, float]:
    """`(domestic, international)` departures a day the airline is estimated to fly
    from an airport on the modelled routes: the middle of each route's daily
    frequency range, which was drawn from published schedules."""
    domestic = international = 0.0
    for m in markets:
        if iata not in (m.origin, m.destination):
            continue
        middle = (m.min_daily_freq + m.max_daily_freq) / 2.0
        if airports[m.origin].is_domestic and airports[m.destination].is_domestic:
            domestic += middle
        else:
            international += middle
    return domestic, international


def validate_reference_data() -> list[str]:
    """Cross-check the reference set for internal consistency.

    Returns a list of problems; empty means the data hangs together. Called by the
    CLI before any solve, because a silently missing airport or an order for an
    unknown type produces a plan that looks fine and is wrong.
    """
    problems: list[str] = []
    types = load_aircraft_types()
    airports = load_airports()
    markets = load_markets()
    fleet = load_fleet_config()

    for code in fleet.get("in_service", {}):
        if code not in types:
            problems.append(f"fleet.yaml in_service references unknown type '{code}'")

    for code, ac in types.items():
        if sum(ac.cabin_seats.values()) != ac.seats:
            problems.append(
                f"aircraft_types.yaml '{code}' cabins sum to {sum(ac.cabin_seats.values())} "
                f"but seats is {ac.seats}"
            )

    for block in ("orders", "retirements", "retrofits"):
        for entry in fleet.get(block, []) or []:
            if entry["type"] not in types:
                problems.append(f"fleet.yaml {block} references unknown type '{entry['type']}'")
            if entry["end"] < entry["start"]:
                problems.append(
                    f"fleet.yaml {block} entry for '{entry['type']}' ends before it starts"
                )

    in_service = fleet.get("in_service", {})
    for entry in fleet.get("retirements", []) or []:
        held = in_service.get(entry["type"], 0)
        if entry["count"] > held:
            problems.append(
                f"fleet.yaml retires {entry['count']} {entry['type']} but only {held} in service"
            )

    seen_ids: set[str] = set()
    for m in markets:
        if m.market_id in seen_ids:
            problems.append(f"markets.csv has duplicate market_id '{m.market_id}'")
        seen_ids.add(m.market_id)
        for code in (m.origin, m.destination):
            if code not in airports:
                problems.append(f"market '{m.market_id}' references unknown airport '{code}'")
        if m.min_daily_freq > m.max_daily_freq:
            problems.append(f"market '{m.market_id}' has min_daily_freq above max_daily_freq")
        if not 0.0 <= m.business_mix <= 1.0:
            problems.append(f"market '{m.market_id}' has business_mix outside 0..1")
        if not 0.0 <= m.competition_index <= 1.0:
            problems.append(f"market '{m.market_id}' has competition_index outside 0..1")

    # A coordinated hub's slot cap is what the airline already flies there on the
    # modelled routes -- and that cannot be more than it is known to fly in total.
    if not any("unknown airport" in p for p in problems):
        published = load_airport_departures()
        for hub in COORDINATED_HUBS:
            domestic, international = scheduled_departures(hub, markets, airports)
            cap = airports[hub].daily_slot_cap
            if abs(cap - (domestic + international)) > 1.0:
                problems.append(
                    f"airports.csv gives {hub} a slot cap of {cap}, but the routes in markets.csv "
                    f"are scheduled for {domestic + international:.1f} departures a day there "
                    f"(the middle of each frequency range); the two must agree"
                )
            if hub in published and domestic > published[hub]:
                problems.append(
                    f"markets.csv schedules {domestic:.1f} domestic departures a day at {hub}, "
                    f"more than the {published[hub]:g} the airline is published as flying"
                )

    topology = load_hub_topology()
    for hub in topology["hubs"]["primary"] + topology["hubs"]["secondary_candidates"]:
        if hub not in airports:
            problems.append(f"hub_topology.yaml references unknown airport '{hub}'")

    growth = load_demand_growth_config()
    region_bucket_map = growth["region_bucket_map"]
    buckets = growth["buckets"]
    seen_regions: set[str] = set()
    for m in markets:
        if m.region in seen_regions:
            continue
        seen_regions.add(m.region)
        if m.region not in region_bucket_map:
            problems.append(
                f"market region '{m.region}' has no entry in demand_growth.yaml's "
                "region_bucket_map"
            )
        elif region_bucket_map[m.region] not in buckets:
            problems.append(
                f"demand_growth.yaml region_bucket_map maps '{m.region}' to unknown "
                f"bucket '{region_bucket_map[m.region]}'"
            )

    return problems
