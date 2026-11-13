"""Check the performance model against numbers it was not fitted to.

A physics model earns trust by reproducing measurements, not by being elaborate. Two
independent sets of published figures are compared here:

  * **fuel burn** -- 26 published sector fuel-burn figures across 11 types. Each
    type's range factor is calibrated on its design-range point only, so every row
    is out-of-sample for the mission model;
  * **block time** -- scheduled gate-to-gate times from Air India's own timetable,
    in both directions and both seasons, which exercises routing around closed
    airspace, the wind climatology and the taxi/climb allowances together.

`anos performance --validate` prints both tables. The tests in
`tests/test_performance_validation.py` pin the aggregate error so that a change to the
physics or its data cannot quietly make the model worse.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace

from anos.config import VALIDATION_DIR
from anos.performance.mission import fly_mission
from anos.performance.sector import (
    PerformanceModel,
    brochure_airframes,
    calibrated_range_factors,
    reserve_policy,
)

FUEL_BENCHMARKS_FILE = VALIDATION_DIR / "fuel_burn_benchmarks.csv"
BLOCK_BENCHMARKS_FILE = VALIDATION_DIR / "block_time_benchmarks.csv"

# Passenger mass assumed by the published fuel-burn figures (OEM convention).
BENCHMARK_PAX_KG = 95.0


def _rows(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


@dataclass(frozen=True)
class FuelCheck:
    type_code: str
    variant: str
    seats: int
    sector_km: float
    published_kg_per_km: float
    model_kg_per_km: float

    @property
    def error(self) -> float:
        """Relative error, model over published, minus one."""
        return self.model_kg_per_km / self.published_kg_per_km - 1.0


@dataclass(frozen=True)
class BlockCheck:
    origin: str
    destination: str
    type_code: str
    month: int
    published_low_min: float
    published_high_min: float
    model_min: float
    flight: str

    @property
    def error_min(self) -> float:
        """Minutes outside the published range (0 when inside it); signed."""
        if self.model_min < self.published_low_min:
            return self.model_min - self.published_low_min
        if self.model_min > self.published_high_min:
            return self.model_min - self.published_high_min
        return 0.0


def _benchmark_airframe(type_code: str, variant: str):
    """The brochure aircraft a published figure refers to.

    The A321LR is the A321neo with three auxiliary tanks at the higher take-off
    weight -- the same aircraft the A321neo's calibration point describes.
    """
    airframe = brochure_airframes()[type_code]
    if variant == "A321LR":
        from anos.data.loaders import load_aircraft_performance_config

        raw = load_aircraft_performance_config()
        point = raw["types"]["A321neo"]["design_point"]
        airframe = replace(
            airframe,
            mtow_kg=float(point["mtow_kg"]),
            oew_kg=float(point["oew_kg"]),
            fuel_capacity_kg=float(point["fuel_capacity_l"]) * float(raw["fuel_density_kg_per_l"]),
        )
    return airframe


def check_fuel_burn(*, in_service: bool = True) -> list[FuelCheck]:
    """Model versus published fuel burn per kilometre, row by row.

    `in_service=True` applies the network-wide in-service burn factor, which is what
    the network is actually planned on; `False` shows the pure brochure calibration.
    """
    from anos.data.loaders import load_aircraft_performance_config

    factor = (
        float(load_aircraft_performance_config()["mission"]["in_service_fuel_factor"])
        if in_service
        else 1.0
    )
    policy = reserve_policy()
    checks: list[FuelCheck] = []
    for row in _rows(FUEL_BENCHMARKS_FILE):
        airframe = _benchmark_airframe(row["type_code"], row["variant"])
        airframe = replace(airframe, range_factor_km=airframe.range_factor_km / factor)
        distance = float(row["sector_km"])
        flown = fly_mission(airframe, distance, int(row["seats"]) * BENCHMARK_PAX_KG, policy)
        checks.append(
            FuelCheck(
                type_code=row["type_code"],
                variant=row["variant"],
                seats=int(row["seats"]),
                sector_km=distance,
                published_kg_per_km=float(row["fuel_kg_per_km"]),
                model_kg_per_km=flown.trip_fuel_kg / distance,
            )
        )
    return checks


def check_block_times(model: PerformanceModel | None = None) -> list[BlockCheck]:
    """Model versus published scheduled block time, row by row."""
    from anos.data.loaders import load_aircraft_types, load_airports
    from anos.models import Market

    pm = model or PerformanceModel()
    ports = load_airports()
    types = load_aircraft_types()

    checks: list[BlockCheck] = []
    for row in _rows(BLOCK_BENCHMARKS_FILE):
        # A throwaway market in the direction of the benchmark: `outbound` is then
        # exactly the published direction.
        market = Market(
            market_id=f"{row['origin']}-{row['destination']}",
            origin=row["origin"],
            destination=row["destination"],
            region="",
            base_daily_demand=0.0,
            avg_fare_usd=0.0,
            business_mix=0.0,
            competition_index=0.0,
            min_daily_freq=0,
            max_daily_freq=0,
            seasonality_profile="",
            strategic=False,
        )
        sector = pm.sector(market, types[row["type_code"]], int(row["month"]), airports=ports)
        checks.append(
            BlockCheck(
                origin=row["origin"],
                destination=row["destination"],
                type_code=row["type_code"],
                month=int(row["month"]),
                published_low_min=float(row["block_min_low"]),
                published_high_min=float(row["block_min_high"]),
                model_min=sector.outbound.block_hours * 60.0,
                flight=row["flight"],
            )
        )
    return checks


@dataclass(frozen=True)
class ErrorSummary:
    n: int
    mean: float
    mean_abs: float
    rms: float
    worst: float


def summarise(errors: list[float]) -> ErrorSummary:
    n = len(errors)
    return ErrorSummary(
        n=n,
        mean=sum(errors) / n,
        mean_abs=sum(abs(e) for e in errors) / n,
        rms=math.sqrt(sum(e * e for e in errors) / n),
        worst=max(errors, key=abs),
    )


def calibration_table() -> list[tuple[str, float, str]]:
    """`(type, range factor km, how it was obtained)` for every type."""
    from anos.data.loaders import load_aircraft_performance_config

    raw = load_aircraft_performance_config()["types"]
    factors = calibrated_range_factors()
    return [
        (
            code,
            factors[code],
            f"inherits {raw[code]['range_factor_from']}"
            if "range_factor_from" in raw[code]
            else f"fitted to {raw[code]['design_point']['range_km']:,} km design range",
        )
        for code in raw
    ]
