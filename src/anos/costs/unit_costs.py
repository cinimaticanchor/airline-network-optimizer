"""Unit economics: what a seat-kilometre costs and earns, against published figures.

Airlines are compared on cost and revenue per available seat-kilometre (CASK, RASK).
A network model whose unit costs are far from any real airline's is producing
numbers nobody should act on, however carefully it is optimised -- so this module
puts the model's unit costs next to the published ones.

`anos unit-costs` prints the table; `tests/test_cost_model.py` pins the calibrated
build-up to a band around the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import yaml

from anos.config import VALIDATION_DIR, Params, load_params
from anos.costs.economics import build_economics, build_performance_model, market_distance_km
from anos.data.loaders import load_airports, load_markets
from anos.models import LegEconomics, Market, NetworkPlan

BENCHMARKS_FILE = VALIDATION_DIR / "airline_benchmarks.yaml"


@lru_cache(maxsize=1)
def load_benchmarks() -> dict[str, Any]:
    with open(BENCHMARKS_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class UnitCost:
    """Fully-allocated cost of one round trip, per available seat-kilometre (USD)."""

    market_id: str
    type_code: str
    distance_km: float
    load_factor: float
    fuel: float
    crew: float
    charges: float
    maintenance: float
    ownership: float
    passenger: float
    revenue: float  # RASK at this load factor and the market's fare

    @property
    def cask(self) -> float:
        return (
            self.fuel + self.crew + self.charges + self.maintenance + self.ownership + self.passenger
        )

    @property
    def cask_ex_fuel(self) -> float:
        return self.cask - self.fuel


def unit_cost(
    market: Market,
    econ: LegEconomics,
    *,
    load_factor: float,
    params: Params | None = None,
    seats: int | None = None,
) -> UnitCost:
    """Spread one round trip's full cost over the seat-kilometres it offers.

    Ownership is always included here, whatever treatment the optimiser uses: unit
    cost is a fully-allocated measure by definition. `seats` restates the same trip
    at a different seat count -- to compare with an operator that fits more seats
    into the same aircraft. The trip's cost is left as it is; the few percent of
    extra fuel the heavier cabin would burn is not added.
    """
    par = params or load_params()
    ports = load_airports()
    domestic = ports[market.origin].is_domestic and ports[market.destination].is_domestic
    fitted = seats if seats is not None else econ.seats_round_trip
    ask = 2.0 * econ.distance_km * fitted
    pax = 2.0 * load_factor * fitted
    cost = econ.cost
    return UnitCost(
        market_id=market.market_id,
        type_code=econ.type_code,
        distance_km=econ.distance_km,
        load_factor=load_factor,
        fuel=cost.fuel / ask,
        crew=cost.crew / ask,
        charges=cost.charges / ask,
        maintenance=cost.maintenance / ask,
        ownership=cost.ownership / ask,
        passenger=pax * par.cost_per_pax(domestic=domestic) / ask,
        revenue=pax * market.avg_fare_usd / ask,
    )


def stage_length_table(
    type_code: str,
    *,
    month: int = 3,
    calibrated_costs: bool = True,
    load_factor: float | None = None,
    seats: int | None = None,
) -> list[UnitCost]:
    """Unit cost of `type_code` on every market it can fly, shortest sector first.

    The shape is as informative as the level: unit cost falls steeply with stage
    length because every departure carries fixed costs (a landing, a turn, a cycle
    of maintenance) whatever the distance.
    """
    lf = load_factor if load_factor is not None else load_benchmarks()["indigo_fy2025"]["load_factor"]
    economics = build_economics(
        performance=build_performance_model(), month=month, calibrated_costs=calibrated_costs
    )
    by_id = {m.market_id: m for m in load_markets()}
    rows = [
        unit_cost(by_id[mid], econ, load_factor=lf, seats=seats)
        for (mid, t), econ in economics.items()
        if t == type_code
    ]
    return sorted(rows, key=lambda r: r.distance_km)


@dataclass(frozen=True)
class BenchmarkCheck:
    """The model's narrowbody unit cost next to IndiGo's published figures (INR/ASK)."""

    market_id: str
    type_code: str
    seats: int  # the benchmark operator's seat count, which the model is restated at
    model_cask_inr: float
    model_fuel_cask_inr: float
    model_rask_inr: float
    own_layout_seats: int
    own_layout_cask_inr: float  # the same trip at the airline's own, roomier layout
    benchmark_cask_inr: float
    benchmark_fuel_cask_inr: tuple[float, float]
    benchmark_rask_inr: float

    @property
    def cask_premium(self) -> float:
        """Model unit cost over the low-cost benchmark, as a fraction."""
        return self.model_cask_inr / self.benchmark_cask_inr - 1.0


def check_against_benchmark(*, calibrated_costs: bool = True, month: int = 3) -> BenchmarkCheck:
    """Evaluate the model on the benchmark's reference sector and compare."""
    bench = load_benchmarks()
    ref = bench["indigo_fy2025"]
    fx = float(bench["fx_inr_per_usd"])
    seats = int(ref["reference_seats"])

    def on_reference_sector(fitted: int | None) -> UnitCost:
        return next(
            r
            for r in stage_length_table(
                ref["reference_type"], month=month, calibrated_costs=calibrated_costs, seats=fitted
            )
            if r.market_id == ref["reference_market"]
        )

    row = on_reference_sector(seats)
    own = on_reference_sector(None)
    from anos.data.loaders import load_aircraft_types

    return BenchmarkCheck(
        market_id=row.market_id,
        type_code=row.type_code,
        seats=seats,
        own_layout_seats=load_aircraft_types()[ref["reference_type"]].seats,
        own_layout_cask_inr=own.cask * fx,
        model_cask_inr=row.cask * fx,
        model_fuel_cask_inr=row.fuel * fx,
        model_rask_inr=row.revenue * fx,
        benchmark_cask_inr=float(ref["cask_inr"]),
        benchmark_fuel_cask_inr=(float(ref["fuel_cask_inr"][0]), float(ref["fuel_cask_inr"][1])),
        benchmark_rask_inr=float(ref["rask_inr"]),
    )


@dataclass(frozen=True)
class NetworkKpis:
    """Whole-plan unit metrics, in USD per seat- or passenger-kilometre."""

    ask: float
    rpk: float
    average_stage_km: float
    rask: float
    cask_variable: float
    cask_with_ownership: float
    yield_per_rpk: float

    @property
    def load_factor(self) -> float:
        return self.rpk / self.ask if self.ask else 0.0


def network_kpis(plan: NetworkPlan) -> NetworkKpis:
    """Unit metrics for a solved plan, on great-circle distance (the industry
    convention -- a detour raises cost per ASK rather than adding ASKs)."""
    by_id = {m.market_id: m for m in load_markets()}
    ask = rpk = departures = 0.0
    for mp in plan.market_plans:
        if mp.total_frequency <= 0 or mp.market_id not in by_id:
            continue
        distance = market_distance_km(by_id[mp.market_id])
        ask += 2.0 * mp.seats_offered * distance
        rpk += 2.0 * mp.pax_carried * distance
        departures += 2.0 * mp.total_frequency
    if ask <= 0:
        return NetworkKpis(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Under the allocated treatment ownership is already inside the route costs.
    ownership = plan.fleet_ownership_usd_per_day if plan.fixed_ownership else 0.0
    seat_departures = sum(2.0 * mp.seats_offered for mp in plan.market_plans)
    return NetworkKpis(
        ask=ask,
        rpk=rpk,
        average_stage_km=ask / seat_departures if seat_departures else 0.0,
        rask=plan.total_revenue_usd / ask,
        cask_variable=plan.total_cost_usd / ask,
        cask_with_ownership=(plan.total_cost_usd + ownership) / ask,
        yield_per_rpk=plan.total_revenue_usd / rpk if rpk else 0.0,
    )
