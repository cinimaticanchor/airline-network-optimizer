"""Belly cargo: what the hold earns on a passenger flight.

Capacity is the smaller of two limits, per direction:

  * **weight** -- the payload the aircraft can still lift once the cabin is full,
    from the mission-performance model. On a payload-restricted sector this is zero:
    an aircraft that has to block seats has nothing left for freight;
  * **volume** -- the hold space left after passengers' bags, at freight density.

What fills that capacity, at what yield, is a commercial assumption
(data/cargo.yaml). Carrying it is not free: there is handling, and every kilogram
carried costs fuel to carry -- taken from the mission model as the marginal burn per
kilogram of payload, so a tonne on a 15-hour sector is charged far more fuel than a
tonne on a 2-hour one.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import yaml

from anos.config import DATA_DIR

CARGO_FILE = DATA_DIR / "cargo.yaml"


@lru_cache(maxsize=1)
def load_cargo_config() -> dict[str, Any]:
    with open(CARGO_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class CargoEconomics:
    """Belly cargo on one round trip."""

    kg_carried: float  # both directions together
    revenue_usd: float
    handling_usd: float
    fuel_kg: float  # extra fuel burned to carry it

    def contribution_usd(self, fuel_price_usd_per_kg: float) -> float:
        return self.revenue_usd - self.handling_usd - self.fuel_kg * fuel_price_usd_per_kg


NO_CARGO = CargoEconomics(kg_carried=0.0, revenue_usd=0.0, handling_usd=0.0, fuel_kg=0.0)


def yield_for_region(region: str, config: dict[str, Any] | None = None) -> float:
    """Net yield per kg for a market region; every domestic region shares one rate."""
    table = (config or load_cargo_config())["yield_usd_per_kg"]
    if region.startswith("domestic"):
        return float(table["domestic"])
    return float(table.get(region, 0.0))


def volume_capacity_kg(
    type_code: str, pax_carried: float, config: dict[str, Any] | None = None
) -> float:
    """Freight the hold has room for once `pax_carried` passengers' bags are loaded."""
    cfg = config or load_cargo_config()
    hold = float(cfg["hold_volume_m3"].get(type_code, 0.0))
    free = hold - float(cfg["baggage_m3_per_pax"]) * pax_carried
    return max(0.0, free) * float(cfg["density_kg_per_m3"])


def cargo_economics(
    *,
    type_code: str,
    region: str,
    seats: int,
    passenger_load_factor: float,
    weight_capacity_kg: tuple[float, float],
    marginal_fuel_kg_per_kg: tuple[float, float],
    config: dict[str, Any] | None = None,
) -> CargoEconomics:
    """Cargo carried and earned on one round trip.

    `weight_capacity_kg` and `marginal_fuel_kg_per_kg` are (outbound, inbound): the
    payload the mission model says is left for freight, and the fuel it costs to
    carry each kilogram, in each direction.
    """
    cfg = config or load_cargo_config()
    rate = yield_for_region(region, cfg)
    if rate <= 0.0:
        return NO_CARGO

    volume = volume_capacity_kg(type_code, seats * passenger_load_factor, cfg)
    fill = float(cfg["load_factor"])

    carried = 0.0
    fuel = 0.0
    for weight_cap, marginal_fuel in zip(weight_capacity_kg, marginal_fuel_kg_per_kg, strict=True):
        kg = min(max(weight_cap, 0.0), volume) * fill
        carried += kg
        fuel += kg * marginal_fuel

    return CargoEconomics(
        kg_carried=carried,
        revenue_usd=carried * rate,
        handling_usd=carried * float(cfg["handling_cost_usd_per_kg"]),
        fuel_kg=fuel,
    )
