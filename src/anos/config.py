"""Filesystem layout and parameter access."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

AIRCRAFT_TYPES_FILE = DATA_DIR / "aircraft_types.yaml"
FLEET_FILE = DATA_DIR / "fleet.yaml"
AIRPORTS_FILE = DATA_DIR / "airports.csv"
MARKETS_FILE = DATA_DIR / "markets.csv"
COST_PARAMS_FILE = DATA_DIR / "cost_params.yaml"
HUB_TOPOLOGY_FILE = DATA_DIR / "hub_topology.yaml"
TIMESPACE_FILE = DATA_DIR / "timespace.yaml"
DEMAND_GROWTH_FILE = DATA_DIR / "demand_growth.yaml"
EXPANSION_ASSUMPTIONS_FILE = DATA_DIR / "expansion_assumptions.yaml"
ENGINE_DEGRADATION_FILE = DATA_DIR / "engine_degradation.yaml"
AIRCRAFT_PERFORMANCE_FILE = DATA_DIR / "aircraft_performance.yaml"
WINDS_FILE = DATA_DIR / "winds.yaml"
AIRSPACE_FILE = DATA_DIR / "airspace.yaml"
VALIDATION_DIR = DATA_DIR / "validation"


@dataclass(frozen=True)
class Params:
    """Typed view over cost_params.yaml.

    Kept as a thin wrapper rather than a deep dataclass tree so that adding a
    parameter to the YAML does not require a code change to read it.
    """

    raw: dict[str, Any]

    # -- fuel ---------------------------------------------------------------
    @property
    def fuel_price_usd_per_kg(self) -> float:
        return float(self.raw["fuel"]["price_usd_per_kg"])

    @property
    def taxi_burn_kg_per_cycle(self) -> float:
        return float(self.raw["fuel"]["taxi_burn_kg_per_cycle"])

    @property
    def fuel_contingency_factor(self) -> float:
        return float(self.raw["fuel"]["contingency_factor"])

    # -- demand behaviour ---------------------------------------------------
    @property
    def frequency_ref(self) -> float:
        return float(self.raw["demand"]["frequency_ref"])

    @property
    def max_frequency_uplift(self) -> float:
        return float(self.raw["demand"]["max_frequency_uplift"])

    @property
    def saturation_k(self) -> float:
        return float(self.raw["demand"]["saturation_k"])

    @property
    def business_mix_weight(self) -> float:
        return float(self.raw["demand"]["business_mix_weight"])

    @property
    def minimum_weekly_pattern(self) -> int:
        return int(self.raw["demand"]["minimum_weekly_pattern"])

    @property
    def demand_cv(self) -> float:
        return float(self.raw["demand"]["uncertainty"]["coefficient_of_variation"])

    @property
    def spill_breakpoints(self) -> list[float]:
        return [float(r) for r in self.raw["demand"]["uncertainty"]["relative_breakpoints"]]

    # -- operations ---------------------------------------------------------
    @property
    def range_safety_factor(self) -> float:
        return float(self.raw["operations"]["range_safety_factor"])

    @property
    def payload_penalty_threshold(self) -> float:
        return float(self.raw["operations"].get("payload_penalty_threshold", 0.95))

    @property
    def turn_buffer_factor(self) -> float:
        return float(self.raw["operations"]["turn_buffer_factor"])

    @property
    def fast_turn_buffer_factor(self) -> float:
        return float(self.raw["operations"]["fast_turn_buffer_factor"])

    def unscheduled_downtime_rate(self, generation: str) -> float:
        """Fraction of the fleet unavailable for unscheduled maintenance/AOG/spares,
        for aircraft of this `AircraftType.generation` -- see cost_params.yaml's
        `operations.unscheduled_downtime_rate` block for why this is per-generation."""
        return float(self.raw["operations"]["unscheduled_downtime_rate"][generation])

    @property
    def target_load_factor(self) -> float:
        return float(self.raw["operations"]["target_load_factor"])

    # -- solver -------------------------------------------------------------
    @property
    def solver_max_seconds(self) -> float:
        return float(self.raw["solver"]["max_seconds"])

    @property
    def solver_num_workers(self) -> int:
        return int(self.raw["solver"]["num_workers"])

    @property
    def solver_relative_gap(self) -> float:
        return float(self.raw["solver"]["relative_gap"])

    def seasonality(self, profile: str, month: int) -> float:
        """Demand multiplier for a seasonality profile in a given month (1-12)."""
        table = self.raw["seasonality"]
        if profile not in table:
            return 1.0
        return float(table[profile][month - 1])

    def charges_per_departure(self, *, domestic: bool, widebody: bool) -> float:
        block = self.raw["charges"]["domestic" if domestic else "international"]
        key = "wide_per_departure_usd" if widebody else "narrow_per_departure_usd"
        return float(block[key])

    @property
    def slot_surcharge_usd(self) -> float:
        return float(self.raw["charges"]["slot_constrained_surcharge_usd"])

    # -- calibrated cost build-up (opt-in) ------------------------------------
    def calibrated_fuel_price(self, *, domestic: bool) -> float:
        prices = self.raw["calibrated"]["fuel_price_usd_per_kg"]
        return float(prices["domestic" if domestic else "international"])

    @property
    def calibrated_crew_cost_factor(self) -> float:
        return float(self.raw["calibrated"]["crew_cost_factor"])

    def calibrated_charges_per_departure(
        self, *, domestic: bool, widebody: bool, mtow_kg: float, sector_km: float
    ) -> float:
        """Landing, handling and en-route navigation for one departure."""
        block = self.raw["calibrated"]["charges"]
        scope = "domestic" if domestic else "international"
        tonnes = mtow_kg / 1000.0
        landing = float(block["landing_per_tonne_usd"][scope]) * tonnes
        handling = float(block["handling_per_departure_usd"][scope]["wide" if widebody else "narrow"])
        en_route = float(block["en_route_per_km_usd"][scope]) * sector_km * (tonnes / 50.0) ** 0.5
        return landing + handling + en_route

    def maintenance_cost(self, generation: str, *, block_hours: float, cycles: int) -> float:
        """Direct maintenance cost of `block_hours` flown over `cycles` landings."""
        rate = self.raw["calibrated"]["maintenance"][generation]
        return float(rate["per_block_hour_usd"]) * block_hours + float(rate["per_cycle_usd"]) * cycles

    def cost_per_pax(self, *, domestic: bool) -> float:
        key = "domestic_cost_per_pax_usd" if domestic else "international_cost_per_pax_usd"
        return float(self.raw["passenger"][key])

    # -- cabins (opt-in) -----------------------------------------------------
    @staticmethod
    def cabin_family(region: str) -> str:
        """Which kind of market a region is, for cabin mix and fare ratios."""
        if region.startswith("domestic"):
            return "domestic"
        return "longhaul" if region.startswith("longhaul") else "regional"

    def cabin_demand_shares(self, region: str, business_mix: float) -> dict[str, float]:
        """Share of a market's passengers wanting each cabin; sums to 1.

        Premium shares scale with the market's business mix; economy is what is left.
        """
        block = self.raw["cabins"]
        base = block["demand_share"][self.cabin_family(region)]
        scale = business_mix / float(block["reference_business_mix"])
        premium = {c: float(s) * scale for c, s in base.items() if c != "economy"}
        total = sum(premium.values())
        if total > 0.6:  # a pathological mix: keep economy the majority cabin
            premium = {c: s * 0.6 / total for c, s in premium.items()}
        return {**premium, "economy": 1.0 - sum(premium.values())}

    def cabin_fares(self, region: str, business_mix: float, blended_fare: float) -> dict[str, float]:
        """Fare by cabin, such that this market's own demand mix blends to
        `blended_fare`."""
        multiples = self.raw["cabins"]["fare_multiple"][self.cabin_family(region)]
        shares = self.cabin_demand_shares(region, business_mix)
        blend = sum(share * float(multiples[c]) for c, share in shares.items())
        economy = blended_fare / blend
        return {c: economy * float(m) for c, m in multiples.items()}

    def cabin_cost_multiple(self, cabin: str) -> float:
        return float(self.raw["cabins"]["cost_multiple"][cabin])

    @property
    def buy_down_recapture(self) -> float:
        return float(self.raw["cabins"]["buy_down_recapture"])

    @property
    def upgrade_recapture(self) -> float:
        return float(self.raw["cabins"]["upgrade_recapture"])

    # -- fare elasticity (opt-in) --------------------------------------------
    @property
    def fare_multipliers(self) -> list[float]:
        return [float(m) for m in self.raw["fare_elasticity"]["fare_multipliers"]]

    @property
    def leisure_elasticity(self) -> float:
        return float(self.raw["fare_elasticity"]["leisure_elasticity"])

    @property
    def business_elasticity(self) -> float:
        return float(self.raw["fare_elasticity"]["business_elasticity"])

    @property
    def fare_elasticity_multiplier_band(self) -> tuple[float, float]:
        lo, hi = self.raw["fare_elasticity"]["multiplier_band"]
        return float(lo), float(hi)

    # -- connections / banking (opt-in) --------------------------------------
    @property
    def connection_capture_rate(self) -> float:
        return float(self.raw["connections"]["capture_rate"])

    @property
    def connection_handling_cost_usd_per_pax(self) -> float:
        return float(self.raw["connections"]["handling_cost_usd_per_pax"])

    @property
    def connection_recapture_rate(self) -> float:
        return float(self.raw["connections"]["recapture_rate"])

    # -- carbon / SAF (opt-in) ------------------------------------------------
    @property
    def co2_per_kg_fuel(self) -> float:
        return float(self.raw["carbon"]["co2_per_kg_fuel"])

    @property
    def carbon_price_usd_per_tonne(self) -> float:
        return float(self.raw["carbon"]["price_usd_per_tonne_co2"])

    @property
    def carbon_priced_countries(self) -> set[str]:
        return set(self.raw["carbon"]["priced_countries"])

    # -- interline (opt-in) ---------------------------------------------------
    @property
    def interline_prorate_usd_per_pax(self) -> float:
        return float(self.raw["interline"]["prorate_usd_per_pax"])

    @property
    def interline_capture_rate(self) -> float:
        return float(self.raw["interline"]["capture_rate"])


@lru_cache(maxsize=1)
def load_params(path: Path | None = None) -> Params:
    """Load and cache the economic parameter set."""
    target = path or COST_PARAMS_FILE
    with open(target, encoding="utf-8") as fh:
        return Params(raw=yaml.safe_load(fh))
