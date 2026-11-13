"""Belly cargo: capacity from the mission model, and its effect on the plan."""

from __future__ import annotations

from datetime import date

import pytest

from anos.costs.cargo import (
    NO_CARGO,
    cargo_economics,
    load_cargo_config,
    volume_capacity_kg,
    yield_for_region,
)
from anos.costs.economics import build_economics, build_performance_model, leg_economics
from anos.data.loaders import load_aircraft_types, load_markets

TARGET = date(2027, 3, 1)
TYPES = load_aircraft_types()
MARKETS = {m.market_id: m for m in load_markets()}
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
    "demand_uncertainty": True,
}


def _econ(closures=None, **kwargs):
    return build_economics(
        performance=build_performance_model(closures), month=3, fixed_ownership=True,
        calibrated_costs=True, **kwargs,
    )


# -- the commercial side -----------------------------------------------------


def test_every_fleet_type_has_a_hold_volume():
    assert set(load_cargo_config()["hold_volume_m3"]) == set(TYPES)


def test_every_market_region_has_a_yield():
    for market in MARKETS.values():
        assert yield_for_region(market.region) > 0, market.region
    assert yield_for_region("domestic_trunk") == yield_for_region("domestic_regional")
    assert yield_for_region("longhaul_americas") > yield_for_region("gulf") > yield_for_region("domestic")


def test_bags_take_hold_space_before_freight_does():
    empty_cabin = volume_capacity_kg("B787-9", 0)
    full_cabin = volume_capacity_kg("B787-9", TYPES["B787-9"].seats)
    assert empty_cabin > full_cabin > 0
    # A narrowbody's hold is mostly bags.
    assert volume_capacity_kg("A320neo", 180) < 0.2 * full_cabin


def _cargo(weight=(20_000.0, 20_000.0), fuel=(0.3, 0.2), region="longhaul_europe", code="B787-9"):
    return cargo_economics(
        type_code=code, region=region, seats=TYPES[code].seats, passenger_load_factor=0.82,
        weight_capacity_kg=weight, marginal_fuel_kg_per_kg=fuel,
    )


def test_cargo_is_capped_by_the_smaller_of_weight_and_volume():
    fill = load_cargo_config()["load_factor"]
    volume = volume_capacity_kg("B787-9", TYPES["B787-9"].seats * 0.82)

    cubed_out = _cargo(weight=(50_000.0, 50_000.0))
    assert cubed_out.kg_carried == pytest.approx(2 * volume * fill)

    weighed_out = _cargo(weight=(3_000.0, 5_000.0))
    assert weighed_out.kg_carried == pytest.approx((3_000 + 5_000) * fill)


def test_each_direction_is_limited_separately():
    """A sector payload-restricted one way still carries freight the other way."""
    one_way = _cargo(weight=(0.0, 20_000.0))
    both_ways = _cargo(weight=(20_000.0, 20_000.0))
    assert 0 < one_way.kg_carried == pytest.approx(both_ways.kg_carried / 2)


def test_carrying_cargo_costs_handling_and_fuel():
    cargo = _cargo()
    assert cargo.handling_usd > 0 and cargo.fuel_kg > 0
    assert cargo.contribution_usd(0.82) == pytest.approx(
        cargo.revenue_usd - cargo.handling_usd - 0.82 * cargo.fuel_kg
    )
    assert cargo.contribution_usd(0.82) < cargo.revenue_usd


def test_no_capacity_means_no_cargo():
    assert _cargo(weight=(0.0, 0.0)).kg_carried == 0.0
    assert NO_CARGO.contribution_usd(1.0) == 0.0


# -- capacity from the mission model -----------------------------------------


def test_cargo_needs_the_mission_model():
    with pytest.raises(ValueError, match="mission-performance"):
        leg_economics(MARKETS["DEL-LHR"], TYPES["B787-9"], belly_cargo=True)


def test_cargo_is_off_by_default():
    econ = _econ()[("DEL-LHR", "B787-9")]
    assert econ.cargo_contribution_usd == 0.0
    assert econ.cargo.kg_carried == 0.0


def test_widebodies_carry_tonnes_and_narrowbodies_carry_little():
    econ = _econ(belly_cargo=True)
    wide = econ[("DEL-SIN", "B787-9")].cargo.kg_carried
    narrow = econ[("DEL-SIN", "A321neo")].cargo.kg_carried
    assert wide > 15_000
    # A three-class A321neo leaves more hold free than a dense one, but it is still
    # a fraction of what a widebody carries.
    assert 0 < narrow < 0.35 * wide


def test_a_payload_restricted_sector_has_almost_nothing_left_for_freight():
    """Delhi-New York blocks seats westbound under the Pakistan closure. An aircraft
    short of payload for passengers has none for cargo that way."""
    econ = _econ(belly_cargo=True)
    restricted = econ[("DEL-JFK", "A350-900")]
    unrestricted = econ[("DEL-LHR", "A350-900")]
    assert restricted.seats_blocked > 0
    assert restricted.cargo.kg_carried < 0.25 * unrestricted.cargo.kg_carried


def test_cargo_fuel_is_dearer_on_longer_sectors():
    perf = build_performance_model()
    ac = TYPES["B787-9"]
    short = perf.sector(MARKETS["DEL-DXB"], ac, 3).outbound.marginal_fuel_kg_per_kg
    long = perf.sector(MARKETS["DEL-LHR"], ac, 3).outbound.marginal_fuel_kg_per_kg
    assert 0 < short < long < 1.0


def test_cargo_matters_on_long_haul_and_barely_on_domestic():
    econ = _econ(belly_cargo=True)
    long_haul = econ[("DEL-LHR", "B787-9")]
    domestic = econ[("DEL-BOM", "A320neo")]
    assert long_haul.cargo_contribution_usd / long_haul.cost_per_round_trip_usd > 0.10
    assert domestic.cargo_contribution_usd / domestic.cost_per_round_trip_usd < 0.02


# -- in the solver -----------------------------------------------------------


@pytest.fixture(scope="module")
def without_cargo(solved):
    return solved(TARGET, **MODEL)


@pytest.fixture(scope="module")
def with_cargo(solved):
    return solved(TARGET, belly_cargo=True, **MODEL)


def test_cargo_is_recorded_on_the_plan(without_cargo, with_cargo):
    assert not without_cargo.belly_cargo and without_cargo.total_cargo_revenue_usd == 0.0
    assert with_cargo.belly_cargo
    assert with_cargo.model_kwargs()["belly_cargo"] is True
    assert with_cargo.total_cargo_kg > 100_000


def test_cargo_can_only_help(without_cargo, with_cargo):
    assert with_cargo.total_contribution_usd >= without_cargo.total_contribution_usd * 0.995


def test_cargo_is_a_realistic_share_of_revenue(with_cargo):
    """Freight is a low-teens share of a long-haul network's revenue, single digits
    across a mixed one."""
    share = with_cargo.total_cargo_revenue_usd / with_cargo.total_revenue_usd
    assert 0.02 < share < 0.15


def test_reported_totals_still_reconcile_with_the_objective(with_cargo):
    assert with_cargo.total_contribution_usd == pytest.approx(with_cargo.objective_usd, rel=2e-3)


def test_cargo_revenue_sits_inside_market_revenue(with_cargo):
    for mp in with_cargo.market_plans:
        assert 0.0 <= mp.cargo_revenue_usd <= mp.revenue_usd + 1e-6
