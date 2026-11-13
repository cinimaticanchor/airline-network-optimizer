"""Cabins: the airline's seat layouts, cabin fares, and the fleet they imply."""

from __future__ import annotations

import copy
from datetime import date

import pytest

from anos.config import load_params
from anos.data.fleet_timeline import fleet_on
from anos.data.loaders import (
    CABIN_ORDER,
    load_aircraft_types,
    load_markets,
    validate_reference_data,
)
from anos.optimize.fleet_assignment import InfeasibleNetworkError, solve_network
from anos.optimize.fleet_decision import sellable_by_cabin

TARGET = date(2027, 3, 1)
TYPES = load_aircraft_types()
MARKETS = {m.market_id: m for m in load_markets()}
PAR = load_params()
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
    "demand_uncertainty": True,
    "belly_cargo": True,
}


# -- seat layouts -------------------------------------------------------------


def test_reference_data_is_consistent():
    assert validate_reference_data() == []


def test_every_type_has_a_layout_that_adds_up():
    for code, ac in TYPES.items():
        assert sum(ac.cabin_seats.values()) == ac.seats, code
        assert set(ac.cabin_seats) <= set(CABIN_ORDER), code
        assert ac.cabin_seats.get("economy", 0) > 0, code


def test_layouts_are_the_airlines_own_not_generic_ones():
    """An A321neo here is Air India's three-class 188 seats, not a 220-seat
    single-class low-cost layout."""
    assert TYPES["A321neo"].cabin_seats == {"business": 12, "premium_economy": 24, "economy": 152}
    assert TYPES["A320neo"].seats == 164
    assert TYPES["A350-900"].cabin_seats == {"business": 28, "premium_economy": 24, "economy": 264}
    assert TYPES["B777-300ER"].cabin_seats["first"] == 4
    assert TYPES["B787-8"].seats == 250


def test_cabins_are_listed_front_to_back():
    for ac in TYPES.values():
        order = [CABIN_ORDER.index(c) for c in dict(ac.cabins)]
        assert order == sorted(order)


def test_blocked_seats_come_out_of_economy_first():
    ac = TYPES["A350-900"]
    restricted = sellable_by_cabin(ac, ac.seats - 60)
    assert restricted["business"] == 28 and restricted["premium_economy"] == 24
    assert restricted["economy"] == 264 - 60
    assert sum(sellable_by_cabin(ac, ac.seats).values()) == ac.seats
    # A restriction deeper than the economy cabin starts on the next one up.
    deep = sellable_by_cabin(ac, 40)
    assert deep["economy"] == 0 and deep["premium_economy"] == 12 and deep["business"] == 28


# -- cabin demand and fares ---------------------------------------------------


@pytest.mark.parametrize("market_id", ["DEL-LHR", "DEL-BOM", "BOM-GOX", "DEL-DXB", "DEL-JFK"])
def test_cabin_fares_blend_back_to_the_market_fare(market_id):
    m = MARKETS[market_id]
    shares = PAR.cabin_demand_shares(m.region, m.business_mix)
    fares = PAR.cabin_fares(m.region, m.business_mix, m.avg_fare_usd)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert sum(shares[c] * fares[c] for c in shares) == pytest.approx(m.avg_fare_usd)
    assert fares["business"] > fares["premium_economy"] > fares["economy"] > 0


def test_a_business_trunk_has_more_premium_demand_than_a_leisure_route():
    trunk, leisure = MARKETS["DEL-BOM"], MARKETS["BOM-GOX"]
    assert trunk.business_mix > leisure.business_mix
    premium = {
        m.market_id: 1.0 - PAR.cabin_demand_shares(m.region, m.business_mix)["economy"]
        for m in (trunk, leisure)
    }
    assert premium["DEL-BOM"] > 2 * premium["BOM-GOX"]


def test_first_class_is_only_demanded_on_long_haul():
    assert "first" in PAR.cabin_demand_shares("longhaul_europe", 0.45)
    assert "first" not in PAR.cabin_demand_shares("domestic_trunk", 0.45)
    assert "first" not in PAR.cabin_demand_shares("gulf", 0.45)


# -- the solve ----------------------------------------------------------------


@pytest.fixture(scope="module")
def blended(solved):
    return solved(TARGET, **MODEL)


@pytest.fixture(scope="module")
def cabins(solved):
    return solved(TARGET, cabin_revenue=True, **MODEL)


def test_cabins_are_off_by_default(blended):
    assert not blended.cabin_revenue
    assert blended.revenue_by_fare_class() == {}
    assert "cabin_revenue" not in blended.model_kwargs()


def test_the_cabin_plan_records_how_it_was_solved(cabins):
    assert cabins.cabin_revenue
    assert cabins.model_kwargs()["cabin_revenue"] is True
    assert cabins.solver_status == "OPTIMAL"
    assert "branch-and-cut" in cabins.solve_note


def test_passengers_fit_the_cabins_they_sit_in(cabins):
    for mp in cabins.market_plans:
        if mp.total_frequency == 0:
            continue
        seats = {c: 0 for c in CABIN_ORDER}
        for code, n in mp.frequencies.items():
            for cabin, count in TYPES[code].cabin_seats.items():
                seats[cabin] += count * n
        for cabin, pax in mp.cabin_pax.items():
            assert pax <= seats[cabin] + 1e-6, (mp.market_id, cabin)
        assert sum(mp.cabin_pax.values()) == pytest.approx(mp.pax_carried, abs=1e-6)


def test_no_cabin_flies_full_once_demand_varies(cabins):
    """Passengers who move cabin join the demand for the one they move to; they do
    not top it up to the last seat. Even a slot-starved trunk, with far more demand
    than it has seats for, stays a little short of full."""
    fullest = 0.0
    for mp in cabins.market_plans:
        if mp.total_frequency == 0:
            continue
        seats = {c: 0 for c in CABIN_ORDER}
        for code, n in mp.frequencies.items():
            for cabin, count in TYPES[code].cabin_seats.items():
                seats[cabin] += count * n
        for cabin, pax in mp.cabin_pax.items():
            if seats[cabin] > 0:
                fullest = max(fullest, pax / seats[cabin])
                assert pax <= 0.995 * seats[cabin], (mp.market_id, cabin)
    # ...but a trunk that could fill its seats twice over does come close.
    assert fullest > 0.95


def test_premium_cabins_earn_a_full_service_share_of_revenue(cabins):
    by_class = cabins.revenue_by_fare_class()
    passenger = sum(by_class.values())
    premium = 1.0 - by_class["economy"] / passenger
    # A few percent of passengers paying several times the economy fare.
    assert 0.18 < premium < 0.40
    assert by_class["business"] > by_class["premium_economy"] > by_class.get("first", 0.0) > 0


def test_cabin_revenue_sums_to_passenger_revenue(cabins):
    for mp in cabins.market_plans:
        assert sum(mp.cabin_revenue_usd.values()) == pytest.approx(
            mp.revenue_usd - mp.cargo_revenue_usd, rel=1e-9, abs=1e-6
        )


def test_reported_totals_reconcile_with_the_objective(cabins):
    assert cabins.total_contribution_usd == pytest.approx(cabins.objective_usd, rel=2e-3)


def test_the_cabin_plan_respects_fleet_hours_and_floors(cabins):
    for code, used in cabins.fleet_used.items():
        assert used <= cabins.fleet_available[code] + 0.05
    flown = {p.market_id: p.total_frequency for p in cabins.market_plans}
    for market in MARKETS.values():
        if market.market_id in flown:
            assert flown[market.market_id] >= market.min_daily_freq, market.market_id


def test_the_cabin_solve_is_repeatable(cabins):
    again = solve_network(TARGET, cabin_revenue=True, **MODEL)
    assert again.total_contribution_usd == pytest.approx(cabins.total_contribution_usd, rel=0.006)


def test_cabins_cannot_be_combined_with_blended_fare_extensions():
    """Connections can: the fleet decision carries them (tests/test_connections.py).
    Recapture onto a connection cannot."""
    for flag in (
        {"enable_fare_elasticity": True},
        {"enable_rotations": True, "hubs": ["DEL"], "rotation_squad": ["DEL-IXM"]},
        {"enable_interline": True},
        {"enable_connections": True, "enable_recapture": True, "hubs": ["DEL"]},
    ):
        with pytest.raises(ValueError, match="cabin_revenue"):
            solve_network(TARGET, cabin_revenue=True, **flag)


def test_cabins_work_on_the_flat_model_too():
    plan = solve_network(TARGET, cabin_revenue=True)
    assert plan.cabin_revenue and not plan.mission_performance
    assert plan.markets_served() > 60


# -- service floors through the cabin solve -----------------------------------


def _scarce_widebody_fleet():
    snapshot = copy.deepcopy(fleet_on(TARGET))
    for code in snapshot.available:
        if TYPES[code].body == "wide":
            snapshot.available[code] = 0.0
    snapshot.available["A350-900"] = 4.0
    return snapshot


def test_unmeetable_floors_are_named_under_the_cabin_model_too():
    soft = solve_network(
        TARGET, cabin_revenue=True, mission_performance=True, soft_service_floors=True,
        fleet=_scarce_widebody_fleet(),
    )
    assert soft.unmet_floors and soft.cabin_revenue
    with pytest.raises(InfeasibleNetworkError) as excinfo:
        solve_network(
            TARGET, cabin_revenue=True, mission_performance=True, fleet=_scarce_widebody_fleet()
        )
    assert excinfo.value.unmet_floors == soft.unmet_floors
    # Strategic long-haul keeps whatever widebody hours there are.
    flown = {p.market_id: p.total_frequency for p in soft.market_plans}
    assert flown.get("BOM-LHR", 0) + flown.get("DEL-LHR", 0) > 0
