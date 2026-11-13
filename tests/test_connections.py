"""One-stop itineraries through a hub, sold by the fleet decision alongside cabins,
varying demand, cargo and weekly planning."""

from __future__ import annotations

from datetime import date

import pytest

from anos.config import load_params
from anos.costs.economics import build_economics, build_performance_model
from anos.data.fleet_timeline import daily_aircraft_hours, fleet_on
from anos.data.loaders import load_aircraft_types, load_airports, load_markets
from anos.forecast.demand import effective_demand
from anos.optimize.fleet_decision import Connection, decide_fleet

TARGET = date(2027, 3, 1)
PAR = load_params()
TYPES = load_aircraft_types()
PORTS = load_airports()
MARKETS = load_markets()
HUBS = ["DEL", "BOM"]
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
    "demand_uncertainty": True,
    "belly_cargo": True,
    "cabin_revenue": True,
    "weekly_frequencies": True,
}


# -- the programme -------------------------------------------------------------------

SMALL = ("DEL-MAA", "DEL-LHR", "MAA-LHR")


def _spec(connections, *, by_cabin=False):
    economics = build_economics(
        [m for m in MARKETS if m.market_id in SMALL],
        performance=build_performance_model(), month=3, fixed_ownership=True,
        calibrated_costs=True,
    )
    flyable = {m for (m, _t) in economics}
    markets = [m for m in MARKETS if m.market_id in SMALL]
    return {
        "markets": markets,
        "economics": economics,
        "types": TYPES,
        "airports": PORTS,
        "params": PAR,
        "demand_at": lambda market, daily: effective_demand(market, daily, 3, PAR),
        "floors": {m.market_id: 0 for m in markets if m.market_id in flyable},
        "hours_available": daily_aircraft_hours(fleet_on(TARGET, params=PAR)),
        "demand_uncertainty": True,
        "by_cabin": by_cabin,
        "weekly": True,
        "connections": connections,
    }


def _through_delhi(cap=150.0, fare=700.0, cost=40.0):
    return Connection(
        connection_id="MAA-DEL-LHR", market_id="MAA-LHR", legs=("DEL-MAA", "DEL-LHR"),
        cap=cap, fare_usd=fare, cost_usd=cost,
    )


@pytest.mark.parametrize("by_cabin", [False, True])
def test_a_paying_connection_is_sold_and_rides_both_legs(by_cabin):
    decision, _ = decide_fleet(**_spec([_through_delhi()], by_cabin=by_cabin))
    sold = decision.connecting["MAA-DEL-LHR"]
    assert 0 < sold <= 150.0 + 1e-6
    # Both legs are flown to carry them.
    flown = {m for (m, _t), trips in decision.weekly_trips.items() if trips > 0}
    assert {"DEL-MAA", "DEL-LHR"} <= flown


def test_a_connection_that_loses_money_carries_nobody():
    decision, _ = decide_fleet(**_spec([_through_delhi(fare=10.0, cost=40.0)]))
    assert decision.connecting["MAA-DEL-LHR"] == pytest.approx(0.0, abs=1e-6)


def test_a_connection_needs_both_legs_in_the_plan():
    """A leg the plan cannot fly means no connection at all, not a free ride."""
    stray = Connection(
        connection_id="MAA-DEL-XXX", market_id="MAA-LHR", legs=("DEL-MAA", "DEL-NOWHERE"),
        cap=100.0, fare_usd=700.0, cost_usd=40.0,
    )
    decision, _ = decide_fleet(**_spec([stray]))
    assert "MAA-DEL-XXX" not in decision.connecting


def test_connecting_and_nonstop_together_stay_within_the_markets_demand():
    """MAA-LHR can be flown nonstop too. However many seats there are, the market's
    nonstop and one-stop passengers together are its demand at its best schedule."""
    spec = _spec([_through_delhi(cap=10_000.0)])
    decision, _ = decide_fleet(**spec)
    market = next(m for m in MARKETS if m.market_id == "MAA-LHR")
    best = max(effective_demand(market, k / 7, 3, PAR) for k in range(1, 7 * market.max_daily_freq + 1))
    nonstop = decision.passengers.get(("MAA-LHR", "all", "all"), 0.0)
    assert nonstop + decision.connecting["MAA-DEL-LHR"] <= best + 1e-6


# -- in the full network ---------------------------------------------------------------


@pytest.fixture(scope="module")
def base(solved):
    return solved(TARGET, **MODEL)


@pytest.fixture(scope="module")
def connected(solved):
    return solved(TARGET, enable_connections=True, hubs=HUBS, **MODEL)


def test_connections_are_sold_and_recorded(connected):
    assert "branch-and-cut" in connected.solve_note
    assert connected.connections_used
    for mid in connected.connections_used:
        mp = next(p for p in connected.market_plans if p.market_id == mid)
        assert mp.connecting_pax_carried > 0
        # Connected through a hub it does not itself touch (Mumbai-London through Delhi).
        assert any(hub not in mid.split("-") for hub in HUBS)


def test_reported_totals_still_reconcile_with_the_objective(connected):
    assert connected.total_contribution_usd == pytest.approx(connected.objective_usd, rel=2e-3)


def test_cabin_revenue_still_sums_to_passenger_revenue(connected):
    passenger = connected.total_revenue_usd - connected.total_cargo_revenue_usd
    assert sum(connected.revenue_by_fare_class().values()) == pytest.approx(passenger, rel=1e-6)


def test_no_flight_carries_more_people_than_it_has_seats(connected):
    through = sum(p.through_pax for p in connected.market_plans)
    assert through == pytest.approx(2 * sum(p.connecting_pax_carried for p in connected.market_plans))
    for mp in connected.market_plans:
        if mp.total_frequency:
            assert mp.pax_carried + mp.through_pax <= mp.seats_offered + 1e-6, mp.market_id
            # Riding through is part of the demand for the seats: nothing flies full.
            assert mp.load_factor < 0.999, mp.market_id


def test_connections_can_only_help(base, connected):
    assert connected.total_contribution_usd >= base.total_contribution_usd * (
        1 - 2 * PAR.solver_relative_gap
    )


def test_feed_fills_the_trunk(base, connected):
    """The reason a hub carrier flies its trunk as often as it does: the flights also
    carry people going further."""
    def trunk(plan):
        return next(p for p in plan.market_plans if p.market_id == "DEL-BOM")

    assert trunk(connected).through_pax > 0
    assert trunk(connected).total_frequency > trunk(base).total_frequency


def test_passenger_journeys_count_the_one_stop_ones(connected):
    assert connected.total_pax == pytest.approx(
        sum(p.pax_carried + p.connecting_pax_carried for p in connected.market_plans)
    )


def test_a_scenario_re_solve_keeps_the_connections(connected):
    kwargs = connected.model_kwargs()
    assert kwargs["enable_connections"] is True and kwargs["hubs"] == HUBS


def test_the_figures_report_the_one_stop_traffic(connected):
    from anos.report.figures import plan_figures, render_figures

    figures = plan_figures(connected)
    assert figures.connection_hubs == tuple(HUBS)
    assert figures.one_stop and all(pax > 0 for _, pax in figures.one_stop)
    assert "One-stop through DEL, BOM" in render_figures(figures)
