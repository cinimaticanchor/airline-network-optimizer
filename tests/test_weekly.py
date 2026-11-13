"""Planning in round trips a week rather than a day."""

from __future__ import annotations

from datetime import date

import pytest

from anos.config import load_params
from anos.data.loaders import load_markets
from anos.models import format_frequency
from anos.optimize.fleet_assignment import solve_network
from anos.optimize.tail_feasibility import check_plan
from anos.report.html_report import render_report

TARGET = date(2027, 3, 1)
PAR = load_params()
MARKETS = {m.market_id: m for m in load_markets()}
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
    "demand_uncertainty": True,
    "belly_cargo": True,
    "cabin_revenue": True,
}


@pytest.fixture(scope="module")
def daily(solved):
    return solved(TARGET, **MODEL)


@pytest.fixture(scope="module")
def weekly(solved):
    return solved(TARGET, weekly_frequencies=True, **MODEL)


def test_frequencies_are_written_the_way_a_planner_writes_them():
    assert format_frequency(3, weekly=False) == "3"
    assert format_frequency(4 / 7, weekly=True) == "4/wk"
    assert format_frequency(2.0, weekly=True) == "14/wk"


def test_daily_planning_is_still_the_default(daily):
    assert not daily.weekly_frequencies
    assert "weekly_frequencies" not in daily.model_kwargs()
    for mp in daily.market_plans:
        assert all(float(n).is_integer() for n in mp.frequencies.values()), mp.market_id


def test_weekly_plans_are_whole_round_trips_a_week(weekly):
    assert weekly.weekly_frequencies and weekly.model_kwargs()["weekly_frequencies"] is True
    assert weekly.solver_status == "OPTIMAL"
    for mp in weekly.market_plans:
        for code, n in mp.frequencies.items():
            assert n * 7 == pytest.approx(round(n * 7), abs=1e-6), (mp.market_id, code)


def test_no_type_flies_a_route_as_a_stray_rotation(weekly):
    """Flown at all, a type flies a route a workable number of times a week."""
    patterns = [round(n * 7) for mp in weekly.market_plans for n in mp.frequencies.values()]
    assert min(patterns) >= PAR.minimum_weekly_pattern


def test_some_routes_fly_less_than_daily(weekly):
    thin = [mp for mp in weekly.market_plans if 0 < mp.total_frequency < 1]
    assert thin
    assert all(round(mp.total_frequency * 7) >= PAR.minimum_weekly_pattern for mp in thin)


def test_weekly_planning_serves_routes_daily_planning_drops(daily, weekly):
    assert weekly.markets_served() > daily.markets_served()


def test_more_freedom_cannot_make_the_plan_worse(daily, weekly):
    """Every daily plan is also a weekly plan, so the weekly optimum cannot be lower
    by more than the solver's gap."""
    assert weekly.total_contribution_usd >= daily.total_contribution_usd * (
        1 - 2 * PAR.solver_relative_gap
    )


def test_weekly_plans_respect_hours_caps_and_floors(weekly):
    for code, used in weekly.fleet_used.items():
        assert used <= weekly.fleet_available[code] + 1e-6
    for mp in weekly.market_plans:
        market = MARKETS[mp.market_id]
        assert mp.total_frequency <= market.max_daily_freq + 1e-6
        if mp.market_id not in weekly.unmet_floors:
            assert mp.total_frequency >= market.min_daily_freq - 1e-6
        assert mp.pax_carried <= mp.seats_offered + 1e-4


def test_reported_totals_equal_the_objective(weekly):
    assert weekly.total_contribution_usd == pytest.approx(weekly.objective_usd, rel=1e-6)


def test_weekly_planning_cannot_be_combined_with_daily_extensions():
    with pytest.raises(ValueError, match="weekly_frequencies"):
        solve_network(TARGET, weekly_frequencies=True, enable_rotations=True, hubs=["DEL"],
                      rotation_squad=["DEL-IXM"])
    with pytest.raises(ValueError, match="weekly_frequencies"):
        solve_network(TARGET, weekly_frequencies=True, enable_fare_elasticity=True)


def test_weekly_planning_works_on_its_own():
    plan = solve_network(TARGET, weekly_frequencies=True)
    assert plan.weekly_frequencies and "branch-and-cut" in plan.solve_note
    assert plan.markets_served() > 60


def test_feasibility_and_report_handle_weekly_patterns(weekly):
    report = check_plan(weekly)
    assert not [f for f in report.blockers if f.category in ("slots", "utilisation")]
    doc = render_report(weekly, report, [])
    assert "/wk" in doc and "planned in round trips a week" in doc
    assert "round trips a week:" in doc  # the map's read-out
