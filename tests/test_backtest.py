"""The backtest against the airline's published schedule."""

from __future__ import annotations

import math
from datetime import date

import pytest

from anos.data.fleet_timeline import daily_aircraft_hours, fleet_on
from anos.data.loaders import load_aircraft_types, load_markets
from anos.optimize.fleet_assignment import solve_network
from anos.planning.backtest import (
    bounds_baseline,
    compare,
    fit,
    fit_of_plan,
    load_published_frequencies,
    schedule_load,
    unbounded,
)

MARKETS = load_markets()
SEASON = date(2026, 10, 1)
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
    "demand_uncertainty": True,
    "belly_cargo": True,
    "cabin_revenue": True,
    "weekly_frequencies": True,  # the model `anos backtest` runs
}


# -- the published data -------------------------------------------------------


def test_every_published_route_is_a_modelled_market_with_a_source():
    published = load_published_frequencies()
    known = {m.market_id for m in MARKETS}
    assert len(published) >= 20
    for mid, row in published.items():
        assert mid in known, mid
        assert row.weekly >= 0 and row.source, mid
        assert row.daily == pytest.approx(row.weekly / 7.0)


def test_the_sample_spans_trunk_and_thin_routes():
    daily = [row.daily for row in load_published_frequencies().values()]
    assert max(daily) > 15 and min(daily) < 1


# -- the fit statistics -------------------------------------------------------


def test_a_perfect_match_has_no_error_and_full_correlation():
    perfect = fit([(1.0, 1.0), (3.0, 3.0), (7.0, 7.0)])
    assert perfect.mean_abs_error == 0 and perfect.bias == 0
    assert perfect.correlation == pytest.approx(1.0)
    assert perfect.within_one == perfect.n == 3


def test_fit_measures_error_bias_and_totals():
    result = fit([(1.0, 3.0), (2.0, 2.0), (4.0, 3.0)])
    assert result.mean_abs_error == pytest.approx(1.0)
    assert result.bias == pytest.approx(1 / 3)
    assert result.within_one == 2
    assert (result.published_total, result.model_total) == (7.0, 8.0)


def test_fit_handles_degenerate_inputs():
    assert fit([]).n == 0
    assert math.isnan(fit([(1.0, 2.0), (1.0, 3.0)]).correlation)  # no spread to correlate


def test_unbounded_markets_drop_floors_and_widen_caps():
    for before, after in zip(MARKETS, unbounded(MARKETS), strict=True):
        assert after.min_daily_freq == 0
        assert after.max_daily_freq == max(4, 2 * before.max_daily_freq)
        assert after.base_daily_demand == before.base_daily_demand


# -- the backtest itself ------------------------------------------------------


@pytest.fixture(scope="module")
def free_plan():
    return solve_network(SEASON, markets=unbounded(MARKETS), enforce_min_service=False, **MODEL)


def test_compare_lists_every_published_route(free_plan):
    rows = compare(free_plan)
    assert [mid for mid, _, _ in rows] == list(load_published_frequencies())
    assert all(model >= 0 for _, _, model in rows)


def test_the_model_reproduces_the_published_schedule_without_being_told(free_plan):
    """Floors released and caps doubled: only demand, fares, costs, the fleet and the
    slots decide. Achieved: mean absolute error about 1.04 daily round trips,
    correlation 0.95, 18 or 19 of 26 routes within one daily flight -- the count
    moves by one between plans inside the solver's 0.5% gap, so the floor here sits
    below both."""
    result = fit_of_plan(free_plan)
    assert result.correlation > 0.85
    assert result.mean_abs_error < 1.5
    assert abs(result.bias) < 0.7
    assert result.within_one >= 17
    assert result.model_total == pytest.approx(result.published_total, rel=0.25)


def test_the_bounds_in_the_data_already_predict_the_schedule():
    """The reason the unbounded run is the one that counts: the frequency ranges in
    markets.csv were drawn from public schedules, so their midpoints alone fit."""
    naive = bounds_baseline(MARKETS)
    assert naive.correlation > 0.85
    assert naive.mean_abs_error < 1.5


# -- could the fleet fly the airline's schedule? -------------------------------


def _schedule_load(hours):
    from anos.costs.economics import build_economics, build_performance_model

    economics = build_economics(
        performance=build_performance_model(), month=SEASON.month, fixed_ownership=True,
        calibrated_costs=True, belly_cargo=True,
    )
    return schedule_load(MARKETS, economics, hours, load_aircraft_types())


def test_the_fleet_can_fly_the_airlines_own_schedule():
    """The airline flies its schedule on these routes, and more besides, with this
    fleet. A model that says the fleet cannot has its aircraft too few or too
    unproductive."""
    load = _schedule_load(daily_aircraft_hours(fleet_on(SEASON)))
    assert load["narrow"].round_trips > 200 and load["wide"].round_trips > 20
    assert 0.6 < load["narrow"].share < 0.95
    # Widebodies are tight: the airline cut long haul in 2026 for want of them.
    assert 0.8 < load["wide"].share < 1.1


def test_block_hours_alone_could_not_fly_it():
    """What gave the old capacity accounting away: a round trip is charged its turns
    as well as its flying, and a budget of flying hours alone falls short of the
    schedule the airline demonstrably operates."""
    snapshot = fleet_on(SEASON)
    types = load_aircraft_types()
    block_only = {
        code: count * types[code].max_daily_util_h
        for code, count in snapshot.available.items()
        if count > 0
    }
    load = _schedule_load(block_only)
    assert load["narrow"].share > 1.0 and load["wide"].share > 1.0


def test_every_route_is_given_to_one_body_or_the_other():
    load = _schedule_load(daily_aircraft_hours(fleet_on(SEASON)))
    expected = sum(
        load_published_frequencies()[m.market_id].daily
        if m.market_id in load_published_frequencies()
        else (m.min_daily_freq + m.max_daily_freq) / 2.0
        for m in MARKETS
    )
    assert load["narrow"].round_trips + load["wide"].round_trips <= expected + 1e-9
    assert load["narrow"].round_trips + load["wide"].round_trips > 0.95 * expected
