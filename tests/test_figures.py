"""`anos figures`: the README's numbers, measured from a plan."""

from __future__ import annotations

from datetime import date

import pytest

from anos.data.loaders import load_aircraft_types, load_airports
from anos.report.figures import Comparison, plan_figures, render_figures

TARGET = date(2027, 3, 1)
TYPES = load_aircraft_types()
PORTS = load_airports()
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
def plan(solved):
    return solved(TARGET, weekly_frequencies=True, **MODEL)


@pytest.fixture(scope="module")
def figures(plan):
    return plan_figures(plan)


def test_the_headline_adds_up(figures):
    assert figures.revenue - figures.variable_cost == pytest.approx(figures.contribution)
    assert figures.contribution - figures.ownership == pytest.approx(figures.operating_result)
    passenger = figures.revenue - figures.cargo_revenue
    assert 0 < figures.premium_revenue < passenger
    assert figures.premium_share == pytest.approx(figures.premium_revenue / passenger)


def test_the_figures_are_the_plans_own(plan, figures):
    assert figures.operating_result == plan.operating_result_usd
    assert figures.load_factor == plan.network_load_factor
    assert figures.markets_served == plan.markets_served()
    assert figures.markets == len(plan.market_plans)
    assert figures.marginal_aircraft == plan.marginal_aircraft(TYPES)
    assert figures.fullest_route[1] == max(
        mp.load_factor for mp in plan.market_plans if mp.total_frequency
    )


def test_hub_departures_are_counted_against_their_slot_caps(plan, figures):
    assert set(figures.hub_departures) == {"DEL", "BOM"}
    for hub, (used, cap) in figures.hub_departures.items():
        assert cap == PORTS[hub].daily_slot_cap
        assert 0 < used <= cap + 1e-6
        assert used == pytest.approx(
            sum(mp.total_frequency for mp in plan.market_plans if hub in mp.market_id.split("-"))
        )


def test_utilisation_is_a_share_of_each_types_hours(figures):
    assert figures.utilisation
    assert all(0.0 <= share <= 1.0 + 1e-6 for share in figures.utilisation.values())


def test_loss_making_routes_are_listed_worst_first(plan, figures):
    margins = [margin for _, margin in figures.loss_making]
    assert margins == sorted(margins) and all(m < 0 for m in margins)
    assert len(figures.loss_making) == sum(
        1 for mp in plan.market_plans if mp.total_frequency and mp.revenue_usd < mp.cost_usd
    )


def test_less_than_daily_means_three_to_six_round_trips_a_week(figures):
    assert figures.less_than_daily  # weekly planning flies some routes thin
    assert all(3 <= weekly <= 6 for _, weekly in figures.less_than_daily)


def test_every_refuelling_stop_is_a_widebody_at_a_stop_airport(figures):
    assert figures.stops  # the Pakistan closure forces some
    for market_id, code, weekly, stops in figures.stops:
        assert TYPES[code].is_widebody, (market_id, code)
        assert weekly > 0 and stops
        assert set(stops) <= {"CPH", "VIE"}


def test_payload_restricted_nonstops_are_listed_apart_from_the_stops(figures):
    """A sector at the edge of a type's range is flown either with a stop or with
    seats left empty -- never listed as both."""
    assert figures.seats_blocked
    stopping = {(market_id, code) for market_id, code, _, _ in figures.stops}
    for market_id, code, weekly, seats in figures.seats_blocked:
        assert (market_id, code) not in stopping
        assert weekly > 0 and 0 < seats < TYPES[code].seats


def test_the_rendering_carries_every_section(figures):
    text = render_figures(figures)
    for heading in (
        "Per day", "Hubs:", "Fleet:", "One more aircraft:", "Routes below their own variable cost",
        "Routes flown less than daily", "Route-and-type pairs that land to refuel",
        "Flown nonstop with seats left empty",
    ):
        assert heading in text
    assert f"${figures.operating_result / 1e6:,.2f}M" in text
    assert f"{figures.markets_served} of {figures.markets}" in text
    # Comparisons and shocks appear only when they were run.
    assert "switched off" not in text and "Shocks" not in text


def test_comparisons_and_shocks_are_rendered_against_the_plan(figures):
    comparisons = [
        Comparison("as planned", 2_400_000.0, 93, {"A350-900": 12}),
        Comparison("one blended fare", 2_750_000.0, 93, {"A350-900": 19, "B777-300ER": 5}),
    ]
    shocks = [("fuel_up_25pct", "jet fuel price moves +25%", -1_280_000.0)]
    text = render_figures(figures, comparisons, shocks)
    assert "one blended fare" in text and "(+$0.35M)" in text
    assert "A350-900 19/wk  B777-300ER 5/wk" in text
    assert "fuel_up_25pct" in text and "-$1.28M" in text


def test_losses_are_written_with_the_sign_in_front(figures):
    text = render_figures(figures)
    assert "$-" not in text
    worst = figures.loss_making[0][1]
    assert f"-${abs(worst) / 1e3:,.1f}k a day" in text


def test_a_plan_from_the_classic_model_still_has_figures(solved):
    """No cabins, no cargo, no stops, no shadow prices -- and nothing breaks."""
    figures = plan_figures(solved(TARGET))
    assert figures.premium_revenue == 0.0 and figures.cargo_revenue == 0.0
    assert figures.stops == [] and figures.slot_values == {}
    assert figures.less_than_daily == []  # the classic model plans whole days
    assert "Per day" in render_figures(figures)
