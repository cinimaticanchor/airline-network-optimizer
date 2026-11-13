"""The HTML report: self-contained, safe, and showing what the plan actually does."""

from __future__ import annotations

import re
from datetime import date

import pytest

from anos.config import load_params
from anos.costs.economics import economics_for_plan
from anos.data.loaders import load_airports
from anos.optimize.tail_feasibility import check_plan
from anos.report.geo import LAT_NORTH, LAT_SOUTH, MapFrame, densify, land_rings
from anos.report.html_report import cost_breakdown, render_report
from anos.scenarios.engine import Scenario, ScenarioResult, fuel_shock, run_scenario

TARGET = date(2027, 3, 1)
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
    return solved(TARGET, **MODEL)


@pytest.fixture(scope="module")
def doc(plan):
    return render_report(plan, check_plan(plan), [])


@pytest.fixture(scope="module")
def classic_doc(solved):
    classic = solved(TARGET)
    return render_report(classic, check_plan(classic), [])


# -- the map ------------------------------------------------------------------


def test_every_airport_projects_inside_the_map():
    frame = MapFrame(1000.0)
    for port in load_airports().values():
        x, y = frame.project(port.lat, port.lon)
        assert 0.0 <= x <= frame.width and 0.0 <= y <= frame.height, port.iata


def test_the_map_is_centred_on_india():
    frame = MapFrame(1000.0)
    ports = load_airports()
    x_del, _ = frame.project(ports["DEL"].lat, ports["DEL"].lon)
    x_jfk, _ = frame.project(ports["JFK"].lat, ports["JFK"].lon)
    x_sfo, _ = frame.project(ports["SFO"].lat, ports["SFO"].lon)
    assert abs(x_del - frame.width / 2) < 30
    # The seam runs down North America: the east coast is at the left edge and the
    # west coast at the right, so neither is reached by crossing it.
    assert x_jfk < 0.2 * frame.width and x_sfo > 0.8 * frame.width


def test_a_line_across_the_seam_is_cut_not_smeared():
    frame = MapFrame(1000.0)
    within = frame.path([(40.0, 0.0), (40.0, 60.0)], closed=False)
    across = frame.path([(40.0, -90.0), (40.0, -110.0)], closed=False)
    assert within.count("M") == 1
    assert across.count("M") == 2
    # Each piece ends on the map's edge at that latitude, on opposite sides. (The
    # edge is curved: an equal-area map narrows toward the poles.)
    xs = sorted(float(m) for m in re.findall(r"[ML](-?\d+\.\d),", across))
    left_edge, _ = frame._to_pixels(40.0, -180.0)
    right_edge, _ = frame._to_pixels(40.0, 180.0)
    assert xs[0] == pytest.approx(left_edge, abs=0.1)
    assert xs[-1] == pytest.approx(right_edge, abs=0.1)
    assert left_edge + right_edge == pytest.approx(frame.width, abs=0.1)


def test_a_ring_across_the_seam_closes_as_separate_shapes():
    frame = MapFrame(1000.0)
    ring = [(30.0, -110.0), (30.0, -90.0), (50.0, -90.0), (50.0, -110.0), (30.0, -110.0)]
    path = frame.path(ring, closed=True)
    assert path.count("Z") == path.count("M") == 2


def test_land_outlines_load_and_stay_in_range():
    rings = land_rings()
    assert len(rings) > 40
    assert all(-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 for ring in rings for lat, lon in ring)
    assert LAT_SOUTH < 0 < LAT_NORTH


def test_densify_keeps_the_endpoints_and_fills_between():
    ports = load_airports()
    a, b = (ports["DEL"].lat, ports["DEL"].lon), (ports["LHR"].lat, ports["LHR"].lon)
    points = densify([a, b], step_km=200.0)
    assert points[0] == a
    assert points[-1] == pytest.approx(b)
    assert len(points) > 30


# -- the document -------------------------------------------------------------


def test_the_report_fetches_nothing(doc):
    assert doc.startswith("<!doctype html>") and doc.rstrip().endswith("</html>")
    for marker in ("<script src=", 'href="http', "@import", "url(http", "<link ", "<img "):
        assert marker not in doc


def test_every_section_is_present_and_linked(doc):
    for anchor in ("summary", "network", "constraints", "unit-costs", "routes", "feasibility"):
        assert f'id="{anchor}"' in doc
        assert f'href="#{anchor}"' in doc


def test_the_headline_is_the_operating_result(plan, doc):
    assert "Operating result per day" in doc
    assert "not a profit forecast" in doc
    assert f"{plan.operating_result_usd / 1e6:,.2f}M" in doc


def test_the_report_says_how_sure_the_solver_is(plan, doc, classic_doc):
    """The gap the solver actually proved is printed, not just the answer."""
    assert plan.solve_note and "proved within" in plan.solve_note
    assert f"Solved: {plan.solve_note}." in doc
    assert "Solved:" not in classic_doc  # a single solve leaves no note


def test_the_cost_breakdown_reconciles_with_the_result(plan):
    rows = cost_breakdown(plan, economics_for_plan(plan, load_params()))
    assert {label for label, _, _ in rows} >= {"Fuel", "Crew", "Maintenance", "Aircraft ownership"}
    assert all(value >= 0 for _, _, value in rows)
    assert sum(value for _, _, value in rows) == pytest.approx(
        plan.total_revenue_usd - plan.operating_result_usd, rel=1e-6
    )
    assert [v for _, _, v in rows] == sorted((v for _, _, v in rows), reverse=True)


def test_the_map_draws_every_served_route(plan, doc):
    served = sum(1 for p in plan.market_plans if p.total_frequency > 0)
    assert doc.count('class="route"') == served
    assert 'class="land"' in doc
    for code in plan.airspace_closures:
        assert f">{code}</text>" in doc


def test_technical_stops_are_drawn_and_named(plan, doc):
    economics = economics_for_plan(plan, load_params())
    stopping = [
        p.market_id
        for p in plan.market_plans
        if any(economics[(p.market_id, t)].technical_stops for t in p.frequencies)
    ]
    assert stopping, "the default plan flies North America through a technical stop"
    assert doc.count('class="stop"') >= len(stopping)
    assert "Routing through a technical stop" in doc
    assert "stops at" in doc


def test_charts_are_readable_without_hovering(plan, doc):
    """Tooltips enhance; every value they show is also on the page."""
    assert doc.count("data-tip=") > 100
    assert 'tabindex="0"' in doc
    best = max(plan.market_plans, key=lambda p: p.contribution_usd)
    assert f"<b>{best.market_id}</b>" in doc  # the route table carries the map's figures


def test_the_premium_share_of_revenue_is_shown(plan, doc):
    by_class = plan.revenue_by_fare_class()
    premium = 1.0 - by_class["economy"] / sum(by_class.values())
    assert "Premium cabins" in doc
    assert f"{premium:.0%}" in doc
    assert "fares and seats by cabin" in doc


def test_shadow_prices_are_shown_with_their_caveat(plan, doc):
    assert "What one more is worth" in doc
    assert "linear\n    relaxation" in doc or "linear relaxation" in doc
    for iata in plan.slot_values_usd:
        assert f"<b>{iata}</b>" in doc


def test_both_colour_schemes_are_defined(doc):
    assert "prefers-color-scheme: dark" in doc
    assert ':root[data-theme="dark"]' in doc
    assert ':root:where(:not([data-theme="light"]))' in doc


def test_the_benchmark_comparison_is_shown_with_its_caveat(doc):
    assert "IndiGo FY2025" in doc
    assert "publishes no" in doc


def test_the_classic_plan_still_renders(classic_doc):
    assert "Contribution per day" in classic_doc
    assert "classic model" in classic_doc
    assert 'id="unit-costs"' not in classic_doc  # needs the calibrated cost model
    assert 'class="closed"' not in classic_doc  # no airspace in the flat model
    assert 'class="route"' in classic_doc


def test_untrusted_text_cannot_become_markup(plan):
    hostile = Scenario(
        name='"><script>alert(1)</script>',
        description="<img src=x onerror=1> a|b & c",
    )
    result = ScenarioResult(scenario=hostile, plan=plan, baseline=plan)
    page = render_report(plan, check_plan(plan), [result])
    assert "<script>alert(1)" not in page
    assert "<img src=x" not in page
    assert "&lt;img src=x" in page
    # Exactly one script block: the report's own.
    assert page.count("<script>") == 1


# -- the scenario the chart exposed ------------------------------------------


def test_a_fuel_shock_reaches_the_calibrated_cost_model(plan):
    """The calibrated build-up carries its own fuel prices. A fuel scenario that
    moved only the flat price showed no effect at all -- found by reading the chart."""
    result = run_scenario(fuel_shock(25), TARGET, plan, solve_kwargs=MODEL)
    assert result.contribution_delta_usd < -0.15 * plan.operating_result_usd
