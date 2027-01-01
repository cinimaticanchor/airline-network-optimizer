"""Route development: demand for routes not flown yet, and what the idle fleet flies."""

from __future__ import annotations

import math
from datetime import date

import pytest

from anos.config import load_params
from anos.data.loaders import load_airports, load_markets
from anos.models import great_circle_km
from anos.planning.route_development import (
    BLOCK_OVERHEAD_H,
    BLOCK_SPEED_KMH,
    MIN_SECTOR_KM,
    candidate_markets,
    develop_routes,
    fit_gravity,
    held_at,
)

PORTS = load_airports()
MARKETS = load_markets()
PAR = load_params()


@pytest.fixture(scope="module")
def gravity():
    return fit_gravity(MARKETS, PORTS)


@pytest.fixture(scope="module")
def candidates(gravity):
    return candidate_markets(MARKETS, PORTS, gravity, min_daily_demand=80.0, limit=120)


# -- the demand model ---------------------------------------------------------------


def test_the_gravity_model_fits_the_markets_it_was_built_on(gravity):
    assert gravity.in_sample_r2 > 0.7
    # ...and says how far off it is on markets it has not seen.
    assert gravity.loo_log_error > 0
    assert gravity.typical_error_factor == pytest.approx(math.exp(gravity.loo_log_error))
    assert gravity.typical_error_factor < 2.5


def test_demand_does_not_depend_on_which_end_is_called_the_origin(gravity):
    km = great_circle_km(PORTS["CCU"].lat, PORTS["CCU"].lon, PORTS["MAA"].lat, PORTS["MAA"].lon)
    assert gravity.demand("CCU", "MAA", km, False) == pytest.approx(gravity.demand("MAA", "CCU", km, False))


def test_a_busier_airport_generates_more_demand(gravity):
    """Delhi appears in more markets, with more traffic, than Indore."""
    assert gravity.airport_effect["DEL"] > gravity.airport_effect["IDR"]
    km = 1000.0
    assert gravity.demand("DEL", "PNQ", km, False) > gravity.demand("IDR", "PNQ", km, False)


def test_fares_rise_with_distance_and_crossing_a_border(gravity):
    assert gravity.fare(2000, False) > gravity.fare(800, False)
    assert gravity.fare(2000, True) > gravity.fare(2000, False)


def test_the_model_recovers_known_markets_roughly(gravity):
    """In sample, most known markets come back within a factor of two."""
    close = 0
    for m in MARKETS:
        o, d = PORTS[m.origin], PORTS[m.destination]
        km = great_circle_km(o.lat, o.lon, d.lat, d.lon)
        predicted = gravity.demand(m.origin, m.destination, km, not (o.is_domestic and d.is_domestic))
        close += 0.5 <= predicted / m.base_daily_demand <= 2.0
    assert close >= 0.9 * len(MARKETS)


# -- candidates -------------------------------------------------------------------------


def test_candidates_are_new_routes_from_india(candidates):
    existing = {frozenset((m.origin, m.destination)) for m in MARKETS}
    assert 0 < len(candidates) <= 120
    for c in candidates:
        assert frozenset((c.origin, c.destination)) not in existing
        assert PORTS[c.origin].is_domestic  # the Indian end first; no fifth freedoms
        o, d = PORTS[c.origin], PORTS[c.destination]
        assert great_circle_km(o.lat, o.lon, d.lat, d.lon) >= MIN_SECTOR_KM
        assert c.min_daily_freq == 0 and not c.strategic
        assert c.base_daily_demand >= 80.0


def test_candidates_earn_most_for_an_hour_of_aircraft_time_first(candidates):
    """Aircraft time is what the plan runs out of, so the candidates kept are those
    whose demand times fare, over a round trip's block time, is largest."""
    def per_hour(c):
        o, d = PORTS[c.origin], PORTS[c.destination]
        km = great_circle_km(o.lat, o.lon, d.lat, d.lon)
        return c.base_daily_demand * c.avg_fare_usd / (BLOCK_OVERHEAD_H + km / BLOCK_SPEED_KMH)

    rates = [per_hour(c) for c in candidates]
    assert rates == sorted(rates, reverse=True)


def test_every_candidate_can_be_costed_and_priced(candidates):
    """Regions and seasonality borrowed from existing markets are ones the
    parameters know."""
    for c in candidates:
        assert PAR.cabin_demand_shares(c.region, c.business_mix)
        assert 0.0 < PAR.seasonality(c.seasonality_profile, 3) < 3.0
        assert c.avg_fare_usd > 0 and 0 <= c.business_mix <= 1 and 0 <= c.competition_index <= 1


def test_holding_a_plan_raises_floors_and_never_lowers_them(solved):
    plan = solved(date(2027, 3, 1))
    held = {m.market_id: m for m in held_at(MARKETS, plan)}
    flown = {mp.market_id: mp.total_frequency for mp in plan.market_plans}
    for m in MARKETS:
        assert held[m.market_id].min_daily_freq >= m.min_daily_freq
        assert held[m.market_id].min_daily_freq >= flown.get(m.market_id, 0.0)


# -- the plan, on a small network -----------------------------------------------------------

SMALL = ("DEL-BOM", "DEL-BLR", "DEL-MAA", "DEL-CCU", "BOM-BLR", "DEL-DXB", "BOM-DXB", "DEL-LHR")
MODEL = {
    "mission_performance": True, "soft_service_floors": True, "fixed_ownership": True,
    "calibrated_costs": True, "demand_uncertainty": True, "weekly_frequencies": True,
}


@pytest.fixture(scope="module")
def development():
    return develop_routes(
        date(2027, 3, 1), model=MODEL, limit=15,
        markets=[m for m in MARKETS if m.market_id in SMALL],
    )


def test_nothing_is_cut(development):
    before = {mp.market_id: mp.total_frequency for mp in development.base.market_plans}
    after = {mp.market_id: mp.total_frequency for mp in development.grown.market_plans}
    for market_id, frequency in before.items():
        assert after[market_id] >= frequency - 1e-6, market_id


def test_new_routes_put_the_idle_fleet_to_work(development):
    assert development.new_routes
    assert development.grown.operating_result_usd > development.base.operating_result_usd
    used = sum(development.grown.fleet_used.values())
    assert used > sum(development.base.fleet_used.values())


def test_robust_routes_are_opened_in_both_runs(development):
    opened = {r.market_id for r in development.new_routes}
    cautious = {mp.market_id for mp in development.cautious.market_plans if mp.total_frequency > 0}
    assert development.robust == opened & cautious
    # Winning less of their demand, new routes cannot earn more.
    assert development.cautious.operating_result_usd <= development.grown.operating_result_usd * (
        1 + 2 * PAR.solver_relative_gap
    )
