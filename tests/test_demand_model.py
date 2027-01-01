"""Demand for routes not flown today: DGCA market size times the airline's share."""

from __future__ import annotations

import math

import numpy as np
import pytest

from anos.data.loaders import load_airports, load_markets
from anos.planning.demand_model import (
    MIN_SCHEDULED,
    _ppml,
    compare_with_gravity,
    fit_size_model,
    fit_traffic_model,
    foreign_regions,
    load_city_pair_traffic,
    load_dgca_cities,
    region_of,
    unsteady_pairs,
)
from anos.planning.route_development import candidate_markets, fit_gravity

PORTS = load_airports()
MARKETS = load_markets()


@pytest.fixture(scope="module")
def model():
    return fit_traffic_model(MARKETS, PORTS, fit_gravity(MARKETS, PORTS))


# -- the data --------------------------------------------------------------------------------


def test_every_airport_has_a_dgca_city():
    cities = load_dgca_cities()
    assert set(PORTS) <= set(cities)
    # Heathrow and Gatwick report as one London market.
    assert cities["LHR"] == cities["LGW"] == "LONDON"


def test_traffic_is_passengers_each_way_a_day():
    traffic = load_city_pair_traffic()
    delhi_mumbai = traffic[frozenset(("DELHI", "MUMBAI"))]
    # The busiest domestic pair: several thousand a day each way, all airlines.
    assert 5_000 < delhi_mumbai < 15_000
    assert all(v > 0 for v in traffic.values())


def test_every_market_the_airline_flies_is_a_dgca_pair_or_a_known_exception():
    cities, traffic = load_dgca_cities(), load_city_pair_traffic()
    missing = [
        m.market_id for m in MARKETS if frozenset((cities[m.origin], cities[m.destination])) not in traffic
    ]
    assert len(missing) <= 2, missing


# -- Poisson pseudo-maximum likelihood ------------------------------------------------------------


def test_ppml_recovers_the_coefficients_it_was_simulated_from():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(4000), rng.normal(size=4000), rng.normal(size=4000)])
    truth = np.array([3.0, 0.8, -0.5])
    y = rng.poisson(np.exp(x @ truth))
    fitted = _ppml(x, y.astype(float), np.zeros(3))
    assert fitted == pytest.approx(truth, abs=0.03)


def test_the_size_model_is_fitted_to_scheduled_markets_only():
    traffic = load_city_pair_traffic()
    location = {}
    for code, city in load_dgca_cities().items():
        if code in PORTS:
            location.setdefault(city, PORTS[code])
    model = fit_size_model(traffic, location)
    assert model.pairs == sum(
        1 for pair, v in traffic.items() if v >= MIN_SCHEDULED and all(c in location for c in pair)
    )
    # A gravity model on routes nobody flies: off by about a factor of two, not twenty.
    assert math.exp(model.cv_log_error) < 3.0


# -- the share model and the combined prediction -----------------------------------------------


def test_the_share_model_is_fitted_and_shrinks_with_market_size(model):
    share = model.share
    assert share.observations >= 95
    assert share.in_sample_r2 > 0.7
    # Bigger markets are more contested: the airline holds a smaller share of them.
    assert share.coefficients[2] < 0


def test_an_observed_market_is_looked_up_not_estimated(model):
    size, observed = model.market_size("CCU", "DXB")
    assert observed
    assert size == pytest.approx(load_city_pair_traffic()[frozenset(("KOLKATA", "DUBAI"))])


def test_a_market_nobody_flies_is_estimated_and_less_certain(model):
    size, observed = model.market_size("BOM", "YVR")
    assert not observed and size > 0
    assert model.predictive_sd("BOM", "YVR", 0, True) > model.predictive_sd("CCU", "DXB", 0, True) + 0.3


def test_demand_is_size_times_share(model):
    size, _ = model.market_size("CCU", "DXB")
    demand = model.demand("CCU", "DXB", 0, True)
    assert 0.1 * size < demand < 1.5 * size


def test_scenarios_are_reproducible_and_correlated_within_a_kind_of_market(model):
    routes = candidate_markets(MARKETS, PORTS, model, limit=120)
    first = model.sample_multipliers(routes, PORTS, 300, seed=4)
    assert first == model.sample_multipliers(routes, PORTS, 300, seed=4)
    log = {m.market_id: np.log([s[m.market_id] for _, s in first]) for m in routes}
    gulf = [
        m.market_id for m in routes
        if region_of(PORTS[m.origin], PORTS[m.destination], model.foreign_region) == "gulf"
    ]
    assert len(gulf) >= 2
    assert np.corrcoef(log[gulf[0]], log[gulf[1]])[0, 1] > 0.05


# -- candidates --------------------------------------------------------------------------------


def test_one_candidate_per_city_pair(model):
    cities = load_dgca_cities()
    candidates = candidate_markets(MARKETS, PORTS, model, limit=400)
    keys = [frozenset((cities[c.origin], cities[c.destination])) for c in candidates]
    assert len(keys) == len(set(keys))
    served = {frozenset((cities[m.origin], cities[m.destination])) for m in MARKETS}
    assert not served & set(keys)


def test_new_airports_reach_the_candidate_list(model):
    candidates = candidate_markets(MARKETS, PORTS, model, limit=400)
    added = {"ATQ", "CCJ", "TRZ", "IXB", "VTZ", "CJB"}
    assert added & {code for c in candidates for code in (c.origin, c.destination)}


# -- is it better? ---------------------------------------------------------------------------------


def test_the_new_model_predicts_unseen_markets_and_unseen_airports_better():
    """The comparison the model exists for, kept as a guard: on the airline's own
    markets, left out one at a time and one airport at a time, size x share beats
    the plain gravity model, and its intervals are about as honest."""
    gravity, traffic = compare_with_gravity(MARKETS, PORTS)
    assert traffic.loo_log_error < gravity.loo_log_error
    assert traffic.airport_out_log_error < 0.8 * gravity.airport_out_log_error
    assert 0.65 < traffic.interval_coverage < 0.95


# -- steadiness and regions --------------------------------------------------------------------


def test_a_service_that_shrank_is_not_taken_for_the_market(model):
    """Mumbai-Melbourne carried 90 a day each way in 2024 and 24 in 2025. Averaged, it
    looked smaller than Mumbai-Sydney, which nobody flies."""
    unsteady = unsteady_pairs()
    assert frozenset(("MELBOURNE", "MUMBAI")) in unsteady
    assert frozenset(("DELHI", "MUMBAI")) not in unsteady
    melbourne, _ = model.market_size("BOM", "MEL")
    sydney, _ = model.market_size("BOM", "SYD")
    assert melbourne > 0.5 * sydney
    assert melbourne >= unsteady[frozenset(("MELBOURNE", "MUMBAI"))]


def test_every_foreign_airport_gets_a_region():
    regions = foreign_regions(MARKETS, PORTS)
    assert {c for c, a in PORTS.items() if not a.is_domestic} <= set(regions)
    assert regions["MAN"] == "longhaul_europe"  # as London, in the same country
    assert regions["KIX"] == regions["NRT"]
    assert regions["JNB"] == "longhaul_europe"  # the nearest analogue, not the Gulf


def test_the_mumbai_routes_air_india_announced_are_offered(model):
    """Ranked by passengers, Dhaka and Kathmandu fell outside the 120 routes offered;
    ranked by revenue per aircraft-hour, all but Ho Chi Minh City are in."""
    offered = {c.market_id for c in candidate_markets(MARKETS, PORTS, model, limit=120)}
    announced = {"BOM-CDG", "BOM-AMS", "BOM-MEL", "BOM-SYD", "BOM-ZRH", "BOM-MXP", "BOM-TLV", "BOM-HKG",
                 "BOM-MAN", "BOM-MUC", "BOM-JNB", "BOM-MNL", "BOM-DAC", "BOM-HKT", "BOM-KTM", "BOM-KUL",
                 "BOM-DPS", "BOM-HAN"}
    assert announced <= offered
