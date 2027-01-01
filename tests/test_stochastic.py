"""Deciding the fleet under demand uncertainty: two-stage scenarios, CVaR, the
gravity model's posterior, and scoring plans on the same footing."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from anos.config import load_params
from anos.costs.economics import build_economics, build_performance_model
from anos.data.fleet_timeline import daily_aircraft_hours, fleet_on
from anos.data.loaders import load_aircraft_types, load_airports, load_markets
from anos.forecast.demand import effective_demand
from anos.models import great_circle_km
from anos.optimize.fleet_assignment import solve_network
from anos.optimize.fleet_decision import decide_fleet, evaluate_frequencies
from anos.planning.route_development import candidate_markets, develop_routes, fit_gravity

TARGET = date(2027, 3, 1)
PAR = load_params()
TYPES = load_aircraft_types()
PORTS = load_airports()
MARKETS = load_markets()
SMALL = ("DEL-BOM", "DEL-BLR", "DEL-DXB", "BOM-BLR", "DEL-LHR")
GAP = PAR.solver_relative_gap

# Two equally likely worlds: the trunk booms and Dubai slumps, or the other way round.
SWING = [
    (0.5, {"DEL-BOM": 1.4, "DEL-DXB": 0.6}),
    (0.5, {"DEL-BOM": 0.6, "DEL-DXB": 1.4}),
]
# Five worlds with one bad one, for the risk-averse objective to care about.
SKEW = [(0.2, {}), (0.2, {}), (0.2, {}), (0.2, {"DEL-DXB": 1.2}), (0.2, {"DEL-DXB": 0.3, "DEL-LHR": 0.5})]


def _spec(**extra):
    markets = [m for m in MARKETS if m.market_id in SMALL]
    economics = build_economics(
        markets, performance=build_performance_model(), month=3, fixed_ownership=True,
        calibrated_costs=True,
    )
    flyable = {m for (m, _t) in economics}
    spec = {
        "markets": markets,
        "economics": economics,
        "types": TYPES,
        "airports": PORTS,
        "params": PAR,
        "demand_at": lambda market, daily: effective_demand(market, daily, 3, PAR),
        "floors": {m.market_id: 0 for m in markets if m.market_id in flyable},
        "hours_available": daily_aircraft_hours(fleet_on(TARGET, params=PAR)),
        "demand_uncertainty": True,
        "by_cabin": False,
        "weekly": True,
    }
    spec.update(extra)
    return spec


# -- the two-stage programme --------------------------------------------------------------


def test_one_scenario_at_the_mean_is_the_plain_model():
    plain, _ = decide_fleet(**_spec())
    single, _ = decide_fleet(**_spec(scenarios=[(1.0, {})]))
    assert single.objective_usd == pytest.approx(plain.objective_usd, rel=2 * GAP)
    assert single.expected_usd == pytest.approx(single.scenario_contribution[0])


def test_the_expected_value_is_the_probability_weighted_scenarios():
    decision, _ = decide_fleet(**_spec(scenarios=SWING))
    assert decision.scenario_probabilities == (0.5, 0.5)
    assert len(decision.scenario_contribution) == 2
    assert decision.expected_usd == pytest.approx(
        0.5 * decision.scenario_contribution[0] + 0.5 * decision.scenario_contribution[1]
    )
    assert decision.objective_usd == pytest.approx(decision.expected_usd, rel=1e-6)


def test_probabilities_are_normalised():
    decision, _ = decide_fleet(**_spec(scenarios=[(2.0, {}), (6.0, {"DEL-BOM": 0.8})]))
    assert decision.scenario_probabilities == pytest.approx((0.25, 0.75))


def test_scoring_a_plan_reproduces_what_the_programme_said_it_would_earn():
    decision, _ = decide_fleet(**_spec(scenarios=SWING))
    scored = evaluate_frequencies(decision.weekly_trips, **_spec(scenarios=SWING))
    for said, measured in zip(decision.scenario_contribution, scored.scenario_contribution, strict=True):
        assert measured == pytest.approx(said, rel=2 * GAP, abs=50.0)


def test_deciding_across_the_scenarios_beats_deciding_on_the_mean():
    """The value of the stochastic solution is never negative: a plan made for the
    average demand, judged on the scenarios, cannot beat the plan made for them."""
    on_mean, _ = decide_fleet(**_spec())
    across, _ = decide_fleet(**_spec(scenarios=SWING))
    judged = evaluate_frequencies(on_mean.weekly_trips, **_spec(scenarios=SWING))
    assert across.expected_usd >= judged.expected_usd * (1 - 2 * GAP) - 1.0


def test_risk_aversion_buys_a_better_bad_case_with_some_of_the_average():
    neutral, _ = decide_fleet(**_spec(scenarios=SKEW))
    averse, _ = decide_fleet(**_spec(scenarios=SKEW, risk_aversion=1.0, tail=0.2))
    worst = min(range(5), key=lambda k: neutral.scenario_contribution[k])
    assert averse.scenario_contribution[worst] >= neutral.scenario_contribution[worst] - 1.0 - 2 * GAP * abs(
        neutral.expected_usd
    )
    assert averse.expected_usd <= neutral.expected_usd * (1 + 2 * GAP) + 1.0


def test_each_markets_scenario_contribution_adds_up_to_the_scenario():
    decision, _ = decide_fleet(**_spec(scenarios=SWING))
    for k, total in enumerate(decision.scenario_contribution):
        by_market = sum(series[k] for series in decision.market_scenario_contribution.values())
        assert by_market == pytest.approx(total, rel=1e-6, abs=1.0)


# -- the gravity model's posterior ----------------------------------------------------------


@pytest.fixture(scope="module")
def gravity():
    return fit_gravity(MARKETS, PORTS)


def _sd(gravity, o, d):
    a, b = PORTS[o], PORTS[d]
    km = great_circle_km(a.lat, a.lon, b.lat, b.lon)
    return gravity.predictive_sd(o, d, km, not (a.is_domestic and b.is_domestic))


def test_predictive_uncertainty_matches_the_out_of_sample_error(gravity):
    """Calibration: averaged over known markets, the predicted spread should be
    close to the error actually made on each when it is left out."""
    sds = [_sd(gravity, m.origin, m.destination) for m in MARKETS]
    assert all(sd >= gravity.residual_sd for sd in sds)
    assert np.mean(sds) == pytest.approx(gravity.loo_log_error, rel=0.25)


def test_an_airport_seen_once_is_less_certain_than_delhi(gravity):
    assert _sd(gravity, "IDR", "DXB") > _sd(gravity, "DEL", "DXB")


def test_scenarios_are_reproducible_weighted_and_correlated_by_airport(gravity):
    # A pool wide enough to hold several Guwahati routes whichever way candidates rank.
    routes = candidate_markets(MARKETS, PORTS, gravity, limit=400)
    first = gravity.sample_multipliers(routes, PORTS, 300, seed=3)
    again = gravity.sample_multipliers(routes, PORTS, 300, seed=3)
    assert first == again
    assert sum(p for p, _ in first) == pytest.approx(1.0)

    log = {m.market_id: np.log([s[m.market_id] for _, s in first]) for m in routes}
    guwahati = [m.market_id for m in routes if "GAU" in (m.origin, m.destination)]
    assert len(guwahati) >= 2
    shared = np.corrcoef(log[guwahati[0]], log[guwahati[1]])[0, 1]
    assert shared > 0.1  # a weak Guwahati is weak on every Guwahati route
    # The point forecast is the median: multipliers centre on 1 in log terms.
    assert abs(float(np.mean([np.mean(v) for v in log.values()]))) < 0.1


# -- end to end --------------------------------------------------------------------------------


def test_a_plan_can_be_scored_on_scenarios_without_being_re_decided():
    model = {"mission_performance": True, "fixed_ownership": True, "calibrated_costs": True,
             "demand_uncertainty": True, "weekly_frequencies": True}
    markets = [m for m in MARKETS if m.market_id in SMALL]
    plan = solve_network(TARGET, markets=markets, **model)
    scored = solve_network(
        TARGET, markets=markets, demand_scenarios=SWING, fixed_weekly_trips=plan.weekly_trips(), **model
    )
    assert scored.weekly_trips() == plan.weekly_trips()
    assert len(scored.scenario_contribution_usd) == 2
    assert "given schedule" in scored.solve_note


def test_route_development_scores_every_plan_out_of_sample():
    model = {"mission_performance": True, "soft_service_floors": True, "fixed_ownership": True,
             "calibrated_costs": True, "demand_uncertainty": True, "weekly_frequencies": True}
    dev = develop_routes(
        TARGET, model=model, limit=10, scenarios=6,
        markets=[m for m in MARKETS if m.market_id in SMALL],
    )
    assert dev.evaluation_count >= 30 and dev.stochastic is not None
    assert [s.label for s in dev.scored] == [
        "on the point forecast", "on 60% of the forecast", "across 6 sampled scenarios",
    ]
    for s in dev.scored:
        assert s.worst_fifth <= s.expected_result + 1e-6
        assert 0.0 <= s.chance_better_than_today <= 1.0
    assert set(dev.route_confidence) <= {r.market_id for r in dev.stochastic_routes}
    assert all(0.0 <= c <= 1.0 for c in dev.route_confidence.values())
    assert not math.isnan(dev.scored[-1].expected_result)


# -- starting from a schedule ------------------------------------------------------------------


def _hurried():
    import copy

    from anos.config import Params

    raw = copy.deepcopy(PAR.raw)
    raw["solver"]["max_seconds"] = 0.01
    return Params(raw=raw)


def test_a_decision_started_from_a_schedule_is_never_worse_than_it():
    """However little time the solver has -- here, none -- it hands back at least
    the schedule it was started from. This is what keeps a large scenario solve on
    a busy machine from returning something worse than the point-forecast plan."""
    on_mean, _ = decide_fleet(**_spec())
    start_value = evaluate_frequencies(on_mean.weekly_trips, **_spec(scenarios=SWING)).expected_usd
    hurried, _ = decide_fleet(
        **_spec(scenarios=SWING, params=_hurried()), start_weekly_trips=on_mean.weekly_trips
    )
    assert hurried.expected_usd >= start_value - 1.0


def test_an_infeasible_starting_schedule_is_ignored_not_trusted():
    impossible = {("DEL-BOM", code): 7 * 400 for code in TYPES}  # far beyond any fleet
    decision, _ = decide_fleet(**_spec(scenarios=SWING), start_weekly_trips=impossible)
    plain, _ = decide_fleet(**_spec(scenarios=SWING))
    assert decision.expected_usd == pytest.approx(plain.expected_usd, rel=2 * GAP, abs=1.0)



# -- the exact expected value: forecast spread inside the spill curve ----------------------


def test_with_no_forecast_spread_the_curve_is_the_ordinary_one():
    from anos.forecast.spill import expected_carried, expected_carried_uncertain

    for capacity in (50.0, 100.0, 180.0):
        assert expected_carried_uncertain(100.0, 0.3, 0.0, capacity) == expected_carried(100.0, 0.3, capacity)


def test_quadrature_matches_monte_carlo():
    from anos.forecast.spill import expected_carried, expected_carried_uncertain

    rng = np.random.default_rng(7)
    sd = 0.45
    xi = np.exp(rng.normal(-0.5 * sd**2, sd, size=200_000))
    for capacity in (60.0, 100.0, 160.0):
        sampled = float(np.mean([expected_carried(100.0 * x, 0.3, capacity) for x in xi[:20_000]]))
        assert expected_carried_uncertain(100.0, 0.3, sd, capacity) == pytest.approx(sampled, rel=0.01)


def test_an_uncertain_forecast_carries_less_on_the_same_seats():
    """At seats near the forecast mean, a forecast that might be well off spills
    more on average than one known to be right -- never more than demand or seats."""
    from anos.forecast.spill import expected_carried_uncertain

    carried = [expected_carried_uncertain(100.0, 0.3, sd, 100.0) for sd in (0.0, 0.2, 0.45, 0.7)]
    assert carried == sorted(carried, reverse=True)
    assert all(0 < c <= 100.0 for c in carried)
    assert expected_carried_uncertain(100.0, 0.3, 0.45, 2000.0) == pytest.approx(100.0, rel=0.01)


def test_the_uncertain_chords_bound_the_curve_from_below_and_stay_close():
    from anos.forecast.spill import expected_carried_uncertain, uncertain_spill_chords

    chords = uncertain_spill_chords(0.3, 0.45)
    slopes = [b for _, b in chords]
    assert slopes == sorted(slopes, reverse=True)  # concave
    for r in (0.3, 0.7, 1.05, 1.6, 2.5, 3.5):
        envelope = min(a + b * r for a, b in chords)
        truth = expected_carried_uncertain(1.0, 0.3, 0.45, r)
        assert truth - 0.02 <= envelope <= truth + 1e-6


def test_forecast_spread_can_only_lower_the_expected_value_at_the_same_mean():
    plain, _ = decide_fleet(**_spec())
    spread, _ = decide_fleet(**_spec(forecast_sd={"DEL-DXB": 0.5, "DEL-LHR": 0.5}))
    assert spread.objective_usd <= plain.objective_usd * (1 + 2 * GAP) + 1.0


def test_route_development_can_decide_on_the_exact_expected_value():
    model = {"mission_performance": True, "soft_service_floors": True, "fixed_ownership": True,
             "calibrated_costs": True, "demand_uncertainty": True, "weekly_frequencies": True}
    dev = develop_routes(
        TARGET, model=model, limit=10, expected_value=True, evaluation=12,
        markets=[m for m in MARKETS if m.market_id in SMALL],
    )
    assert dev.expected is not None and dev.stochastic is None
    assert dev.evaluation_count == 12
    assert [s.label for s in dev.scored][-1] == "on the exact expected value"
    assert set(dev.route_confidence) <= {r.market_id for r in dev.stochastic_routes}
