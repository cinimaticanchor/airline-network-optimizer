"""The branch-and-cut fleet decision, and the shadow prices of its constraints."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import date

import pytest

from anos.config import Params, load_params
from anos.costs.economics import build_economics, build_performance_model
from anos.data.fleet_timeline import daily_aircraft_hours, fleet_on
from anos.data.loaders import load_aircraft_types, load_airports, load_markets
from anos.forecast.demand import effective_demand
from anos.optimize import fleet_decision
from anos.optimize.fleet_assignment import solve_network
from anos.optimize.fleet_decision import (
    DAYS,
    _build,
    _chords,
    _run,
    _warm_start,
    decide_fleet,
    shadow_prices,
)

TARGET = date(2027, 3, 1)
PAR = load_params()
TYPES = load_aircraft_types()
PORTS = load_airports()
MARKETS = load_markets()
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
    "demand_uncertainty": True,
    "belly_cargo": True,
    "cabin_revenue": True,
}


def _spec(airports=None, by_cabin=True, weekly=False):
    economics = build_economics(
        performance=build_performance_model(), month=3, fixed_ownership=True,
        calibrated_costs=True, belly_cargo=True,
    )
    flyable = {m for (m, _t) in economics}
    return {
        "markets": MARKETS,
        "economics": economics,
        "types": TYPES,
        "airports": airports or PORTS,
        "params": PAR,
        "demand_at": lambda market, daily: effective_demand(market, daily, 3, PAR),
        "floors": {m.market_id: m.min_daily_freq for m in MARKETS if m.market_id in flyable},
        "hours_available": daily_aircraft_hours(fleet_on(TARGET, params=PAR)),
        "demand_uncertainty": True,
        "by_cabin": by_cabin,
        "weekly": weekly,
    }


@pytest.fixture(scope="module")
def decided():
    return decide_fleet(**_spec())


@pytest.fixture(scope="module")
def plan(solved):
    return solved(TARGET, **MODEL)


# -- the decision -------------------------------------------------------------


def test_the_decision_is_proven_within_the_gap(decided):
    decision, prices = decided
    assert decision.status == "OPTIMAL"
    # The relaxation bounds every fleet from above; the answer sits just under it.
    assert prices.relaxation_usd >= decision.objective_usd
    assert decision.objective_usd > 0.95 * prices.relaxation_usd


def test_the_decision_respects_hours_slots_and_floors(decided):
    decision, _ = decided
    spec = _spec()
    hours: dict[str, float] = {}
    slots: dict[str, float] = {}
    by_market: dict[str, float] = {}
    for (mid, code), trips in decision.weekly_trips.items():
        assert trips % DAYS == 0  # planned daily: whole days' worth of round trips
        n = trips / DAYS
        hours[code] = hours.get(code, 0.0) + spec["economics"][(mid, code)].aircraft_hours_consumed * n
        by_market[mid] = by_market.get(mid, 0.0) + n
        market = next(m for m in MARKETS if m.market_id == mid)
        for iata in (market.origin, market.destination):
            slots[iata] = slots.get(iata, 0.0) + n
    for code, used in hours.items():
        assert used <= spec["hours_available"].get(code, 0.0) + 1e-6, code
    for iata, used in slots.items():
        assert used <= PORTS[iata].daily_slot_cap + 1e-6, iata
    for market in MARKETS:
        if market.market_id in spec["floors"]:
            flown = by_market.get(market.market_id, 0.0)
            assert market.min_daily_freq - 1e-6 <= flown <= market.max_daily_freq + 1e-6


def test_passengers_never_exceed_seats(decided):
    decision, _ = decided
    spec = _spec()
    seats: dict[str, float] = {}
    carried: dict[str, float] = {}
    for (mid, code), trips in decision.weekly_trips.items():
        seats[mid] = seats.get(mid, 0.0) + spec["economics"][(mid, code)].seats_round_trip * trips / DAYS
    for (mid, _bought, _sat), n in decision.passengers.items():
        carried[mid] = carried.get(mid, 0.0) + n
    for mid, n in carried.items():
        assert n <= seats.get(mid, 0.0) + 1e-4, mid


def test_chords_pin_a_concave_curve_from_above():
    """Demand is held to its curve by the chords alone -- no frequency levels."""
    points = [(0.0, 0.0), (1.0, 10.0), (2.0, 16.0), (3.0, 19.0)]
    lines = _chords(points)
    assert len(lines) == 3
    for x, y in points:
        assert min(a + b * x for a, b in lines) == pytest.approx(y)
    # Between two points the envelope is the straight line joining them.
    assert min(a + b * 1.5 for a, b in lines) == pytest.approx(13.0)


def test_blended_and_cabin_models_are_both_decided_here():
    blended = decide_fleet(**_spec(by_cabin=False))
    assert blended is not None and blended[0].status == "OPTIMAL"


def test_an_impossible_fleet_returns_nothing():
    spec = _spec()
    spec["hours_available"] = {code: 0.0 for code in TYPES}
    assert decide_fleet(**spec) is None  # hard floors, nothing to fly them with


def test_a_starting_point_a_hair_outside_its_bounds_is_accepted():
    """A solver's answer respects bounds only to its tolerance: a passenger flow of
    minus a millionth is normal. HiGHS refuses outright a starting point with any
    value outside its bounds, so the warm start must be tidied before it is handed
    over -- this crashed the solve on one instance in eight."""
    spec = _spec()
    spec["markets"] = [m for m in MARKETS if m.market_id in ("DEL-BOM", "DEL-BLR", "DEL-DXB")]
    prog = _build(**spec, soft_floors=False, floor_weights=None, relax=False)
    prog.model.maximize(prog.value)
    first = _run(prog, "HIGHS", 0.0, 30.0)
    assert first is not None

    nudged = dict(first.values)
    flow = next(v for v in prog.flows[0].values() if v.lower_bound == 0.0)
    trips = next(iter(prog.units.values()))
    nudged[flow] = -1e-6
    nudged[trips] = first.values[trips] + 1e-7
    again = _run(prog, "HIGHS", 0.0, 30.0, hint=nudged)
    assert again is not None
    assert again.objective == pytest.approx(first.objective, rel=1e-6)


def _small_programme():
    spec = _spec()
    spec["markets"] = [
        m for m in MARKETS if m.market_id in ("DEL-BOM", "DEL-BLR", "DEL-DXB", "BLR-MAA", "DEL-LHR")
    ]
    prog = _build(**spec, soft_floors=False, floor_weights=None, relax=False)
    prog.model.maximize(prog.value)
    return spec, prog


def test_the_relaxations_neighbourhood_gives_a_sound_second_start():
    """The start is a real answer (so no better than the optimum), its bound is the
    relaxation's (so no worse than it), and finding it leaves the programme as it was."""
    _, prog = _small_programme()
    integers = [v for v in prog.model.variables() if v.integer]
    before = {v: (v.lower_bound, v.upper_bound) for v in integers}

    start = _warm_start(prog, 0.0, 15.0)
    assert start is not None
    optimum = _run(prog, "HIGHS", 0.0, 30.0).objective
    assert start.objective <= optimum + 1e-6
    assert start.bound >= optimum - 1e-6
    assert start.objective >= 0.97 * optimum  # close enough to be worth starting from

    assert [v for v in prog.model.variables() if v.integer] == integers
    assert {v: (v.lower_bound, v.upper_bound) for v in integers} == before


def test_a_stalled_first_solve_falls_back_to_the_second_start_and_scip(monkeypatch):
    """Give the first solver no time at all, and the relaxation's start and SCIP have
    to reach the answer between them."""
    spec, prog = _small_programme()
    optimum = _run(prog, "HIGHS", 0.0, 30.0).objective

    monkeypatch.setattr(fleet_decision, "QUICK_SECONDS", 1e-4)
    decision, _ = decide_fleet(**spec)
    assert decision.status == "OPTIMAL"
    assert decision.objective_usd >= (1.0 - PAR.solver_relative_gap) * optimum - 1.0
    assert decision.objective_usd <= optimum + 1.0


def test_the_fast_path_agrees_with_the_constraint_programming_model():
    """Same model, two solvers. An extension flag with nothing to act on keeps the
    solve on the original solver, so the two answers can be compared.

    Both are solved to proven optimality: at the default 0.5% gap each may stop
    anywhere inside it, and the comparison would be between two stopping points. What
    is left is rounding. The original solver counts whole passengers and rounds its
    spill chords down, so it can never beat this one, and it trails by a few
    passengers a market."""
    raw = copy.deepcopy(PAR.raw)
    raw["solver"]["relative_gap"] = 0.0
    markets = [m for m in MARKETS if m.market_id in ("DEL-BOM", "DEL-BLR", "BLR-MAA", "DEL-DXB")]
    assert not any(m.interline_available for m in markets)
    common = {
        "markets": markets, "mission_performance": True, "demand_uncertainty": True,
        "params": Params(raw=raw),
    }
    fast = solve_network(TARGET, **common)
    original = solve_network(TARGET, enable_interline=True, **common)
    assert "branch-and-cut" in fast.solve_note and original.solve_note == ""
    assert original.total_contribution_usd <= fast.total_contribution_usd + 1.0
    assert original.total_contribution_usd >= 0.995 * fast.total_contribution_usd


# -- shadow prices ------------------------------------------------------------


def _short_of_slots():
    """The network with Delhi and Mumbai held to three-quarters of what the airline
    flies there -- the allocation this model used before it was sourced, and a case
    where slots genuinely run out."""
    tight = dict(PORTS)
    tight["DEL"] = replace(PORTS["DEL"], daily_slot_cap=120)
    tight["BOM"] = replace(PORTS["BOM"], daily_slot_cap=72)
    return tight


def test_only_exhausted_resources_carry_a_price(decided, plan):
    _, prices = decided
    assert all(v > 0 for v in prices.slot_usd.values())
    assert all(v > 0 for v in prices.fleet_hour_usd.values())
    assert prices.fleet_hour_usd  # some type's hours always run out
    assert plan.slot_values_usd.keys() == prices.slot_usd.keys()


def test_the_hubs_are_not_short_of_slots_at_what_the_airline_flies_today(plan):
    """With Delhi and Mumbai capped at the departures the airline already has on
    these routes, the plan does not use them all -- so a slot there is worth nothing
    at the margin. The old, unsourced caps were what made slots look scarce."""
    assert "DEL" not in plan.slot_values_usd and "BOM" not in plan.slot_values_usd
    flown = {
        hub: sum(p.total_frequency for p in plan.market_plans if hub in p.market_id.split("-"))
        for hub in ("DEL", "BOM")
    }
    assert flown["DEL"] < PORTS["DEL"].daily_slot_cap
    assert flown["BOM"] < PORTS["BOM"].daily_slot_cap


def test_an_airport_that_runs_out_of_slots_is_priced():
    prices = shadow_prices(**_spec(airports=_short_of_slots()))
    # Delhi is full and priced; an airport with slack is not.
    assert prices.slot_usd["DEL"] > 0
    assert "CCU" not in prices.slot_usd
    assert prices.slot_usd["DEL"] > prices.slot_usd.get("BOM", 0.0)


def test_a_slot_price_is_what_one_more_slot_adds():
    """The definition of a shadow price, checked on the relaxation itself. The value
    of a linear programme is concave in a constraint's limit, so the gain from one
    more slot lies between the price before it and the price after it."""
    tight = _short_of_slots()
    base = shadow_prices(**_spec(airports=tight))
    wider = dict(tight)
    wider["DEL"] = replace(tight["DEL"], daily_slot_cap=tight["DEL"].daily_slot_cap + 1)
    plus_one = shadow_prices(**_spec(airports=wider))
    gain = plus_one.relaxation_usd - base.relaxation_usd
    assert plus_one.slot_usd["DEL"] - 1.0 <= gain <= base.slot_usd["DEL"] + 1.0
    assert gain > 0


def test_marginal_aircraft_lists_only_types_the_plan_has_run_out_of(plan):
    rows = plan.marginal_aircraft(TYPES)
    assert rows == sorted(rows, key=lambda r: -r[1])
    for code, value, ownership in rows:
        available = plan.fleet_available.get(code, 0.0)
        assert available == 0 or plan.fleet_used.get(code, 0.0) >= 0.95 * available, code
        assert value > 0 and ownership == TYPES[code].ownership_cost_per_day_usd
    listed = {code for code, _, _ in rows}
    assert "A320neo" not in listed  # a good part of its hours are idle


def test_the_network_does_not_want_more_narrowbodies(plan):
    """Consistent with the delivery-slip result: at the margin another A321neo adds
    less than it costs to own."""
    by_code = {code: (value, ownership) for code, value, ownership in plan.marginal_aircraft(TYPES)}
    value, ownership = by_code["A321neo"]
    assert value < ownership


def test_prices_are_absent_when_the_fleet_was_not_decided_here():
    classic = solve_network(TARGET)
    assert classic.slot_values_usd == {} and classic.fleet_hour_values_usd == {}
    assert classic.marginal_aircraft(TYPES) == []
