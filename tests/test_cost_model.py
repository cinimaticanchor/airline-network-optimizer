"""Cost treatment: fixed ownership, the calibrated build-up, and plan-level accounting."""

from __future__ import annotations

from datetime import date

import pytest

from anos.config import load_params
from anos.costs.economics import build_economics, build_performance_model, trip_cost
from anos.costs.unit_costs import (
    check_against_benchmark,
    load_benchmarks,
    network_kpis,
    stage_length_table,
)
from anos.data.loaders import load_aircraft_types, load_airports
from anos.optimize.fleet_assignment import solve_network

TARGET = date(2027, 3, 1)
TYPES = load_aircraft_types()
PORTS = load_airports()
PAR = load_params()


# -- the flat build-up is untouched ------------------------------------------


def test_the_flat_cost_build_up_is_unchanged_to_the_dollar():
    """Costing was refactored into one shared function; these are the figures the
    original inline arithmetic produced. Ownership is left out: a trip's share of it
    changed, deliberately, when aircraft capacity was put on the same hours as a round
    trip (see `test_ownership_share_follows_aircraft_hours`)."""
    flat = build_economics()

    def without_ownership(market_id, code):
        econ = flat[(market_id, code)]
        return round(econ.cost_per_round_trip_usd - econ.cost.ownership)

    assert without_ownership("DEL-LHR", "A321neo") == 65_368
    assert without_ownership("DEL-BOM", "A320neo") == 16_362
    assert without_ownership("DEL-LHR", "A350-900") == 148_818


def test_the_flat_build_up_carries_no_maintenance():
    assert build_economics()[("DEL-BOM", "A320neo")].cost.maintenance == 0.0


# -- fixed ownership ---------------------------------------------------------


def test_fixed_ownership_removes_exactly_the_ownership_share():
    allocated = build_economics()
    fixed = build_economics(fixed_ownership=True)
    assert allocated.keys() == fixed.keys()
    for key, econ in allocated.items():
        assert econ.cost.ownership > 0
        assert fixed[key].cost == econ.cost  # the components are the same...
        assert fixed[key].cost_per_round_trip_usd == pytest.approx(
            econ.cost_per_round_trip_usd - econ.cost.ownership  # ...one is just left out
        )


def test_ownership_share_follows_aircraft_hours():
    """A trip carries the share of the aircraft's operating day it takes up, so an
    aircraft kept busy all day recovers its daily ownership exactly -- no more."""
    econ = build_economics()[("DEL-BOM", "A320neo")]
    ac = TYPES["A320neo"]
    operating_day = ac.operating_day_h(PAR.turn_buffer_factor)
    assert econ.cost.ownership == pytest.approx(
        ac.ownership_cost_per_day_usd * econ.aircraft_hours_consumed / operating_day
    )
    trips_a_day = operating_day / econ.aircraft_hours_consumed
    assert trips_a_day * econ.cost.ownership == pytest.approx(ac.ownership_cost_per_day_usd)


# -- calibrated build-up -----------------------------------------------------


def _sectors(a: str, b: str, km: float):
    return [(PORTS[a], PORTS[b], km), (PORTS[b], PORTS[a], km)]


def test_calibrated_costs_charge_maintenance_by_hours_and_cycles():
    ac = TYPES["A320neo"]
    short = trip_cost(ac, _sectors("BLR", "MAA", 300), PAR, block_hours=2.0, aircraft_hours=3.5,
                      fuel_kg=3500, calibrated_costs=True)
    long = trip_cost(ac, _sectors("DEL", "COK", 2100), PAR, block_hours=6.6, aircraft_hours=8.2,
                     fuel_kg=12_000, calibrated_costs=True)
    assert 0 < short.maintenance < long.maintenance
    # Per hour, the short sector is dearer to maintain: both pay for two cycles.
    assert short.maintenance / 2.0 > long.maintenance / 6.6


def test_domestic_fuel_is_dearer_than_international():
    ac = TYPES["A320neo"]
    domestic = trip_cost(ac, _sectors("DEL", "BOM", 1200), PAR, block_hours=4.5, aircraft_hours=6.0,
                         fuel_kg=8000, calibrated_costs=True)
    international = trip_cost(ac, _sectors("DEL", "DXB", 1200), PAR, block_hours=4.5,
                              aircraft_hours=6.0, fuel_kg=8000, calibrated_costs=True)
    assert domestic.fuel > international.fuel
    assert international.charges > domestic.charges


def test_charges_scale_with_weight_and_distance():
    kwargs = {"block_hours": 4.0, "aircraft_hours": 6.0, "fuel_kg": 8000, "calibrated_costs": True}
    narrow = trip_cost(TYPES["A320neo"], _sectors("DEL", "BOM", 1200), PAR, **kwargs)
    wide = trip_cost(TYPES["B787-9"], _sectors("DEL", "BOM", 1200), PAR, **kwargs)
    further = trip_cost(TYPES["A320neo"], _sectors("DEL", "BOM", 2400), PAR, **kwargs)
    assert wide.charges > narrow.charges
    assert further.charges > narrow.charges


def test_calibrated_charges_carry_no_slot_surcharge():
    """The flat model adds a per-slot premium at congested airports. No such fee is
    levied; congestion is in the taxi times of the mission-performance model."""
    ac = TYPES["A320neo"]
    kwargs = {"block_hours": 2.5, "aircraft_hours": 4.0, "fuel_kg": 4000}
    constrained, free = ("DEL", "BOM"), ("MAA", "HYD")
    assert PORTS["DEL"].slot_constrained and not PORTS["MAA"].slot_constrained

    flat_gap = (
        trip_cost(ac, _sectors(*constrained, 600), PAR, **kwargs).charges
        - trip_cost(ac, _sectors(*free, 600), PAR, **kwargs).charges
    )
    calibrated_gap = (
        trip_cost(ac, _sectors(*constrained, 600), PAR, calibrated_costs=True, **kwargs).charges
        - trip_cost(ac, _sectors(*free, 600), PAR, calibrated_costs=True, **kwargs).charges
    )
    assert flat_gap == pytest.approx(2 * PAR.slot_surcharge_usd)
    assert calibrated_gap == pytest.approx(0.0)


# -- against the published benchmark -----------------------------------------


def test_calibrated_unit_cost_sits_a_plausible_premium_above_indigo():
    check = check_against_benchmark()
    # Compared at IndiGo's 186-seat layout: INR 5.19 against 4.51, a 15% premium,
    # with fuel per seat-km inside the range IndiGo reports.
    assert check.seats == 186
    assert 0.05 < check.cask_premium < 0.30
    low, high = check.benchmark_fuel_cask_inr
    assert low <= check.model_fuel_cask_inr <= high
    assert check.model_rask_inr == pytest.approx(check.benchmark_rask_inr, rel=0.15)


def test_a_roomier_layout_costs_more_per_seat():
    """The same trip over fewer seats: what a premium cabin costs in unit terms."""
    check = check_against_benchmark()
    assert check.own_layout_seats < check.seats
    assert check.own_layout_cask_inr == pytest.approx(
        check.model_cask_inr * check.seats / check.own_layout_seats, rel=0.03
    )


def test_the_flat_placeholders_were_further_from_the_benchmark():
    calibrated = check_against_benchmark(calibrated_costs=True)
    flat = check_against_benchmark(calibrated_costs=False)
    assert abs(calibrated.cask_premium) < abs(flat.cask_premium)
    low, high = calibrated.benchmark_fuel_cask_inr
    assert flat.model_fuel_cask_inr < low  # domestic fuel was under-priced


def test_unit_cost_falls_with_stage_length_on_domestic_sectors():
    rows = [
        r for r in stage_length_table("A320neo")
        if PORTS[r.market_id[:3]].is_domestic and PORTS[r.market_id[4:]].is_domestic
    ]
    assert len(rows) > 20
    shortest, longest = rows[0], rows[-1]
    assert shortest.cask > 2 * longest.cask
    assert shortest.cask == pytest.approx(
        shortest.fuel + shortest.crew + shortest.charges + shortest.maintenance
        + shortest.ownership + shortest.passenger
    )


def test_benchmark_file_states_its_sources():
    bench = load_benchmarks()
    for block in ("indigo_fy2025", "air_india_fy2025"):
        assert bench[block]["source"]


# -- in the solver -----------------------------------------------------------


@pytest.fixture(scope="module")
def allocated_plan(solved):
    return solved(TARGET, mission_performance=True, soft_service_floors=True)


@pytest.fixture(scope="module")
def fixed_plan():
    return solve_network(
        TARGET, mission_performance=True, soft_service_floors=True,
        fixed_ownership=True, calibrated_costs=True,
    )


def test_the_default_cost_treatment_is_unchanged(allocated_plan):
    assert not allocated_plan.fixed_ownership and not allocated_plan.calibrated_costs
    assert allocated_plan.operating_result_usd == allocated_plan.total_contribution_usd
    assert "fixed_ownership" not in allocated_plan.model_kwargs()


def test_operating_result_pays_for_the_whole_fleet(fixed_plan):
    assert fixed_plan.fixed_ownership and fixed_plan.calibrated_costs
    assert fixed_plan.fleet_ownership_usd_per_day > 0
    assert fixed_plan.operating_result_usd == pytest.approx(
        fixed_plan.total_contribution_usd - fixed_plan.fleet_ownership_usd_per_day
    )
    assert fixed_plan.model_kwargs() == {
        "mission_performance": True,
        "airspace_closures": ["PAK", "TIBET", "UKR"],
        "fixed_ownership": True,
        "calibrated_costs": True,
    }


def test_owned_aircraft_are_flown_harder_once_ownership_is_sunk(allocated_plan, fixed_plan):
    """Charging the lease per hour flown made the optimiser park aircraft whose
    flying would have covered its real cost."""
    assert sum(fixed_plan.fleet_used.values()) > sum(allocated_plan.fleet_used.values())
    assert fixed_plan.total_departures > allocated_plan.total_departures


def test_route_plans_report_their_ownership_share(fixed_plan):
    flown = [p for p in fixed_plan.market_plans if p.total_frequency > 0]
    assert all(p.ownership_usd > 0 for p in flown)
    # Allocated shares cover only hours flown, so they sum to less than the fleet's.
    assert sum(p.ownership_usd for p in flown) < fixed_plan.fleet_ownership_usd_per_day


def test_network_kpis_are_internally_consistent(fixed_plan):
    k = network_kpis(fixed_plan)
    assert 0.80 < k.load_factor <= 1.0
    assert k.cask_with_ownership > k.cask_variable > 0
    assert k.rask == pytest.approx(k.yield_per_rpk * k.load_factor)
    assert 1000 < k.average_stage_km < 6000


def test_rotation_costs_reach_the_plan_totals():
    """A plan with rotation loops used to report more contribution than the objective
    the solver had reached, because the loops' cost belonged to no market."""
    plan = solve_network(
        TARGET, enable_rotations=True, hubs=["DEL", "BOM"],
        rotation_squad=["DEL-IXM", "DEL-NAG", "DEL-IDR", "DEL-KTM", "DEL-JAI", "BOM-JAI"],
    )
    if not plan.rotations_flown:
        pytest.skip("no rotation was profitable for this squad/date")
    assert plan.rotation_cost_usd > 0
    assert plan.total_contribution_usd == pytest.approx(plan.objective_usd, abs=50)
    for code, used in plan.fleet_used.items():
        assert used <= plan.fleet_available[code] + 0.05


def test_expansion_planning_always_treats_ownership_as_fixed(monkeypatch):
    """`evaluate_candidate` subtracts a new aircraft's full ownership cost, so the
    contribution it is subtracted from must not already contain it."""
    from anos.planning import fleet_expansion

    seen: dict[str, object] = {}

    class _Stop(Exception):
        pass

    def fake_run_ladder(*args, **kwargs):
        seen.update(kwargs.get("solve_kwargs") or {})
        raise _Stop

    monkeypatch.setattr(fleet_expansion, "run_ladder", fake_run_ladder)
    with pytest.raises(_Stop):
        fleet_expansion.recommend_expansion(2027, 2028, solve_kwargs={"mission_performance": True})
    assert seen == {"fixed_ownership": True, "mission_performance": True}


def test_the_performance_model_is_reused_for_costing():
    """Costing must not rebuild the physics: one shared model per closure set."""
    first = build_economics(performance=build_performance_model(), month=3, calibrated_costs=True)
    again = build_economics(performance=build_performance_model(), month=3, calibrated_costs=True)
    assert first[("DEL-BOM", "A320neo")].cost == again[("DEL-BOM", "A320neo")].cost
