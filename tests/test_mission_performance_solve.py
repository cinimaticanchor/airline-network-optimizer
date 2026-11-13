"""`solve_network` on the mission-performance model, and soft service floors."""

from __future__ import annotations

import copy
from datetime import date

import pytest

from anos.costs.economics import market_distance_km
from anos.data.fleet_timeline import fleet_on
from anos.data.loaders import load_aircraft_types, load_markets
from anos.optimize.fleet_assignment import InfeasibleNetworkError, solve_network
from anos.optimize.tail_feasibility import check_plan
from anos.scenarios.engine import Scenario, airspace_suite, run_scenario

TARGET = date(2027, 3, 1)
TYPES = load_aircraft_types()
OPEN = ["UKR", "TIBET"]


@pytest.fixture(scope="module")
def flat(solved):
    return solved(TARGET)


@pytest.fixture(scope="module")
def physical(solved):
    return solved(TARGET, mission_performance=True, soft_service_floors=True)


@pytest.fixture(scope="module")
def physical_open():
    return solve_network(
        TARGET, mission_performance=True, airspace_closures=OPEN, soft_service_floors=True
    )


# -- the opt-in is inert by default -----------------------------------------


def test_default_solve_is_still_the_flat_model(flat):
    assert not flat.mission_performance
    assert flat.airspace_closures == ()
    assert flat.unmet_floors == {}
    assert flat.model_kwargs() == {}
    # The flat model's signature (and physically impossible) assignment is intact.
    del_lhr = next(p for p in flat.market_plans if p.market_id == "DEL-LHR")
    assert "A321neo" in del_lhr.frequencies


def test_soft_floors_change_nothing_when_every_floor_is_meetable(flat):
    soft = solve_network(TARGET, soft_service_floors=True)
    assert soft.unmet_floors == {}
    assert soft.total_contribution_usd == pytest.approx(flat.total_contribution_usd, rel=0.01)


# -- the physical plan ------------------------------------------------------


def test_the_physical_plan_records_how_it_was_built(physical):
    assert physical.mission_performance
    assert set(physical.airspace_closures) == {"PAK", "TIBET", "UKR"}
    assert physical.model_kwargs() == {
        "mission_performance": True,
        "airspace_closures": ["PAK", "TIBET", "UKR"],
    }
    assert physical.fuel_kg_per_day > 0


def test_no_narrowbody_is_assigned_to_long_haul(physical):
    # Judged on distance, not the region label: Delhi-Tel Aviv is filed under
    # "longhaul_europe" but is a 4,000 km sector a narrowbody genuinely can fly.
    long_haul = {m.market_id for m in load_markets() if market_distance_km(m) > 5500}
    assert {"DEL-LHR", "DEL-FRA", "DEL-JFK", "DEL-NRT"} <= long_haul
    for plan in physical.market_plans:
        if plan.market_id in long_haul:
            for code in plan.frequencies:
                assert TYPES[code].body == "wide" or code == "A321XLR", (plan.market_id, code)


def test_delhi_london_is_flown_by_widebodies(physical):
    del_lhr = next(p for p in physical.market_plans if p.market_id == "DEL-LHR")
    assert del_lhr.total_frequency >= 2
    assert all(TYPES[code].body == "wide" for code in del_lhr.frequencies)


def test_the_flat_model_overstated_the_network(flat, physical):
    """Flying long haul with aircraft that can actually do it costs real money."""
    assert physical.total_contribution_usd < flat.total_contribution_usd


def test_the_widebody_fleet_is_put_to_work(flat, physical):
    """The flat model left the widebodies idle because narrowbodies 'could' fly Europe."""

    def widebody_hours(plan):
        return sum(h for code, h in plan.fleet_used.items() if TYPES[code].body == "wide")

    assert widebody_hours(physical) > widebody_hours(flat)


def test_no_plan_exceeds_fleet_hours(physical):
    for code, used in physical.fleet_used.items():
        assert used <= physical.fleet_available[code] + 0.05


def test_reopening_pakistan_is_worth_real_money(physical, physical_open):
    """Air India has publicly put the closure at roughly USD 600M a year. This model
    covers part of the network on one representative day, so only the sign and the
    order of magnitude are asserted."""
    gain_per_year = (physical_open.total_contribution_usd - physical.total_contribution_usd) * 365
    assert 100e6 < gain_per_year < 1_000e6
    assert physical_open.fuel_kg_per_day < physical.fuel_kg_per_day * 1.02


# -- soft service floors ----------------------------------------------------


def _scarce_widebody_fleet():
    """The real fleet with every widebody removed except four A350-900s: far too few
    to honour the long-haul service floors."""
    snapshot = copy.deepcopy(fleet_on(TARGET))
    for code in snapshot.available:
        if TYPES[code].body == "wide":
            snapshot.available[code] = 0.0
    snapshot.available["A350-900"] = 4.0
    return snapshot


@pytest.fixture(scope="module")
def scarce():
    return solve_network(
        TARGET, mission_performance=True, soft_service_floors=True, fleet=_scarce_widebody_fleet()
    )


def test_technical_stops_keep_every_floor_meetable_under_the_closure(physical):
    """With Pakistan closed only the 777-200LR reaches San Francisco nonstop, and
    there are too few of them. A technical stop is what keeps the route flyable."""
    assert physical.unmet_floors == {}


def test_an_unmeetable_floor_is_named_not_just_reported_as_infeasible(scarce):
    with pytest.raises(InfeasibleNetworkError) as excinfo:
        solve_network(TARGET, mission_performance=True, fleet=_scarce_widebody_fleet())
    assert excinfo.value.unmet_floors == scarce.unmet_floors
    assert "DEL-JFK" in str(excinfo.value)
    assert "soft_service_floors" in str(excinfo.value)


def test_soft_floors_break_only_what_must_break(scarce):
    assert scarce.unmet_floors
    assert set(scarce.unmet_floor_reasons) == set(scarce.unmet_floors)
    assert all(reason for reason in scarce.unmet_floor_reasons.values())

    # Only long-haul floors give: the narrowbody fleet was left alone.
    by_id = {m.market_id: m for m in load_markets()}
    assert all(market_distance_km(by_id[mid]) > 5500 for mid in scarce.unmet_floors)

    flown = {p.market_id: p.total_frequency for p in scarce.market_plans}
    for market in load_markets():
        short = scarce.unmet_floors.get(market.market_id, 0)
        assert flown.get(market.market_id, 0) + short >= market.min_daily_freq, market.market_id


def test_strategic_floors_are_the_last_to_give(scarce):
    """Four A350s cannot cover every strategic long-haul floor, but what hours there
    are go to strategic markets before any other."""
    by_id = {m.market_id: m for m in load_markets()}
    long_haul_floors = [
        m for m in load_markets() if m.min_daily_freq > 0 and market_distance_km(m) > 5500
    ]
    flown = {p.market_id: p.total_frequency for p in scarce.market_plans}
    served_strategic = [m for m in long_haul_floors if m.strategic and flown.get(m.market_id, 0) > 0]
    served_other = [m for m in long_haul_floors if not m.strategic and flown.get(m.market_id, 0) > 0]
    assert served_strategic
    assert not served_other
    assert any(not by_id[mid].strategic for mid in scarce.unmet_floors)


def test_soft_floors_beat_releasing_every_floor_on_service(scarce):
    released = solve_network(
        TARGET, mission_performance=True, enforce_min_service=False,
        fleet=_scarce_widebody_fleet(),
    )
    assert scarce.markets_served() > released.markets_served()
    # Honouring floors can only cost contribution relative to releasing them all.
    assert scarce.total_contribution_usd <= released.total_contribution_usd * 1.006


# -- downstream consumers ---------------------------------------------------


def test_feasibility_check_uses_the_plans_own_physical_model(physical):
    report = check_plan(physical)
    # No fleet type is over its hours when judged on the block times it was planned on.
    assert not [f for f in report.blockers if f.category == "utilisation"]
    restricted = [f for f in report.findings if f.category == "payload-range"]
    assert restricted, "Delhi-North America is flown payload-restricted under the closure"
    assert all(f.severity == "info" and "blocked" in f.detail for f in restricted)


def test_airspace_scenarios_are_only_offered_for_a_physical_baseline(flat, physical):
    assert airspace_suite(flat) == []
    names = {s.name for s in airspace_suite(physical)}
    assert names == {"airspace_pak_reopened", "airspace_ukr_reopened", "airspace_irn_closed"}


def test_an_airspace_scenario_re_solves_on_the_changed_closure_set(physical):
    reopened = next(s for s in airspace_suite(physical) if s.name == "airspace_pak_reopened")
    result = run_scenario(
        reopened, TARGET, physical, solve_kwargs={"soft_service_floors": True}
    )
    assert "PAK" not in result.plan.airspace_closures
    assert result.contribution_delta_usd > 0
    assert not result.service_floors_unmeetable


def test_a_scenario_reports_exactly_the_floors_that_gave(physical):
    """Under soft floors a scenario names the commitments it broke, rather than
    releasing every floor and listing whatever happened to fall below one."""

    def ground_the_widebodies(cfg):
        for code in list(cfg["in_service"]):
            if TYPES[code].body == "wide":
                cfg["in_service"][code] = 0
        cfg["in_service"]["A350-900"] = 4
        cfg["orders"] = [o for o in cfg["orders"] if TYPES[o["type"]].body == "narrow"]

    scenario = Scenario(
        name="widebodies_grounded",
        description="all but four widebodies unavailable",
        fleet=ground_the_widebodies,
    )
    result = run_scenario(
        scenario, TARGET, physical,
        solve_kwargs={"mission_performance": True, "soft_service_floors": True},
    )
    assert result.service_floors_unmeetable
    assert result.unmet_floors == sorted(result.plan.unmet_floors)
    assert "DEL-JFK" in result.unmet_floors or "DEL-LHR" in result.unmet_floors
    assert result.contribution_delta_usd < 0
