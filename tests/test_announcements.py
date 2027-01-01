"""Air India's announced schedule: the network to plan from, and the plan to check against."""

from __future__ import annotations

from datetime import date

import pytest

from anos.data.loaders import load_airports, load_markets
from anos.optimize.fleet_assignment import solve_network
from anos.planning.announcements import (
    UNPUBLISHED_WEEKLY,
    Verdict,
    announced_network,
    announcement_changes,
    compare,
    load_announcements,
    schedule_on,
)
from anos.planning.demand_model import fit_traffic_model
from anos.planning.route_development import fit_gravity

PORTS = load_airports()
MARKETS = load_markets()
ROWS = load_announcements()
MUMBAI_EXPANSION = date(2026, 12, 24)
BEFORE_IT = date(2026, 12, 23)


@pytest.fixture(scope="module")
def demand():
    return fit_traffic_model(MARKETS, PORTS, fit_gravity(MARKETS, PORTS))


# -- the file ----------------------------------------------------------------------------------


def test_every_announcement_is_sourced_and_well_formed():
    changes = {"operating", "new", "increase", "seasonal", "suspended", "ended"}
    for a in ROWS:
        assert a.source.startswith("https://"), a.route
        assert a.change in changes, a.route
        origin, destination = a.route.split("-")
        assert origin in PORTS and PORTS[origin].is_domestic, a.route  # the Indian end first
        if a.change in ("suspended", "ended"):
            assert a.weekly == 0, a.route
        if a.until is not None:
            assert a.effective <= a.until, a.route


def test_every_announced_route_is_one_the_model_can_fly_but_shanghai():
    missing = {a.route for a in ROWS if any(code not in PORTS for code in a.route.split("-"))}
    assert missing == {"DEL-PVG"}


# -- the schedule on a date --------------------------------------------------------------------


def test_the_schedule_depends_on_what_was_known_when():
    before = schedule_on(date(2027, 4, 10), known_on=BEFORE_IT)
    after = schedule_on(date(2027, 4, 10))
    assert before["BOM-LHR"] == 14 and after["BOM-LHR"] == 21
    assert "BOM-CDG" not in before and after["BOM-CDG"] == 7
    # Routes the Mumbai list records as already flown were known before it.
    assert before["BOM-DAC"] == 7 and before["BOM-FRA"] is None


def test_seasonal_and_suspended_service():
    assert schedule_on(date(2027, 1, 15))["BOM-YYZ"] == 3
    assert "BOM-YYZ" not in schedule_on(date(2027, 4, 10))  # the season is over
    assert schedule_on(date(2027, 4, 10))["DEL-ORD"] == 0
    # Phase two of the Mumbai expansion is not there in April.
    assert "BOM-SYD" not in schedule_on(date(2027, 4, 10))
    assert schedule_on(date(2027, 9, 30))["BOM-SYD"] == 7


def test_the_mumbai_announcement_changes_twenty_one_routes():
    changes = announcement_changes(MUMBAI_EXPANSION, by=date(2027, 9, 30))
    assert len(changes) == 21
    assert changes["BOM-LHR"] == (14, 21)
    assert changes["BOM-EWR"] == (3, 7)
    assert changes["BOM-DAC"] == (7, 14)
    assert changes["BOM-ZRH"] == (0, 4)


# -- the network to plan from ------------------------------------------------------------------


def test_the_announced_network_pins_keeps_drops_and_adds(demand):
    net = announced_network(date(2027, 9, 30), MARKETS, PORTS, demand)
    assert net.pinned["BOM-LHR"] == pytest.approx(3.0)
    assert net.kept["BOM-FRA"] == pytest.approx(UNPUBLISHED_WEEKLY / 7)
    assert {"DEL-ORD", "DEL-IAD", "DEL-VIE", "DEL-CPH", "DEL-BHX", "BLR-SFO"} <= net.dropped
    assert {"BOM-CDG", "BOM-MNL", "BOM-JNB", "DEL-KIX"} <= set(net.added)
    assert net.unmodelled == ["DEL-PVG"]
    by_id = {m.market_id: m for m in net.markets}
    # An added route can be flown as often as announced.
    assert by_id["BOM-KTM"].max_daily_freq >= 2
    today = {m.market_id: m for m in net.today()}
    assert today["BOM-LHR"].min_daily_freq == pytest.approx(3.0)
    assert net.ceilings()["DEL-ORD"] == 0.0


def test_hub_slots_rise_by_what_the_added_routes_need(demand):
    net = announced_network(date(2027, 9, 30), MARKETS, PORTS, demand)
    floors = {**net.kept, **net.pinned}
    added_at_mumbai = sum(floors[r] for r in net.added if "BOM" in r.split("-"))
    assert net.slot_caps["BOM"] == pytest.approx(PORTS["BOM"].daily_slot_cap + added_at_mumbai)
    assert net.slot_caps["BOM"] > PORTS["BOM"].daily_slot_cap + 20  # the expansion is ~21 a day


# -- pinning a schedule in the solver ------------------------------------------------------------

SMALL = {"DEL-BOM", "BOM-LHR", "DEL-LHR", "BOM-DXB"}
MODEL = {"fixed_ownership": True, "calibrated_costs": True, "weekly_frequencies": True}


def test_a_ceiling_with_an_equal_floor_pins_a_route():
    markets = [m for m in MARKETS if m.market_id in SMALL]
    markets = [m if m.market_id != "BOM-LHR" else m.__class__(**{**m.__dict__, "min_daily_freq": 2.0})
               for m in markets]
    plan = solve_network(date(2027, 3, 1), markets=markets, frequency_ceilings={"BOM-LHR": 2.0}, **MODEL)
    flown = {mp.market_id: round(mp.total_frequency * 7) for mp in plan.market_plans}
    assert flown["BOM-LHR"] == 14


def test_a_slot_cap_override_binds():
    markets = [m.__class__(**{**m.__dict__, "min_daily_freq": 0.0}) for m in MARKETS if m.market_id in SMALL]
    plan = solve_network(date(2027, 3, 1), markets=markets, slot_caps={"BOM": 1.0}, **MODEL)
    at_mumbai = sum(mp.total_frequency for mp in plan.market_plans if "BOM" in mp.market_id.split("-"))
    assert at_mumbai <= 1.0 + 1e-6


# -- the test against the announcement -----------------------------------------------------------


def test_a_verdict_agrees_when_the_plan_moves_at_least_half_as_far():
    assert Verdict("BOM-CDG", 0, 7, 4, True).agrees
    assert not Verdict("BOM-CDG", 0, 7, 3, True).agrees
    assert Verdict("BOM-LHR", 14, 21, 21, True).agrees
    assert not Verdict("BOM-EWR", 3, 7, 4, True).agrees


def test_compare_reads_the_plan():
    class Plan:
        market_plans = [type("MP", (), {"market_id": "BOM-CDG", "total_frequency": 1.0})()]

    verdicts = compare(Plan(), {"BOM-CDG": (0, 7), "BOM-ZRH": (0, 4)}, offered={"BOM-CDG"})
    assert [(v.route, v.planned, v.offered) for v in verdicts] == [("BOM-CDG", 7, True), ("BOM-ZRH", 0, False)]
