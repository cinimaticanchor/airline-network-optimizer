"""Sector performance and its wiring into the economics layer."""

from __future__ import annotations

import pytest

from anos.config import load_params
from anos.costs.economics import build_economics, build_performance_model, leg_economics
from anos.data.loaders import load_aircraft_types, load_airports, load_markets
from anos.performance.sector import PerformanceModel

TYPES = load_aircraft_types()
PORTS = load_airports()
MARKETS = {m.market_id: m for m in load_markets()}
OPEN = ["UKR", "TIBET"]  # Pakistan open
CLOSED = ["PAK", "UKR", "TIBET"]


def _sector(market: str, type_code: str, month: int = 1, closures: list[str] | None = None):
    return PerformanceModel(closures).sector(MARKETS[market], TYPES[type_code], month, airports=PORTS)


# -- physics the planner cares about ----------------------------------------


def test_a_standard_a321neo_cannot_fly_delhi_london():
    """The flat model's top route. 6,731 km is inside 'brochure range x 0.92'; it is
    not inside what a standard-tank A321neo can lift westbound in January."""
    for closures in (OPEN, CLOSED):
        sector = _sector("DEL-LHR", "A321neo", closures=closures)
        assert not sector.eligible
        assert sector.outbound.liftable_seats == 0


def test_narrowbodies_stay_off_long_haul():
    for market in ("DEL-FRA", "DEL-NRT", "BOM-LHR", "DEL-JFK"):
        for code, ac in TYPES.items():
            if ac.body == "narrow" and code != "A321XLR":
                assert not _sector(market, code).eligible, (market, code)


def test_widebodies_fly_delhi_london_with_a_full_cabin():
    for code in ("B787-8", "B787-9", "A350-900", "B777-300ER"):
        sector = _sector("DEL-LHR", code)
        assert sector.eligible and sector.seats_blocked == 0


def test_short_haul_is_never_payload_limited():
    for code, ac in TYPES.items():
        sector = _sector("DEL-BOM", code)
        assert sector.sellable_seats == ac.seats
        assert sector.outbound.payload_limit == "mzfw"


def test_westbound_is_the_limiting_direction_to_europe_and_america():
    for market in ("DEL-LHR", "DEL-JFK"):
        sector = _sector(market, "A350-900")
        assert sector.outbound.block_hours > sector.inbound.block_hours
        assert sector.outbound.max_payload_kg <= sector.inbound.max_payload_kg
        assert sector.outbound.trip_fuel_kg > sector.inbound.trip_fuel_kg


def test_winter_is_harder_westbound_than_summer():
    january = _sector("DEL-LHR", "B787-9", month=1)
    july = _sector("DEL-LHR", "B787-9", month=7)
    assert january.outbound.block_hours > july.outbound.block_hours
    assert january.outbound.max_payload_kg <= july.outbound.max_payload_kg


def test_the_pakistan_closure_lengthens_delhi_westbound_but_not_mumbai_or_eastbound():
    assert _sector("DEL-LHR", "B787-9", closures=CLOSED).detour_km > 700
    assert _sector("DEL-LHR", "B787-9", closures=OPEN).detour_km < 200
    # Mumbai already routes over the Arabian Sea; Singapore is the other way.
    assert _sector("BOM-LHR", "B787-9", closures=CLOSED).detour_km < 200
    assert _sector("DEL-SIN", "B787-9", closures=CLOSED).detour_km == pytest.approx(0, abs=1)


def test_the_closure_is_what_restricts_delhi_new_york():
    """With Pakistan open an A350-900 lifts a full cabin to New York; closed, it is
    payload-restricted but still flyable -- which is how Air India operates it -- and
    the 777-300ER cannot make it nonstop at all, which is why those flights stop."""
    open_skies = _sector("DEL-JFK", "A350-900", closures=OPEN)
    assert open_skies.eligible and open_skies.seats_blocked == 0

    closed = _sector("DEL-JFK", "A350-900", closures=CLOSED)
    assert closed.eligible and closed.seats_blocked > 0
    assert closed.outbound.block_hours - open_skies.outbound.block_hours > 1.5

    triple_seven_open = _sector("DEL-JFK", "B777-300ER", closures=OPEN)
    assert triple_seven_open.eligible and triple_seven_open.technical_stops == ()
    # Closed, it gets there only by landing to refuel on the way out.
    triple_seven = _sector("DEL-JFK", "B777-300ER", closures=CLOSED)
    assert triple_seven.eligible
    assert triple_seven.outbound.technical_stop in {"VIE", "CPH"}
    assert triple_seven.inbound.technical_stop is None


def test_sellable_seats_never_exceed_the_cabin():
    model = PerformanceModel()
    for market in MARKETS.values():
        for ac in TYPES.values():
            sector = model.sector(market, ac, 1, airports=PORTS)
            assert 0 <= sector.sellable_seats <= ac.seats
            assert sector.cargo_capacity_kg >= 0


def test_an_ineligible_sector_explains_itself():
    sector = _sector("DEL-LHR", "A321neo")
    assert "A321neo" in sector.ineligible_reason and "seats" in sector.ineligible_reason


def test_a_per_type_burn_factor_raises_fuel_and_can_only_reduce_capability():
    # Mumbai-New York: payload-restricted westbound but comfortably nonstop, so the
    # comparison is like for like (a type pushed below the nonstop floor switches to
    # a technical stop instead, which is a different operation).
    base = _sector("BOM-JFK", "A350-900")
    aged = PerformanceModel(fuel_burn_factor={"A350-900": 1.02}).sector(
        MARKETS["BOM-JFK"], TYPES["A350-900"], 1, airports=PORTS
    )
    assert base.technical_stops == () and aged.technical_stops == ()
    assert 0 < base.seats_blocked
    assert aged.trip_fuel_kg_round_trip > base.trip_fuel_kg_round_trip
    assert aged.outbound.liftable_seats < base.outbound.liftable_seats


def test_an_unknown_closure_is_rejected_up_front():
    with pytest.raises(KeyError):
        PerformanceModel(["ATLANTIS"])


# -- economics wiring --------------------------------------------------------


def test_flat_economics_are_untouched_when_no_performance_model_is_passed():
    """The opt-in must be inert by default: same pairings, same numbers."""
    par = load_params()
    flat = build_economics(params=par)
    again = build_economics(params=par, performance=None, month=None)
    assert flat.keys() == again.keys()
    for key in flat:
        assert flat[key].cost_per_round_trip_usd == again[key].cost_per_round_trip_usd
        assert flat[key].seats_round_trip == again[key].seats_round_trip
        assert flat[key].aircraft_hours_consumed == again[key].aircraft_hours_consumed


def test_performance_economics_need_a_month():
    with pytest.raises(ValueError):
        leg_economics(MARKETS["DEL-BOM"], TYPES["A320neo"], performance=build_performance_model())


def test_performance_economics_drop_the_impossible_pairings():
    flat = build_economics()
    physical = build_economics(performance=build_performance_model(), month=3)
    assert ("DEL-LHR", "A321neo") in flat
    assert ("DEL-LHR", "A321neo") not in physical
    assert ("DEL-FRA", "A319") in flat
    assert ("DEL-FRA", "A319") not in physical
    assert ("DEL-LHR", "B787-9") in physical


def test_performance_economics_use_published_scale_block_times():
    """Delhi-Mumbai is scheduled at about 2h15 each way; the flat model had 1h46."""
    flat = build_economics()[("DEL-BOM", "A320neo")]
    physical = build_economics(performance=build_performance_model(), month=3)[("DEL-BOM", "A320neo")]
    assert flat.block_hours_round_trip / 2 < 1.85
    assert physical.block_hours_round_trip / 2 == pytest.approx(2.2, abs=0.15)


def test_blocked_seats_reach_the_economics():
    econ = build_economics(performance=build_performance_model(CLOSED), month=1)[("DEL-JFK", "A350-900")]
    assert econ.seats_blocked > 0
    assert econ.seats_round_trip < TYPES["A350-900"].seats
    assert econ.fuel_kg_round_trip > 150_000


def test_the_performance_model_is_shared_between_solves():
    assert build_performance_model() is build_performance_model()
    assert build_performance_model(OPEN) is not build_performance_model(CLOSED)


# -- technical stops ---------------------------------------------------------


def test_a_stop_splits_one_impossible_sector_into_two_possible_ones():
    via = _sector("DEL-JFK", "B777-300ER", closures=CLOSED).outbound
    assert len(via.legs) == 2
    first, second = via.legs
    assert first[0] == "DEL" and first[1] == via.technical_stop == second[0] and second[1] == "JFK"
    assert via.liftable_seats == TYPES["B777-300ER"].seats
    assert via.track_km == pytest.approx(first[2] + second[2])


def test_a_stop_costs_time_on_the_ground_and_in_the_air():
    direct = _sector("DEL-JFK", "A350-900", closures=CLOSED).outbound  # nonstop, restricted
    via = _sector("DEL-JFK", "B787-9", closures=CLOSED).outbound
    assert direct.technical_stop is None and via.technical_stop is not None
    assert via.block_hours - direct.block_hours > 1.5


def test_a_type_that_can_go_nonstop_does():
    for market, code in [("DEL-LHR", "B777-300ER"), ("DEL-JFK", "B777-200LR"), ("DEL-SYD", "B787-9")]:
        assert _sector(market, code, closures=CLOSED).technical_stops == ()


def test_stops_are_not_a_way_to_put_narrowbodies_on_long_haul():
    for market in ("DEL-JFK", "DEL-LHR", "DEL-ORD"):
        for code in ("A321neo", "A321XLR", "B737MAX8"):
            sector = _sector(market, code, closures=CLOSED)
            assert sector.technical_stops == ()
            assert not sector.eligible


def test_medium_haul_never_uses_a_stop():
    """Stops are for ultra-long-haul only: nothing under 9,000 km is routed through one."""
    model = PerformanceModel(CLOSED)
    for market in MARKETS.values():
        for ac in TYPES.values():
            sector = model.sector(market, ac, 1, airports=PORTS)
            if sector.great_circle_km < 9000:
                assert sector.technical_stops == (), (market.market_id, ac.code)


def test_each_sector_of_a_stop_is_costed_as_a_flight():
    """Two landings, two handlings, two maintenance cycles -- and a crew change."""
    physical = build_economics(
        performance=build_performance_model(CLOSED), month=1, calibrated_costs=True
    )
    stopping = physical[("DEL-JFK", "B777-300ER")]
    nonstop = physical[("DEL-JFK", "B777-200LR")]
    assert stopping.technical_stops and not nonstop.technical_stops
    assert stopping.cost.charges > nonstop.cost.charges
    assert stopping.cost.maintenance > nonstop.cost.maintenance
    assert stopping.aircraft_hours_consumed > nonstop.aircraft_hours_consumed
