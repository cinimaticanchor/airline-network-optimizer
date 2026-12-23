"""Geometry, winds and closed-airspace routing."""

from __future__ import annotations

import pytest

from anos.data.loaders import load_airports
from anos.models import great_circle_km
from anos.performance import airspace
from anos.performance.geodesy import (
    initial_bearing_deg,
    intermediate_point,
    route_length_km,
    sample_leg,
    sample_route,
)
from anos.performance.winds import fly_track, load_wind_field

PORTS = load_airports()


def _ll(iata: str) -> tuple[float, float]:
    return PORTS[iata].lat, PORTS[iata].lon


# -- geodesy -----------------------------------------------------------------


def test_bearings_on_the_cardinal_directions():
    assert initial_bearing_deg(0, 0, 10, 0) == pytest.approx(0.0)
    assert initial_bearing_deg(0, 0, 0, 10) == pytest.approx(90.0)
    assert initial_bearing_deg(0, 0, -10, 0) == pytest.approx(180.0)
    assert initial_bearing_deg(0, 0, 0, -10) == pytest.approx(270.0)


def test_intermediate_point_endpoints_and_midpoint():
    a, b = _ll("DEL"), _ll("LHR")
    assert intermediate_point(*a, *b, 0.0) == pytest.approx(a)
    assert intermediate_point(*a, *b, 1.0) == pytest.approx(b)
    mid = intermediate_point(*a, *b, 0.5)
    total = great_circle_km(*a, *b)
    assert great_circle_km(*a, *mid) == pytest.approx(total / 2, rel=1e-6)
    assert great_circle_km(*mid, *b) == pytest.approx(total / 2, rel=1e-6)


def test_sampling_preserves_length():
    a, b = _ll("DEL"), _ll("JFK")
    segments = sample_leg(a, b)
    assert sum(s.length_km for s in segments) == pytest.approx(great_circle_km(*a, *b), rel=1e-6)
    assert max(s.length_km for s in segments) <= 150.0 + 1e-6


def test_a_degenerate_leg_has_no_segments():
    assert sample_leg(_ll("DEL"), _ll("DEL")) == []


# -- winds -------------------------------------------------------------------


def test_the_winter_jet_is_stronger_than_the_summer_one_over_north_india():
    winds = load_wind_field()
    assert winds.zonal_wind_ms(30, 77, 1) > 2 * winds.zonal_wind_ms(30, 77, 7)


def test_the_monsoon_brings_easterlies_over_peninsular_india():
    winds = load_wind_field()
    assert winds.zonal_wind_ms(12, 77, 7) < 0 < winds.zonal_wind_ms(12, 77, 1)


def test_the_strongest_winter_jet_is_over_east_asia():
    winds = load_wind_field()
    assert winds.zonal_wind_ms(32, 135, 1) > winds.zonal_wind_ms(32, 60, 1)


def test_westbound_is_longer_through_the_air_than_eastbound():
    west = fly_track(sample_leg(_ll("DEL"), _ll("LHR")), 1, 900)
    east = fly_track(sample_leg(_ll("LHR"), _ll("DEL")), 1, 900)
    assert west.mean_tailwind_kmh < 0 < east.mean_tailwind_kmh
    assert west.esad_km > west.track_km > east.esad_km
    assert west.air_hours > east.air_hours


def test_still_air_distance_equals_track_when_the_wind_is_calm():
    """With no wind at all ESAD collapses to the ground distance."""
    from dataclasses import replace

    winds = load_wind_field()
    calm = replace(
        winds,
        january_ms=tuple(0.0 for _ in winds.january_ms),
        july_ms=tuple(0.0 for _ in winds.july_ms),
        regional=(),
    )
    flown = fly_track(sample_leg(_ll("DEL"), _ll("SIN")), 1, 850, field=calm)
    assert flown.esad_km == pytest.approx(flown.track_km)
    assert flown.air_hours == pytest.approx(flown.track_km / 850)


def test_a_reliability_headwind_always_lengthens_the_sector():
    segments = sample_leg(_ll("LHR"), _ll("DEL"))  # a tailwind sector
    mean = fly_track(segments, 1, 900)
    bad_day = fly_track(segments, 1, 900, adverse_bias_ms=8)
    assert bad_day.esad_km > mean.esad_km


# -- airspace ----------------------------------------------------------------


def test_open_skies_route_is_the_great_circle():
    assert airspace.route(_ll("DEL"), _ll("LHR"), frozenset()) == (_ll("DEL"), _ll("LHR"))


def test_a_route_that_misses_every_closure_is_left_alone():
    # Mumbai-Singapore goes nowhere near Pakistan, Tibet or Ukraine.
    waypoints = airspace.route(_ll("BOM"), _ll("SIN"), airspace.default_closures())
    assert waypoints == (_ll("BOM"), _ll("SIN"))


def test_delhi_london_detours_south_around_pakistan():
    direct = great_circle_km(*_ll("DEL"), *_ll("LHR"))
    waypoints = list(airspace.route(_ll("DEL"), _ll("LHR"), frozenset({"PAK", "TIBET"})))
    detoured = route_length_km(waypoints)

    assert len(waypoints) > 2
    # Reported at 60-120 minutes of extra flying: 700-1,700 km.
    assert 700 < detoured - direct < 1700
    # ...and it goes out over the Arabian Sea, not north through China.
    assert min(lat for lat, _ in waypoints) < 24.0
    assert max(lat for lat, _ in waypoints[:-1]) < 40.0


def test_a_detour_never_enters_closed_airspace():
    active = frozenset({"PAK", "TIBET", "UKR"})
    closures = [airspace.load_closures()[c] for c in active]
    for origin, destination in [("DEL", "LHR"), ("DEL", "JFK"), ("DEL", "NRT"), ("DEL", "DXB")]:
        waypoints = list(airspace.route(_ll(origin), _ll(destination), active))
        for seg in sample_route(waypoints, max_segment_km=40):
            assert not any(c.contains(seg.lat, seg.lon) for c in closures), (origin, destination)


def test_a_detour_is_never_shorter_than_the_great_circle():
    active = airspace.default_closures()
    for market in [("DEL", "FRA"), ("DEL", "SFO"), ("DEL", "ICN"), ("BOM", "LHR")]:
        a, b = _ll(market[0]), _ll(market[1])
        assert route_length_km(list(airspace.route(a, b, active))) >= great_circle_km(*a, *b) - 1e-6


def test_routes_are_symmetric_in_length():
    active = airspace.default_closures()
    out = route_length_km(list(airspace.route(_ll("DEL"), _ll("LHR"), active)))
    back = route_length_km(list(airspace.route(_ll("LHR"), _ll("DEL"), active)))
    assert out == pytest.approx(back, rel=1e-6)


def test_closing_more_airspace_cannot_shorten_a_route():
    a, b = _ll("DEL"), _ll("FRA")
    lengths = [
        route_length_km(list(airspace.route(a, b, frozenset(active))))
        for active in ([], ["TIBET"], ["TIBET", "PAK"], ["TIBET", "PAK", "IRN"])
    ]
    assert lengths == sorted(lengths)
    assert lengths[-1] > lengths[-2]  # Iran on top of Pakistan really does bite


def test_tibet_pushes_delhi_tokyo_south_of_the_himalaya():
    waypoints = list(airspace.route(_ll("DEL"), _ll("NRT"), frozenset({"TIBET"})))
    assert len(waypoints) > 2
    assert route_length_km(waypoints) > great_circle_km(*_ll("DEL"), *_ll("NRT")) * 1.02


def test_an_unknown_closure_is_an_error_not_silently_ignored():
    with pytest.raises(KeyError):
        airspace.route(_ll("DEL"), _ll("LHR"), frozenset({"ATLANTIS"}))


def test_an_endpoint_inside_closed_airspace_is_an_error():
    karachi = (24.9, 67.16)
    with pytest.raises(ValueError):
        airspace.route(_ll("DEL"), karachi, frozenset({"PAK"}))


def test_point_in_polygon():
    pak = airspace.load_closures()["PAK"]
    assert pak.contains(30.2, 67.0)  # Quetta
    assert pak.contains(24.9, 67.16)  # Karachi
    assert not pak.contains(*_ll("DEL"))
    assert not pak.contains(*_ll("DXB"))


def test_no_airport_in_the_network_lies_inside_closed_airspace():
    """An Indian airport near the border inside a closure outline cannot be routed
    to at all. Amritsar, Jammu and Leh once were, when the outlines ran straight past
    them."""
    from anos.data.loaders import load_airports
    from anos.performance.airspace import load_closures

    inside = [
        (code, name)
        for code, airport in load_airports().items()
        for name, closure in load_closures().items()
        if closure.contains(airport.lat, airport.lon)
    ]
    assert inside == []
