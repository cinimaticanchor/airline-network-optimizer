"""The Breguet mission model: mass limits, reserves, calibration.

These tests pin the *physics* -- relationships that must hold for any aircraft --
rather than particular fuel figures, which belong to the validation tests.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from anos.performance.mission import (
    Airframe,
    ReservePolicy,
    calibrate_range_factor,
    fly_mission,
    max_payload_kg,
    max_range_km,
    payload_range_curve,
)

# A generic single-aisle, round numbers.
NARROW = Airframe(
    code="TEST",
    mtow_kg=79_000,
    mzfw_kg=64_000,
    oew_kg=44_000,
    fuel_capacity_kg=19_000,
    cruise_kmh=830,
    range_factor_km=28_000,
)
NO_RESERVES = ReservePolicy(
    contingency_fraction=0.0, alternate_km=0.0, hold_hours=0.0, climb_penalty_fraction=0.0
)


def test_without_reserves_the_model_is_exactly_the_breguet_equation():
    payload = 15_000
    flown = fly_mission(NARROW, 3000, payload, NO_RESERVES)
    zfw = NARROW.oew_kg + payload
    assert flown.takeoff_weight_kg == pytest.approx(zfw * math.exp(3000 / 28_000))
    assert flown.landing_weight_kg == pytest.approx(zfw)
    assert flown.reserve_fuel_kg == pytest.approx(0.0)


def test_masses_reconcile():
    flown = fly_mission(NARROW, 2500, 16_000)
    zfw = NARROW.oew_kg + 16_000
    assert flown.takeoff_weight_kg == pytest.approx(zfw + flown.trip_fuel_kg + flown.reserve_fuel_kg)
    assert flown.landing_weight_kg == pytest.approx(zfw + flown.reserve_fuel_kg)
    assert flown.fuel_loaded_kg == pytest.approx(flown.takeoff_weight_kg - zfw)


def test_contingency_is_the_stated_share_of_trip_fuel():
    only_contingency = ReservePolicy(
        contingency_fraction=0.05, alternate_km=0.0, hold_hours=0.0, climb_penalty_fraction=0.0
    )
    flown = fly_mission(NARROW, 4000, 15_000, only_contingency)
    assert flown.reserve_fuel_kg == pytest.approx(0.05 * flown.trip_fuel_kg)


def test_fuel_per_km_rises_with_distance_because_fuel_is_carried():
    """The whole reason a flat hourly burn is wrong: a long sector burns more per km."""
    short = fly_mission(NARROW, 1500, 15_000, NO_RESERVES)
    long = fly_mission(NARROW, 4500, 15_000, NO_RESERVES)
    assert long.trip_fuel_kg / 4500 > short.trip_fuel_kg / 1500


def test_heavier_payload_burns_more_fuel():
    light = fly_mission(NARROW, 3000, 10_000)
    heavy = fly_mission(NARROW, 3000, 18_000)
    assert heavy.trip_fuel_kg > light.trip_fuel_kg


def test_each_mass_limit_is_reported():
    assert fly_mission(NARROW, 500, 25_000).limit == "mzfw"
    assert fly_mission(NARROW, 5000, 19_000).limit == "mtow"
    # Light enough to stay under MTOW, far enough to run the tanks dry.
    assert fly_mission(NARROW, 9000, 2_000).limit == "fuel_capacity"
    ok = fly_mission(NARROW, 2000, 15_000)
    assert ok.feasible and ok.limit == "none"


def test_max_payload_is_exactly_at_the_binding_limit():
    for distance in (500, 3000, 5000, 7500):
        payload, limit = max_payload_kg(NARROW, distance)
        at_limit = fly_mission(NARROW, distance, payload)
        assert at_limit.feasible, (distance, limit)
        over = fly_mission(NARROW, distance, payload + 50)
        assert not over.feasible and over.limit == limit


def test_payload_range_curve_has_the_three_classic_regimes_in_order():
    curve = payload_range_curve(NARROW, step_km=100)
    limits = [limit for _, _, limit in curve]
    # Deduplicate consecutive repeats: the regimes must appear in this order.
    regimes = [limits[0]] + [b for a, b in zip(limits, limits[1:], strict=False) if a != b]
    assert regimes == ["mzfw", "mtow", "fuel_capacity"]

    payloads = [payload for _, payload, _ in curve]
    assert all(a >= b - 1e-6 for a, b in zip(payloads, payloads[1:], strict=False))


def test_payload_falls_fastest_once_the_tanks_are_full():
    """Past the tank limit every extra km costs payload one-for-one in fuel not carried,
    which is why ultra-long-haul capability collapses so abruptly."""
    curve = payload_range_curve(NARROW, step_km=100)
    slope = {
        limit: next(
            (p0 - p1)
            for (d0, p0, l0), (d1, p1, l1) in zip(curve, curve[1:], strict=False)
            if l0 == l1 == limit
        )
        for limit in ("mtow", "fuel_capacity")
    }
    assert slope["fuel_capacity"] > slope["mtow"] > 0


def test_max_range_inverts_max_payload():
    payload = 14_000
    reach = max_range_km(NARROW, payload)
    liftable, _ = max_payload_kg(NARROW, reach)
    assert liftable == pytest.approx(payload, abs=5)


def test_a_payload_over_the_structural_limit_has_no_range():
    assert max_range_km(NARROW, NARROW.max_structural_payload_kg + 1) == 0.0


def test_a_sector_beyond_reach_reports_negative_payload():
    payload, _ = max_payload_kg(NARROW, 15_000)
    assert payload < 0


def test_calibration_reproduces_the_design_point_exactly():
    fitted = calibrate_range_factor(NARROW, design_range_km=6300, design_payload_kg=15_675)
    calibrated = replace(NARROW, range_factor_km=fitted)
    assert max_range_km(calibrated, 15_675) == pytest.approx(6300, abs=1)


def test_a_more_efficient_airframe_flies_further_and_burns_less():
    better = replace(NARROW, range_factor_km=NARROW.range_factor_km * 1.15)
    assert max_range_km(better, 15_000) > max_range_km(NARROW, 15_000)
    assert (
        fly_mission(better, 3000, 15_000).trip_fuel_kg
        < fly_mission(NARROW, 3000, 15_000).trip_fuel_kg
    )


def test_reserves_cost_range():
    assert max_range_km(NARROW, 15_000) < max_range_km(NARROW, 15_000, NO_RESERVES)
