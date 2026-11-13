"""The performance model against published figures it was not fitted to.

These are regression guards on *accuracy*: the thresholds sit a little above the
error the model achieves today, so a change to the physics or its data that makes
the model materially worse fails here rather than passing unnoticed.
"""

from __future__ import annotations

import pytest

from anos.data.loaders import load_aircraft_performance_config, load_aircraft_types
from anos.performance.mission import max_range_km
from anos.performance.sector import (
    brochure_airframes,
    calibrated_range_factors,
    operating_airframes,
    reserve_policy,
)
from anos.performance.validation import (
    calibration_table,
    check_block_times,
    check_fuel_burn,
    summarise,
)


def test_every_fleet_type_has_performance_data():
    assert set(load_aircraft_performance_config()["types"]) == set(load_aircraft_types())


def test_calibration_reproduces_each_published_design_range():
    raw = load_aircraft_performance_config()
    density = float(raw["fuel_density_kg_per_l"])
    factors = calibrated_range_factors()
    from dataclasses import replace

    for code, spec in raw["types"].items():
        if "design_point" not in spec:
            continue
        point = spec["design_point"]
        brochure = replace(
            brochure_airframes()[code],
            mtow_kg=float(point.get("mtow_kg", spec["mtow_kg"])),
            mzfw_kg=float("inf"),
            oew_kg=float(point.get("oew_kg", spec["oew_kg"])),
            fuel_capacity_kg=float(point.get("fuel_capacity_l", spec["fuel_capacity_l"])) * density,
            range_factor_km=factors[code],
        )
        reach = max_range_km(brochure, point["pax"] * point["pax_weight_kg"], reserve_policy())
        assert reach == pytest.approx(point["range_km"], abs=2), code


def test_range_factors_are_physically_ordered():
    """New-generation engines beat the ones they replaced; clean-sheet twins beat the 777."""
    k = calibrated_range_factors()
    assert k["A320neo"] > k["A320ceo"]
    assert k["B787-9"] > k["B777-300ER"]
    assert k["A350-900"] > k["B777-300ER"]
    assert k["B777-9"] > k["B777-300ER"]
    # Every value is in the range real jet transports occupy.
    assert all(22_000 < v < 40_000 for v in k.values())


def test_inherited_calibrations_match_their_source():
    k = calibrated_range_factors()
    assert k["A321XLR"] == k["A321neo"]
    assert k["A321ceo"] == k["A320ceo"]
    assert {code for code, _, how in calibration_table() if how.startswith("inherits")} == {
        "A321XLR",
        "A321ceo",
    }


def test_the_airline_aircraft_flies_less_far_than_the_brochure_one():
    types = load_aircraft_types()
    for code, operating in operating_airframes().items():
        payload = types[code].seats * 95.0
        if payload > brochure_airframes()[code].max_structural_payload_kg:
            continue
        assert max_range_km(operating, payload) < max_range_km(brochure_airframes()[code], payload)


def test_fuel_burn_matches_published_figures_out_of_sample():
    checks = check_fuel_burn()
    assert len(checks) >= 25
    summary = summarise([c.error for c in checks])
    # Achieved: mean 0.0%, mean absolute 6.5%, RMS 8.2%. The published sources are
    # themselves only consistent to about +/-10%.
    assert abs(summary.mean) < 0.03
    assert summary.mean_abs < 0.08
    assert summary.rms < 0.10
    assert abs(summary.worst) < 0.22


def test_the_in_service_factor_centres_the_residual():
    """The one network-wide scalar exists to remove the brochure calibration's bias."""
    brochure = summarise([c.error for c in check_fuel_burn(in_service=False)])
    in_service = summarise([c.error for c in check_fuel_burn(in_service=True)])
    assert brochure.mean < 0  # brochure calibration alone runs light
    assert abs(in_service.mean) < abs(brochure.mean)


def test_block_times_match_the_published_timetable():
    checks = check_block_times()
    assert len(checks) >= 14
    minutes = summarise([c.error_min for c in checks])
    # Achieved: mean +0.4 min, mean absolute 16 min, on sectors of 2 to 17.5 hours.
    assert abs(minutes.mean) < 8
    assert minutes.mean_abs < 22
    relative = summarise([c.error_min / c.published_low_min for c in checks])
    assert relative.mean_abs < 0.035
    assert abs(relative.worst) < 0.10


def test_the_timetable_asymmetry_is_reproduced():
    """Westbound is scheduled longer than eastbound, by roughly what the model says."""
    by_key = {(c.origin, c.destination, c.month): c for c in check_block_times()}
    for west, east, month in [(("DEL", "LHR"), ("LHR", "DEL"), 1), (("DEL", "JFK"), ("JFK", "DEL"), 1)]:
        published = by_key[(*west, month)].published_low_min - by_key[(*east, month)].published_low_min
        modelled = by_key[(*west, month)].model_min - by_key[(*east, month)].model_min
        assert published > 60 and modelled > 60
        assert modelled == pytest.approx(published, abs=45)
