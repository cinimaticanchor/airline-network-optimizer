"""Expected spill: the maths, and its effect on the plan."""

from __future__ import annotations

import math
from datetime import date

import pytest

from anos.config import load_params
from anos.forecast.spill import (
    expected_carried,
    expected_spill,
    interpolated_carried,
    normal_loss,
    spill_chords,
)

PAR = load_params()
CV = PAR.demand_cv
BREAKPOINTS = PAR.spill_breakpoints
TARGET = date(2027, 3, 1)
MODEL = {
    "mission_performance": True,
    "soft_service_floors": True,
    "fixed_ownership": True,
    "calibrated_costs": True,
}


# -- the maths ---------------------------------------------------------------


def test_normal_loss_reference_values():
    assert normal_loss(0.0) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi))
    assert normal_loss(4.0) == pytest.approx(0.0, abs=1e-5)
    # Far below the mean the loss is just the distance to it.
    assert normal_loss(-4.0) == pytest.approx(4.0, abs=1e-4)


def test_carriage_never_exceeds_demand_or_seats():
    for capacity in (0, 20, 90, 150, 180, 240, 400, 2000):
        carried = expected_carried(180.0, CV, capacity)
        assert 0.0 <= carried <= min(180.0, capacity) + 1e-9


def test_capacity_equal_to_mean_demand_does_not_carry_the_mean():
    """The whole point: seats sized to the forecast spill on the busy days and fly
    empty on the quiet ones."""
    carried = expected_carried(180.0, CV, 180.0)
    assert carried == pytest.approx(180.0 * (1.0 - CV * normal_loss(0.0)))
    assert 0.85 < carried / 180.0 < 0.90


def test_carriage_rises_with_capacity_at_a_falling_rate():
    capacities = [0, 60, 120, 180, 240, 300, 360]
    carried = [expected_carried(180.0, CV, c) for c in capacities]
    gains = [b - a for a, b in zip(carried, carried[1:], strict=False)]
    assert all(g >= -1e-9 for g in gains)
    assert all(later <= earlier + 1e-9 for earlier, later in zip(gains, gains[1:], strict=False))


def test_carriage_scales_with_demand_and_capacity_together():
    """Homogeneity -- the property that lets the optimiser use one set of chords."""
    base = expected_carried(100.0, CV, 120.0)
    assert expected_carried(700.0, CV, 840.0) == pytest.approx(7.0 * base)


def test_no_variation_collapses_to_the_point_model():
    assert expected_carried(180.0, 0.0, 150.0) == 150.0
    assert expected_carried(180.0, 0.0, 220.0) == 180.0


def test_more_variable_demand_spills_more():
    assert expected_spill(180.0, 0.40, 200.0) > expected_spill(180.0, 0.20, 200.0) > 0


def test_ample_capacity_carries_nearly_everyone():
    assert expected_spill(180.0, CV, 2.2 * 180.0) < 0.01


def test_zero_demand_or_capacity_carries_nobody():
    assert expected_carried(0.0, CV, 180.0) == 0.0
    assert expected_carried(180.0, CV, 0.0) == 0.0
    assert spill_chords(0.0, CV, BREAKPOINTS) == [(0.0, 0.0)]


def test_chords_are_exact_at_breakpoints_and_conservative_between():
    mean = 240.0
    for r in BREAKPOINTS:
        assert interpolated_carried(mean, CV, r * mean, BREAKPOINTS) == pytest.approx(
            expected_carried(mean, CV, r * mean), abs=1e-6
        )
    for r in (0.2, 0.5, 0.68, 0.83, 0.95, 1.05, 1.18, 1.35, 1.6, 2.0, 3.0):
        envelope = interpolated_carried(mean, CV, r * mean, BREAKPOINTS)
        truth = expected_carried(mean, CV, r * mean)
        assert envelope <= truth + 1e-6
        # ...and never far below it: the breakpoints are dense where the curve bends.
        assert envelope >= truth - 0.012 * mean


def test_unit_chords_scale_to_any_demand():
    unit = spill_chords(1.0, CV, BREAKPOINTS)
    scaled = spill_chords(350.0, CV, BREAKPOINTS)
    for (a1, b1), (a, b) in zip(unit, scaled, strict=True):
        assert a == pytest.approx(350.0 * a1)
        assert b == pytest.approx(b1)


# -- in the solver -----------------------------------------------------------


@pytest.fixture(scope="module")
def point_plan(solved):
    return solved(TARGET, **MODEL)


@pytest.fixture(scope="module")
def spill_plan(solved):
    return solved(TARGET, demand_uncertainty=True, **MODEL)


def test_point_demand_is_still_the_default(point_plan):
    assert not point_plan.demand_uncertainty
    assert "demand_uncertainty" not in point_plan.model_kwargs()
    assert any(p.load_factor > 0.995 for p in point_plan.market_plans if p.total_frequency)


def test_the_flag_is_recorded_on_the_plan(spill_plan):
    assert spill_plan.demand_uncertainty
    assert spill_plan.model_kwargs()["demand_uncertainty"] is True


def test_every_market_respects_the_expected_carriage_curve(spill_plan):
    for mp in spill_plan.market_plans:
        if mp.total_frequency == 0:
            continue
        limit = expected_carried(mp.demand_effective, CV, mp.seats_offered)
        assert mp.pax_carried <= limit + 1.0, mp.market_id


def test_nothing_flies_full_once_demand_varies(point_plan, spill_plan):
    """Under point demand dozens of routes sit at exactly 100%. With demand varying
    none does -- though a slot-starved trunk, where demand far exceeds the seats that
    can be offered, comes within a percent of it."""
    def near_full(plan):
        return [p for p in plan.market_plans if p.total_frequency and p.load_factor > 0.995]

    flown = [p for p in spill_plan.market_plans if p.total_frequency]
    assert max(p.load_factor for p in flown) < 0.999
    assert not near_full(spill_plan)
    assert len(near_full(point_plan)) > 10


def test_network_load_factor_lands_where_real_networks_do(point_plan, spill_plan):
    """Point demand fills what it schedules (over 90%). Real full-service networks
    run in the low-to-mid 80s."""
    assert point_plan.network_load_factor > 0.90
    assert 0.78 < spill_plan.network_load_factor < 0.90


def test_ignoring_variation_overstates_the_result(point_plan, spill_plan):
    assert spill_plan.total_contribution_usd < point_plan.total_contribution_usd
    assert spill_plan.operating_result_usd < point_plan.operating_result_usd


def test_spill_is_reported_per_market(spill_plan):
    spilling = [p for p in spill_plan.market_plans if p.total_frequency and p.spilled_demand > 1]
    assert len(spilling) > 40
