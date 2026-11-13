"""Expected spill: how many passengers a market really carries when demand varies.

A forecast is a mean. Actual demand for a market on a given day scatters around it --
by day of week, by event, by chance -- and seats cannot be stockpiled: a quiet day's
empty seats do not carry a busy day's overflow. Sizing capacity to the mean therefore
does not carry the mean. On the days demand exceeds capacity the excess is *spilled*;
on the rest, seats fly empty. This is why real networks run in the low-to-mid 80s of
percent load factor rather than at 100%, and why a model with point demand, which
fills every aircraft it schedules, overstates revenue.

With demand `D ~ Normal(mu, sigma)` and capacity `C`, the expected number carried is

    E[min(D, C)]  =  mu - sigma x L((C - mu) / sigma)

where `L(z) = pdf(z) - z x (1 - cdf(z))` is the standard normal loss function. This
is the spill model airline fleet planners have used for decades, with the dispersion
expressed as a coefficient of variation (the "K-factor").

**In the optimiser.** Expected carriage is concave and increasing in capacity, so it
is represented by its chords between a fixed set of breakpoints. For a concave
function that set of inequalities is exactly the piecewise-linear interpolant, which
lies on or below the true curve -- exact at the breakpoints, conservative between.

It is also *homogeneous*: scaling demand and capacity together scales carriage by the
same factor, `E[min(D, C)] = mu x h(C / mu)`. So a chord of `h` with intercept `a` and
slope `b` gives `pax <= a x mu + b x C`, linear in mean demand as well as capacity.
Mean demand is already a linear expression in the model (it is read off the
frequency-level selectors), which means the whole curve costs a handful of
inequalities per market and no extra variables.

**Scope.** Demand is pooled per market per day: a passenger spilled from one
departure is assumed able to take another of the same airline's that day. Spill is
valued at the market's average fare; in reality a revenue-management system spills
the lowest fares first, so the revenue lost to spill is somewhat overstated here.
"""

from __future__ import annotations

import math


def _pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_loss(z: float) -> float:
    """The standard normal loss function `E[(Z - z)+]`."""
    return _pdf(z) - z * (1.0 - _cdf(z))


def expected_carried(mean: float, cv: float, capacity: float) -> float:
    """Expected passengers carried on `capacity` seats, given demand with this mean
    and coefficient of variation. Never more than the mean or the capacity."""
    if mean <= 0.0 or capacity <= 0.0:
        return 0.0
    if cv <= 0.0:
        return min(mean, capacity)
    sigma = cv * mean
    carried = mean - sigma * normal_loss((capacity - mean) / sigma)
    # The normal has a sliver of probability below zero demand; without this clamp
    # that sliver would let carriage exceed a very small capacity by a hair.
    return max(0.0, min(carried, mean, capacity))


def expected_spill(mean: float, cv: float, capacity: float) -> float:
    """Expected passengers turned away."""
    return max(0.0, mean - expected_carried(mean, cv, capacity))


def spill_chords(
    mean: float, cv: float, relative_breakpoints: list[float]
) -> list[tuple[float, float]]:
    """Chords of the expected-carriage curve, as `(intercept, slope)` pairs.

    `relative_breakpoints` are capacities as multiples of mean demand, ascending from
    0. Each chord is the line through two neighbouring breakpoints; together,
    `pax <= intercept + slope x capacity` for all of them reproduces the curve's
    piecewise-linear interpolant. A final horizontal chord caps carriage at the mean.
    """
    if mean <= 0.0:
        return [(0.0, 0.0)]
    points = [(r * mean, expected_carried(mean, cv, r * mean)) for r in relative_breakpoints]
    chords: list[tuple[float, float]] = []
    for (c0, g0), (c1, g1) in zip(points[:-1], points[1:], strict=True):
        slope = (g1 - g0) / (c1 - c0)
        chords.append((g0 - slope * c0, slope))
    chords.append((mean, 0.0))
    return chords


def interpolated_carried(
    mean: float, cv: float, capacity: float, relative_breakpoints: list[float]
) -> float:
    """What the chord representation allows at `capacity` -- the lower envelope the
    optimiser actually sees."""
    return max(
        0.0,
        min(a + b * capacity for a, b in spill_chords(mean, cv, relative_breakpoints)),
    )
