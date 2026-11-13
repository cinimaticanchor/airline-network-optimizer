"""Does the optimiser fly what the airline flies?

A network model can be internally consistent and still describe an airline that does
not exist. The direct check is to compare the frequencies it chooses with the ones
the airline actually schedules (`data/validation/published_frequencies.csv`).

**The comparison has to be made carefully, because the inputs already know the
answer.** Each market in markets.csv carries a minimum and a maximum daily frequency,
and those bounds were drawn from public schedules -- so a model that did nothing but
pick the middle of each market's range would already look good. Three runs are
therefore reported, plus that naive baseline:

  * **as planned** -- the model as it is normally run, floors and caps in place;
  * **economics only** -- service floors released;
  * **unbounded** -- floors released *and* every cap doubled, so that nothing but
    demand, fares, costs, the fleet and the slot allocations decides the answer.

The unbounded run is the real test. The naive baseline says how much of the first
two is the bounds talking.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from functools import lru_cache

from anos.config import VALIDATION_DIR
from anos.models import AircraftType, LegEconomics, Market, NetworkPlan

PUBLISHED_FILE = VALIDATION_DIR / "published_frequencies.csv"


@dataclass(frozen=True)
class PublishedFrequency:
    market_id: str
    weekly: int
    source: str
    note: str

    @property
    def daily(self) -> float:
        return self.weekly / 7.0


@lru_cache(maxsize=1)
def load_published_frequencies() -> dict[str, PublishedFrequency]:
    with open(PUBLISHED_FILE, encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return {
            row["market_id"]: PublishedFrequency(
                market_id=row["market_id"],
                weekly=int(row["weekly"]),
                source=row["source"],
                note=row["note"],
            )
            for row in rows
        }


@dataclass(frozen=True)
class Fit:
    """How closely a set of daily frequencies matches the published ones."""

    n: int
    mean_abs_error: float  # daily round trips
    bias: float  # model minus published, daily round trips
    correlation: float
    within_one: int  # routes within one daily round trip
    published_total: float
    model_total: float


def fit(pairs: list[tuple[float, float]]) -> Fit:
    """Summarise `(published, model)` daily-frequency pairs."""
    n = len(pairs)
    if n == 0:
        return Fit(0, 0.0, 0.0, float("nan"), 0, 0.0, 0.0)
    mean_p = sum(p for p, _ in pairs) / n
    mean_m = sum(m for _, m in pairs) / n
    cov = sum((p - mean_p) * (m - mean_m) for p, m in pairs)
    var_p = sum((p - mean_p) ** 2 for p, _ in pairs)
    var_m = sum((m - mean_m) ** 2 for _, m in pairs)
    return Fit(
        n=n,
        mean_abs_error=sum(abs(m - p) for p, m in pairs) / n,
        bias=mean_m - mean_p,
        correlation=cov / math.sqrt(var_p * var_m) if var_p > 0 and var_m > 0 else float("nan"),
        within_one=sum(1 for p, m in pairs if abs(m - p) <= 1.0),
        published_total=sum(p for p, _ in pairs),
        model_total=sum(m for _, m in pairs),
    )


def compare(plan: NetworkPlan) -> list[tuple[str, float, int]]:
    """`(market, published daily, model daily)` for every published route."""
    flown = {p.market_id: p.total_frequency for p in plan.market_plans}
    return [
        (mid, published.daily, flown.get(mid, 0))
        for mid, published in load_published_frequencies().items()
    ]


def fit_of_plan(plan: NetworkPlan) -> Fit:
    return fit([(published, float(model)) for _, published, model in compare(plan)])


def unbounded(markets: list[Market], *, cap_factor: int = 2, minimum_cap: int = 4) -> list[Market]:
    """The same markets with service floors removed and frequency caps widened, so
    the frequency bounds in the data no longer steer the answer."""
    return [
        replace(
            m,
            min_daily_freq=0,
            max_daily_freq=max(minimum_cap, cap_factor * m.max_daily_freq),
        )
        for m in markets
    ]


@dataclass(frozen=True)
class ScheduleLoad:
    """What the airline's own schedule would take of the model's fleet."""

    body: str  # "narrow" or "wide"
    round_trips: float  # a day
    hours_needed: float  # aircraft-hours a day
    hours_available: float

    @property
    def share(self) -> float:
        return self.hours_needed / self.hours_available if self.hours_available else float("inf")


def schedule_load(
    markets: list[Market],
    economics: dict[tuple[str, str], LegEconomics],
    hours_available: dict[str, float],
    types: dict[str, AircraftType],
) -> dict[str, ScheduleLoad]:
    """Could the model's fleet fly what the airline flies?

    Each modelled route is taken at its published frequency where one is known and
    the middle of its range otherwise, and flown by a narrowbody if one in the fleet
    can do it and a widebody if not -- in each case the type that takes the fewest
    aircraft-hours. The hours that schedule needs are set against the hours the
    fleet has, by body.

    It needs no solve and it is a check on the model, not the airline: the airline
    does fly this schedule, with these aircraft, and has more to fly besides. If the
    model says its fleet cannot, the model has the aircraft too few or too
    unproductive. (That is how an error in the way capacity was counted was found.)
    """
    published = load_published_frequencies()
    in_fleet = {code for code, hours in hours_available.items() if hours > 0}
    needed = {"narrow": 0.0, "wide": 0.0}
    trips = {"narrow": 0.0, "wide": 0.0}
    for market in markets:
        daily = (
            published[market.market_id].daily
            if market.market_id in published
            else (market.min_daily_freq + market.max_daily_freq) / 2.0
        )
        for body in ("narrow", "wide"):
            hours = [
                economics[(market.market_id, code)].aircraft_hours_consumed
                for code in in_fleet
                if types[code].body == body and (market.market_id, code) in economics
            ]
            if hours:
                needed[body] += daily * min(hours)
                trips[body] += daily
                break
    return {
        body: ScheduleLoad(
            body=body,
            round_trips=trips[body],
            hours_needed=needed[body],
            hours_available=sum(h for code, h in hours_available.items() if types[code].body == body),
        )
        for body in ("narrow", "wide")
    }


def bounds_baseline(markets: list[Market]) -> Fit:
    """The fit of a 'model' that just picks the middle of each market's frequency
    range -- how well the data's own bounds predict the schedule with no
    optimisation at all."""
    by_id = {m.market_id: m for m in markets}
    return fit(
        [
            (published.daily, (by_id[mid].min_daily_freq + by_id[mid].max_daily_freq) / 2.0)
            for mid, published in load_published_frequencies().items()
            if mid in by_id
        ]
    )
