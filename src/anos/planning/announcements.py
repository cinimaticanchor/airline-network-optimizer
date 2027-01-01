"""What Air India has announced, as the network to plan from and the plan to check against.

`data/announced_schedule.csv` records the airline's announcements route by route: what
it flies, will fly from a date, or has stopped flying, each with its source. Two uses:

**The starting network.** Route development otherwise starts from the model's own
re-plan of the airline's markets, which is not the airline's timetable: it flew
Mumbai-New York JFK twice daily where the airline flies it daily, kept Delhi-Chicago
and Delhi-Washington that the airline has suspended, and dropped Mumbai-Toronto that
it flies. `announced_network` builds the network the airline has said it flies on a
date: every route with a published frequency is pinned to it, every route flown at an
unpublished frequency is kept at the minimum weekly pattern or more, every suspended
route is dropped, and every announced route that is not in markets.csv is added with
its demand from the route-development demand model. Hub slot caps rise by the
departures those added routes need -- the airline has said it will fly them.

**The test.** Planned as of a date before an announcement (`known_on`), the plan can be
set against what the airline then announced (`announcement_changes`, `compare`).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

from anos.config import DATA_DIR
from anos.data.loaders import COORDINATED_HUBS
from anos.models import Airport, Market, NetworkPlan

DAYS = 7
ANNOUNCED_FILE = DATA_DIR / "announced_schedule.csv"
# Flown at a frequency the airline has not published: at least the smallest weekly
# pattern the fleet decision allows a type on a route.
UNPUBLISHED_WEEKLY = 3


@dataclass(frozen=True)
class Announcement:
    route: str
    weekly: int | None  # None: flown, frequency not published
    aircraft: str
    effective: date
    until: date | None
    change: str
    announced: date
    source: str


def load_announcements(path=ANNOUNCED_FILE) -> list[Announcement]:
    def day(text: str) -> date | None:
        return date.fromisoformat(text) if text else None

    with open(path, encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return [
            Announcement(
                route=r["route"],
                weekly=int(r["weekly"]) if r["weekly"] else None,
                aircraft=r["aircraft"],
                effective=day(r["effective"]),
                until=day(r["until"]),
                change=r["change"],
                announced=day(r["announced"]),
                source=r["source"],
            )
            for r in rows
        ]


def schedule_on(
    day: date, *, known_on: date | None = None, announcements: list[Announcement] | None = None
) -> dict[str, int | None]:
    """Route -> round trips a week the airline has announced for `day`, counting only
    announcements made by `known_on` (default: all). None where the route is flown at
    an unpublished frequency; 0 where it is suspended or ended. A route whose only
    announcement has lapsed (seasonal service over) is absent. An `operating` row
    records a route already flown when it was written -- the Mumbai expansion's list of
    current routes, say -- so it counts as known before then."""
    rows = announcements if announcements is not None else load_announcements()
    latest: dict[str, Announcement] = {}
    for a in rows:
        if known_on is not None and a.announced > known_on and a.change != "operating":
            continue
        if a.effective > day or (a.until is not None and day > a.until):
            continue
        held = latest.get(a.route)
        if held is None or (a.effective, a.announced) >= (held.effective, held.announced):
            latest[a.route] = a
    return {route: a.weekly for route, a in latest.items()}


def announcement_changes(
    announced: date, *, by: date, announcements: list[Announcement] | None = None
) -> dict[str, tuple[int, int]]:
    """What the announcement made on `announced` changes by `by`: route -> (round trips
    a week before it, after it). Routes it names without changing are left out."""
    rows = announcements if announcements is not None else load_announcements()
    before = schedule_on(by, known_on=announced - timedelta(days=1), announcements=rows)
    after = schedule_on(by, known_on=announced, announcements=rows)
    named = {a.route for a in rows if a.announced == announced}
    out = {}
    for route in sorted(named):
        b, a = before.get(route) or 0, after.get(route)
        if a is not None and a != b:
            out[route] = (b, a)
    return out


@dataclass
class AnnouncedNetwork:
    """The network the airline has said it flies on `day`, ready to plan from."""

    day: date
    markets: list[Market]  # markets.csv, with every announced route not in it added
    pinned: dict[str, float]  # market -> daily frequency, published
    kept: dict[str, float]  # market -> daily floor, flown at an unpublished frequency
    dropped: set[str]  # markets the airline has suspended or stopped
    added: list[str]  # announced routes built from the demand model
    unmodelled: list[str]  # announced routes with an airport the model does not have
    slot_caps: dict[str, float] = field(default_factory=dict)

    def today(self) -> list[Market]:
        """The markets with floors at the announced schedule: the network as flown."""
        floors = {**self.kept, **self.pinned}
        return [replace(m, min_daily_freq=floors.get(m.market_id, 0.0)) for m in self.markets]

    def ceilings(self) -> dict[str, float]:
        """Daily frequency caps that, with `today`'s floors, pin the published routes
        and keep suspended ones unflown."""
        return {**self.pinned, **{mid: 0.0 for mid in self.dropped}}


def announced_network(
    day: date,
    markets: list[Market],
    airports: dict[str, Airport],
    demand_model,
    *,
    known_on: date | None = None,
    announcements: list[Announcement] | None = None,
) -> AnnouncedNetwork:
    """The airline's network on `day` as announced by `known_on`; see the module
    docstring. `demand_model` supplies demand for announced routes not in `markets`."""
    from anos.planning.route_development import market_for

    schedule = schedule_on(day, known_on=known_on, announcements=announcements)
    by_id = {m.market_id: m for m in markets}
    out = list(markets)
    pinned: dict[str, float] = {}
    kept: dict[str, float] = {}
    dropped: set[str] = set()
    added: list[str] = []
    unmodelled: list[str] = []
    for route, weekly in sorted(schedule.items()):
        origin, destination = route.split("-")
        if route not in by_id:
            if weekly == 0:
                continue
            if origin not in airports or destination not in airports:
                unmodelled.append(route)
                continue
            market = market_for(origin, destination, markets, airports, demand_model)
            need = math.ceil((weekly or UNPUBLISHED_WEEKLY) / DAYS)
            market = replace(market, max_daily_freq=max(market.max_daily_freq, need))
            out.append(market)
            by_id[route] = market
            added.append(route)
        if weekly == 0:
            dropped.add(route)
        elif weekly is None:
            kept[route] = UNPUBLISHED_WEEKLY / DAYS
        else:
            pinned[route] = weekly / DAYS
    # The coordinated hubs' caps are the airline's allocation on the routes in
    # markets.csv; routes added from the announcements need departures beyond it.
    caps = {}
    for hub in COORDINATED_HUBS:
        extra = sum({**kept, **pinned}.get(r, 0.0) for r in added if hub in r.split("-"))
        caps[hub] = airports[hub].daily_slot_cap + extra
    return AnnouncedNetwork(
        day=day, markets=out, pinned=pinned, kept=kept, dropped=dropped,
        added=added, unmodelled=unmodelled, slot_caps=caps,
    )


# -- the test ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    route: str
    before: int  # round trips a week before the announcement
    announced: int
    planned: int  # what the plan made before it chose
    offered: bool  # whether the plan could have chosen it at all

    @property
    def agrees(self) -> bool:
        """The plan moved the route the way the airline did, by at least half as much."""
        if self.announced > self.before:
            return self.planned >= self.before + 0.5 * (self.announced - self.before)
        return self.planned <= self.before - 0.5 * (self.before - self.announced)


def compare(plan: NetworkPlan, changes: dict[str, tuple[int, int]], offered: set[str]) -> list[Verdict]:
    """Each changed route: what the airline announced against what `plan` chose.
    `offered` is every market the plan could fly."""
    flown = {mp.market_id: round(mp.total_frequency * DAYS) for mp in plan.market_plans}
    return [
        Verdict(route, before, after, flown.get(route, 0), route in offered)
        for route, (before, after) in sorted(changes.items())
    ]


def render_comparison(verdicts: list[Verdict], unmodelled: set[str] = frozenset()) -> str:
    lines = ["Against what the airline announced (round trips a week)",
             "  route      before  announced  planned"]
    for v in verdicts:
        if v.route in unmodelled:
            note = "not modelled: an airport the model does not have"
        elif not v.offered:
            note = "not offered to the plan"
        else:
            note = "agrees" if v.agrees else "differs"
        lines.append(f"  {v.route:9} {v.before:7} {v.announced:10} {v.planned:8}   {note}")
    judged = [v for v in verdicts if v.route not in unmodelled]
    hits = sum(v.agrees for v in judged)
    lines.append(f"  {hits} of {len(judged)} modelled routes move the way the airline moved them")
    return "\n".join(lines)
