"""Every figure the README quotes, measured from the model in one run.

The README's account of what the model says is a list of numbers, and nearly every
change to the model moves most of them. Re-measuring them a few at a time is how a
document drifts away from the code it describes. `anos figures` gathers them: the
headline result, how full the hubs and the fleet are, what a slot or an aircraft is
worth at the margin, which routes lose money, fly less than daily or need a
refuelling stop, what planning by the week and selling by cabin are each worth, and
how far the standard shocks move the result.

`plan_figures` reads one solved plan and solves nothing. `comparison_figures` and
`scenario_figures` re-solve the network, several times.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from anos.config import Params, load_params
from anos.costs.economics import economics_for_plan
from anos.data.loaders import COORDINATED_HUBS, load_aircraft_types, load_airports
from anos.models import NetworkPlan
from anos.optimize.fleet_assignment import solve_network
from anos.scenarios.engine import (
    airspace_suite,
    delivery_slip,
    demand_shock,
    fuel_shock,
    run_scenario,
)

DAYS = 7
PREMIUM_CABINS = ("first", "business", "premium_economy")


@dataclass
class PlanFigures:
    """What one plan says. Money is US dollars a day."""

    as_of: date
    solve_note: str
    revenue: float
    premium_revenue: float
    premium_share: float  # of passenger revenue
    cargo_revenue: float
    cargo_tonnes: float
    variable_cost: float
    contribution: float
    ownership: float
    operating_result: float
    load_factor: float
    fullest_route: tuple[str, float]
    markets_served: int
    markets: int
    hub_departures: dict[str, tuple[float, int]]  # hub -> (used, slot cap)
    slot_values: dict[str, float]
    utilisation: dict[str, float]  # type -> share of its hours used
    marginal_aircraft: list[tuple[str, float, float]]  # (type, value, ownership)
    loss_making: list[tuple[str, float]]  # (market, margin), worst first
    less_than_daily: list[tuple[str, int]]  # (market, round trips a week)
    stops: list[tuple[str, str, int, tuple[str, ...]]]  # (market, type, weekly, stops)
    # Flown nonstop, but with seats left empty to make the range.
    seats_blocked: list[tuple[str, str, int, int]] = field(default_factory=list)  # (.., seats)
    # One-stop itineraries through a hub, when the plan sold any: (market, pax each way a day).
    one_stop: list[tuple[str, float]] = field(default_factory=list)
    connection_hubs: tuple[str, ...] = ()
    unmet_floors: dict[str, float] = field(default_factory=dict)


def plan_figures(plan: NetworkPlan, params: Params | None = None) -> PlanFigures:
    """The figures one solved plan carries."""
    par = params or load_params()
    types = load_aircraft_types()
    ports = load_airports()
    economics = economics_for_plan(plan, par)
    flown = [mp for mp in plan.market_plans if mp.total_frequency > 0]

    revenue = plan.total_revenue_usd
    cargo = plan.total_cargo_revenue_usd
    by_cabin = plan.revenue_by_fare_class()
    premium = sum(by_cabin.get(cabin, 0.0) for cabin in PREMIUM_CABINS)
    passenger = revenue - cargo

    stops, blocked = [], []
    for mp in flown:
        for code, daily in mp.frequencies.items():
            econ = economics.get((mp.market_id, code))
            if daily <= 0 or econ is None:
                continue
            weekly = round(daily * DAYS)
            if econ.technical_stops:
                stops.append((mp.market_id, code, weekly, tuple(econ.technical_stops)))
            elif econ.seats_blocked > 0:
                blocked.append((mp.market_id, code, weekly, round(econ.seats_blocked)))

    fullest = max(flown, key=lambda mp: mp.load_factor, default=None)
    return PlanFigures(
        as_of=plan.as_of,
        solve_note=plan.solve_note,
        revenue=revenue,
        premium_revenue=premium,
        premium_share=premium / passenger if passenger > 0 else 0.0,
        cargo_revenue=cargo,
        cargo_tonnes=plan.total_cargo_kg / 1000.0,
        variable_cost=revenue - plan.total_contribution_usd,
        contribution=plan.total_contribution_usd,
        ownership=plan.fleet_ownership_usd_per_day,
        operating_result=plan.operating_result_usd,
        load_factor=plan.network_load_factor,
        fullest_route=(fullest.market_id, fullest.load_factor) if fullest else ("", 0.0),
        markets_served=len(flown),
        markets=len(plan.market_plans),
        hub_departures={
            hub: (
                sum(mp.total_frequency for mp in flown if hub in mp.market_id.split("-")),
                ports[hub].daily_slot_cap,
            )
            for hub in COORDINATED_HUBS
        },
        slot_values=dict(plan.slot_values_usd),
        utilisation={
            code: plan.fleet_used.get(code, 0.0) / available
            for code, available in sorted(plan.fleet_available.items())
            if available > 0
        },
        marginal_aircraft=plan.marginal_aircraft(types),
        loss_making=sorted(
            ((mp.market_id, mp.revenue_usd - mp.cost_usd) for mp in flown if mp.revenue_usd < mp.cost_usd),
            key=lambda row: row[1],
        ),
        less_than_daily=sorted(
            ((mp.market_id, round(mp.total_frequency * DAYS)) for mp in flown if mp.total_frequency < 1),
            key=lambda row: (row[1], row[0]),
        ),
        stops=sorted(stops),
        seats_blocked=sorted(blocked),
        one_stop=sorted(
            ((mp.market_id, mp.connecting_pax_carried) for mp in plan.market_plans if mp.connecting_pax_carried > 0),
            key=lambda row: -row[1],
        ),
        connection_hubs=plan.connection_hubs,
        unmet_floors=dict(plan.unmet_floors),
    )


@dataclass
class Comparison:
    """The same network with one modelling choice switched off."""

    label: str
    operating_result: float
    markets_served: int
    focus_mix: dict[str, int]  # weekly round trips by type on the focus route


def _weekly_mix(plan: NetworkPlan, market_id: str) -> dict[str, int]:
    for mp in plan.market_plans:
        if mp.market_id == market_id:
            return {code: round(n * DAYS) for code, n in sorted(mp.frequencies.items()) if n > 0}
    return {}


def comparison_figures(
    plan: NetworkPlan, target: date, *, focus_route: str = "DEL-LHR"
) -> list[Comparison]:
    """What planning by the week and selling by cabin are each worth: the plan as
    solved, then held to whole daily frequencies, then sold at one blended fare.
    Each is a full re-solve with everything else as the plan had it."""
    model = plan.model_kwargs()
    rows = [
        Comparison(
            "as planned", plan.operating_result_usd, plan.markets_served(),
            _weekly_mix(plan, focus_route),
        )
    ]
    switches = (
        ("whole daily frequencies", "weekly_frequencies"),
        ("one blended fare", "cabin_revenue"),
    )
    for label, flag in switches:
        if not model.get(flag):
            continue
        other = solve_network(target, **{**model, flag: False})
        rows.append(
            Comparison(
                label, other.operating_result_usd, other.markets_served(),
                _weekly_mix(other, focus_route),
            )
        )
    return rows


def scenario_figures(plan: NetworkPlan, target: date) -> list[tuple[str, str, float]]:
    """`(name, description, change in the operating result)` for the shocks the
    README quotes: fuel, demand, a delivery slip, and each airspace change."""
    shocks = [fuel_shock(25), demand_shock(-12), delivery_slip(12), *airspace_suite(plan)]
    out = []
    for shock in shocks:
        result = run_scenario(shock, target, plan)
        out.append((shock.name, shock.description, result.contribution_delta_usd))
    return out


def _m(value: float, *, signed: bool = False) -> str:
    sign = "-" if value < 0 else ("+" if signed else "")
    return f"{sign}${abs(value) / 1e6:,.2f}M"


def _k(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value) / 1e3:,.1f}k"


def render_figures(
    figures: PlanFigures,
    comparisons: list[Comparison] | None = None,
    scenarios: list[tuple[str, str, float]] | None = None,
) -> str:
    """The figures as plain text, grouped the way the README uses them."""
    f = figures
    lines = [
        f"Figures for {f.as_of}" + (f"  ({f.solve_note})" if f.solve_note else ""),
        "",
        "Per day",
        f"  revenue                 {_m(f.revenue)}",
        f"    premium cabins        {_m(f.premium_revenue)}  ({f.premium_share:.1%} of passenger revenue)",
        f"    belly cargo           {_m(f.cargo_revenue)}  ({f.cargo_tonnes:,.0f} t)",
        f"  variable cost           {_m(f.variable_cost)}",
        f"  contribution            {_m(f.contribution)}",
        f"  fleet ownership         {_m(f.ownership)}",
        f"  operating result        {_m(f.operating_result)}",
        f"  load factor             {f.load_factor:.1%}   (fullest route {f.fullest_route[0]} at {f.fullest_route[1]:.1%})",
        f"  markets served          {f.markets_served} of {f.markets}",
    ]
    if f.unmet_floors:
        lines.append(f"  service floors unmet    {', '.join(sorted(f.unmet_floors))}")

    lines += ["", "Hubs: departures a day used, of the slot cap"]
    for hub, (used, cap) in f.hub_departures.items():
        worth = f.slot_values.get(hub)
        note = f"one more slot is worth {_k(worth)}" if worth else "slack, so a slot is worth nothing"
        lines.append(f"  {hub}   {used:6.1f} of {cap:<4d} {note}")

    lines += ["", "Fleet: share of each type's hours used"]
    lines.append("  " + "   ".join(f"{code} {share:.0%}" for code, share in f.utilisation.items()))

    lines += ["", "One more aircraft: value a day against ownership a day"]
    for code, value, ownership in f.marginal_aircraft:
        verdict = "worth owning" if value > ownership else "not worth owning"
        lines.append(f"  {code:<11}{_k(value):>9}  against {_k(ownership):>8}   {verdict}")

    lines += ["", f"Routes below their own variable cost: {len(f.loss_making)}"]
    for market_id, margin in f.loss_making[:3]:
        lines.append(f"  {market_id:<9}{_k(margin):>10} a day")

    lines += ["", f"Routes flown less than daily: {len(f.less_than_daily)}"]
    if f.less_than_daily:
        lines.append("  " + "   ".join(f"{market_id} {weekly}/wk" for market_id, weekly in f.less_than_daily))

    lines += ["", f"Route-and-type pairs that land to refuel: {len(f.stops)}"]
    for market_id, code, weekly, stops in f.stops:
        lines.append(f"  {market_id:<9}{code:<11}{weekly:>3}/wk  via {' and '.join(stops)}")

    lines += ["", f"Flown nonstop with seats left empty to make the range: {len(f.seats_blocked)}"]
    for market_id, code, weekly, seats in f.seats_blocked:
        lines.append(f"  {market_id:<9}{code:<11}{weekly:>3}/wk  {seats} seats blocked")

    if f.connection_hubs:
        total = sum(pax for _, pax in f.one_stop)
        lines += [
            "",
            f"One-stop through {', '.join(f.connection_hubs)}: {total:,.0f} passengers each way a day"
            f" on {len(f.one_stop)} markets",
        ]
        if f.one_stop:
            lines.append("  " + "   ".join(f"{mid} {pax:,.0f}" for mid, pax in f.one_stop[:8]))

    if comparisons:
        lines += ["", "The same network with one choice switched off"]
        base = comparisons[0]
        for row in comparisons:
            mix = "  ".join(f"{code} {weekly}/wk" for code, weekly in row.focus_mix.items())
            change = row.operating_result - base.operating_result
            delta = "" if row is base else f"  ({_m(change, signed=True)})"
            lines.append(
                f"  {row.label:<24}{_m(row.operating_result)}{delta}   "
                f"{row.markets_served} markets   DEL-LHR: {mix}"
            )

    if scenarios:
        lines += ["", "Shocks: change in the operating result a day"]
        for name, description, delta in scenarios:
            lines.append(f"  {name:<28}{_m(delta, signed=True):>8}   {description}")
    return "\n".join(lines)
