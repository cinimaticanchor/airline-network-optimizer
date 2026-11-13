"""The fleet decision as a mixed-integer programme, and what its constraints are worth.

The network model is a few integer decisions -- how many round trips of each type on
each market -- sitting on top of a large continuous one: how many passengers are
carried, and under the cabin model how many of each fare class end up in each cabin.
The constraint-programming solver used for the model's other extensions treats every
passenger count as an integer to be searched over. That is fine on the plain model
and slow once demand varies; on the cabin model, where the *mix* of types on a route
matters, it does not close the gap at all. A branch-and-cut solver keeps the passenger
flows continuous and proves its answer within the usual 0.5% in seconds.

So whenever demand varies or cabins are on (and none of the blended-fare extensions
is), this module decides the fleet and the plan is built straight from its answer.

**Frequency is counted in round trips a week.** Airlines schedule thin routes three
or four times a week, not "daily or not at all". With `weekly=True` each (market,
type) is a whole number of weekly round trips; without it that number is held to
multiples of seven, which is the daily planning the rest of the model uses. Hours,
slots, seats and passengers are all daily averages of the weekly pattern.

**No frequency levels.** Demand rises with frequency along a concave curve
(`anos.forecast.demand`). The main model represents that by enumerating every
frequency level as a boolean. Here it is unnecessary: a concave curve is the lower
envelope of its own chords, so `demand <= chord(frequency)` for every chord pins
demand to the curve with no booleans at all. The chords are taken at every weekly
step up to one flight a day, where the curve bends most, and at every daily step
after that.

**A second start from the relaxation, when the first solve stalls.** The open-source
solvers are erratic on this model: near-identical instances take anywhere from
seconds to the whole time limit. When they stall it is usually because the solver is
slow to find a good first answer, not because the bound is weak -- so one can be
handed to it. The linear relaxation is solved (a fraction of a second), and then the
programme is solved with every integer held next to its relaxed value: a far smaller
search that takes a few seconds and lands within 0.1% to 0.6% of the best answer
known. That is held in reserve. HiGHS first gets a plain run; if it has not proved
its answer, the relaxation's start is found and SCIP takes over from the better of
the two answers. Starting *every* solve that way was tried and measured: it cured
two-minute stalls on an earlier version of the model and, on the current one, made
eight benchmark instances slower in total than leaving HiGHS alone.

**Shadow prices.** A linear programme prices its own constraints: the dual value of
a constraint is what one more unit of it would add to the objective. Solving this
model's linear relaxation therefore says what one more daily departure slot at an
airport, or one more aircraft-hour of a type, is worth. They are marginal values at
the relaxed optimum, so they answer "which constraint should I work on, and roughly
what is it worth?" -- not "what will I earn if I buy ten aircraft".

**The passenger model.** With one blended fare, a market carries the expected number
of passengers its seats allow (`anos.forecast.spill`). With cabins, demand for each
cabin is first carried in that cabin; of what it cannot seat, a share travels in
another cabin instead -- buying down into a lower one at that cabin's fare (common),
or upgraded into a higher one at the fare they were going to pay (occasional).
Either way the airline earns the lower of the two fares. Those arrivals join the
demand for the cabin they move to and are seated on the same terms as its own: they
do not simply fill whatever seats it expected to fly empty, so no cabin flies full.

**Connections.** A market can also be sold one-stop through a hub, on two legs that
are themselves markets in the plan (`Connection`). Its passengers are a flow like any
other: they take a seat on each leg, in the lowest cabin, and join the demand for
that cabin on the same terms as its own -- so a feeder flight earns from the
passengers it carries onward, and a trunk is worth more frequencies than its local
traffic alone would justify. A market's nonstop and one-stop passengers together
cannot exceed its demand at its best schedule. Whether the two flights actually meet
at the hub is not checked here; the time-space solver is where timing lives.

Minimum service floors are handled as in the main model: hard if they can all be
met, otherwise the missing floor frequencies are minimised first (strategic markets
protected) and revenue is maximised without giving any of that back.
"""

from __future__ import annotations

import datetime
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ortools.math_opt.python import mathopt

from anos.config import Params
from anos.data.loaders import CABIN_ORDER
from anos.forecast.spill import spill_chords
from anos.models import AircraftType, Airport, LegEconomics, Market

DAYS = 7
BACKENDS = {"HIGHS": mathopt.SolverType.HIGHS, "SCIP": mathopt.SolverType.GSCIP}
QUICK_SECONDS = 45.0  # how long the first solver gets before the second is called in
WARM_SECONDS = 15.0  # the most the second start may take
# How far from its relaxed value the warm start lets an integer move: rounded up or
# down only, and if nothing whole lies that close, one step further either way.
NEIGHBOURHOODS = (0, 1)


def sellable_by_cabin(aircraft: AircraftType, sellable_seats: int) -> dict[str, int]:
    """Seats on sale in each cabin when only `sellable_seats` of the aircraft's can be
    lifted. The blocked seats come out of the lowest cabin first, then the next up."""
    seats = {cabin: aircraft.cabin_seats.get(cabin, 0) for cabin in CABIN_ORDER}
    blocked = max(0, aircraft.seats - sellable_seats)
    for cabin in reversed(CABIN_ORDER):
        taken = min(blocked, seats[cabin])
        seats[cabin] -= taken
        blocked -= taken
    return seats


@dataclass(frozen=True)
class Connection:
    """A one-stop itinerary the programme may sell: `market_id` served through a hub
    on two legs that are themselves markets."""

    connection_id: str
    market_id: str
    legs: tuple[str, str]  # the feeder and trunk markets whose seats it takes
    cap: float  # the most passengers each way per day it can attract
    fare_usd: float  # each way
    cost_usd: float  # passenger and transfer handling cost, each way

    @property
    def margin_usd(self) -> float:
        return self.fare_usd - self.cost_usd


@dataclass(frozen=True)
class FleetDecision:
    """The solved fleet: who flies what, and who is carried."""

    weekly_trips: dict[tuple[str, str], int]  # (market, type) -> round trips a week
    # Passengers each way per day, keyed (market, cabin bought, cabin sat in). Under
    # the blended fare both cabins are "all".
    passengers: dict[tuple[str, str, str], float]
    status: str  # "OPTIMAL" (proved within the target gap) or "FEASIBLE"
    objective_usd: float
    seconds: float
    gap: float = 0.0  # how far the best bound proved is above the objective, as a fraction
    # Passengers each way per day on each one-stop itinerary sold, by connection id.
    connecting: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ShadowPrices:
    """What one more unit of each binding constraint is worth, per day, at the
    optimum of the model's linear relaxation."""

    slot_usd: dict[str, float]  # airport -> value of one more daily departure slot
    fleet_hour_usd: dict[str, float]  # type -> value of one more aircraft-hour a day
    relaxation_usd: float  # the relaxation's objective: an upper bound on the plan


@dataclass
class _Programme:
    model: mathopt.Model
    step: int  # weekly round trips one unit of a frequency variable stands for
    units: dict[tuple[str, str], mathopt.Variable] = field(default_factory=dict)
    flows: dict[tuple[str, str, str], mathopt.Variable] = field(default_factory=dict)
    connecting: dict[str, mathopt.Variable] = field(default_factory=dict)
    value: mathopt.LinearExpression = field(default_factory=mathopt.LinearExpression)
    shortfall: mathopt.LinearExpression = field(default_factory=mathopt.LinearExpression)
    has_floors: bool = False
    slot_limits: dict[str, mathopt.LinearConstraint] = field(default_factory=dict)
    hour_limits: dict[str, mathopt.LinearConstraint] = field(default_factory=dict)


def _chords(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """`(intercept, slope)` of the line through each pair of neighbouring points."""
    out = []
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
        slope = (y1 - y0) / (x1 - x0)
        out.append((y0 - slope * x0, slope))
    return out


def _build(
    *,
    markets: list[Market],
    economics: dict[tuple[str, str], LegEconomics],
    types: dict[str, AircraftType],
    airports: dict[str, Airport],
    params: Params,
    demand_at: Callable[[Market, float], float],
    floors: dict[str, int],
    hours_available: dict[str, float],
    demand_uncertainty: bool,
    by_cabin: bool,
    weekly: bool,
    soft_floors: bool,
    floor_weights: dict[str, int] | None,
    relax: bool,
    connections: list[Connection] | None = None,
) -> _Programme:
    """Build the programme. `relax` drops integrality, leaving its linear relaxation."""
    spill = spill_chords(1.0, params.demand_cv, params.spill_breakpoints) if demand_uncertainty else []
    rank = {cabin: i for i, cabin in enumerate(CABIN_ORDER)}  # 0 is the highest cabin
    step = 1 if weekly else DAYS

    prog = _Programme(model=mathopt.Model(name="fleet_decision"), step=step)
    model = prog.model
    slot_use: dict[str, list[mathopt.Variable]] = {}

    # One-stop itineraries, each a flow that takes a seat on both of its legs. Built
    # first so that every leg knows who is riding it.
    flyable = {m for (m, _t) in economics if m in floors}
    riding: dict[str, list[mathopt.Variable]] = {}  # leg market -> flows riding it
    serving: dict[str, list[mathopt.Variable]] = {}  # market -> one-stop flows serving it
    for c in connections or []:
        if c.cap <= 0 or not all(leg in flyable for leg in c.legs):
            continue
        flow = model.add_variable(lb=0.0, ub=c.cap, name=f"y[{c.connection_id}]")
        prog.connecting[c.connection_id] = flow
        prog.value += 2.0 * c.margin_usd * flow
        for leg in c.legs:
            riding.setdefault(leg, []).append(flow)
        serving.setdefault(c.market_id, []).append(flow)

    for market in markets:
        mid = market.market_id
        if mid not in floors:
            continue
        eligible = sorted(t for (m, t) in economics if m == mid)
        if not eligible:
            continue
        through = mathopt.fast_sum(riding.get(mid, []))
        one_stop = mathopt.fast_sum(serving.get(mid, []))
        cap_units = market.max_daily_freq * DAYS // step

        for t in eligible:
            var = model.add_variable(lb=0, ub=cap_units, is_integer=not relax, name=f"n[{mid},{t}]")
            prog.units[(mid, t)] = var
            econ = economics[(mid, t)]
            # A round trip flown `step` times a week costs step/7 of one a day.
            prog.value -= (
                (econ.cost_per_round_trip_usd - econ.cargo_contribution_usd) * step / DAYS * var
            )
            for iata in (market.origin, market.destination):
                slot_use.setdefault(iata, []).append(var)
            if weekly and params.minimum_weekly_pattern > 1:
                # Flown at all, a type flies the route a workable number of times
                # a week -- not a single stray rotation.
                used = model.add_variable(lb=0, ub=1, is_integer=not relax, name=f"u[{mid},{t}]")
                model.add_linear_constraint(var >= params.minimum_weekly_pattern * used)
                model.add_linear_constraint(var <= cap_units * used)

        # Daily-equivalent frequency of each type and of the market.
        daily = {t: (step / DAYS) * prog.units[(mid, t)] for t in eligible}
        frequency = mathopt.fast_sum(daily.values())
        model.add_linear_constraint(frequency <= market.max_daily_freq)
        floor = floors[mid]
        if floor > 0:
            if soft_floors:
                short = model.add_variable(lb=0.0, ub=floor, name=f"s[{mid}]")
                model.add_linear_constraint(short >= floor - frequency)
                prog.shortfall += (floor_weights or {}).get(mid, 1) * short
                prog.has_floors = True
            else:
                model.add_linear_constraint(frequency >= floor)

        # Mean demand follows frequency along a concave curve: pin it with chords.
        points = [(0.0, 0.0)]
        if weekly:
            points += [(w / DAYS, demand_at(market, w / DAYS)) for w in range(1, DAYS)]
        points += [(float(k), demand_at(market, float(k))) for k in range(1, market.max_daily_freq + 1)]
        peak = max(y for _, y in points)
        demand = model.add_variable(lb=0.0, ub=peak, name=f"d[{mid}]")
        for intercept, slope in _chords(points):
            model.add_linear_constraint(demand <= intercept + slope * frequency)

        domestic = airports[market.origin].is_domestic and airports[market.destination].is_domestic
        base_cost = params.cost_per_pax(domestic=domestic)

        if not by_cabin:
            # One blended fare: a seat is a seat.
            seats = mathopt.fast_sum(
                economics[(mid, t)].seats_round_trip * daily[t] for t in eligible
            )
            pax = model.add_variable(lb=0.0, ub=peak, name=f"p[{mid}]")
            prog.flows[(mid, "all", "all")] = pax
            model.add_linear_constraint(pax <= demand)
            model.add_linear_constraint(pax + through <= seats)
            # Passengers riding through on a connection are part of the demand for
            # the seats, exactly as arrivals from another cabin are below.
            for intercept, slope in spill:
                model.add_linear_constraint(
                    pax + (1.0 - intercept) * through <= intercept * demand + slope * seats
                )
            if serving.get(mid):
                model.add_linear_constraint(pax + one_stop <= peak)
            prog.value += 2.0 * (market.avg_fare_usd - base_cost) * pax
            continue

        shares = params.cabin_demand_shares(market.region, market.business_mix)
        fares = params.cabin_fares(market.region, market.business_mix, market.avg_fare_usd)
        cabin_seats = {
            cabin: mathopt.fast_sum(
                sellable_by_cabin(types[t], economics[(mid, t)].seats_round_trip)[cabin] * daily[t]
                for t in eligible
            )
            for cabin in CABIN_ORDER
        }
        flows: dict[tuple[str, str], mathopt.Variable] = {}
        wanted: dict[str, mathopt.LinearExpression] = {}
        for bought in CABIN_ORDER:
            share = shares.get(bought, 0.0)
            if share <= 0:
                continue
            wanted[bought] = share * demand
            for sat in CABIN_ORDER:
                flow = model.add_variable(lb=0.0, ub=share * peak, name=f"x[{mid},{bought},{sat}]")
                flows[(bought, sat)] = flow
                prog.flows[(mid, bought, sat)] = flow
                # Carried outside the cabin wanted, a passenger pays the lower fare.
                fare = min(fares[bought], fares[sat])
                cost = base_cost * params.cabin_cost_multiple(sat)
                prog.value += 2.0 * (fare - cost) * flow

        if serving.get(mid):
            model.add_linear_constraint(mathopt.fast_sum(flows.values()) + one_stop <= peak)

        for cabin in CABIN_ORDER:
            arriving = mathopt.fast_sum(
                f for (bought, sat), f in flows.items() if sat == cabin and bought != cabin
            )
            if cabin == CABIN_ORDER[-1]:
                arriving = arriving + through  # connecting passengers sit in the lowest cabin
            own = flows.get((cabin, cabin), 0.0)
            want = wanted.get(cabin, 0.0)
            model.add_linear_constraint(own + arriving <= cabin_seats[cabin])
            # The cabin fills as far as its seats and the demand for them allow, and
            # whoever arrives from another cabin is part of that demand: everyone
            # seated is at most `intercept * (want + arriving) + slope * seats`.
            # Arrivals do not simply take whatever seats are expected to be empty.
            for intercept, slope in spill:
                model.add_linear_constraint(
                    own + (1.0 - intercept) * arriving
                    <= intercept * want + slope * cabin_seats[cabin]
                )
            if cabin not in wanted:
                continue
            leaving = {
                sat: f for (bought, sat), f in flows.items() if bought == cabin and sat != cabin
            }
            model.add_linear_constraint(own + mathopt.fast_sum(leaving.values()) <= want)
            # Only part of what the cabin could not seat travels elsewhere.
            unseated = want - own
            model.add_linear_constraint(
                mathopt.fast_sum(f for sat, f in leaving.items() if rank[sat] < rank[cabin])
                <= params.upgrade_recapture * unseated
            )
            model.add_linear_constraint(
                mathopt.fast_sum(f for sat, f in leaving.items() if rank[sat] > rank[cabin])
                <= params.buy_down_recapture * unseated
            )

    # Fleet hours by type and departure slots by airport, as daily averages.
    for code in types:
        using = [(key, var) for key, var in prog.units.items() if key[1] == code]
        if not using:
            continue
        prog.hour_limits[code] = model.add_linear_constraint(
            mathopt.fast_sum(
                economics[key].aircraft_hours_consumed * (step / DAYS) * var for key, var in using
            )
            <= max(hours_available.get(code, 0.0), 0.0)
        )
    for iata, using in slot_use.items():
        prog.slot_limits[iata] = model.add_linear_constraint(
            mathopt.fast_sum((step / DAYS) * var for var in using) <= airports[iata].daily_slot_cap
        )
    return prog


@dataclass(frozen=True)
class _Outcome:
    """The best answer found for one objective, and the best bound proved on it."""

    values: dict[mathopt.Variable, float]
    objective: float
    bound: float
    seconds: float
    is_max: bool

    def proven(self, gap: float) -> bool:
        slack = (self.bound - self.objective) if self.is_max else (self.objective - self.bound)
        return slack <= gap * max(abs(self.objective), 1.0) + 1e-6


def _tidied(values: dict[mathopt.Variable, float]) -> dict[mathopt.Variable, float]:
    """A solver's answer made fit to hand to another as a starting point.

    An answer respects bounds and integrality only to the solver's tolerance -- a
    passenger flow of minus a millionth is normal -- and HiGHS refuses outright a
    starting point with any value outside its bounds. Whole numbers are rounded and
    everything is pulled back inside its bounds.
    """
    return {
        var: min(max(float(round(x)) if var.integer else x, var.lower_bound), var.upper_bound)
        for var, x in values.items()
    }


def _run(
    prog: _Programme,
    backend: str,
    gap: float,
    seconds: float,
    hint: dict[mathopt.Variable, float] | None = None,
) -> _Outcome | None:
    """One solve on one backend; `None` if it finds nothing."""
    result = mathopt.solve(
        prog.model,
        BACKENDS[backend],
        params=mathopt.SolveParameters(
            time_limit=datetime.timedelta(seconds=seconds), relative_gap_tolerance=gap
        ),
        model_params=mathopt.ModelSolveParameters(
            solution_hints=[mathopt.SolutionHint(variable_values=_tidied(hint))] if hint else []
        ),
    )
    solved = result.termination.reason in (
        mathopt.TerminationReason.OPTIMAL,
        mathopt.TerminationReason.FEASIBLE,
    )
    if not (solved and result.has_primal_feasible_solution()):
        return None
    return _Outcome(
        values=result.variable_values(),
        objective=result.objective_value(),
        bound=result.best_objective_bound(),
        seconds=result.solve_time().total_seconds(),
        is_max=prog.model.objective.is_maximize,
    )


def _best_of(first: _Outcome | None, second: _Outcome | None) -> _Outcome | None:
    """The better answer and the tighter bound of two attempts at one objective."""
    if first is None or second is None:
        return first or second
    better = max if first.is_max else min
    tighter = min if first.is_max else max
    best = first if better(first.objective, second.objective) == first.objective else second
    return _Outcome(
        values=best.values,
        objective=best.objective,
        bound=tighter(first.bound, second.bound),
        seconds=first.seconds + second.seconds,
        is_max=first.is_max,
    )


def _warm_start(prog: _Programme, gap: float, seconds: float) -> _Outcome | None:
    """A good first answer, cheaply, and the relaxation's bound on any answer.

    Solves the linear relaxation, then the programme itself with every integer held
    close to its relaxed value -- the nearest of `NEIGHBOURHOODS` that contains an
    answer. `None` if the relaxation cannot be solved or nothing whole lies that
    close to it -- which says nothing about the programme itself, only that it has
    to be solved without a head start.
    """
    started = time.perf_counter()
    model = prog.model
    integers = [v for v in model.variables() if v.integer]
    for var in integers:
        var.integer = False
    try:
        relaxed = mathopt.solve(
            model,
            mathopt.SolverType.HIGHS,
            params=mathopt.SolveParameters(time_limit=datetime.timedelta(seconds=seconds)),
        )
    finally:
        for var in integers:
            var.integer = True
    if relaxed.termination.reason != mathopt.TerminationReason.OPTIMAL:
        return None
    at = relaxed.variable_values()

    bounds = {var: (var.lower_bound, var.upper_bound) for var in integers}
    near = None
    try:
        for reach in NEIGHBOURHOODS:
            for var, (lower, upper) in bounds.items():
                var.lower_bound = max(lower, math.floor(at[var] + 1e-6) - reach)
                var.upper_bound = min(upper, math.ceil(at[var] - 1e-6) + reach)
            left = max(seconds - (time.perf_counter() - started), 1.0)
            near = _run(prog, "HIGHS", gap / 2.0, left)
            if near is not None:
                break
    finally:
        for var, (lower, upper) in bounds.items():
            var.lower_bound, var.upper_bound = lower, upper
    if near is None:
        return None
    return _Outcome(
        values=near.values,
        objective=near.objective,
        bound=relaxed.objective_value(),  # the restricted solve's own bound is not one
        seconds=time.perf_counter() - started,
        is_max=near.is_max,
    )


def _solve(
    prog: _Programme, params: Params, backend: str, gap: float, *, warm: bool = False
) -> _Outcome | None:
    """Solve to within `gap`, on one backend or -- with "AUTO" -- on two.

    "AUTO" gives HiGHS a plain run first. If that has not proved its answer, SCIP
    gets the rest of the time, starting from the best answer so far: each solver
    stalls on instances the other finds easy. With `warm`, the best answer so far
    includes `_warm_start`'s, found between the two. The better answer and the
    tighter bound are kept, whichever stage each came from. An instance may still not
    be proved to the target gap in the time allowed; the gap actually proved is
    reported.
    """
    budget = params.solver_max_seconds
    if backend != "AUTO":
        return _run(prog, backend, gap, budget)

    allowed = min(QUICK_SECONDS, budget)
    best = _run(prog, "HIGHS", gap, allowed)
    if best is not None and best.proven(gap):
        return best
    left = budget - (best.seconds if best is not None else allowed)

    if warm:
        start = _warm_start(prog, gap, min(WARM_SECONDS, max(left, 1.0) / 3.0))
        if start is not None:
            left -= start.seconds
            best = _best_of(best, start)
            if best.proven(gap):
                return best

    slow = _run(
        prog, "SCIP", gap, max(left, 1.0), hint=best.values if best is not None else None
    )
    return _best_of(best, slow)


def decide_fleet(
    *,
    markets: list[Market],
    economics: dict[tuple[str, str], LegEconomics],
    types: dict[str, AircraftType],
    airports: dict[str, Airport],
    params: Params,
    demand_at: Callable[[Market, float], float],
    floors: dict[str, int],
    hours_available: dict[str, float],
    demand_uncertainty: bool,
    by_cabin: bool,
    weekly: bool = False,
    soft_floors: bool = False,
    floor_weights: dict[str, int] | None = None,
    connections: list[Connection] | None = None,
    backend: str = "AUTO",
) -> tuple[FleetDecision, ShadowPrices | None] | None:
    """Choose every market's frequency and types to maximise revenue less trip cost.

    Returns the decision and the shadow prices of the constraints it ran into, or
    `None` if no fleet satisfies the constraints.

    `floors` maps each market that may be flown to its minimum daily frequency (0 for
    none); markets absent from it are not flown. `demand_at(market, daily_frequency)`
    gives mean demand each way per day. `by_cabin` selects the cabin model over the
    blended-fare one, and `weekly` lets frequency be any whole number of round trips
    a week rather than a whole number a day. With `soft_floors`, frequency may fall
    below a floor but the weighted shortfall (`floor_weights`, default 1) is driven
    to its minimum before revenue is considered.
    """
    spec = {
        "markets": markets,
        "economics": economics,
        "types": types,
        "airports": airports,
        "params": params,
        "demand_at": demand_at,
        "floors": floors,
        "hours_available": hours_available,
        "demand_uncertainty": demand_uncertainty,
        "by_cabin": by_cabin,
        "weekly": weekly,
        "soft_floors": soft_floors,
        "floor_weights": floor_weights,
        "connections": connections,
    }
    prog = _build(**spec, relax=False)

    seconds = 0.0
    shortfall_cap: float | None = None
    if soft_floors and prog.has_floors:
        # Phase 1: break as few floors as possible, to proven optimality -- phase 2
        # is only meaningful against the true minimum.
        prog.model.minimize(prog.shortfall)
        first = _solve(prog, params, backend, gap=0.0)
        if first is None:
            return None
        seconds += first.seconds
        shortfall_cap = first.objective + 1e-6
        prog.model.add_linear_constraint(prog.shortfall <= shortfall_cap)

    prog.model.maximize(prog.value)
    outcome = _solve(prog, params, backend, gap=params.solver_relative_gap, warm=True)
    if outcome is None:
        return None

    decision = FleetDecision(
        weekly_trips={
            key: prog.step * int(round(outcome.values[var])) for key, var in prog.units.items()
        },
        passengers={key: max(0.0, outcome.values[var]) for key, var in prog.flows.items()},
        # Optimality is judged on the bound actually proved.
        status="OPTIMAL" if outcome.proven(params.solver_relative_gap) else "FEASIBLE",
        objective_usd=outcome.objective,
        seconds=seconds + outcome.seconds,
        gap=max(0.0, outcome.bound - outcome.objective) / max(abs(outcome.objective), 1.0),
        connecting={
            key: max(0.0, outcome.values[var]) for key, var in prog.connecting.items()
        },
    )
    return decision, _shadow_prices(spec, shortfall_cap, params)


def shadow_prices(**spec) -> ShadowPrices | None:
    """Shadow prices alone, without deciding the fleet: takes the same arguments as
    `decide_fleet` (less `backend`) and solves only the linear relaxation. Hard
    floors; quick."""
    spec.setdefault("weekly", False)
    spec.setdefault("soft_floors", False)
    spec.setdefault("floor_weights", None)
    spec.setdefault("connections", None)
    return _shadow_prices(spec, None, spec["params"])


def _shadow_prices(spec: dict, shortfall_cap: float | None, params: Params) -> ShadowPrices | None:
    """Dual values of the slot and fleet-hour constraints in the linear relaxation."""
    relaxed = _build(**spec, relax=True)
    if shortfall_cap is not None:
        relaxed.model.add_linear_constraint(relaxed.shortfall <= shortfall_cap)
    relaxed.model.maximize(relaxed.value)
    result = mathopt.solve(
        relaxed.model,
        mathopt.SolverType.HIGHS,
        params=mathopt.SolveParameters(
            time_limit=datetime.timedelta(seconds=params.solver_max_seconds)
        ),
    )
    if (
        result.termination.reason != mathopt.TerminationReason.OPTIMAL
        or not result.has_dual_feasible_solution()
    ):
        return None
    duals = result.dual_values()
    return ShadowPrices(
        slot_usd={
            iata: abs(duals[c]) for iata, c in relaxed.slot_limits.items() if abs(duals[c]) > 1e-6
        },
        fleet_hour_usd={
            code: abs(duals[c]) for code, c in relaxed.hour_limits.items() if abs(duals[c]) > 1e-6
        },
        relaxation_usd=result.objective_value(),
    )
