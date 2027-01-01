"""Where should idle aircraft fly? New routes and more frequency, nothing taken away.

The plan leaves part of the fleet on the ground: the routes in `markets.csv` do not
need it. This module looks for flying to give it, under two rules set by the
question it answers: **no route is dropped or flown less** than the plan flies it
now, and growth comes from **new routes and added frequency**.

It works in three steps.

1. **Demand for routes the airline does not fly.** A gravity model -- the standard
   tool for estimating traffic between city pairs with no history -- is fitted to
   the 101 markets the model has. Demand between two airports rises with how much
   traffic each generates and falls with distance:

       log demand = constant + effect(origin) + effect(destination)
                    + b * log distance + c * international

   Each airport's effect is what it contributes across the markets it appears in;
   most appear in one or two, so the effects are shrunk towards zero (ridge
   regression, with the amount of shrinkage chosen by leave-one-out validation) and
   an airport the data says little about is treated as average. Fares get the same
   treatment without the airport effects. The model's error is measured by leaving
   each known market out and predicting it from the rest; that error is reported
   with every answer, because it is large.

2. **The candidates.** Every pair of airports already in `airports.csv` that is not
   yet a market, with an Indian airport at one end at least (no fifth freedoms), a
   sector long enough to fly and a predicted demand worth a flight. Each becomes a
   market with no service floor; region, schedule sensitivity, competition and
   seasonality are borrowed from existing markets like it.

3. **The plan.** The network is re-solved with the candidates added and every
   existing market held at least at the frequency the plan already flies it. Slots,
   fleet hours, range and payload all still bind. Ownership is a fixed cost, so any
   flight that covers its own variable cost is worth adding -- which is exactly the
   question for an aircraft that would otherwise sit on the ground.

The result is run twice: once on the demand predicted, and once with new routes
assumed to win only `ramp_up` of it, as a new route does in its first year. Routes
opened in both are the ones to trust.

4. **Deciding under the uncertainty, not after it.** With `scenarios` set, the
   gravity model's posterior is sampled: each scenario is one draw of the whole
   coefficient vector plus each route's own scatter, so routes sharing an airport
   rise and fall together. The fleet is then decided once to do well across all
   the scenarios (`anos.optimize.fleet_decision`, two-stage), optionally weighting
   the worst fifth of them (`risk_aversion`). Every plan -- made on the point
   forecast, on the haircut, or across the scenarios -- is then scored on a second,
   independent set of scenarios that no plan was made on, so the gain from deciding
   under uncertainty is measured out of sample rather than assumed, and each new
   route gets the probability that it covers its cost.

5. **The exact expected value, with no scenarios at all.** Sampled scenarios carry
   their own error: with a handful of draws the solver keeps the routes that drew
   high and drops those that drew low, and the plan does worse on fresh scenarios
   than one made on the plain forecast. But with connections off, each route's
   passengers depend only on its own seats and demand, so a plan's expected
   contribution is the sum of each route's expected contribution, and that depends
   only on the route's own forecast distribution. Correlation between routes does
   not enter. So the expected-value problem is solved exactly at the size of the
   ordinary model: each new route's demand is its forecast mean, and its spill
   curve integrates over its own predictive spread as well as day-to-day variation
   (`anos.forecast.spill.expected_carried_uncertain`).
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date
from typing import TYPE_CHECKING

import numpy as np

from anos.config import Params, load_params
from anos.data.loaders import COORDINATED_HUBS, load_airports, load_markets
from anos.models import Airport, Market, NetworkPlan, great_circle_km
from anos.optimize.fleet_assignment import solve_network

if TYPE_CHECKING:
    from anos.planning.announcements import AnnouncedNetwork

DAYS = 7
METROS = frozenset({"DEL", "BOM", "BLR", "MAA", "HYD", "CCU"})
LEISURE = frozenset({"GOX", "COK", "TRV"})
MIN_SECTOR_KM = 300.0  # anything shorter goes by road or rail
# A rough block time for ranking candidates: taxi and climb, then cruise.
BLOCK_OVERHEAD_H = 0.5
BLOCK_SPEED_KMH = 800.0
LAMBDAS = (0.1, 0.3, 1.0, 3.0, 10.0)  # ridge shrinkage tried for the airport effects


def _distance(a: Airport, b: Airport) -> float:
    return great_circle_km(a.lat, a.lon, b.lat, b.lon)


# -- 1. demand and fare for city pairs with no history ---------------------------------


@dataclass(frozen=True)
class GravityModel:
    """Demand and fare for any pair of airports, fitted to the existing markets.

    The fit is also a posterior. Ridge regression is the Gaussian prior
    `effect ~ N(0, sigma^2 / shrinkage)` on the airport effects, so the coefficients
    have a closed-form posterior `N(coefficients, covariance)` and a new route's
    log demand a predictive distribution: its mean, plus parameter uncertainty
    (large for an airport the data has barely seen), plus the residual scatter.
    `sample_multipliers` draws whole coefficient vectors, so the demand of two routes
    that share an airport moves together -- if Guwahati turns out weaker than the
    data suggests, every Guwahati route is weaker in the same scenario.
    """

    intercept: float
    distance_elasticity: float  # b: the change in log demand per unit of log distance
    international: float  # c
    airport_effect: dict[str, float]
    shrinkage: float  # the ridge penalty chosen
    in_sample_r2: float
    loo_log_error: float  # root-mean-square error of log demand, each market left out
    fare_coefficients: tuple[float, float, float]  # constant, log distance, international
    fare_log_error: float
    coefficients: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    covariance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False)
    columns: dict[str, int] = field(default_factory=dict, repr=False)
    residual_sd: float = 0.0  # scatter of log demand around the fitted mean

    @property
    def typical_error_factor(self) -> float:
        """How far off a prediction typically is, as a multiple: 1.8 means a market
        predicted at 100 passengers is typically somewhere between 55 and 180."""
        return math.exp(self.loo_log_error)

    def demand(self, origin: str, destination: str, distance_km: float, international: bool) -> float:
        return math.exp(
            self.intercept
            + self.airport_effect.get(origin, 0.0)
            + self.airport_effect.get(destination, 0.0)
            + self.distance_elasticity * math.log(distance_km)
            + self.international * float(international)
        )

    def fare(self, distance_km: float, international: bool) -> float:
        a, b, c = self.fare_coefficients
        return math.exp(a + b * math.log(distance_km) + c * float(international))

    def design_row(self, origin: str, destination: str, distance_km: float, international: bool) -> np.ndarray:
        row = np.zeros(len(self.coefficients))
        row[0], row[1], row[2] = 1.0, math.log(distance_km), float(international)
        for code in (origin, destination):
            if code in self.columns:
                row[self.columns[code]] = 1.0
        return row

    def predictive_sd(self, origin: str, destination: str, distance_km: float, international: bool) -> float:
        """Standard deviation of a new route's log demand: parameter uncertainty plus
        residual scatter. Wider for an airport the data has seen once than for Delhi."""
        x = self.design_row(origin, destination, distance_km, international)
        return math.sqrt(self.residual_sd**2 + float(x @ self.covariance @ x))

    def sample_multipliers(
        self, routes: list[Market], airports: dict[str, Airport], n: int, *, seed: int = 0
    ) -> list[tuple[float, dict[str, float]]]:
        """`n` equally likely demand scenarios for `routes`: each a draw of the whole
        coefficient vector from the posterior plus each route's own residual, as a
        multiplier on the route's point prediction (the posterior median)."""
        rng = np.random.default_rng(seed)
        rows = np.array(
            [
                self.design_row(
                    m.origin, m.destination, _distance(airports[m.origin], airports[m.destination]),
                    not (airports[m.origin].is_domestic and airports[m.destination].is_domestic),
                )
                for m in routes
            ]
        )
        draws = rng.multivariate_normal(self.coefficients, self.covariance, size=n)
        noise = rng.normal(0.0, self.residual_sd, size=(n, len(routes)))
        shifts = (draws - self.coefficients) @ rows.T + noise  # n x routes, in log demand
        return [
            (1.0 / n, {m.market_id: float(math.exp(shift)) for m, shift in zip(routes, shifts[k], strict=True)})
            for k in range(n)
        ]


def _ridge(x: np.ndarray, y: np.ndarray, penalty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and the hat-matrix diagonal of a ridge regression whose penalty
    applies column by column (zero for the unpenalised columns)."""
    a = x.T @ x + np.diag(penalty)
    coef = np.linalg.solve(a, x.T @ y)
    hat = np.einsum("ij,ji->i", x, np.linalg.solve(a, x.T))
    return coef, hat


def fit_gravity(markets: list[Market], airports: dict[str, Airport]) -> GravityModel:
    """Fit demand and fare to the existing markets; see the module docstring."""
    codes = sorted({code for m in markets for code in (m.origin, m.destination)})
    column = {code: 3 + i for i, code in enumerate(codes)}
    rows, demand, fare = [], [], []
    for m in markets:
        o, d = airports[m.origin], airports[m.destination]
        row = np.zeros(3 + len(codes))
        row[0] = 1.0
        row[1] = math.log(_distance(o, d))
        row[2] = float(not (o.is_domestic and d.is_domestic))
        row[column[m.origin]] = 1.0
        row[column[m.destination]] = 1.0
        rows.append(row)
        demand.append(math.log(m.base_daily_demand))
        fare.append(math.log(m.avg_fare_usd))
    x, y = np.array(rows), np.array(demand)

    best = None
    for lam in LAMBDAS:
        penalty = np.array([0.0, 0.0, 0.0] + [lam] * len(codes))
        coef, hat = _ridge(x, y, penalty)
        residual = y - x @ coef
        loo = residual / np.clip(1.0 - hat, 1e-6, None)
        score = float(np.sqrt(np.mean(loo**2)))
        if best is None or score < best[0]:
            best = (score, lam, coef, residual)
    score, lam, coef, residual = best
    r2 = 1.0 - float(np.sum(residual**2) / np.sum((y - y.mean()) ** 2))
    penalty = np.array([0.0, 0.0, 0.0] + [lam] * len(codes))
    _, hat = _ridge(x, y, penalty)
    # Residual variance with the degrees of freedom the fit used up, and the
    # posterior covariance of the coefficients under the ridge prior.
    residual_var = float(np.sum(residual**2) / max(len(y) - np.sum(hat), 1.0))
    covariance = residual_var * np.linalg.inv(x.T @ x + np.diag(penalty))

    # Fare: log fare on log distance and whether the sector is international.
    xf = x[:, :3]
    fare_coef, fare_hat = _ridge(xf, np.array(fare), np.zeros(3))
    fare_residual = np.array(fare) - xf @ fare_coef
    fare_loo = fare_residual / np.clip(1.0 - fare_hat, 1e-6, None)

    return GravityModel(
        intercept=float(coef[0]),
        distance_elasticity=float(coef[1]),
        international=float(coef[2]),
        airport_effect={code: float(coef[column[code]]) for code in codes},
        shrinkage=lam,
        in_sample_r2=r2,
        loo_log_error=score,
        fare_coefficients=(float(fare_coef[0]), float(fare_coef[1]), float(fare_coef[2])),
        fare_log_error=float(np.sqrt(np.mean(fare_loo**2))),
        coefficients=coef,
        covariance=covariance,
        columns=column,
        residual_sd=math.sqrt(residual_var),
    )


# -- 2. candidate routes ----------------------------------------------------------------


def _region(o: Airport, d: Airport, foreign_region: dict[str, str]) -> str:
    from anos.planning.demand_model import region_of

    return region_of(o, d, foreign_region)


def candidate_markets(
    markets: list[Market],
    airports: dict[str, Airport],
    gravity: GravityModel,
    *,
    min_daily_demand: float = 80.0,
    limit: int = 120,
) -> list[Market]:
    """New markets worth considering: pairs of known airports that are not yet
    markets, with an Indian airport at one end, a sector of at least
    `MIN_SECTOR_KM` and predicted demand of at least `min_daily_demand` each way a
    day. To keep the solve tractable, the `limit` that would earn most for an hour of
    aircraft time -- demand times fare, over the round trip's block time -- are kept:
    aircraft time is what the plan runs out of. (Kept by passengers instead, the list
    filled with domestic routes the optimiser then turned down, and left out Dhaka
    and Kathmandu, which it opens when offered.)"""
    existing = {frozenset((m.origin, m.destination)) for m in markets}
    # A city already served counts as served whichever of its airports a new pair
    # names: Mumbai-Gatwick is not a new market beside Mumbai-Heathrow.
    from anos.planning.demand_model import foreign_regions

    cities = getattr(gravity, "cities", None) or {}
    served_cities = {frozenset((cities.get(m.origin, m.origin), cities.get(m.destination, m.destination))) for m in markets}
    foreign_region = foreign_regions(markets, airports)

    like: dict[str, list[Market]] = {}
    for m in markets:
        like.setdefault(m.region, []).append(m)

    found = []
    codes = sorted(airports)
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            o, d = airports[a], airports[b]
            if frozenset((a, b)) in existing or not (o.is_domestic or d.is_domestic):
                continue
            if frozenset((cities.get(a, a), cities.get(b, b))) in served_cities:
                continue
            distance = _distance(o, d)
            if distance < MIN_SECTOR_KM:
                continue
            candidate = _as_market(o, d, gravity, foreign_region, like, markets)
            if candidate.base_daily_demand < min_daily_demand:
                continue
            found.append(candidate)
    # Two airports in one city (Heathrow and Gatwick) would each claim the city's whole
    # market: keep one candidate per city pair, at the airport the network already uses
    # most.
    used = Counter(code for m in markets for code in (m.origin, m.destination))
    by_city_pair: dict[frozenset[str], Market] = {}
    for m in found:
        key = frozenset((cities.get(m.origin, m.origin), cities.get(m.destination, m.destination)))
        held = by_city_pair.get(key)
        rank = used[m.origin] + used[m.destination]
        if held is None or rank > used[held.origin] + used[held.destination]:
            by_city_pair[key] = m
    def per_hour(m: Market) -> float:
        km = _distance(airports[m.origin], airports[m.destination])
        return m.base_daily_demand * m.avg_fare_usd / (2.0 * (BLOCK_OVERHEAD_H + km / BLOCK_SPEED_KMH))

    found = sorted(by_city_pair.values(), key=per_hour, reverse=True)
    return found[:limit]


def _as_market(
    o: Airport,
    d: Airport,
    gravity: GravityModel,
    foreign_region: dict[str, str],
    like: dict[str, list[Market]],
    markets: list[Market],
) -> Market:
    """A market the airline does not have, as markets.csv would write it: demand and
    fare from the model, everything else from markets of the same kind."""
    distance = _distance(o, d)
    international = not (o.is_domestic and d.is_domestic)
    demand = gravity.demand(o.iata, d.iata, distance, international)
    # The Indian end first, as in markets.csv.
    if not o.is_domestic:
        o, d = d, o
    region = _region(o, d, foreign_region)
    peers = like.get(region) or markets
    return Market(
        market_id=f"{o.iata}-{d.iata}",
        origin=o.iata,
        destination=d.iata,
        region=region,
        base_daily_demand=round(demand, 1),
        avg_fare_usd=round(gravity.fare(distance, international), 2),
        business_mix=round(sum(p.business_mix for p in peers) / len(peers), 2),
        competition_index=round(sum(p.competition_index for p in peers) / len(peers), 2),
        min_daily_freq=0,
        max_daily_freq=max(1, math.ceil(demand / 120.0)),
        seasonality_profile=Counter(p.seasonality_profile for p in peers).most_common(1)[0][0],
        strategic=False,
    )


def market_for(
    origin: str, destination: str, markets: list[Market], airports: dict[str, Airport], gravity: GravityModel
) -> Market:
    """One market the airline does not have yet, built as `candidate_markets` builds
    its candidates -- for a route it has announced, say."""
    from anos.planning.demand_model import foreign_regions

    like: dict[str, list[Market]] = {}
    for m in markets:
        like.setdefault(m.region, []).append(m)
    return _as_market(
        airports[origin], airports[destination], gravity, foreign_regions(markets, airports), like, markets
    )


def held_at(markets: list[Market], plan: NetworkPlan) -> list[Market]:
    """The markets with each one's floor raised to what the plan flies it at: no
    route dropped, none flown less."""
    flown = {mp.market_id: mp.total_frequency for mp in plan.market_plans}
    return [replace(m, min_daily_freq=max(m.min_daily_freq, flown.get(m.market_id, 0.0))) for m in markets]


# -- 3. the plan ------------------------------------------------------------------------


@dataclass(frozen=True)
class NewRoute:
    market_id: str
    weekly: dict[str, int]  # type -> round trips a week
    predicted_demand: float  # each way a day, before ramp-up
    fare_usd: float
    load_factor: float
    contribution_usd: float  # a day


@dataclass(frozen=True)
class Scored:
    """A plan judged on a common set of demand scenarios."""

    label: str
    expected_result: float  # operating result a day, probability-weighted
    worst_fifth: float  # mean operating result over the worst 20% of scenarios
    chance_better_than_today: float  # share of scenarios beating today's plan
    markets_served: int
    results: tuple[float, ...] = ()  # operating result in each scoring scenario

    def against(self, other: Scored) -> tuple[float, float]:
        """`(mean, standard error)` of this plan's result less `other`'s, scenario by
        scenario. Both were scored on the same scenarios, so the comparison is paired
        and the error is that of the difference, not of either plan."""
        diffs = [a - b for a, b in zip(self.results, other.results, strict=True)]
        n = len(diffs)
        mean = sum(diffs) / n
        var = sum((d - mean) ** 2 for d in diffs) / max(n - 1, 1)
        return mean, math.sqrt(var / n)


@dataclass
class Development:
    """The network before and after using the idle fleet."""

    gravity: GravityModel
    candidates: int
    ramp_up: float
    base: NetworkPlan
    grown: NetworkPlan
    cautious: NetworkPlan  # new routes winning only `ramp_up` of their predicted demand
    new_routes: list[NewRoute] = field(default_factory=list)
    robust: set[str] = field(default_factory=set)  # opened in both runs
    added_frequency: list[tuple[str, float, float]] = field(default_factory=list)  # (market, before, after) daily
    # With scenarios: the plan decided across them, how every plan scores on them,
    # and for each new route in the stochastic plan the chance it covers its cost.
    scenario_count: int = 0
    evaluation_count: int = 0  # fresh scenarios the plans are scored on
    risk_aversion: float = 0.0
    stochastic: NetworkPlan | None = None  # decided across sampled scenarios
    expected: NetworkPlan | None = None  # decided on the exact expected value
    scored: list[Scored] = field(default_factory=list)
    route_confidence: dict[str, float] = field(default_factory=dict)
    stochastic_routes: list[NewRoute] = field(default_factory=list)
    baseline: AnnouncedNetwork | None = None  # the announced network planned from, if any
    candidate_ids: list[str] = field(default_factory=list)

    @property
    def recommended(self) -> NetworkPlan:
        """The plan to act on: decided on the exact expected value, or across scenarios,
        or on the point forecast."""
        return self.expected or self.stochastic or self.grown

    def utilisation(self, plan: NetworkPlan) -> dict[str, float]:
        return {
            code: plan.fleet_used.get(code, 0.0) / hours
            for code, hours in sorted(plan.fleet_available.items())
            if hours > 0
        }

    def hub_departures(self, plan: NetworkPlan) -> dict[str, float]:
        return {
            hub: sum(mp.total_frequency for mp in plan.market_plans if hub in mp.market_id.split("-"))
            for hub in COORDINATED_HUBS
        }


def _new_routes(plan: NetworkPlan, by_id: dict[str, Market]) -> list[NewRoute]:
    out = []
    for mp in plan.market_plans:
        if mp.market_id not in by_id or mp.total_frequency <= 0:
            continue
        c = by_id[mp.market_id]
        out.append(
            NewRoute(
                market_id=mp.market_id,
                weekly={code: round(n * DAYS) for code, n in sorted(mp.frequencies.items()) if n > 0},
                predicted_demand=c.base_daily_demand,
                fare_usd=c.avg_fare_usd,
                load_factor=mp.load_factor,
                contribution_usd=mp.revenue_usd - mp.cost_usd,
            )
        )
    return sorted(out, key=lambda r: -r.contribution_usd)


def _score(label: str, plan: NetworkPlan, scored: NetworkPlan, today: float) -> Scored:
    """A plan's operating result across the scenarios it was scored on."""
    ownership = scored.fleet_ownership_usd_per_day
    results = sorted(c - ownership for c in scored.scenario_contribution_usd)
    probabilities = scored.scenario_probabilities
    expected = sum(p * (c - ownership) for p, c in zip(probabilities, scored.scenario_contribution_usd, strict=True))
    tail = max(1, round(0.2 * len(results)))
    return Scored(
        label=label,
        expected_result=expected,
        worst_fifth=sum(results[:tail]) / tail,
        chance_better_than_today=sum(1 for r in results if r > today) / len(results),
        markets_served=plan.markets_served(),
        results=tuple(c - ownership for c in scored.scenario_contribution_usd),
    )


def develop_routes(
    target: date,
    *,
    model: dict,
    ramp_up: float = 0.6,
    min_daily_demand: float = 80.0,
    limit: int = 120,
    markets: list[Market] | None = None,
    scenarios: int = 0,
    risk_aversion: float = 0.0,
    seed: int = 0,
    expected_value: bool = False,
    evaluation: int | None = None,
    demand_model: str = "traffic",
    baseline: AnnouncedNetwork | None = None,
) -> Development:
    """Solve the network as it is, then again with new routes on offer and every
    existing route held at its planned frequency or above. `model` is the
    `solve_network` model flags (the command line's defaults). The gravity model is
    always fitted to the full reference set; `markets` narrows the network solved.
    `demand_model` is "traffic" -- DGCA market size times the airline's share
    (`anos.planning.demand_model`) -- or "gravity", the gravity model above.
    With `scenarios` > 0 the fleet is also decided across that many sampled demand
    scenarios; with `expected_value` it is decided on the exact expected value
    (step 5 above). Either way every plan is then scored on `evaluation` fresh
    scenarios (default: twice `scenarios`, at least 30). With a `baseline` -- the
    airline's announced network, `anos.planning.announcements.announced_network` --
    today is that network as announced rather than the model's re-plan of
    markets.csv, and new routes are those it does not have."""
    airports = load_airports()
    reference = load_markets()
    markets = markets if markets is not None else reference
    gravity = fit_gravity(reference, airports)
    if demand_model == "traffic":
        from anos.planning.demand_model import fit_traffic_model

        gravity = fit_traffic_model(reference, airports, gravity)
    elif demand_model != "gravity":
        raise ValueError(f"unknown demand model {demand_model!r}: 'traffic' or 'gravity'")
    caps = baseline.slot_caps if baseline is not None else None
    candidates = candidate_markets(
        baseline.markets if baseline is not None else reference,
        airports, gravity, min_daily_demand=min_daily_demand, limit=limit,
    )

    if baseline is not None:
        markets = baseline.today()
        base = solve_network(
            target, markets=markets, frequency_ceilings=baseline.ceilings(), slot_caps=caps, **model
        )
    else:
        base = solve_network(target, markets=markets, **model)
    held = held_at(markets, base)
    grown = solve_network(target, markets=held + candidates, slot_caps=caps, **model)
    # Both later solves start from the plan made on the point forecast: it is
    # feasible for each, so neither can come back worse than it.
    cautious = solve_network(
        target,
        markets=held
        + [replace(c, base_daily_demand=c.base_daily_demand * ramp_up) for c in candidates],
        start_weekly_trips=grown.weekly_trips(),
        slot_caps=caps,
        **model,
    )

    by_id = {c.market_id: c for c in candidates}
    opened_cautiously = {
        mp.market_id for mp in cautious.market_plans if mp.market_id in by_id and mp.total_frequency > 0
    }
    new_routes = _new_routes(grown, by_id)

    stochastic = None
    scored: list[Scored] = []
    confidence: dict[str, float] = {}
    stochastic_routes: list[NewRoute] = []
    expected = None
    deciding = scenarios > 0 or expected_value
    if evaluation is None:
        evaluation = max(2 * scenarios, 30) if deciding else 0
    if deciding:
        # Scored out of sample: scenarios no plan was made on.
        fresh = gravity.sample_multipliers(candidates, airports, evaluation, seed=seed + 1)
        offered = held + candidates
    if expected_value:
        spread = {}
        for c in candidates:
            o, d = airports[c.origin], airports[c.destination]
            spread[c.market_id] = gravity.predictive_sd(
                c.origin, c.destination, _distance(o, d), not (o.is_domestic and d.is_domestic)
            )
        at_mean = [
            replace(c, base_daily_demand=c.base_daily_demand * math.exp(0.5 * spread[c.market_id] ** 2))
            for c in candidates
        ]
        expected = solve_network(
            target, markets=held + at_mean, forecast_sd=spread,
            start_weekly_trips=grown.weekly_trips(), slot_caps=caps, **model,
        )
    if scenarios > 0:
        draws = gravity.sample_multipliers(candidates, airports, scenarios, seed=seed)
        # A programme `scenarios` times the size gets a budget to match.
        raw = copy.deepcopy(load_params().raw)
        raw["solver"]["max_seconds"] = min(
            float(raw["solver"]["max_seconds"]) * max(1.0, scenarios / 4.0), 1800.0
        )
        stochastic = solve_network(
            target, markets=offered, demand_scenarios=draws, risk_aversion=risk_aversion,
            start_weekly_trips=grown.weekly_trips(), params=Params(raw=raw), slot_caps=caps, **model,
        )
    recommended = expected if expected is not None else stochastic
    if deciding:
        stochastic_routes = _new_routes(recommended, by_id)
        today = base.operating_result_usd
        plans = [("on the point forecast", grown), (f"on {ramp_up:.0%} of the forecast", cautious)]
        if stochastic is not None:
            plans.append((f"across {scenarios} sampled scenarios", stochastic))
        if expected is not None:
            plans.append(("on the exact expected value", expected))
        for label, plan in plans:
            judged = solve_network(
                target, markets=offered, demand_scenarios=fresh,
                fixed_weekly_trips=plan.weekly_trips(), slot_caps=caps, **model,
            )
            scored.append(_score(label, plan, judged, today))
            if plan is recommended:
                opened = {r.market_id for r in stochastic_routes}
                for mid, series in judged.market_scenario_contribution_usd.items():
                    if mid in opened:
                        confidence[mid] = sum(1 for v in series if v > 0) / len(series)

    before = {mp.market_id: mp.total_frequency for mp in base.market_plans}
    added = [
        (mp.market_id, before.get(mp.market_id, 0.0), mp.total_frequency)
        for mp in grown.market_plans
        if mp.market_id in before and mp.total_frequency > before[mp.market_id] + 1e-6
    ]
    added.sort(key=lambda row: -(row[2] - row[1]))

    return Development(
        gravity=gravity,
        candidates=len(candidates),
        ramp_up=ramp_up,
        base=base,
        grown=grown,
        cautious=cautious,
        new_routes=new_routes,
        robust={r.market_id for r in new_routes} & opened_cautiously,
        added_frequency=added,
        scenario_count=scenarios,
        evaluation_count=evaluation,
        risk_aversion=risk_aversion,
        stochastic=stochastic,
        expected=expected,
        scored=scored,
        route_confidence=confidence,
        stochastic_routes=stochastic_routes,
        baseline=baseline,
        candidate_ids=[c.market_id for c in candidates],
    )


def _m(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value) / 1e6:,.2f}M"


def render_development(dev: Development, marginal: list[tuple[str, float, float]]) -> str:
    """The development as plain text: the demand model's fit, what the idle fleet
    flies, and what to add to the fleet. `marginal` is the grown plan's
    `marginal_aircraft`."""
    g = dev.gravity
    base, grown, cautious = dev.base, dev.grown, dev.cautious
    if hasattr(g, "size"):
        lines = [
            "Demand for routes not flown today: DGCA market size x the airline's share",
            f"  share fitted to {g.share.observations} markets: R-squared {g.in_sample_r2:.2f}; leaving each"
            f" market out, a prediction is typically off by a factor of {g.typical_error_factor:.2f}.",
            f"  market size from DGCA where anyone flies the pair; otherwise from a Poisson gravity"
            f" model on {g.size.pairs} flown pairs, off by a factor of {math.exp(g.size.cv_log_error):.1f}.",
            f"  {dev.candidates} candidate routes offered to the optimiser.",
        ]
    else:
        lines = [
            "Demand for routes not flown today (gravity model, fitted to the existing markets)",
            f"  fit: R-squared {g.in_sample_r2:.2f}; tested by leaving each market out, a prediction is",
            f"  typically off by a factor of {g.typical_error_factor:.1f} either way. Fares: a factor of"
            f" {math.exp(g.fare_log_error):.2f}.",
            f"  {dev.candidates} candidate routes offered to the optimiser.",
        ]
    if dev.baseline is not None:
        b = dev.baseline
        lines += [
            f"  today is Air India's announced network on {b.day}: {len(b.pinned)} routes at their"
            f" published frequency, {len(b.kept)} flown at an unpublished one, {len(b.dropped)} suspended;"
            f" {len(b.added)} announced routes added to markets.csv"
            + (f"; not modelled: {', '.join(b.unmodelled)}" if b.unmodelled else "") + ".",
        ]
    lines += [
        "",
        "Per day                     today      with new routes   new routes at "
        f"{dev.ramp_up:.0%} of demand",
    ]
    for label, value in (
        ("operating result", lambda p: _m(p.operating_result_usd)),
        ("contribution", lambda p: _m(p.total_contribution_usd)),
        ("markets served", lambda p: str(p.markets_served())),
        ("load factor", lambda p: f"{p.network_load_factor:.1%}"),
    ):
        lines.append(f"  {label:<24}{value(base):>10}{value(grown):>18}{value(cautious):>20}")
    for hub in COORDINATED_HUBS:
        caps = dev.baseline.slot_caps if dev.baseline is not None else {}
        cap = round(caps.get(hub, load_airports()[hub].daily_slot_cap))
        worth = grown.slot_values_usd.get(hub)
        note = f"   of {cap}" + (f"; full -- one more slot worth ${worth / 1e3:,.1f}k a day" if worth else "")
        lines.append(
            f"  {hub + ' departures':<24}{dev.hub_departures(base)[hub]:>10.0f}"
            f"{dev.hub_departures(grown)[hub]:>18.0f}{dev.hub_departures(cautious)[hub]:>20.0f}"
            + note
        )

    lines += ["", "Fleet hours used            today      with new routes"]
    before, after = dev.utilisation(base), dev.utilisation(grown)
    for code in after:
        lines.append(f"  {code:<24}{before.get(code, 0.0):>10.0%}{after[code]:>18.0%}")

    lines += [
        "",
        f"New routes opened: {len(dev.new_routes)}  "
        f"(robust = still opened when they win only {dev.ramp_up:.0%} of the demand predicted)",
    ]
    for r in dev.new_routes:
        mix = "  ".join(f"{code} {n}/wk" for code, n in r.weekly.items())
        flag = "robust" if r.market_id in dev.robust else ""
        lines.append(
            f"  {r.market_id:<9}{mix:<34}{r.predicted_demand:>6.0f} pax/day  ${r.fare_usd:>5,.0f}"
            f"  LF {r.load_factor:>4.0%}  {_m(r.contribution_usd):>8}  {flag}"
        )

    if dev.scored:
        lines += [
            "",
            f"Every plan scored on {dev.evaluation_count} demand scenarios drawn from the demand"
            " model's posterior",
            "  (routes sharing an airport rise and fall together; no plan was made on these)",
            f"  {'plan made':<30}{'expected result':>16}{'worst fifth':>13}{'beats today':>13}{'markets':>9}",
        ]
        for row in dev.scored:
            lines.append(
                f"  {row.label:<30}{_m(row.expected_result):>16}{_m(row.worst_fifth):>13}"
                f"{row.chance_better_than_today:>13.0%}{row.markets_served:>9}"
            )
        point = dev.scored[0]
        for row in dev.scored[1:]:
            mean, se = row.against(point)
            lines.append(
                f"  deciding {row.label} instead of on the point forecast:"
                f" {_m(mean)} a day expected (standard error {_m(se)}),"
                f" {_m(row.worst_fifth - point.worst_fifth)} in the worst fifth"
            )
        which = "the exact expected value" if dev.expected is not None else "the sampled scenarios"
        lines += [
            "",
            f"New routes in the plan decided on {which}: {len(dev.stochastic_routes)}"
            "  (confidence = share of the scoring scenarios in which the route covers its cost)",
        ]
        for r in dev.stochastic_routes:
            mix = "  ".join(f"{code} {n}/wk" for code, n in r.weekly.items())
            lines.append(
                f"  {r.market_id:<9}{mix:<34}{r.predicted_demand:>6.0f} pax/day  {_m(r.contribution_usd):>8}"
                f"  confidence {dev.route_confidence.get(r.market_id, 0.0):>4.0%}"
            )

    lines += ["", f"Existing routes given more frequency: {len(dev.added_frequency)}"]
    for market_id, was, now in dev.added_frequency[:12]:
        lines.append(f"  {market_id:<9}{was * DAYS:>5.0f} -> {now * DAYS:>3.0f} a week")

    lines += [
        "",
        "Solver: " + "; ".join(
            f"{label} {plan.solve_note.split('proved within ')[-1]}"
            for label, plan in (("today", base), ("with new routes", grown), ("cautious", cautious))
            if "proved within" in plan.solve_note
        ),
        "",
        "One more aircraft, once the new routes are flown: value a day against ownership",
    ]
    for code, value, ownership in marginal:
        verdict = "add" if value > ownership else "not yet"
        lines.append(f"  {code:<11}${value / 1e3:>6.1f}k  against  ${ownership / 1e3:>5.1f}k   {verdict}")
    return "\n".join(lines)
