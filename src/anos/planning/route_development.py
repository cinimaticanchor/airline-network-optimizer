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
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np

from anos.data.loaders import COORDINATED_HUBS, load_airports, load_markets
from anos.models import Airport, Market, NetworkPlan, great_circle_km
from anos.optimize.fleet_assignment import solve_network

DAYS = 7
METROS = frozenset({"DEL", "BOM", "BLR", "MAA", "HYD", "CCU"})
LEISURE = frozenset({"GOX", "COK", "TRV"})
MIN_SECTOR_KM = 300.0  # anything shorter goes by road or rail
LAMBDAS = (0.1, 0.3, 1.0, 3.0, 10.0)  # ridge shrinkage tried for the airport effects


def _distance(a: Airport, b: Airport) -> float:
    return great_circle_km(a.lat, a.lon, b.lat, b.lon)


# -- 1. demand and fare for city pairs with no history ---------------------------------


@dataclass(frozen=True)
class GravityModel:
    """Demand and fare for any pair of airports, fitted to the existing markets."""

    intercept: float
    distance_elasticity: float  # b: the change in log demand per unit of log distance
    international: float  # c
    airport_effect: dict[str, float]
    shrinkage: float  # the ridge penalty chosen
    in_sample_r2: float
    loo_log_error: float  # root-mean-square error of log demand, each market left out
    fare_coefficients: tuple[float, float, float]  # constant, log distance, international
    fare_log_error: float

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
    )


# -- 2. candidate routes ----------------------------------------------------------------


def _region(o: Airport, d: Airport, foreign_region: dict[str, str]) -> str:
    if o.is_domestic and d.is_domestic:
        if o.iata in METROS and d.iata in METROS:
            return "domestic_trunk"
        if o.iata in LEISURE or d.iata in LEISURE:
            return "domestic"
        return "domestic_regional"
    foreign = d.iata if o.is_domestic else o.iata
    return foreign_region[foreign]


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
    day. The `limit` with the most demand are kept, to keep the solve tractable."""
    existing = {frozenset((m.origin, m.destination)) for m in markets}
    foreign_region: dict[str, str] = {}
    for m in markets:
        for code in (m.origin, m.destination):
            if not airports[code].is_domestic:
                foreign_region.setdefault(code, m.region)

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
            distance = _distance(o, d)
            if distance < MIN_SECTOR_KM:
                continue
            international = not (o.is_domestic and d.is_domestic)
            demand = gravity.demand(a, b, distance, international)
            if demand < min_daily_demand:
                continue
            # The Indian end first, as in markets.csv.
            if not o.is_domestic:
                o, d = d, o
            region = _region(o, d, foreign_region)
            peers = like.get(region) or markets
            found.append(
                Market(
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
            )
    found.sort(key=lambda m: -m.base_daily_demand)
    return found[:limit]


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


def develop_routes(
    target: date,
    *,
    model: dict,
    ramp_up: float = 0.6,
    min_daily_demand: float = 80.0,
    limit: int = 120,
    markets: list[Market] | None = None,
) -> Development:
    """Solve the network as it is, then again with new routes on offer and every
    existing route held at its planned frequency or above. `model` is the
    `solve_network` model flags (the command line's defaults). The gravity model is
    always fitted to the full reference set; `markets` narrows the network solved."""
    airports = load_airports()
    reference = load_markets()
    markets = markets if markets is not None else reference
    gravity = fit_gravity(reference, airports)
    candidates = candidate_markets(
        reference, airports, gravity, min_daily_demand=min_daily_demand, limit=limit
    )

    base = solve_network(target, markets=markets, **model)
    held = held_at(markets, base)
    grown = solve_network(target, markets=held + candidates, **model)
    cautious = solve_network(
        target,
        markets=held
        + [replace(c, base_daily_demand=c.base_daily_demand * ramp_up) for c in candidates],
        **model,
    )

    by_id = {c.market_id: c for c in candidates}
    opened_cautiously = {
        mp.market_id for mp in cautious.market_plans if mp.market_id in by_id and mp.total_frequency > 0
    }
    new_routes = []
    for mp in grown.market_plans:
        if mp.market_id not in by_id or mp.total_frequency <= 0:
            continue
        c = by_id[mp.market_id]
        new_routes.append(
            NewRoute(
                market_id=mp.market_id,
                weekly={code: round(n * DAYS) for code, n in sorted(mp.frequencies.items()) if n > 0},
                predicted_demand=c.base_daily_demand,
                fare_usd=c.avg_fare_usd,
                load_factor=mp.load_factor,
                contribution_usd=mp.revenue_usd - mp.cost_usd,
            )
        )
    new_routes.sort(key=lambda r: -r.contribution_usd)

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
    )


def _m(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value) / 1e6:,.2f}M"


def render_development(dev: Development, marginal: list[tuple[str, float, float]]) -> str:
    """The development as plain text: the demand model's fit, what the idle fleet
    flies, and what to add to the fleet. `marginal` is the grown plan's
    `marginal_aircraft`."""
    g = dev.gravity
    base, grown, cautious = dev.base, dev.grown, dev.cautious
    lines = [
        "Demand for routes not flown today (gravity model, fitted to the existing markets)",
        f"  fit: R-squared {g.in_sample_r2:.2f}; tested by leaving each market out, a prediction is",
        f"  typically off by a factor of {g.typical_error_factor:.1f} either way. Fares: a factor of"
        f" {math.exp(g.fare_log_error):.2f}.",
        f"  {dev.candidates} candidate routes offered to the optimiser.",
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
        cap = load_airports()[hub].daily_slot_cap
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
