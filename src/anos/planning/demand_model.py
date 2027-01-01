"""Demand for a route: how big its market is, times Air India's share of it.

The gravity model in `route_development` learns every airport's pull from the one
or two markets it appears in, and those markets' demand figures are themselves
estimates. This model starts from what was actually flown instead.

**Market size.** DGCA publishes passengers flown on every scheduled city pair, all
airlines, domestic and international (`data/validation/dgca_city_pairs.csv`). Where
anyone flies the pair steadily, its size is the average of the years in that file.
Where no one does, a gravity model fitted to the hundreds of pairs that are flown
supplies it:

    E[passengers] = exp(constant + effect(city a) + effect(city b)
                        + b * log distance + c * international)

fitted to the pairs carrying at least `MIN_SCHEDULED` passengers each way a day and
estimated by **Poisson pseudo-maximum likelihood** (Santos Silva and Tenreyro, "The
log of gravity", 2006) -- the standard for gravity equations, because it fits the
traffic itself rather than its logarithm and so neither overweights thin pairs nor
needs a correction to turn a log prediction back into passengers. The city effects
are ridge-penalised, with the penalty chosen by ten-fold cross-validation.

**Share.** Air India's addressable demand on each of its existing markets divided by
that market's size is regressed on what plausibly drives it: the kind of market
(domestic trunk, Gulf, long-haul Europe...), whether one end is the airline's hub,
how big the market is and how far. For long-haul markets the "share" exceeds one,
and that is information, not an error: DGCA counts only nonstop passengers, while
the airline's demand includes everyone travelling between the two cities, most of
whom today connect through a Gulf or European hub.

A pair flown only one of the years, or far less in one than the other, is a service
that started, stopped or shrank, and its traffic measures that service rather than
the market: Mumbai-Melbourne carried 90 a day each way in 2024 and 24 in 2025, and
averaging the two made it look smaller than Mumbai-Sydney, which nobody flies. Such
a pair's size is the larger of its best year and the gravity estimate, and neither
model is fitted to it.

A new route's demand is size times share, and its uncertainty is the share model's
(parameter uncertainty plus residual scatter), plus the size model's error where the
size had to be estimated. The model is compared with the plain gravity model in
`compare_with_gravity`, on the questions that matter for a route nobody flies yet.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from anos.config import VALIDATION_DIR
from anos.models import Airport, Market, great_circle_km

METROS = frozenset({"DEL", "BOM", "BLR", "MAA", "HYD", "CCU"})
LEISURE = frozenset({"GOX", "GOI", "COK", "TRV"})
HUBS = frozenset({"DEL", "BOM"})
SHARE_LAMBDAS = (0.3, 1.0, 3.0, 10.0, 30.0)
# Pairs carrying fewer passengers than this each way a day are charters and one-offs,
# not a scheduled market: they are looked up like any other, but the size model is
# not fitted to them (they would dominate its log error -- x17 out of sample with
# them, x2.2 without).
MIN_SCHEDULED = 30.0
SIZE_LAMBDAS = (0.1, 1.0, 10.0)  # times mean daily traffic
FOLDS = 10
Z80 = 1.2816  # half-width of a central 80% interval, in standard deviations
# A pair is flown steadily when its smaller year carries at least this share of its
# larger one, and it was flown in every year of the file.
STEADY = 0.5
# An airport none of the airline's markets reaches takes the region of another
# airport in its country, else of the nearest one that has a region -- except where
# the nearest is the wrong kind of market. Johannesburg's nearest is in the Gulf; in
# distance from India and in the traffic it carries, long-haul Europe is the analogue.
REGION_BY_COUNTRY = {"ZA": "longhaul_europe"}


def _distance(a: Airport, b: Airport) -> float:
    return great_circle_km(a.lat, a.lon, b.lat, b.lon)


# -- the data -----------------------------------------------------------------------------


def load_dgca_cities() -> dict[str, str]:
    """IATA code -> the city name DGCA reports its traffic under."""
    with open(VALIDATION_DIR / "dgca_cities.csv", encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return {row["iata"]: row["dgca_city"] for row in rows}


def load_city_pair_years() -> tuple[dict[frozenset[str], dict[str, float]], list[str]]:
    """DGCA city pair -> {year: passengers each way a day}, and the years in the file."""
    by_pair: dict[frozenset[str], dict[str, float]] = defaultdict(dict)
    years: set[str] = set()
    with open(VALIDATION_DIR / "dgca_city_pairs.csv", encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        for row in rows:
            years.add(row["year"])
            passengers = float(row["passengers"])
            if passengers > 0:
                by_pair[frozenset((row["city_a"], row["city_b"]))][row["year"]] = passengers / 2.0 / 365.0
    return dict(by_pair), sorted(years)


def load_city_pair_traffic() -> dict[frozenset[str], float]:
    """DGCA city pair -> passengers each way a day, averaged over the years the pair
    was flown."""
    by_pair, _ = load_city_pair_years()
    return {pair: sum(v.values()) / len(v) for pair, v in by_pair.items()}


def unsteady_pairs() -> dict[frozenset[str], float]:
    """Pairs not flown steadily (see `STEADY`) -> passengers each way a day in their
    best year."""
    by_pair, years = load_city_pair_years()
    out = {}
    for pair, v in by_pair.items():
        if len(v) < len(years) or min(v.values()) < STEADY * max(v.values()):
            out[pair] = max(v.values())
    return out


def foreign_regions(markets: list[Market], airports: dict[str, Airport]) -> dict[str, str]:
    """Every foreign airport -> the kind of market it makes with India, as markets.csv
    names them: from the airline's markets where one reaches it, else as
    `REGION_BY_COUNTRY` describes."""
    region: dict[str, str] = {}
    for m in markets:
        for code in (m.origin, m.destination):
            if not airports[code].is_domestic:
                region.setdefault(code, m.region)
    known = dict(region)
    for code, a in sorted(airports.items()):
        if a.is_domestic or code in region:
            continue
        same_country = sorted(c for c in known if airports[c].country == a.country)
        if a.country in REGION_BY_COUNTRY:
            region[code] = REGION_BY_COUNTRY[a.country]
        elif same_country:
            region[code] = known[same_country[0]]
        elif known:
            nearest = min(known, key=lambda c: _distance(a, airports[c]))
            region[code] = known[nearest]
    return region


def region_of(o: Airport, d: Airport, foreign_region: dict[str, str]) -> str:
    """The kind of market a pair of airports makes, as markets.csv names them."""
    if o.is_domestic and d.is_domestic:
        if o.iata in METROS and d.iata in METROS:
            return "domestic_trunk"
        if o.iata in LEISURE or d.iata in LEISURE:
            return "domestic"
        return "domestic_regional"
    foreign = d.iata if o.is_domestic else o.iata
    return foreign_region[foreign]


# -- regressions ------------------------------------------------------------------------------


def _ridge(x: np.ndarray, y: np.ndarray, penalty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = x.T @ x + np.diag(penalty)
    coef = np.linalg.solve(a, x.T @ y)
    hat = np.einsum("ij,ji->i", x, np.linalg.solve(a, x.T))
    return coef, hat


def _ppml(x: np.ndarray, y: np.ndarray, penalty: np.ndarray, iterations: int = 100) -> np.ndarray:
    """Penalised Poisson pseudo-maximum likelihood by iteratively reweighted least
    squares: each step solves `(X'WX + P) b = X'W z` with `W = mu` and working
    response `z = eta + (y - mu) / mu`."""
    coef = np.zeros(x.shape[1])
    coef[0] = math.log(max(float(np.mean(y)), 1e-9))
    for _ in range(iterations):
        eta = np.clip(x @ coef, -30.0, 30.0)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        xw = x * mu[:, None]
        new = np.linalg.solve(x.T @ xw + np.diag(penalty), xw.T @ z)
        if np.max(np.abs(new - coef)) < 1e-8:
            return new
        coef = new
    return coef


@dataclass
class SizeModel:
    """Passengers each way a day on a city pair nobody flies yet, from those that are
    flown."""

    coefficients: np.ndarray
    columns: dict[str, int]
    shrinkage: float
    cv_log_error: float  # root-mean-square log error, each pair predicted out of fold
    pairs: int

    def predict(self, city_a: str, city_b: str, distance_km: float, international: bool) -> float:
        row = np.zeros(len(self.coefficients))
        row[0], row[1], row[2] = 1.0, math.log(distance_km), float(international)
        for city in (city_a, city_b):
            if city in self.columns:
                row[self.columns[city]] = 1.0
        return float(math.exp(row @ self.coefficients))


def _size_design(
    pairs: list[tuple[str, str, float, bool]], cities: list[str]
) -> tuple[np.ndarray, dict[str, int]]:
    column = {c: 3 + i for i, c in enumerate(cities)}
    x = np.zeros((len(pairs), 3 + len(cities)))
    for i, (a, b, km, intl) in enumerate(pairs):
        x[i, 0], x[i, 1], x[i, 2] = 1.0, math.log(km), float(intl)
        x[i, column[a]] = x[i, column[b]] = 1.0
    return x, column


def fit_size_model(
    traffic: dict[frozenset[str], float],
    city_location: dict[str, Airport],
    min_passengers: float = MIN_SCHEDULED,
) -> SizeModel:
    """Poisson gravity with ridge-penalised city effects, the penalty chosen by
    ten-fold cross-validation on the log error of the predictions. Fitted to the
    pairs flown as a scheduled market -- so what it predicts for a pair nobody flies
    is the traffic it would have *if* served, and is if anything optimistic: pairs go
    unserved mostly because there is too little demand."""
    pairs, y = [], []
    for pair, passengers in sorted(traffic.items(), key=lambda kv: sorted(kv[0])):
        a, b = sorted(pair)
        if a not in city_location or b not in city_location or passengers < min_passengers:
            continue
        o, d = city_location[a], city_location[b]
        pairs.append((a, b, _distance(o, d), not (o.is_domestic and d.is_domestic)))
        y.append(passengers)
    y = np.array(y)
    cities = sorted({c for a, b, _, _ in pairs for c in (a, b)})
    x, column = _size_design(pairs, cities)
    folds = np.arange(len(y)) % FOLDS
    scale = float(np.mean(y))

    best = None
    for lam in SIZE_LAMBDAS:
        penalty = np.array([0.0, 0.0, 0.0] + [lam * scale] * len(cities))
        errors = np.zeros(len(y))
        for k in range(FOLDS):
            train, test = folds != k, folds == k
            coef = _ppml(x[train], y[train], penalty)
            errors[test] = x[test] @ coef - np.log(y[test])
        score = float(np.sqrt(np.mean(errors**2)))
        if best is None or score < best[0]:
            best = (score, lam)
    score, lam = best
    penalty = np.array([0.0, 0.0, 0.0] + [lam * scale] * len(cities))
    return SizeModel(
        coefficients=_ppml(x, y, penalty), columns=column, shrinkage=lam,
        cv_log_error=score, pairs=len(y),
    )


@dataclass
class ShareModel:
    """Air India's addressable demand on a market, as a multiple of what is flown on
    it today, with a posterior over its coefficients."""

    coefficients: np.ndarray
    covariance: np.ndarray
    regions: list[str]
    residual_sd: float
    shrinkage: float
    loo_log_error: float
    in_sample_r2: float
    observations: int

    def row(self, region: str, hub: bool, size: float, distance_km: float) -> np.ndarray:
        x = np.zeros(len(self.coefficients))
        x[0], x[1], x[2], x[3] = 1.0, float(hub), math.log(size), math.log(distance_km)
        if region in self.regions:
            x[4 + self.regions.index(region)] = 1.0
        return x


def _share_design(rows: list[tuple[str, bool, float, float]], regions: list[str]) -> np.ndarray:
    x = np.zeros((len(rows), 4 + len(regions)))
    for i, (region, hub, size, km) in enumerate(rows):
        x[i, 0], x[i, 1], x[i, 2], x[i, 3] = 1.0, float(hub), math.log(size), math.log(km)
        x[i, 4 + regions.index(region)] = 1.0
    return x


def _fit_share(rows: list[tuple[str, bool, float, float]], y: np.ndarray, regions: list[str]) -> ShareModel:
    x = _share_design(rows, regions)
    best = None
    for lam in SHARE_LAMBDAS:
        penalty = np.array([0.0] * 4 + [lam] * len(regions))
        coef, hat = _ridge(x, y, penalty)
        residual = y - x @ coef
        loo = residual / np.clip(1.0 - hat, 1e-6, None)
        score = float(np.sqrt(np.mean(loo**2)))
        if best is None or score < best[0]:
            best = (score, lam, coef, residual, hat, penalty)
    score, lam, coef, residual, hat, penalty = best
    residual_var = float(np.sum(residual**2) / max(len(y) - np.sum(hat), 1.0))
    return ShareModel(
        coefficients=coef,
        covariance=residual_var * np.linalg.inv(x.T @ x + np.diag(penalty)),
        regions=regions,
        residual_sd=math.sqrt(residual_var),
        shrinkage=lam,
        loo_log_error=score,
        in_sample_r2=1.0 - float(np.sum(residual**2) / np.sum((y - y.mean()) ** 2)),
        observations=len(y),
    )


# -- the combined model ---------------------------------------------------------------------


@dataclass
class TrafficModel:
    """Demand for any pair of known airports: market size times Air India's share.

    Offers the same methods as `route_development.GravityModel`, so either can drive
    route development."""

    share: ShareModel
    size: SizeModel
    traffic: dict[frozenset[str], float]
    cities: dict[str, str]  # iata -> DGCA city
    airports: dict[str, Airport]
    foreign_region: dict[str, str]
    fares: object  # a GravityModel, for its fare equation
    share_rows: dict[frozenset[str], tuple] = field(default_factory=dict, repr=False)
    unsteady: dict[frozenset[str], float] = field(default_factory=dict)  # pair -> best year

    # -- the GravityModel interface ------------------------------------------------------------
    @property
    def loo_log_error(self) -> float:
        return self.share.loo_log_error

    @property
    def typical_error_factor(self) -> float:
        return math.exp(self.share.loo_log_error)

    @property
    def in_sample_r2(self) -> float:
        return self.share.in_sample_r2

    @property
    def fare_log_error(self) -> float:
        return self.fares.fare_log_error

    def fare(self, distance_km: float, international: bool) -> float:
        return self.fares.fare(distance_km, international)

    def market_size(self, origin: str, destination: str) -> tuple[float, bool]:
        """`(passengers each way a day, whether DGCA observed it)`. A pair not flown
        steadily is the larger of its best year and the gravity estimate."""
        a, b = self.cities.get(origin), self.cities.get(destination)
        pair = frozenset((a, b)) if a and b else None
        if pair in self.traffic and pair not in self.unsteady:
            return self.traffic[pair], True
        o, d = self.airports[origin], self.airports[destination]
        size = self.size.predict(a or origin, b or destination, _distance(o, d),
                                 not (o.is_domestic and d.is_domestic))
        if pair in self.unsteady and self.unsteady[pair] >= size:
            return self.unsteady[pair], True
        return size, False

    @property
    def fitting_traffic(self) -> dict[frozenset[str], float]:
        """The traffic both halves are fitted to: each pair's average, or its best year
        where it was not flown steadily."""
        return {**self.traffic, **self.unsteady}

    def _share_row(self, origin: str, destination: str) -> tuple[np.ndarray, float, bool]:
        o, d = self.airports[origin], self.airports[destination]
        size, observed = self.market_size(origin, destination)
        region = region_of(o, d, self.foreign_region)
        hub = origin in HUBS or destination in HUBS
        return self.share.row(region, hub, size, _distance(o, d)), size, observed

    def demand(self, origin: str, destination: str, distance_km: float, international: bool) -> float:
        x, size, _ = self._share_row(origin, destination)
        return size * math.exp(float(x @ self.share.coefficients))

    def predictive_sd(self, origin: str, destination: str, distance_km: float, international: bool) -> float:
        x, _, observed = self._share_row(origin, destination)
        variance = self.share.residual_sd**2 + float(x @ self.share.covariance @ x)
        if not observed:
            variance += self.size.cv_log_error**2
        return math.sqrt(variance)

    def sample_multipliers(
        self, routes: list[Market], airports: dict[str, Airport], n: int, *, seed: int = 0
    ) -> list[tuple[float, dict[str, float]]]:
        """`n` equally likely scenarios: a draw of the share model's coefficients
        (so markets of the same kind move together), each route's own residual, and
        the size model's error where the size was estimated."""
        rng = np.random.default_rng(seed)
        built = [self._share_row(m.origin, m.destination) for m in routes]
        rows = np.array([x for x, _, _ in built])
        size_sd = np.array([0.0 if observed else self.size.cv_log_error for _, _, observed in built])
        draws = rng.multivariate_normal(self.share.coefficients, self.share.covariance, size=n)
        shifts = (
            (draws - self.share.coefficients) @ rows.T
            + rng.normal(0.0, self.share.residual_sd, size=(n, len(routes)))
            + rng.normal(0.0, 1.0, size=(n, len(routes))) * size_sd
        )
        return [
            (1.0 / n, {m.market_id: float(math.exp(s)) for m, s in zip(routes, shifts[k], strict=True)})
            for k in range(n)
        ]


def _share_observations(
    markets: list[Market],
    airports: dict[str, Airport],
    traffic: dict[frozenset[str], float],
    cities: dict[str, str],
    foreign_region: dict[str, str],
) -> tuple[list[frozenset[str]], list[tuple[str, bool, float, float]], np.ndarray]:
    """One observation per DGCA city pair the airline serves and DGCA has traffic for:
    the airline's demand summed over its markets on that pair, against the pair's size."""
    demand: dict[frozenset[str], float] = defaultdict(float)
    first: dict[frozenset[str], Market] = {}
    for m in markets:
        pair = frozenset((cities[m.origin], cities[m.destination]))
        demand[pair] += m.base_daily_demand
        first.setdefault(pair, m)
    keys, rows, y = [], [], []
    for pair, d in sorted(demand.items(), key=lambda kv: sorted(kv[0])):
        if pair not in traffic:
            continue
        m = first[pair]
        o, dd = airports[m.origin], airports[m.destination]
        rows.append((region_of(o, dd, foreign_region), m.origin in HUBS or m.destination in HUBS,
                     traffic[pair], _distance(o, dd)))
        y.append(math.log(d / traffic[pair]))
        keys.append(pair)
    return keys, rows, np.array(y)


def fit_traffic_model(markets: list[Market], airports: dict[str, Airport], fares) -> TrafficModel:
    """Fit both halves: size on DGCA's steadily flown pairs, share on the airline's
    markets."""
    cities = load_dgca_cities()
    traffic = load_city_pair_traffic()
    unsteady = unsteady_pairs()
    foreign_region = foreign_regions(markets, airports)
    # Where a city has several airports, the first in the file stands for its location.
    city_location: dict[str, Airport] = {}
    for code, city in cities.items():
        if code in airports:
            city_location.setdefault(city, airports[code])
    size = fit_size_model({p: v for p, v in traffic.items() if p not in unsteady}, city_location)
    keys, rows, y = _share_observations(markets, airports, {**traffic, **unsteady}, cities, foreign_region)
    regions = sorted({r for r, _, _, _ in rows})
    share = _fit_share(rows, y, regions)
    return TrafficModel(
        share=share, size=size, traffic=traffic, cities=cities, airports=airports,
        foreign_region=foreign_region, fares=fares,
        share_rows=dict(zip(keys, rows, strict=True)), unsteady=unsteady,
    )


# -- is it better? ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """How well each model predicts the airline's demand on markets it was not given."""

    label: str
    loo_log_error: float  # each market left out in turn
    airport_out_log_error: float  # every market at an airport left out together
    interval_coverage: float  # share of left-out markets inside the model's 80% interval
    markets: int


def compare_with_gravity(markets: list[Market], airports: dict[str, Airport]) -> list[Comparison]:
    """Score the plain gravity model and the size-times-share model on the same
    markets, three ways: leave one market out; leave out every market at one airport
    (the test for an airport the model has never seen); and how often the truth
    falls inside the model's own 80% interval when left out."""
    from anos.planning.route_development import fit_gravity

    cities = load_dgca_cities()
    gravity = fit_gravity(markets, airports)
    model = fit_traffic_model(markets, airports, gravity)
    traffic = model.fitting_traffic
    keys, rows, y = _share_observations(markets, airports, traffic, cities, model.foreign_region)
    observed = {pair for pair in keys}
    # Only markets whose city pair DGCA observed, so both models face the same ones.
    scored = [m for m in markets if frozenset((cities[m.origin], cities[m.destination])) in observed]

    def gravity_predict(train: list[Market], m: Market) -> tuple[float, float]:
        g = fit_gravity(train, airports)
        o, d = airports[m.origin], airports[m.destination]
        km, intl = _distance(o, d), not (o.is_domestic and d.is_domestic)
        return math.log(g.demand(m.origin, m.destination, km, intl)), g.predictive_sd(m.origin, m.destination, km, intl)

    def share_predict(train: list[Market], m: Market) -> tuple[float, float]:
        k, r, yy = _share_observations(train, airports, traffic, cities, model.foreign_region)
        regions = sorted({row[0] for row in r} | {row[0] for row in rows})
        fitted = _fit_share(r, yy, regions)
        o, d = airports[m.origin], airports[m.destination]
        size = traffic[frozenset((cities[m.origin], cities[m.destination]))]
        x = fitted.row(region_of(o, d, model.foreign_region), m.origin in HUBS or m.destination in HUBS,
                       size, _distance(o, d))
        # The pair's demand is split between its markets as their own figures split it.
        pair = frozenset((cities[m.origin], cities[m.destination]))
        siblings = [s for s in markets if frozenset((cities[s.origin], cities[s.destination])) == pair]
        part = m.base_daily_demand / sum(s.base_daily_demand for s in siblings)
        sd = math.sqrt(fitted.residual_sd**2 + float(x @ fitted.covariance @ x))
        return math.log(size * part) + float(x @ fitted.coefficients), sd

    def score(predict) -> tuple[float, float, float]:
        loo_err, inside = [], 0
        for m in scored:
            pair = frozenset((cities[m.origin], cities[m.destination]))
            train = [t for t in markets if frozenset((cities[t.origin], cities[t.destination])) != pair]
            mean, sd = predict(train, m)
            err = mean - math.log(m.base_daily_demand)
            loo_err.append(err)
            inside += abs(err) <= Z80 * sd
        airport_err = []
        spokes = sorted({c for m in scored for c in (m.origin, m.destination)} - HUBS)
        for code in spokes:
            train = [t for t in markets if code not in (t.origin, t.destination)]
            for m in scored:
                if code in (m.origin, m.destination):
                    airport_err.append(predict(train, m)[0] - math.log(m.base_daily_demand))
        rms = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
        return rms(loo_err), rms(airport_err), inside / len(scored)

    out = []
    for label, predict in (("gravity on the airline's markets", gravity_predict),
                           ("DGCA market size x share", share_predict)):
        loo, airport_out, coverage = score(predict)
        out.append(Comparison(label, loo, airport_out, coverage, len(scored)))
    return out
