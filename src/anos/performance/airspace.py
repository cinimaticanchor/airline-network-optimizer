"""Closed airspace as geometry: the shortest route that stays out of it.

A closure is not a surcharge. When Pakistan closed its airspace to Indian carriers,
Delhi-London did not get "a bit more expensive" -- it became a different sector,
routed out over Gujarat and the Arabian Sea, long enough that some North America
flights could no longer make it nonstop with a full cabin. The only way to get that
right is to actually route around the closure and then fly the resulting track
through the mission model.

**Method.** A visibility graph: the nodes are the origin, the destination and every
vertex of every active closure polygon (pushed slightly outward); two nodes are
joined if the great circle between them stays outside all active polygons; the route
is the shortest path through that graph. For polygonal obstacles the shortest
obstacle-avoiding path is known to turn only at obstacle vertices, so this finds the
optimum rather than an approximation of it -- up to the resolution of the polygons
themselves and of the incursion check, which samples each leg every few tens of km.

Polygons are tested in plain latitude/longitude. That is sound here because none of
them is near a pole or the antimeridian; it would need revisiting before adding one
that is.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

from anos.models import great_circle_km
from anos.performance.geodesy import LatLon, intermediate_point


@dataclass(frozen=True)
class Closure:
    """One closed region."""

    code: str
    name: str
    polygon: tuple[LatLon, ...]
    active_by_default: bool

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        lats = [p[0] for p in self.polygon]
        lons = [p[1] for p in self.polygon]
        return min(lats), max(lats), min(lons), max(lons)

    def contains(self, lat: float, lon: float) -> bool:
        """Ray-casting point-in-polygon test, after a cheap bounding-box reject."""
        lat_lo, lat_hi, lon_lo, lon_hi = self.bounds
        if not (lat_lo <= lat <= lat_hi and lon_lo <= lon <= lon_hi):
            return False

        inside = False
        n = len(self.polygon)
        for i in range(n):
            lat_a, lon_a = self.polygon[i]
            lat_b, lon_b = self.polygon[(i + 1) % n]
            if (lat_a > lat) != (lat_b > lat):
                crossing_lon = lon_a + (lat - lat_a) / (lat_b - lat_a) * (lon_b - lon_a)
                if lon < crossing_lon:
                    inside = not inside
        return inside


@lru_cache(maxsize=1)
def load_closures() -> dict[str, Closure]:
    from anos.data.loaders import load_airspace_config

    raw = load_airspace_config()
    return {
        code: Closure(
            code=code,
            name=spec["name"],
            polygon=tuple((float(lat), float(lon)) for lat, lon in spec["polygon"]),
            active_by_default=bool(spec.get("active", False)),
        )
        for code, spec in raw["closures"].items()
    }


def default_closures() -> frozenset[str]:
    """The closure codes in force unless a run says otherwise."""
    return frozenset(code for code, c in load_closures().items() if c.active_by_default)


def _settings() -> tuple[float, float]:
    from anos.data.loaders import load_airspace_config

    raw = load_airspace_config()
    return float(raw.get("vertex_buffer_deg", 0.35)), float(raw.get("sample_km", 40.0))


def _blocked(point: LatLon, closures: tuple[Closure, ...]) -> bool:
    return any(c.contains(point[0], point[1]) for c in closures)


def _leg_clear(a: LatLon, b: LatLon, closures: tuple[Closure, ...], sample_km: float) -> bool:
    """Whether the great circle from `a` to `b` stays outside every closure."""
    distance = great_circle_km(a[0], a[1], b[0], b[1])
    steps = max(1, math.ceil(distance / sample_km))
    for i in range(1, steps):
        if _blocked(intermediate_point(a[0], a[1], b[0], b[1], i / steps), closures):
            return False
    return True


def _detour_nodes(closures: tuple[Closure, ...], buffer_deg: float) -> list[LatLon]:
    """Polygon vertices pushed outward, keeping only those in open airspace.

    A vertex is pushed directly away from its polygon's centroid. On a concave corner
    that can land inside the polygon (or inside a neighbouring one); such nodes are
    useless as turning points and are dropped.
    """
    nodes: list[LatLon] = []
    for closure in closures:
        centre_lat = sum(p[0] for p in closure.polygon) / len(closure.polygon)
        centre_lon = sum(p[1] for p in closure.polygon) / len(closure.polygon)
        for lat, lon in closure.polygon:
            d_lat, d_lon = lat - centre_lat, lon - centre_lon
            norm = math.hypot(d_lat, d_lon) or 1.0
            node = (lat + buffer_deg * d_lat / norm, lon + buffer_deg * d_lon / norm)
            if not _blocked(node, closures):
                nodes.append(node)
    return nodes


@lru_cache(maxsize=32)
def _obstacle_graph(
    active: frozenset[str],
) -> tuple[tuple[Closure, ...], list[LatLon], dict[int, list[tuple[int, float]]]]:
    """Detour nodes and the mutual-visibility edges between them.

    Depends only on which closures are active, not on any origin or destination, so
    it is built once per closure set and shared by every route.
    """
    buffer_deg, sample_km = _settings()
    all_closures = load_closures()
    closures = tuple(all_closures[code] for code in sorted(active))
    nodes = _detour_nodes(closures, buffer_deg)

    edges: dict[int, list[tuple[int, float]]] = {i: [] for i in range(len(nodes))}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if _leg_clear(nodes[i], nodes[j], closures, sample_km):
                d = great_circle_km(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1])
                edges[i].append((j, d))
                edges[j].append((i, d))
    return closures, nodes, edges


@lru_cache(maxsize=4096)
def route(origin: LatLon, destination: LatLon, active: frozenset[str]) -> tuple[LatLon, ...]:
    """Waypoints of the shortest route from `origin` to `destination` avoiding the
    `active` closures. The direct great circle is returned whenever it is clear.

    Raises:
        KeyError: if `active` names a closure not in data/airspace.yaml.
        ValueError: if no route exists -- an endpoint is itself inside closed airspace.
    """
    unknown = active - set(load_closures())
    if unknown:
        raise KeyError(f"unknown airspace closure(s): {', '.join(sorted(unknown))}")
    if not active:
        return origin, destination

    closures, nodes, edges = _obstacle_graph(active)
    _, sample_km = _settings()

    if _blocked(origin, closures) or _blocked(destination, closures):
        raise ValueError("origin or destination lies inside closed airspace")
    if _leg_clear(origin, destination, closures, sample_km):
        return origin, destination

    # Dijkstra over: origin (-1), the shared detour nodes (0..n-1), destination (-2).
    def neighbours(node: int) -> list[tuple[int, float]]:
        if node == -1:
            return [
                (i, great_circle_km(origin[0], origin[1], p[0], p[1]))
                for i, p in enumerate(nodes)
                if _leg_clear(origin, p, closures, sample_km)
            ]
        out = list(edges[node])
        here = nodes[node]
        if _leg_clear(here, destination, closures, sample_km):
            out.append((-2, great_circle_km(here[0], here[1], destination[0], destination[1])))
        return out

    best: dict[int, float] = {-1: 0.0}
    previous: dict[int, int] = {}
    queue: list[tuple[float, int]] = [(0.0, -1)]
    while queue:
        dist, node = heapq.heappop(queue)
        if node == -2:
            break
        if dist > best.get(node, math.inf):
            continue
        for nxt, length in neighbours(node):
            candidate = dist + length
            if candidate < best.get(nxt, math.inf):
                best[nxt] = candidate
                previous[nxt] = node
                heapq.heappush(queue, (candidate, nxt))

    if -2 not in best:
        raise ValueError("no route avoids the active airspace closures")

    path: list[LatLon] = [destination]
    node = previous[-2]
    while node != -1:
        path.append(nodes[node])
        node = previous[node]
    path.append(origin)
    return tuple(reversed(path))
