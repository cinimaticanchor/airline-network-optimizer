"""A world map for the report, drawn from data shipped with the package.

The report must open anywhere with nothing to fetch, so the map cannot lean on a tile
server or a charting library. It is plain SVG: an Equal Earth projection (equal-area,
so no region is flattered) centred on India, land outlines from Natural Earth's
public-domain 1:110m dataset (`data/geo/land_110m.json`), and routes drawn along the
tracks the performance model actually flies -- so a detour around closed airspace is
visible as a detour.

Centring the map on 80 degrees east puts its seam down the middle of North America.
That is deliberate: every route in an India-based network then reaches its
destination without crossing the seam, eastbound to the Pacific coast and westbound
to the Atlantic one.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

from anos.config import DATA_DIR
from anos.performance.geodesy import LatLon, intermediate_point

LAND_FILE = DATA_DIR / "geo" / "land_110m.json"

CENTRAL_MERIDIAN = 80.0
# Equal Earth polynomial coefficients (Savric, Patterson and Jenny, 2018).
_A1, _A2, _A3, _A4 = 1.340264, -0.081106, 0.000893, 0.003796
_M = math.sqrt(3.0) / 2.0

# Latitudes the map shows: nothing the network touches lies outside them.
LAT_SOUTH, LAT_NORTH = -48.0, 84.0


def _relative_lon(lon: float) -> float:
    """Longitude measured from the central meridian, in (-180, 180]."""
    return (lon - CENTRAL_MERIDIAN + 180.0) % 360.0 - 180.0


def _equal_earth(lat: float, rel_lon: float) -> tuple[float, float]:
    """Equal Earth projection of a point given its longitude relative to centre."""
    theta = math.asin(_M * math.sin(math.radians(lat)))
    t2 = theta * theta
    t6 = t2 * t2 * t2
    x = (
        math.radians(rel_lon)
        * math.cos(theta)
        / (_M * (_A1 + 3 * _A2 * t2 + t6 * (7 * _A3 + 9 * _A4 * t2)))
    )
    y = theta * (_A1 + _A2 * t2 + t6 * (_A3 + _A4 * t2))
    return x, y


class MapFrame:
    """Maps latitude/longitude to pixel coordinates in a `width`-pixel-wide SVG."""

    def __init__(self, width: float = 1000.0) -> None:
        x_edge, _ = _equal_earth(0.0, 180.0)
        _, y_top = _equal_earth(LAT_NORTH, 0.0)
        _, y_bottom = _equal_earth(LAT_SOUTH, 0.0)
        self.scale = width / (2.0 * x_edge)
        self.width = width
        self.height = (y_top - y_bottom) * self.scale
        self._x0 = x_edge
        self._y_top = y_top

    def project(self, lat: float, lon: float) -> tuple[float, float]:
        return self._to_pixels(lat, _relative_lon(lon))

    def _to_pixels(self, lat: float, rel_lon: float) -> tuple[float, float]:
        clamped = max(LAT_SOUTH, min(LAT_NORTH, lat))
        x, y = _equal_earth(clamped, rel_lon)
        return (x + self._x0) * self.scale, (self._y_top - y) * self.scale

    def path(self, points: list[LatLon], *, closed: bool) -> str:
        """SVG path data for a line or ring, cut cleanly where it crosses the seam.

        Each piece ends exactly on the map edge. For a closed ring the pieces are
        closed individually, so a continent split by the seam fills as two shapes
        rather than one smeared across the whole map.
        """
        pieces: list[list[tuple[float, float]]] = [[]]
        previous: tuple[float, float] | None = None
        for lat, lon in points:
            rel = _relative_lon(lon)
            if previous is not None and abs(rel - previous[1]) > 180.0:
                # The seam lies between the two points: find where, and split there.
                edge = 180.0 if previous[1] > 0 else -180.0
                span = (edge - previous[1]) + (rel - (-edge))
                fraction = (edge - previous[1]) / span if span else 0.5
                seam_lat = previous[0] + fraction * (lat - previous[0])
                pieces[-1].append(self._to_pixels(seam_lat, edge))
                pieces.append([self._to_pixels(seam_lat, -edge)])
            pieces[-1].append(self._to_pixels(lat, rel))
            previous = (lat, rel)

        if closed and len(pieces) > 1:
            # A ring that starts mid-piece: its first and last pieces are one piece.
            pieces[0] = pieces.pop() + pieces[0]

        out = []
        for piece in pieces:
            if len(piece) < 2:
                continue
            body = "L".join(f"{x:.1f},{y:.1f}" for x, y in piece)
            out.append(f"M{body}{'Z' if closed else ''}")
        return "".join(out)

    def outline(self) -> str:
        """The boundary of the projected area, for clipping and the sea background."""
        steps = 24
        left = [
            self._to_pixels(LAT_SOUTH + (LAT_NORTH - LAT_SOUTH) * i / steps, -180.0)
            for i in range(steps + 1)
        ]
        right = [
            self._to_pixels(LAT_NORTH - (LAT_NORTH - LAT_SOUTH) * i / steps, 180.0)
            for i in range(steps + 1)
        ]
        return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in left + right) + "Z"


@lru_cache(maxsize=1)
def land_rings() -> list[list[LatLon]]:
    """Land outlines as rings of (lat, lon)."""
    with open(LAND_FILE, encoding="utf-8") as fh:
        raw = json.load(fh)
    return [[(lat, lon) for lon, lat in ring] for ring in raw["rings"]]


def densify(waypoints: list[LatLon], *, step_km: float = 200.0) -> list[LatLon]:
    """Points along the great circles joining `waypoints`, close enough together
    that the projected line follows the curve."""
    from anos.models import great_circle_km

    out: list[LatLon] = [waypoints[0]]
    for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
        steps = max(1, math.ceil(great_circle_km(a[0], a[1], b[0], b[1]) / step_km))
        out.extend(intermediate_point(a[0], a[1], b[0], b[1], i / steps) for i in range(1, steps + 1))
    return out
