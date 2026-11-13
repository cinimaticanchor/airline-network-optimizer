"""Spherical geometry for routes: bearings, intermediate points, sampled tracks.

`anos.models.great_circle_km` already gives the length of a great circle. Winds and
airspace both need to know *where* the aircraft is along it and which way it is
pointing, which is what this module adds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anos.models import great_circle_km

LatLon = tuple[float, float]


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """True course at the start of the great circle from point 1 to point 2.

    Degrees clockwise from north, in [0, 360).
    """
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlam)
    return math.degrees(math.atan2(y, x)) % 360.0


def intermediate_point(
    lat1: float, lon1: float, lat2: float, lon2: float, fraction: float
) -> LatLon:
    """The point `fraction` of the way along the great circle from point 1 to point 2."""
    p1, l1 = math.radians(lat1), math.radians(lon1)
    p2, l2 = math.radians(lat2), math.radians(lon2)
    # Angular distance between the endpoints.
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2
    delta = 2 * math.asin(min(1.0, math.sqrt(a)))
    if delta < 1e-12:
        return lat1, lon1

    s1 = math.sin((1 - fraction) * delta) / math.sin(delta)
    s2 = math.sin(fraction * delta) / math.sin(delta)
    x = s1 * math.cos(p1) * math.cos(l1) + s2 * math.cos(p2) * math.cos(l2)
    y = s1 * math.cos(p1) * math.sin(l1) + s2 * math.cos(p2) * math.sin(l2)
    z = s1 * math.sin(p1) + s2 * math.sin(p2)
    lat = math.atan2(z, math.hypot(x, y))
    lon = math.atan2(y, x)
    return math.degrees(lat), (math.degrees(lon) + 540.0) % 360.0 - 180.0


@dataclass(frozen=True)
class TrackSegment:
    """One short piece of a route, described at its midpoint."""

    lat: float
    lon: float
    bearing_deg: float
    length_km: float


def sample_leg(
    start: LatLon, end: LatLon, *, max_segment_km: float = 150.0
) -> list[TrackSegment]:
    """Cut one great-circle leg into segments no longer than `max_segment_km`.

    150 km resolves a jet stream comfortably (its core is several hundred km wide)
    while keeping a 14,000 km sector under a hundred samples.
    """
    total = great_circle_km(start[0], start[1], end[0], end[1])
    if total < 1e-6:
        return []

    n = max(1, math.ceil(total / max_segment_km))
    points = [
        intermediate_point(start[0], start[1], end[0], end[1], i / n) for i in range(n + 1)
    ]
    segments: list[TrackSegment] = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        mid = intermediate_point(a[0], a[1], b[0], b[1], 0.5)
        segments.append(
            TrackSegment(
                lat=mid[0],
                lon=mid[1],
                bearing_deg=initial_bearing_deg(mid[0], mid[1], b[0], b[1]),
                length_km=great_circle_km(a[0], a[1], b[0], b[1]),
            )
        )
    return segments


def sample_route(waypoints: list[LatLon], *, max_segment_km: float = 150.0) -> list[TrackSegment]:
    """Sample a route given as an ordered list of waypoints joined by great circles."""
    segments: list[TrackSegment] = []
    for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
        segments.extend(sample_leg(a, b, max_segment_km=max_segment_km))
    return segments


def route_length_km(waypoints: list[LatLon]) -> float:
    """Total length of a route given as waypoints joined by great circles."""
    return sum(
        great_circle_km(a[0], a[1], b[0], b[1])
        for a, b in zip(waypoints[:-1], waypoints[1:], strict=True)
    )
