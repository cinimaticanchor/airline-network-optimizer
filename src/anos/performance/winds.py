"""Seasonal upper winds, and what they do to a route.

A sector's length on a map is not the distance the aircraft flies through the air.
Against a 40 m/s jet stream a jet covers the ground about one-sixth slower, so the
same city pair is a longer mission westbound than eastbound, and a longer one in
January than in July. Timetables show it plainly: Delhi-Tokyo is scheduled about an
hour and a half shorter than Tokyo-Delhi.

The quantity that carries this into the mission model is the **equivalent still-air
distance** (ESAD): the still-air distance that takes the same time, and therefore
burns the same fuel, as the real route flown through the wind.

    ESAD = sum over the track of   segment length x TAS / ground speed

The wind field is a parametric climatology (see data/winds.yaml for what it is and
is not). It is evaluated at each sample point along the actual routed track, so a
route that detours around closed airspace is charged the winds of the detour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from anos.performance.geodesy import TrackSegment

MS_TO_KMH = 3.6


@dataclass(frozen=True)
class WindField:
    """The climatology in data/winds.yaml, ready to evaluate."""

    latitudes: tuple[float, ...]
    january_ms: tuple[float, ...]
    july_ms: tuple[float, ...]
    regional: tuple[dict[str, Any], ...]
    reliability_headwind_ms: float

    def zonal_wind_ms(self, lat: float, lon: float, month: int) -> float:
        """West-to-east wind at cruise level at this place and month (m/s)."""
        # Cosine blend through the year: 1.0 in January, 0.0 in July.
        winter = 0.5 * (1.0 + math.cos(2.0 * math.pi * (month - 1) / 12.0))
        background = winter * _interpolate(self.latitudes, self.january_ms, lat) + (
            1.0 - winter
        ) * _interpolate(self.latitudes, self.july_ms, lat)

        wind = background
        for feature in self.regional:
            strength = feature["monthly_weight"][month - 1] * _box_taper(
                lat, lon, feature["lat"], feature["lon"]
            )
            if strength <= 0.0:
                continue
            if "multiplier" in feature:
                wind += strength * (feature["multiplier"] - 1.0) * background
            if "offset_ms" in feature:
                wind += strength * feature["offset_ms"]
        return wind


def _interpolate(xs: tuple[float, ...], ys: tuple[float, ...], x: float) -> float:
    """Piecewise-linear interpolation, held flat beyond the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def _box_taper(lat: float, lon: float, lat_box: list[float], lon_box: list[float]) -> float:
    """1.0 at the centre of a lat/lon box, falling smoothly to 0.0 at its edges."""

    def bell(value: float, lo: float, hi: float) -> float:
        if not lo < value < hi:
            return 0.0
        return math.sin(math.pi * (value - lo) / (hi - lo)) ** 2

    return bell(lat, lat_box[0], lat_box[1]) * bell(lon, lon_box[0], lon_box[1])


@lru_cache(maxsize=1)
def load_wind_field() -> WindField:
    from anos.data.loaders import load_winds_config

    raw = load_winds_config()
    return WindField(
        latitudes=tuple(float(x) for x in raw["latitudes"]),
        january_ms=tuple(float(x) for x in raw["zonal_wind_ms"]["january"]),
        july_ms=tuple(float(x) for x in raw["zonal_wind_ms"]["july"]),
        regional=tuple(raw.get("regional", [])),
        reliability_headwind_ms=float(raw["reliability_headwind_ms"]),
    )


@dataclass(frozen=True)
class TrackWind:
    """A route as the aircraft experiences it."""

    track_km: float  # distance over the ground
    esad_km: float  # equivalent still-air distance
    air_hours: float  # time airborne at cruise speed, before climb/descent penalty
    mean_tailwind_kmh: float  # track-average along-track wind, negative = headwind


def fly_track(
    segments: list[TrackSegment],
    month: int,
    cruise_kmh: float,
    *,
    field: WindField | None = None,
    adverse_bias_ms: float = 0.0,
) -> TrackWind:
    """Fly a sampled track through the wind field at `cruise_kmh` true airspeed.

    `adverse_bias_ms` makes the along-track wind that much worse everywhere -- used
    for dispatch-reliability payload checks, where the route must work on a bad-wind
    day rather than the average one.
    """
    winds = field or load_wind_field()
    track_km = 0.0
    air_hours = 0.0
    wind_distance = 0.0

    for seg in segments:
        u_kmh = winds.zonal_wind_ms(seg.lat, seg.lon, month) * MS_TO_KMH
        bearing = math.radians(seg.bearing_deg)
        # A west wind is a tailwind for an eastbound aircraft (bearing 90 degrees).
        tailwind = u_kmh * math.sin(bearing) - adverse_bias_ms * MS_TO_KMH
        crosswind = u_kmh * math.cos(bearing)
        # Holding the track against a crosswind costs a little forward speed.
        along_track_airspeed = math.sqrt(max(cruise_kmh**2 - crosswind**2, 1.0))
        ground_speed = max(along_track_airspeed + tailwind, 0.25 * cruise_kmh)

        track_km += seg.length_km
        air_hours += seg.length_km / ground_speed
        wind_distance += tailwind * seg.length_km

    return TrackWind(
        track_km=track_km,
        esad_km=air_hours * cruise_kmh,
        air_hours=air_hours,
        mean_tailwind_kmh=wind_distance / track_km if track_km else 0.0,
    )
