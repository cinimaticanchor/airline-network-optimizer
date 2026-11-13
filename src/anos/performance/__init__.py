"""Aircraft mission performance: what a type can physically carry on a sector, how
long it takes, and how much fuel it burns doing it.

Everywhere else in this package those three answers used to come from three flat
numbers per type -- a brochure range, an average hourly burn and a cruise speed. That
is why the aggregate solver was willing to put an A321neo on Delhi-London: 6,731 km
is inside "7,400 km x 0.92". This package replaces those shortcuts with the physics a
performance engineer would use:

  * `mission`  -- a Breguet-range mission model with real mass limits (MTOW, MZFW,
                  tank capacity) and regulatory reserves, calibrated per type on its
                  published design-range point and validated out-of-sample against
                  published fuel-burn figures;
  * `winds`    -- a seasonal upper-wind climatology, so London-bound and Delhi-bound
                  are different sectors, as they are on any real timetable;
  * `airspace` -- closed airspace as geometry to be routed around, not a footnote;
  * `sector`   -- the facade the economics layer consumes: one `SectorPerformance`
                  per (market, type, month).

It is opt-in at the Python API (`build_economics(performance=...)`,
`solve_network(mission_performance=True)`), so the long-standing aggregate numbers
remain reproducible exactly.
"""

from anos.performance.mission import Airframe, MissionResult, ReservePolicy, fly_mission
from anos.performance.sector import PerformanceModel, SectorPerformance

__all__ = [
    "Airframe",
    "MissionResult",
    "PerformanceModel",
    "ReservePolicy",
    "SectorPerformance",
    "fly_mission",
]
