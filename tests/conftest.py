"""Solves shared between test modules.

Several modules look at the same solved network from different angles, and one solve
of the full network takes anywhere from seconds to a minute or two. `solved` runs
each distinct solve once a session: ask for a plan with the same date and flags from
two modules and the second gets the first one's answer.

The plans handed out are shared, so tests must not modify them.
"""

from __future__ import annotations

import pytest

from anos.optimize.fleet_assignment import solve_network


@pytest.fixture(scope="session")
def solved():
    plans = {}

    def solve(target, **flags):
        # Lists (hubs, a rotation squad) are compared by what is in them.
        key = (target, tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in flags.items())))
        if key not in plans:
            plans[key] = solve_network(target, **flags)
        return plans[key]

    return solve
