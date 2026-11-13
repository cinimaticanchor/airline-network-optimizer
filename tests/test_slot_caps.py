"""Slot caps at the coordinated hubs: sourced, and consistent with the markets."""

from __future__ import annotations

from dataclasses import replace

import pytest

import anos.data.loaders as loaders
from anos.data.loaders import (
    COORDINATED_HUBS,
    load_airport_departures,
    load_airports,
    load_markets,
    scheduled_departures,
    validate_reference_data,
)

PORTS = load_airports()
MARKETS = load_markets()


def test_published_departures_take_the_latest_figure():
    published = load_airport_departures()
    assert set(COORDINATED_HUBS) <= set(published)
    # Delhi has a 2024 schedule count and the airline's own 2025 figure.
    assert published["DEL"] == 180


@pytest.mark.parametrize("hub", COORDINATED_HUBS)
def test_a_hubs_cap_is_what_the_airline_flies_there_on_the_modelled_routes(hub):
    domestic, international = scheduled_departures(hub, MARKETS, PORTS)
    assert PORTS[hub].daily_slot_cap == pytest.approx(domestic + international, abs=1.0)


@pytest.mark.parametrize("hub", COORDINATED_HUBS)
def test_the_modelled_routes_are_only_part_of_what_the_airline_flies(hub):
    """The model's domestic routes at a hub cannot add up to more departures than
    the airline is published as flying there -- and they are a large part of it."""
    domestic, _ = scheduled_departures(hub, MARKETS, PORTS)
    published = load_airport_departures()[hub]
    assert 0.4 * published < domestic <= published


@pytest.mark.parametrize("hub", COORDINATED_HUBS)
def test_the_service_floors_fit_inside_the_cap(hub):
    floors = sum(m.min_daily_freq for m in MARKETS if hub in (m.origin, m.destination))
    assert floors < PORTS[hub].daily_slot_cap


def test_validation_catches_a_cap_that_has_drifted_from_the_markets(monkeypatch):
    drifted = dict(PORTS)
    drifted["DEL"] = replace(PORTS["DEL"], daily_slot_cap=120)
    monkeypatch.setattr(loaders, "load_airports", lambda: drifted)
    problems = validate_reference_data()
    assert any("DEL" in p and "slot cap" in p for p in problems)
    assert not any("BOM" in p and "slot cap" in p for p in problems)
