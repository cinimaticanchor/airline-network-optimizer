"""Command line interface.

    anos validate                 check the reference data hangs together
    anos fleet                    fleet availability on a date
    anos solve                    optimise the network
    anos feasibility              optimise, then check the plan can be flown
    anos scenarios                stress the plan against the standard suite
    anos report                   write an HTML decision-support report
    anos compare                  baseline vs. banking/topology/elasticity extensions
    anos expansion-plan           multi-year fleet-expansion NPV plan
    anos performance              what a type can lift on a sector; validate the physics
    anos unit-costs               cost per seat-km by stage length, against published figures
    anos backtest                 the frequencies the model chooses against the published schedule
    anos figures                  every figure the README quotes, measured in one run
    anos develop                  new routes and added frequency for the idle fleet; nothing cut

Network commands plan on the mission-performance model (anos.performance): real
payload-range limits, seasonal winds, and routing around closed airspace. Pass
--classic for the original flat brochure-range model, and --closures to choose which
airspace is closed (e.g. --closures UKR,TIBET to model Pakistan reopening).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime

from anos.config import OUTPUT_DIR, load_params
from anos.costs.economics import economics_for_plan
from anos.data.fleet_timeline import daily_aircraft_hours, fleet_on
from anos.data.loaders import (
    COORDINATED_HUBS,
    load_aircraft_types,
    load_airports,
    load_markets,
    validate_reference_data,
)
from anos.models import NetworkPlan, format_frequency
from anos.optimize.fleet_assignment import InfeasibleNetworkError, solve_network
from anos.optimize.tail_feasibility import check_plan

BAR = "-" * 78


def _parse_date(text: str) -> date:
    return datetime.strptime(text, "%Y-%m-%d").date()


def _usd(value: float) -> str:
    """Format money at whatever magnitude reads best."""
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}k"
    return f"${value:,.0f}"


# -- commands ----------------------------------------------------------------


def cmd_validate(args: argparse.Namespace) -> int:
    problems = validate_reference_data()
    if not problems:
        markets = load_markets()
        types = load_aircraft_types()
        print(f"Reference data is consistent: {len(markets)} markets, {len(types)} aircraft types.")
        return 0

    print(f"Found {len(problems)} problem(s) in the reference data:\n")
    for p in problems:
        print(f"  - {p}")
    return 1


def cmd_fleet(args: argparse.Namespace) -> int:
    snapshot = fleet_on(args.date, probabilistic=args.probabilistic)
    hours = daily_aircraft_hours(snapshot)
    types = load_aircraft_types()

    mode = "risk-adjusted" if args.probabilistic else "nominal"
    print(f"\nFleet availability on {args.date} ({mode} delivery dates)")
    print(BAR)
    print(f"{'Type':<12}{'Nominal':>10}{'Retrofit':>10}{'Maint':>9}{'Available':>11}{'Hours/day':>11}")
    print(BAR)

    for code in sorted(snapshot.nominal, key=lambda c: -snapshot.nominal[c]):
        nominal = snapshot.nominal[code]
        if nominal < 0.05:
            continue
        print(
            f"{code:<12}{nominal:>10.1f}{snapshot.in_retrofit.get(code, 0.0):>10.1f}"
            f"{snapshot.in_maintenance.get(code, 0.0):>9.1f}"
            f"{snapshot.available.get(code, 0.0):>11.1f}{hours.get(code, 0.0):>11.0f}"
        )

    print(BAR)
    narrow = sum(n for c, n in snapshot.nominal.items() if types[c].body == "narrow")
    wide = sum(n for c, n in snapshot.nominal.items() if types[c].body == "wide")
    print(
        f"{'TOTAL':<12}{snapshot.total_nominal():>10.1f}"
        f"{sum(snapshot.in_retrofit.values()):>10.1f}"
        f"{sum(snapshot.in_maintenance.values()):>9.1f}"
        f"{snapshot.total_available():>11.1f}{sum(hours.values()):>11.0f}"
    )
    print(f"\n  narrowbody {narrow:,.0f}   widebody {wide:,.0f}")
    print(
        f"  {snapshot.total_nominal() - snapshot.total_available():,.1f} airframes "
        f"({1 - snapshot.total_available() / max(snapshot.total_nominal(), 1):.1%}) "
        "unavailable to the schedule\n"
    )
    return 0


def _model_kwargs(args: argparse.Namespace) -> dict[str, object]:
    """`solve_network` arguments selecting the physical model for a CLI run."""
    if getattr(args, "classic", False):
        return {}
    closures = getattr(args, "closures", None)
    return {
        "mission_performance": True,
        "airspace_closures": _parse_closures(closures),
        # A floor the fleet cannot physically meet should be reported, not fatal.
        "soft_service_floors": True,
        # The fleet is given, so its ownership is a fixed cost, and trip costs come
        # from the benchmark-calibrated build-up.
        "fixed_ownership": True,
        "calibrated_costs": True,
        # Demand varies day to day; passengers are what the seats are expected to carry.
        "demand_uncertainty": True,
        # The hold earns too.
        "belly_cargo": True,
        # Demand, fares and seats by cabin, on the airline's own layouts.
        "cabin_revenue": True,
        # Thin routes fly a few times a week, not daily or never.
        "weekly_frequencies": True,
    }


def _solve_failed(what: str, exc: Exception) -> int:
    """Report a failed solve and return the exit code."""
    if isinstance(exc, KeyError):
        # A bad --closures code: a usage error, not an infeasible network.
        print(f"\n{exc.args[0]}\n", file=sys.stderr)
    else:
        print(f"\n{what}: {exc}\n", file=sys.stderr)
    return 1


def _parse_closures(text: str | None) -> list[str] | None:
    """`None` -> the defaults in data/airspace.yaml; "none" -> nothing closed."""
    if text is None:
        return None
    if text.strip().lower() in {"", "none"}:
        return []
    return [code.strip().upper() for code in text.split(",") if code.strip()]


def _print_unmet_floors(plan: NetworkPlan) -> None:
    if not plan.unmet_floors:
        return
    print(f"\nService floors this fleet cannot meet ({len(plan.unmet_floors)})")
    print(BAR)
    for mid in sorted(plan.unmet_floors):
        short = plan.unmet_floors[mid]
        print(f"  {mid:<10}{short} daily round trip(s) short")
        reason = plan.unmet_floor_reasons.get(mid)
        if reason:
            print(f"  {'':<10}{reason}")
    print(BAR)
    print("  Every other floor is met; the plan is the best one that breaks only these.")


def _print_plan_summary(plan: NetworkPlan) -> None:
    params = load_params()
    print(f"\nNetwork plan for {plan.as_of} (month {plan.month:02d}, scenario '{plan.scenario}')")
    print(BAR)
    if plan.mission_performance:
        closed = ", ".join(plan.airspace_closures) or "none"
        print(f"  physical model      mission performance; airspace closed: {closed}")
    else:
        print("  physical model      classic (flat brochure range and hourly burn)")
    costs = "benchmark-calibrated" if plan.calibrated_costs else "flat placeholders"
    ownership = "fixed fleet cost" if plan.fixed_ownership else "allocated per hour flown"
    print(f"  cost model          {costs}; ownership {ownership}")
    demand = "varies day to day (expected spill)" if plan.demand_uncertainty else "point forecast"
    fares = "by cabin" if plan.cabin_revenue else "one blended fare per market"
    print(f"  demand model        {demand}; fares {fares}")
    unit = "round trips a week" if plan.weekly_frequencies else "round trips a day"
    print(f"  frequency           planned in whole {unit}")
    if plan.solve_note:
        print(f"  solved              {plan.solve_note}")
    print(f"  solver              {plan.solver_status} in {plan.solve_seconds:.2f}s")
    print(f"  markets served      {plan.markets_served()} of {len(plan.market_plans)}")
    print(f"  daily departures    {plan.total_departures:,.0f}")
    print(f"  daily passengers    {plan.total_pax * 2:,.0f}")
    print(f"  seats offered       {plan.total_seats * 2:,.0f}")
    print(f"  load factor         {plan.network_load_factor:.1%}  (target {params.target_load_factor:.0%})")
    if plan.fuel_kg_per_day > 0:
        co2_t = plan.fuel_kg_per_day * params.co2_per_kg_fuel / 1000.0
        print(f"  fuel burned         {plan.fuel_kg_per_day / 1000.0:,.0f} t/day  ({co2_t:,.0f} t CO2)")
    print(BAR)
    print(f"  daily revenue       {_usd(plan.total_revenue_usd):>12}")
    if plan.cabin_revenue:
        by_class = plan.revenue_by_fare_class()
        passenger = sum(by_class.values())
        premium = passenger - by_class.get("economy", 0.0)
        if passenger > 0:
            print(
                f"    premium cabins    {_usd(premium):>12}"
                f"  ({premium / passenger:.1%} of passenger revenue)"
            )
    if plan.belly_cargo:
        share = plan.total_cargo_revenue_usd / plan.total_revenue_usd if plan.total_revenue_usd else 0.0
        print(
            f"    of which cargo    {_usd(plan.total_cargo_revenue_usd):>12}"
            f"  ({share:.1%}; {plan.total_cargo_kg / 1000.0:,.0f} t/day)"
        )
    if plan.fixed_ownership:
        # Ownership is paid on every airframe whether or not the plan flies it, so
        # it sits below the routes' contribution rather than inside their costs.
        print(f"  variable cost       {_usd(plan.total_cost_usd):>12}")
        print(f"  contribution        {_usd(plan.total_contribution_usd):>12}")
        print(f"  fleet ownership     {_usd(plan.fleet_ownership_usd_per_day):>12}  (fixed: every airframe on the books)")
        print(f"  operating result    {_usd(plan.operating_result_usd):>12}  (before overheads)")
        print(f"  annualised          {_usd(plan.operating_result_usd * 365):>12}")
    else:
        print(f"  daily cost          {_usd(plan.total_cost_usd):>12}")
        print(f"  daily contribution  {_usd(plan.total_contribution_usd):>12}")
        print(f"  annualised          {_usd(plan.total_contribution_usd * 365):>12}")
    print(BAR)


def _print_marginal_values(plan: NetworkPlan) -> None:
    """What one more slot or aircraft would be worth, from the relaxation's duals."""
    if not (plan.slot_values_usd or plan.fleet_hour_values_usd):
        return
    print("\nWhat one more is worth (per day, at the relaxed optimum)")
    print(BAR)
    for iata, value in sorted(plan.slot_values_usd.items(), key=lambda kv: -kv[1]):
        print(f"  one more daily slot at {iata:<6}{_usd(value):>12}   ({_usd(value * 365)} a year)")
    rows = plan.marginal_aircraft(load_aircraft_types())
    if rows:
        print(f"\n  {'One more aircraft':<20}{'Adds':>12}{'Costs to own':>15}")
        for code, value, ownership in rows:
            verdict = "  <- worth more than it costs" if value > ownership else ""
            print(f"  {code:<20}{_usd(value):>12}{_usd(ownership):>15}{verdict}")
    print(BAR)
    print("  Marginal values from the linear relaxation: a guide to which constraint to")
    print("  work on, not a forecast of what a large purchase would earn.")


def _print_fleet_utilisation(plan: NetworkPlan) -> None:
    print("\nFleet utilisation")
    print(BAR)
    print(f"{'Type':<12}{'Hours used':>12}{'Available':>12}{'Utilisation':>13}")
    print(BAR)
    for code, ratio in sorted(plan.utilisation().items(), key=lambda kv: -kv[1]):
        used = plan.fleet_used.get(code, 0.0)
        if used < 0.5:
            continue
        flag = "  <- saturated" if ratio > 0.95 else ""
        print(
            f"{code:<12}{used:>12,.0f}{plan.fleet_available.get(code, 0.0):>12,.0f}"
            f"{ratio:>12.1%}{flag}"
        )
    print(BAR)


def _print_route_table(plan: NetworkPlan, n: int) -> None:
    ranked = sorted(plan.market_plans, key=lambda p: -p.contribution_usd)
    served = [p for p in ranked if p.total_frequency > 0]

    def rows(entries, title):
        print(f"\n{title}")
        print(BAR)
        weekly = plan.weekly_frequencies
        print(f"{'Market':<12}{'Freq':>6}  {'Fleet mix':<25}{'LF':>7}{'Contribution/day':>18}")
        print(BAR)
        for p in entries:
            mix = ", ".join(
                f"{t}x{format_frequency(n, weekly=weekly)}" for t, n in sorted(p.frequencies.items())
            )
            if len(mix) > 24:
                mix = mix[:21] + "..."
            print(
                f"{p.market_id:<12}{format_frequency(p.total_frequency, weekly=weekly):>6}  {mix:<25}"
                f"{p.load_factor:>6.0%}{_usd(p.contribution_usd):>18}"
            )
        print(BAR)

    rows(served[:n], f"Top {min(n, len(served))} routes by daily contribution")
    losers = [p for p in served if p.contribution_usd < 0]
    if losers:
        rows(sorted(losers, key=lambda p: p.contribution_usd)[:n], "Loss-making routes")

    unserved = [p for p in ranked if p.total_frequency == 0]
    if unserved:
        print(f"\n{len(unserved)} market(s) left unserved: " + ", ".join(p.market_id for p in unserved[:18]))
        if len(unserved) > 18:
            print(f"  ... and {len(unserved) - 18} more")


def cmd_solve(args: argparse.Namespace) -> int:
    hubs = args.hubs.split(",") if args.hubs else None
    try:
        plan = solve_network(
            args.date,
            month=args.month,
            probabilistic_fleet=args.probabilistic,
            enforce_min_service=not args.no_min_service,
            verbose=args.verbose,
            fast_turn=args.fast_turn,
            enable_fare_elasticity=args.enable_fare_elasticity,
            enable_connections=args.enable_connections,
            hubs=hubs,
            enable_rotations=args.enable_rotations,
            rotation_squad=args.rotation_squad.split(",") if args.rotation_squad else None,
            **_model_kwargs(args),
        )
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("No feasible plan", exc)

    _print_plan_summary(plan)
    _print_unmet_floors(plan)
    _print_fleet_utilisation(plan)
    _print_marginal_values(plan)
    _print_route_table(plan, args.top)
    if plan.connections_used:
        print(f"\nServed via a banked connection: {', '.join(plan.connections_used)}")
    if plan.rotations_flown:
        print("\nRotations flown:")
        for rid, n in sorted(plan.rotations_flown.items()):
            print(f"  {rid:<20}{n} loop(s)/day")
    print()
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from anos.network.itinerary import solve_extended_network

    hubs = args.hubs.split(",") if args.hubs else ["DEL", "BOM"]

    kwargs = _model_kwargs(args)
    if kwargs.pop("cabin_revenue", False) | kwargs.pop("weekly_frequencies", False):
        print(
            "Note: banking, rotations and fare elasticity are built on the daily, "
            "blended-fare model,\n      so this comparison runs without cabins or weekly planning."
        )

    print("Solving baseline...")
    try:
        baseline, extended = solve_extended_network(
            args.date,
            month=args.month,
            hubs=hubs,
            fast_turn=not args.no_fast_turn,
            enable_fare_elasticity=not args.no_fare_elasticity,
            enable_connections=not args.no_connections,
            enable_rotations=not args.no_rotations,
            rotation_lf_threshold=args.rotation_lf_threshold,
            solve_kwargs=kwargs,
        )
    except InfeasibleNetworkError as exc:
        print(f"\nNo feasible plan: {exc}\n", file=sys.stderr)
        return 1

    dep_delta = extended.total_departures - baseline.total_departures
    contrib_delta = extended.total_contribution_usd - baseline.total_contribution_usd
    contrib_delta_pct = (
        contrib_delta / baseline.total_contribution_usd * 100
        if baseline.total_contribution_usd
        else 0.0
    )

    print(f"\nBaseline vs. extended network -- {args.date} (hubs: {', '.join(hubs)})")
    print(BAR)
    print(f"{'':<28}{'Baseline':>16}{'Extended':>16}{'Delta':>16}")
    print(BAR)
    print(
        f"{'Contribution/day':<28}{_usd(baseline.total_contribution_usd):>16}"
        f"{_usd(extended.total_contribution_usd):>16}{_usd(contrib_delta):>16}"
        f"  ({contrib_delta_pct:+.1f}%)"
    )
    print(
        f"{'Annualised':<28}{_usd(baseline.total_contribution_usd * 365):>16}"
        f"{_usd(extended.total_contribution_usd * 365):>16}"
        f"{_usd(contrib_delta * 365):>16}"
    )
    print(
        f"{'Daily departures':<28}{baseline.total_departures:>16}"
        f"{extended.total_departures:>16}{dep_delta:>+16}"
    )
    print(BAR)

    base_plans = {p.market_id: p for p in baseline.market_plans}
    if extended.connections_used:
        print("\nNewly reachable or reinforced via a banked connection:")
        for mid in extended.connections_used:
            was_unserved = base_plans.get(mid) is None or base_plans[mid].total_frequency == 0
            flag = "  <- was unserved nonstop" if was_unserved else ""
            print(f"  {mid}{flag}")

    if extended.rotations_flown:
        print("\nRotations flown (squad markets pooled into a shared loop):")
        for rid, n in sorted(extended.rotations_flown.items()):
            print(f"  {rid:<20}{n} loop(s)/day")

    from anos.network.itinerary import low_load_factor_squad

    squad = low_load_factor_squad(baseline, threshold=args.rotation_lf_threshold)
    if squad:
        print(f"\nSquad (<= {args.rotation_lf_threshold:.0%} load factor in the baseline):")
        for mid in squad:
            print(f"  {mid}  (baseline LF {base_plans[mid].load_factor:.0%})")

    unserved_baseline = sorted(
        p.market_id for p in baseline.market_plans if p.total_frequency == 0
    )
    still_unserved = [
        mid
        for mid in unserved_baseline
        if mid not in extended.connections_used
        and (
            mid not in {p.market_id: p for p in extended.market_plans}
            or {p.market_id: p for p in extended.market_plans}[mid].total_frequency == 0
        )
    ]
    if still_unserved:
        print(
            "\nStill unserved (no domestic feeder exists at the hubs tried, so "
            "banking cannot help these without a different hub or a new market row):"
        )
        print(f"  {', '.join(still_unserved)}")
    print()
    return 0


def cmd_feasibility(args: argparse.Namespace) -> int:
    try:
        plan = solve_network(
            args.date,
            month=args.month,
            probabilistic_fleet=args.probabilistic,
            **_model_kwargs(args),
        )
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("No feasible plan", exc)

    _print_plan_summary(plan)
    _print_unmet_floors(plan)
    report = check_plan(plan)

    verdict = "OPERABLE" if report.is_feasible else "NOT OPERABLE"
    print(f"\nTail-assignment feasibility: {verdict}")
    print(f"  {len(report.blockers)} blocker(s), {len(report.warnings)} warning(s)")
    print(BAR)

    order = {"blocker": 0, "warning": 1, "info": 2}
    for finding in sorted(report.findings, key=lambda f: (order[f.severity], f.category)):
        print(f"\n  [{finding.severity.upper()}] {finding.category} -- {finding.subject}")
        print(f"      {finding.detail}")

    if not report.findings:
        print("\n  No findings. The plan is operable as drawn.")
    print(f"\n{BAR}\n")
    return 0 if report.is_feasible else 1


def cmd_scenarios(args: argparse.Namespace) -> int:
    from anos.scenarios.engine import airspace_suite, run_suite, standard_suite

    kwargs = _model_kwargs(args)
    print("Solving baseline...")
    try:
        baseline = solve_network(args.date, month=args.month, **kwargs)
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("Baseline is infeasible", exc)

    measure = "operating result" if baseline.fixed_ownership else "contribution"
    print(f"Baseline daily {measure}: {_usd(baseline.operating_result_usd)}")
    _print_unmet_floors(baseline)
    print("Running scenario suite...\n")

    results = run_suite(
        args.date,
        baseline,
        [*standard_suite(), *airspace_suite(baseline)],
        month=args.month,
        solve_kwargs=kwargs,
    )

    print(f"Scenario impact on {args.date}")
    print(BAR)
    width = max(34, max(len(r.scenario.name) for r in results) + 2)
    heading = "Op. result/day" if baseline.fixed_ownership else "Contribution/day"
    print(f"{'Scenario':<{width}}{heading:>18}{'Delta':>14}{'Delta %':>10}")
    print(BAR)
    print(f"{'baseline':<{width}}{_usd(baseline.operating_result_usd):>18}{'-':>14}{'-':>10}")
    for r in results:
        flag = "  !" if r.service_floors_unmeetable else ""
        print(
            f"{r.scenario.name:<{width}}{_usd(r.plan.operating_result_usd):>18}"
            f"{_usd(r.contribution_delta_usd):>14}{r.contribution_delta_pct:>9.1f}%{flag}"
        )
    print(BAR)

    breached = [r for r in results if r.service_floors_unmeetable]
    if breached:
        print("\n  ! These scenarios cannot honour the network's minimum service floors.")
        if baseline.mission_performance:
            print("    The figures above are the best network that breaks only the floors listed.")
        else:
            print("    The figures above are the best network achievable with those floors released.")
        for r in breached:
            shown = ", ".join(r.unmet_floors[:10])
            more = f" (+{len(r.unmet_floors) - 10} more)" if len(r.unmet_floors) > 10 else ""
            print(f"      {r.scenario.name}: {len(r.unmet_floors)} commitment(s) unmet -- {shown}{more}")

    print("\nWhat each scenario assumes")
    for r in results:
        print(f"  {r.scenario.name:<28} {r.scenario.description}")
        dropped = r.markets_dropped
        if dropped:
            shown = ", ".join(dropped[:8])
            more = f" (+{len(dropped) - 8} more)" if len(dropped) > 8 else ""
            print(f"  {'':<28} drops: {shown}{more}")
    print()
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from anos.report.html_report import write_report
    from anos.scenarios.engine import airspace_suite, run_suite, standard_suite

    kwargs = _model_kwargs(args)
    print("Solving baseline...")
    try:
        plan = solve_network(args.date, month=args.month, **kwargs)
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("No feasible plan", exc)

    print("Checking operational feasibility...")
    feasibility = check_plan(plan)

    results = []
    if not args.no_scenarios:
        print("Running scenario suite...")
        results = run_suite(
            args.date,
            plan,
            [*standard_suite(), *airspace_suite(plan)],
            month=args.month,
            solve_kwargs=kwargs,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out or OUTPUT_DIR / f"network-plan-{args.date}.html"
    write_report(plan, feasibility, results, out)
    print(f"\nWrote {out}\n")
    return 0


def cmd_expansion_plan(args: argparse.Namespace) -> int:
    from anos.data.loaders import load_fleet_config
    from anos.forecast.demand_growth import load_growth_assumptions
    from anos.planning.fleet_expansion import load_expansion_assumptions, recommend_expansion

    if args.end_year < args.start_year:
        print("--end-year must be >= --start-year", file=sys.stderr)
        return 1

    growth = load_growth_assumptions()
    assumptions = load_expansion_assumptions()
    today = load_fleet_config()["as_of"]

    physics: dict[str, object] = {"mission_performance": True} if args.mission_performance else {}

    baseline_result = None
    if args.enable_engine_degradation:
        print(f"Solving {args.start_year}-{args.end_year} WITHOUT engine degradation (comparison baseline)...")
        baseline_result = recommend_expansion(
            args.start_year, args.end_year, solve_kwargs=physics or None
        )
        print(f"Re-solving {args.start_year}-{args.end_year} WITH engine degradation (this takes a while)...")
        result = recommend_expansion(
            args.start_year,
            args.end_year,
            solve_kwargs={**physics, "enable_engine_degradation": True},
        )
    else:
        print(f"Growing demand and re-solving {args.start_year}-{args.end_year} (this takes a while)...")
        result = recommend_expansion(args.start_year, args.end_year, solve_kwargs=physics or None)

    print(f"\nMulti-year expansion plan: {args.start_year}-{args.end_year}")
    print(BAR)

    print("\nDemand-growth assumptions (see data/demand_growth.yaml for sources)")
    print(f"  anchor year: {growth.anchor_year}")
    for bucket, spec in growth.raw["buckets"].items():
        print(
            f"  {bucket:<28}{spec['near_term_cagr']:>6.1%} -> {spec['long_run_cagr']:>5.1%} CAGR"
            f"  (decaying with a {spec['decay_half_life_years']:.0f}-year half-life)"
        )

    print("\nYear-by-year trajectory (March checkpoints)")
    print(BAR)
    print(f"{'Year':<6}{'Contribution/day':>18}{'Annualised':>16}{'Markets served':>16}")
    print(BAR)
    for checkpoint in result.ladder.checkpoints:
        floor_flag = "  !" if checkpoint.service_floors_unmeetable else ""
        print(
            f"{checkpoint.year:<6}{_usd(checkpoint.plan.total_contribution_usd):>18}"
            f"{_usd(checkpoint.plan.total_contribution_usd * 365):>16}"
            f"{checkpoint.plan.markets_served():>16}{floor_flag}"
        )
    print(BAR)
    if any(c.service_floors_unmeetable for c in result.ladder.checkpoints):
        print("  ! that year could not honour every minimum service floor at the modelled fleet;")
        print("    the figures shown are the best network achievable with floors released.")

    fleet_signals = [s for s in result.signals if s.signal_type == "fleet_utilisation"]
    spill_signals = [s for s in result.signals if s.signal_type == "market_spill"]
    actionable_spill = [s for s in spill_signals if s.actionable]
    slot_bound_spill = [s for s in spill_signals if not s.actionable]

    print(f"\nConstraints outstanding against the final committed fleet (threshold {assumptions.fleet_utilisation_threshold:.0%} utilisation, {assumptions.min_candidate_count}+ years persistent)")
    if fleet_signals:
        print("  Fleet types still trending toward saturation:")
        for s in sorted(fleet_signals, key=lambda s: s.first_binding_year):
            print(f"    {s.subject:<14} binding from {s.first_binding_year}")
    else:
        print("  No fleet type is persistently saturated against the committed order book.")
    if actionable_spill:
        print("  Markets spilling demand that more fleet could plausibly relieve:")
        for s in sorted(actionable_spill, key=lambda s: s.first_binding_year):
            print(f"    {s.subject:<14} spilling from {s.first_binding_year}")
    if slot_bound_spill:
        print(f"  Markets spilling demand but slot-saturated, not fleet-constrained ({len(slot_bound_spill)} -- see anos.planning.constraint_detection):")
        shown = ", ".join(s.subject for s in sorted(slot_bound_spill, key=lambda s: s.first_binding_year)[:10])
        more = f" (+{len(slot_bound_spill) - 10} more)" if len(slot_bound_spill) > 10 else ""
        print(f"    {shown}{more}")

    print("\nCandidate orders evaluated")
    print(BAR)
    if not result.evaluations:
        print("  No persistent fleet-utilisation signal crossed the detection threshold in this horizon.")
    for e in result.evaluations:
        c = e.candidate
        verdict = "ACCEPTED" if e.recommended else "rejected"
        print(f"  [{verdict}] {c.count}x {c.type_code}")
        print(f"      trigger:    {c.trigger.detail}")
        overdue = "  ! already due given today's date" if c.order_year <= today.year else ""
        print(f"      order by:   {c.order_year}  (lead time to first delivery){overdue}")
        print(f"      delivers:   {c.delivery_start_year}-{c.delivery_end_year}")
        print(f"      NPV:        {_usd(e.npv_usd)}  (discounted at {assumptions.discount_rate_annual:.0%}/yr to the order year)")
        print(f"      payback:    {e.payback_year if e.payback_year is not None else 'not within this horizon'}")
        for year in sorted(e.net_cash_flow_usd):
            print(
                f"        {year}  contribution {_usd(e.contribution_delta_usd[year]):>10}"
                f"   ownership {_usd(e.ownership_cost_delta_usd[year]):>10}"
                f"   net {_usd(e.net_cash_flow_usd[year]):>10}"
            )
        if e.review_flag:
            print(f"      ! {e.review_flag}")
        print()
    print(BAR)

    print("\nFleet-availability risk")
    print(
        "  Legacy-generation types (A319/A320ceo/A321ceo, B777-200LR/300ER, B787-8) carry a\n"
        "  materially higher unscheduled_downtime_rate than neo/new-widebody types in every\n"
        "  fleet_on() snapshot above -- grounded in Air India's own documented spares-funding\n"
        "  history (13 B787s grounded for years, ~23% of fleet idle at peak pre-Tata era), not\n"
        "  an engine-family defect: the neo narrowbody fleet is CFM LEAP-powered, not the\n"
        "  Pratt & Whitney GTF variant behind the industry-wide grounding crisis. See\n"
        "  cost_params.yaml's operations.unscheduled_downtime_rate comment for the full citation.\n"
        "  Caveat (2026-08 research, not yet folded into that rate): CFM LEAP-1A has its own,\n"
        "  different durability issue -- HPT shroud coating erosion driving shop visits at\n"
        "  roughly 2,000-4,000 cycles versus a ~20,000-cycle design target -- so \"LEAP not GTF\"\n"
        "  should not be read as \"no engine risk.\" It is a reliability/downtime risk, distinct\n"
        "  from the fuel-burn-degradation question below; unscheduled_downtime_rate has not been\n"
        "  revisited in light of it yet."
    )

    if args.enable_engine_degradation and baseline_result is not None:
        from anos.costs.engine_degradation import load_degradation_assumptions, sensitivity_bands
        from anos.planning.scenario_ladder import run_ladder

        deg = load_degradation_assumptions()
        n_checkpoints = len(result.ladder.checkpoints)
        baseline_avg = (
            sum(c.plan.total_contribution_usd for c in baseline_result.ladder.checkpoints)
            / n_checkpoints
        )

        print("\nEngine fuel-burn degradation (research-grounded, opt-in)")
        print(BAR)
        print(
            f"  Central assumption: {deg.d_max:.1%} fuel-burn premium at a {deg.age_ref_years:.0f}-year\n"
            "  fleet age, a logarithmic curve calibrated to a published A320-family empirical\n"
            "  study (not per-tail engine data, which does not exist in any public source -- see\n"
            "  data/engine_degradation.yaml for full citations and per-type baseline-age assumptions)."
        )

        print("\n  Sensitivity across the real cited 2-6% fuel-burn-impact range (vs. the same")
        print("  committed order book, no engine degradation):")
        for band_name in ("low", "central", "high"):
            band = sensitivity_bands(deg)[band_name]
            band_ladder = run_ladder(
                args.start_year, args.end_year,
                solve_kwargs={"enable_engine_degradation": True, "degradation_assumptions": band},
            )
            band_avg = (
                sum(c.plan.total_contribution_usd for c in band_ladder.checkpoints) / n_checkpoints
            )
            band_delta_annual = (band_avg - baseline_avg) * 365
            print(
                f"    {band_name:<8} (peak {band.d_max:.1%} at {band.age_ref_years:.0f}y fleet age)"
                f"   {_usd(band_delta_annual)}/yr average contribution impact"
            )

        baseline_orders = sorted((o.type_code, o.count) for o in baseline_result.accepted_orders)
        degraded_orders = sorted((o.type_code, o.count) for o in result.accepted_orders)
        print()
        if baseline_orders != degraded_orders:
            print("  Accounting for engine degradation CHANGES the accepted-order recommendation:")
            print(f"    without degradation: {baseline_orders or 'none'}")
            print(f"    with degradation:    {degraded_orders or 'none'}")
        else:
            print(
                f"  Accounting for engine degradation does not flip any accept/reject decision in\n"
                f"  this horizon (same accepted orders either way: {degraded_orders or 'none'}), though\n"
                "  it does raise the true fuel-cost baseline shown above -- material for budgeting\n"
                "  even where it doesn't change which aircraft to order."
            )

    print("\nWhat this plan cannot claim")
    print("  - Every checkpoint fixes the month at March; it does not capture within-year")
    print("    seasonality shifting which month is actually most fleet-constrained.")
    print("  - Order evaluation is greedy and sequential (most urgent signal first), not a")
    print("    joint optimisation across every candidate at once.")
    print("  - Only persistent fleet_utilisation signals are converted into candidate orders;")
    print("    a market_spill signal (even an actionable one) is surfaced above but left for a")
    print("    human planner to judge which type, if any, should relieve it.")
    print(f"  - Bounded to the {args.start_year}-{args.end_year} horizon; demand-growth curves are stated")
    print("    assumptions (Boeing/Airbus/DGCA-sourced), not fitted to Air India's own bookings,")
    print("    and are trusted less the further beyond this horizon they are extrapolated.")
    print("  - NPV is a solved-model estimate, not an exact figure: CP-SAT's own solver gap")
    print("    (tightened for this evaluation, but not eliminated) means a candidate whose NPV")
    print("    sits close to zero can flip sign between runs -- treat those as genuine toss-ups")
    print("    for a human to weigh, not as a confident accept or reject.")
    if not args.enable_engine_degradation:
        print("  - Every fuel-burn figure above assumes fresh-engine performance. Real turbofans")
        print("    burn more fuel as they age -- rerun with --enable-engine-degradation to see the")
        print("    research-grounded, sensitivity-tested size of that effect on this plan.")
    print()
    return 0


def cmd_unit_costs(args: argparse.Namespace) -> int:
    from anos.costs.unit_costs import (
        check_against_benchmark,
        load_benchmarks,
        network_kpis,
        stage_length_table,
    )

    types = load_aircraft_types()
    if args.type not in types:
        print(f"\nUnknown aircraft type {args.type!r}\n", file=sys.stderr)
        return 1

    bench = load_benchmarks()
    fx = float(bench["fx_inr_per_usd"])
    calibrated = not args.classic
    rows = stage_length_table(args.type, calibrated_costs=calibrated)
    label = "benchmark-calibrated" if calibrated else "flat placeholder"
    print(f"\n{args.type} unit cost by stage length -- {label} costs, {rows[0].load_factor:.0%} load factor")
    print("INR per available seat-km, fully allocated (ownership included)")
    print(BAR)
    print(
        f"  {'Market':<9}{'km':>6}{'Fuel':>7}{'Crew':>7}{'Charges':>9}{'Maint':>7}"
        f"{'Owner':>7}{'Pax':>6}{'CASK':>8}{'RASK':>8}"
    )
    step = max(1, len(rows) // 14)
    for r in rows[::step]:
        print(
            f"  {r.market_id:<9}{r.distance_km:>6,.0f}{r.fuel * fx:>7.2f}{r.crew * fx:>7.2f}"
            f"{r.charges * fx:>9.2f}{r.maintenance * fx:>7.2f}{r.ownership * fx:>7.2f}"
            f"{r.passenger * fx:>6.2f}{r.cask * fx:>8.2f}{r.revenue * fx:>8.2f}"
        )
    print(BAR)

    check = check_against_benchmark(calibrated_costs=calibrated)
    lo, hi = check.benchmark_fuel_cask_inr
    print(
        f"\nAgainst IndiGo FY2025, on {check.market_id} with the {check.type_code} "
        f"at IndiGo's {check.seats} seats"
    )
    print(BAR)
    print(f"  {'':<22}{'Model':>10}{'IndiGo':>12}")
    print(f"  {'CASK (INR)':<22}{check.model_cask_inr:>10.2f}{check.benchmark_cask_inr:>12.2f}   {check.cask_premium:+.0%}")
    print(f"  {'Fuel CASK (INR)':<22}{check.model_fuel_cask_inr:>10.2f}{f'{lo:.2f}-{hi:.2f}':>12}")
    print(f"  {'RASK (INR)':<22}{check.model_rask_inr:>10.2f}{check.benchmark_rask_inr:>12.2f}")
    print(BAR)
    print(
        f"  At the airline's own {check.own_layout_seats}-seat layout the same sector costs "
        f"INR {check.own_layout_cask_inr:.2f} per seat-km:"
    )
    print("  fewer seats share the same trip cost, which is what a premium cabin is.")
    print("  IndiGo is a low-cost carrier; a full-service operator should sit above it.")
    print("  How far above is a judgement -- Air India does not publish unit costs.")

    if args.date:
        try:
            plan = solve_network(args.date, **_model_kwargs(args))
        except (InfeasibleNetworkError, KeyError) as exc:
            return _solve_failed("No feasible plan", exc)
        k = network_kpis(plan)
        print(f"\nNetwork plan for {plan.as_of}, whole fleet")
        print(BAR)
        print(f"  available seat-km / day   {k.ask / 1e6:>10,.1f} M")
        print(f"  average stage             {k.average_stage_km:>10,.0f} km")
        print(f"  load factor (RPK/ASK)     {k.load_factor:>10.1%}")
        print(f"  RASK                      {k.rask * 100:>10.2f} US cents   (INR {k.rask * fx:.2f})")
        print(f"  CASK, variable            {k.cask_variable * 100:>10.2f} US cents   (INR {k.cask_variable * fx:.2f})")
        print(f"  CASK, with ownership      {k.cask_with_ownership * 100:>10.2f} US cents   (INR {k.cask_with_ownership * fx:.2f})")
        print(f"  yield                     {k.yield_per_rpk * 100:>10.2f} US cents per RPK")
        print(BAR)
    print()
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from anos.planning.backtest import (
        bounds_baseline,
        compare,
        fit,
        load_published_frequencies,
        schedule_load,
        unbounded,
    )

    kwargs = _model_kwargs(args)
    markets = load_markets()
    by_id = {m.market_id: m for m in markets}
    published = load_published_frequencies()

    print(f"Solving the network for {args.date} three ways...")
    try:
        planned = solve_network(args.date, **kwargs)
        economics = solve_network(args.date, enforce_min_service=False, **kwargs)
        free = solve_network(
            args.date, markets=unbounded(markets), enforce_min_service=False, **kwargs
        )
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("No feasible plan", exc)

    runs = {"planned": compare(planned), "economics": compare(economics), "unbounded": compare(free)}
    print("\nRound trips a week: published schedule against the model")
    print(BAR)
    print(
        f"  {'Market':<9}{'Published':>10}{'As planned':>12}{'Econ. only':>12}"
        f"{'Unbounded':>11}   Daily bounds in data"
    )
    for i, (mid, daily, _) in enumerate(runs["planned"]):
        market = by_id.get(mid)
        bounds = f"{market.min_daily_freq}..{market.max_daily_freq}" if market else "-"
        print(
            f"  {mid:<9}{daily * 7:>10.0f}{runs['planned'][i][2] * 7:>12.0f}"
            f"{runs['economics'][i][2] * 7:>12.0f}{runs['unbounded'][i][2] * 7:>11.0f}   {bounds}"
        )
    print(BAR)

    print(f"\nFit over {len(published)} published routes")
    print(BAR)
    print(f"  {'':<34}{'Mean abs. error':>16}{'Bias':>8}{'Corr.':>8}{'Within 1/day':>14}")
    rows = [
        ("As planned (floors and caps)", fit([(p, float(m)) for _, p, m in runs["planned"]])),
        ("Economics only (floors released)", fit([(p, float(m)) for _, p, m in runs["economics"]])),
        ("Unbounded (floors off, caps x2)", fit([(p, float(m)) for _, p, m in runs["unbounded"]])),
        ("Naive: middle of each range", bounds_baseline(markets)),
    ]
    for label, f in rows:
        print(
            f"  {label:<34}{f.mean_abs_error:>16.2f}{f.bias:>+8.2f}{f.correlation:>8.2f}"
            f"{f.within_one:>10} of {f.n}"
        )
    print(BAR)
    print("  Each market's frequency range in the data was drawn from public schedules, so the")
    print("  first two rows are steered by it -- the naive row shows how far. The unbounded")
    print("  row is the test: only demand, fares, costs, fleet and slots decide it.")
    ports = load_airports()
    used = {
        hub: sum(mp.total_frequency for mp in free.market_plans if hub in mp.market_id.split("-"))
        for hub in COORDINATED_HUBS
    }
    print(
        "  In that run the hubs use "
        + " and ".join(
            f"{used[hub]:.0f} of {ports[hub].daily_slot_cap} departures a day at {hub}"
            for hub in COORDINATED_HUBS
        )
        + "."
    )

    load = schedule_load(
        markets, economics_for_plan(planned, load_params()), planned.fleet_available,
        load_aircraft_types(),
    )
    print("\nCould the model's fleet fly the airline's own schedule on these routes?")
    print(BAR)
    for body, label in (("narrow", "Narrowbodies"), ("wide", "Widebodies")):
        row = load[body]
        print(
            f"  {label:<14}{row.round_trips:>6.0f} round trips a day need "
            f"{row.hours_needed:>6,.0f} of {row.hours_available:>6,.0f} aircraft-hours"
            f"{row.share:>7.0%}"
        )
    print(BAR)
    print("  Each route at its published frequency, or the middle of its range. The airline")
    print("  flies this and more, so a figure over 100% means the model has its aircraft too")
    print("  few or too unproductive.")
    print()
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from anos.report.figures import (
        comparison_figures,
        plan_figures,
        render_figures,
        scenario_figures,
    )

    hubs = args.hubs.split(",") if args.hubs else None
    try:
        plan = solve_network(
            args.date, enable_connections=bool(hubs), hubs=hubs, **_model_kwargs(args)
        )
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("No feasible plan", exc)

    comparisons = scenarios = None
    if not args.quick:
        print("Re-solving the network for the comparisons and the shocks...\n")
        comparisons = comparison_figures(plan, args.date)
        scenarios = scenario_figures(plan, args.date)
    print(render_figures(plan_figures(plan), comparisons, scenarios))
    print()
    return 0


def cmd_develop(args: argparse.Namespace) -> int:
    from anos.planning.route_development import develop_routes, render_development

    print(
        "Solving the network three ways: as it is, with new routes on offer, and with new "
        "routes winning\nonly part of their predicted demand. Every existing route is held at "
        "its planned frequency or above.\n"
    )
    baseline, changes = None, {}
    if args.announced or args.known_on:
        from anos.data.loaders import load_airports, load_markets
        from anos.planning.announcements import (
            announced_network,
            announcement_changes,
            load_announcements,
        )
        from anos.planning.demand_model import fit_traffic_model
        from anos.planning.route_development import fit_gravity

        airports, reference = load_airports(), load_markets()
        demand = fit_gravity(reference, airports)
        if args.demand_model == "traffic":
            demand = fit_traffic_model(reference, airports, demand)
        baseline = announced_network(args.date, reference, airports, demand, known_on=args.known_on)
        if args.known_on:
            # Planned as if before the later announcements, but with the hub slots the
            # airline went on to use: the test is where it flies, not how much.
            baseline.slot_caps = announced_network(args.date, reference, airports, demand).slot_caps
            later = sorted({a.announced for a in load_announcements() if a.announced > args.known_on})
            for day in later:
                changes.update(announcement_changes(day, by=args.date))
    try:
        dev = develop_routes(
            args.date, model=_model_kwargs(args), ramp_up=args.ramp_up, limit=args.candidates,
            scenarios=args.scenarios, risk_aversion=args.risk_aversion,
            expected_value=args.expected_value, demand_model=args.demand_model, baseline=baseline,
        )
    except (InfeasibleNetworkError, KeyError) as exc:
        return _solve_failed("No feasible plan", exc)
    print(render_development(dev, dev.grown.marginal_aircraft(load_aircraft_types())))
    if changes:
        from anos.planning.announcements import compare, render_comparison

        offered = set(dev.candidate_ids) | {m.market_id for m in baseline.markets}
        unmodelled = {r for r in changes if any(c not in load_airports() for c in r.split("-"))}
        print()
        print(render_comparison(compare(dev.recommended, changes, offered), unmodelled))
    print()
    return 0


def _hm(hours: float) -> str:
    minutes = int(round(hours * 60))
    return f"{minutes // 60}h{minutes % 60:02d}"


def cmd_performance(args: argparse.Namespace) -> int:
    from anos.data.loaders import load_airports
    from anos.performance import validation
    from anos.performance.mission import payload_range_curve
    from anos.performance.sector import PerformanceModel, reserve_policy

    types = load_aircraft_types()
    try:
        model = PerformanceModel(_parse_closures(args.closures))
    except KeyError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 1

    shown = False
    if args.validate:
        shown = True
        print("\nCalibration -- one fitted number per type")
        print(BAR)
        for code, factor, how in validation.calibration_table():
            print(f"  {code:<12}range factor {factor:>7,.0f} km   {how}")

        fuel = validation.check_fuel_burn()
        print("\nFuel burn vs. published figures (out of sample)")
        print(BAR)
        print(f"  {'Variant':<14}{'Seats':>6}{'Sector km':>11}{'Published':>11}{'Model':>9}{'Error':>9}")
        for c in fuel:
            print(
                f"  {c.variant:<14}{c.seats:>6}{c.sector_km:>11,.0f}"
                f"{c.published_kg_per_km:>9.2f}  {c.model_kg_per_km:>7.2f}  {c.error:>+8.1%}"
            )
        s = validation.summarise([c.error for c in fuel])
        print(BAR)
        print(f"  {s.n} figures: mean error {s.mean:+.1%}, mean absolute {s.mean_abs:.1%}, RMS {s.rms:.1%}")

        blocks = validation.check_block_times()
        print("\nBlock time vs. Air India's published timetable")
        print(BAR)
        print(f"  {'Sector':<10}{'Type':<11}{'Month':>6}{'Published':>16}{'Model':>9}{'Error':>10}")
        for b in blocks:
            published = (
                _hm(b.published_low_min / 60)
                if b.published_low_min == b.published_high_min
                else f"{_hm(b.published_low_min / 60)}-{_hm(b.published_high_min / 60)}"
            )
            print(
                f"  {b.origin + '-' + b.destination:<10}{b.type_code:<11}{b.month:>6}"
                f"{published:>16}{_hm(b.model_min / 60):>9}{b.error_min:>+7.0f} min"
            )
        s = validation.summarise([b.error_min for b in blocks])
        print(BAR)
        print(f"  {s.n} sectors: mean error {s.mean:+.1f} min, mean absolute {s.mean_abs:.1f} min")

    if args.type:
        shown = True
        if args.type not in types:
            print(f"\nUnknown aircraft type {args.type!r}\n", file=sys.stderr)
            return 1
        airframe = model.airframe(args.type)
        seats = types[args.type].seats
        print(f"\nPayload-range, {types[args.type].name} as operated (still air, reserves intact)")
        print(BAR)
        print(f"  {'Distance km':>12}{'Max payload t':>15}{'Seats liftable':>16}   Limited by")
        for distance, payload, limit in payload_range_curve(airframe, reserve_policy(), step_km=1000):
            liftable = min(seats, int(payload // model.pax_weight_kg))
            print(
                f"  {distance:>12,.0f}{payload / 1000:>15.1f}{liftable:>10} of {seats:<4}"
                f"   {limit.replace('_', ' ')}"
            )

    if args.market:
        shown = True
        ports = load_airports()
        by_id = {m.market_id: m for m in load_markets()}
        market = by_id.get(args.market.upper())
        if market is None:
            print(f"\nUnknown market {args.market!r}\n", file=sys.stderr)
            return 1
        closed = ", ".join(sorted(model.closures)) or "none"
        print(f"\n{market.market_id} in month {args.month:02d} -- airspace closed: {closed}")
        print(BAR)
        first = model.sector(market, next(iter(types.values())), args.month, airports=ports)
        print(
            f"  great circle {first.great_circle_km:,.0f} km; routed "
            f"{first.outbound.track_km:,.0f} km (airspace detour {first.detour_km:,.0f} km)"
        )
        print(
            f"\n  {'Type':<12}{'Out':>8}{'Back':>8}{'Seats out':>11}{'Seats back':>12}"
            f"{'Fuel t':>8}   Verdict"
        )
        for code, ac in types.items():
            sector = model.sector(market, ac, args.month, airports=ports)
            if sector.eligible:
                verdict = "ok" if sector.seats_blocked == 0 else f"ok, {sector.seats_blocked} seats blocked"
                if sector.outbound.technical_stop:
                    verdict += f", stops at {sector.outbound.technical_stop} outbound"
                if sector.inbound.technical_stop:
                    verdict += f", stops at {sector.inbound.technical_stop} inbound"
            else:
                worst = min(
                    (sector.outbound, sector.inbound), key=lambda d: d.max_payload_kg
                )
                verdict = f"cannot -- {worst.payload_limit.replace('_', ' ')} limited"
            print(
                f"  {code:<12}{_hm(sector.outbound.block_hours):>8}{_hm(sector.inbound.block_hours):>8}"
                f"{sector.outbound.liftable_seats:>7}/{ac.seats:<4}{sector.inbound.liftable_seats:>7}/{ac.seats:<4}"
                f"{sector.fuel_kg_round_trip / 1000:>8.1f}   {verdict}"
            )

    if not shown:
        print("\nNothing to show: pass --validate, --market ORIG-DEST and/or --type CODE.\n")
        return 1
    print()
    return 0


# -- entry point -------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anos",
        description="Air India network and fleet optimisation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser, *, month: bool = True) -> None:
        p.add_argument(
            "--date",
            type=_parse_date,
            default=date(2027, 3, 1),
            metavar="YYYY-MM-DD",
            help="date whose fleet availability the plan is built against",
        )
        p.add_argument(
            "--probabilistic",
            action="store_true",
            help="risk-adjust delivery dates by programme confidence",
        )
        if month:
            p.add_argument(
                "--month",
                type=int,
                choices=range(1, 13),
                metavar="1-12",
                help="month whose seasonality applies (defaults to the date's month)",
            )
            add_model(p)

    def add_model(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--classic",
            action="store_true",
            help="use the original flat brochure-range model instead of mission performance",
        )
        p.add_argument(
            "--closures",
            type=str,
            default=None,
            metavar="CODE,CODE,...",
            help=(
                "airspace to treat as closed (codes from data/airspace.yaml); "
                "'none' for open skies. Default: that file's active set"
            ),
        )

    p_validate = sub.add_parser("validate", help="check the reference data")
    p_validate.set_defaults(func=cmd_validate)

    p_fleet = sub.add_parser("fleet", help="fleet availability on a date")
    add_common(p_fleet, month=False)
    p_fleet.set_defaults(func=cmd_fleet)

    p_solve = sub.add_parser("solve", help="optimise the network")
    add_common(p_solve)
    p_solve.add_argument("--top", type=int, default=15, help="routes to list (default 15)")
    p_solve.add_argument(
        "--no-min-service",
        action="store_true",
        help="drop minimum service floors to see unconstrained economics",
    )
    p_solve.add_argument("--verbose", action="store_true", help="stream solver progress")
    p_solve.add_argument(
        "--fast-turn",
        action="store_true",
        help="minimum-connect-time turnaround, freeing hours for more departures",
    )
    p_solve.add_argument(
        "--enable-fare-elasticity",
        action="store_true",
        help="let the solver choose a fare level per market (stated elasticity assumption)",
    )
    p_solve.add_argument(
        "--enable-connections",
        action="store_true",
        help="allow one-stop itineraries through --hubs to compete for spare seats",
    )
    p_solve.add_argument(
        "--enable-rotations",
        action="store_true",
        help="allow --rotation-squad markets sharing a hub to share one loop's hours",
    )
    p_solve.add_argument(
        "--hubs",
        type=str,
        default=None,
        metavar="IATA,IATA,...",
        help="hubs connections/rotations may route through, e.g. DEL,BOM",
    )
    p_solve.add_argument(
        "--rotation-squad",
        type=str,
        default=None,
        metavar="MID,MID,...",
        help="market_ids eligible to be pooled into a rotation loop",
    )
    p_solve.set_defaults(func=cmd_solve)

    p_feas = sub.add_parser("feasibility", help="optimise, then check the plan can be flown")
    add_common(p_feas)
    p_feas.set_defaults(func=cmd_feasibility)

    p_scen = sub.add_parser("scenarios", help="stress the plan against the standard suite")
    add_common(p_scen)
    p_scen.set_defaults(func=cmd_scenarios)

    p_report = sub.add_parser("report", help="write an HTML decision-support report")
    add_common(p_report)
    p_report.add_argument("--out", type=str, default=None, help="output path")
    p_report.add_argument(
        "--no-scenarios", action="store_true", help="skip the scenario suite"
    )
    p_report.set_defaults(func=cmd_report)

    p_compare = sub.add_parser(
        "compare", help="baseline vs. banking/topology/elasticity extensions"
    )
    add_common(p_compare)
    p_compare.add_argument(
        "--hubs",
        type=str,
        default="DEL,BOM",
        metavar="IATA,IATA,...",
        help="hubs to try connections/rotations through (default DEL,BOM)",
    )
    p_compare.add_argument(
        "--rotation-lf-threshold",
        type=float,
        default=0.50,
        help="baseline load factor at or below which a market joins the rotation squad",
    )
    p_compare.add_argument("--no-fast-turn", action="store_true", help="disable the turnaround-time lever")
    p_compare.add_argument("--no-fare-elasticity", action="store_true", help="disable fare elasticity")
    p_compare.add_argument("--no-connections", action="store_true", help="disable hub banking")
    p_compare.add_argument("--no-rotations", action="store_true", help="disable rotation loops")
    p_compare.set_defaults(func=cmd_compare)

    p_expansion = sub.add_parser(
        "expansion-plan", help="multi-year fleet-expansion NPV plan"
    )
    p_expansion.add_argument(
        "--start-year", type=int, default=2027, help="first checkpoint year (default 2027)"
    )
    p_expansion.add_argument(
        "--end-year", type=int, default=2032, help="last checkpoint year (default 2032)"
    )
    p_expansion.add_argument(
        "--enable-engine-degradation",
        action="store_true",
        help=(
            "age-adjust fuel burn (see anos.costs.engine_degradation) and show its "
            "impact vs. a fresh-engine baseline, with a low/central/high sensitivity band"
        ),
    )
    p_expansion.add_argument(
        "--mission-performance",
        action="store_true",
        help="plan every checkpoint on the mission-performance model (slower)",
    )
    p_expansion.set_defaults(func=cmd_expansion_plan)

    p_perf = sub.add_parser(
        "performance", help="what a type can lift on a sector; validate the physics"
    )
    p_perf.add_argument("--market", type=str, default=None, metavar="ORIG-DEST", help="e.g. DEL-JFK")
    p_perf.add_argument("--type", type=str, default=None, help="payload-range table for one type")
    p_perf.add_argument(
        "--month", type=int, choices=range(1, 13), default=1, metavar="1-12",
        help="month whose winds apply (default 1, the worst westbound month)",
    )
    p_perf.add_argument(
        "--validate", action="store_true",
        help="compare the model against published fuel-burn and timetable figures",
    )
    add_model(p_perf)
    p_perf.set_defaults(func=cmd_performance)

    p_backtest = sub.add_parser(
        "backtest", help="the frequencies the model chooses against the published schedule"
    )
    p_backtest.add_argument(
        "--date", type=_parse_date, default=date(2026, 10, 1), metavar="YYYY-MM-DD",
        help="date to plan (default 2026-10-01, the season the published figures are from)",
    )
    add_model(p_backtest)
    p_backtest.set_defaults(func=cmd_backtest)

    p_figures = sub.add_parser(
        "figures", help="every figure the README quotes, measured in one run"
    )
    p_figures.add_argument(
        "--date", type=_parse_date, default=date(2027, 3, 1), metavar="YYYY-MM-DD",
        help="date to plan (default 2027-03-01, the date the README's figures are for)",
    )
    p_figures.add_argument(
        "--hubs", type=str, default=None, metavar="IATA,IATA,...",
        help="also sell one-stop itineraries through these hubs (off by default)",
    )
    p_figures.add_argument(
        "--quick", action="store_true",
        help="one solve only: skip the comparisons and shocks, which re-solve the network",
    )
    add_model(p_figures)
    p_figures.set_defaults(func=cmd_figures)

    p_develop = sub.add_parser(
        "develop", help="new routes and added frequency for the idle fleet; nothing cut"
    )
    p_develop.add_argument(
        "--date", type=_parse_date, default=date(2027, 3, 1), metavar="YYYY-MM-DD",
        help="date to plan (default 2027-03-01)",
    )
    p_develop.add_argument(
        "--candidates", type=int, default=120,
        help="how many candidate routes, by revenue per aircraft-hour, to offer (default 120)",
    )
    p_develop.add_argument(
        "--ramp-up", type=float, default=0.6,
        help="share of predicted demand a new route wins in the cautious run (default 0.6)",
    )
    p_develop.add_argument(
        "--scenarios", type=int, default=0,
        help="also decide the fleet across this many demand scenarios sampled from the "
        "gravity model's posterior, and score every plan on them (default 0: off)",
    )
    p_develop.add_argument(
        "--demand-model", choices=("traffic", "gravity"), default="traffic",
        help="demand for new routes: DGCA market size x the airline's share (default), or "
        "the gravity model fitted to the airline's own markets",
    )
    p_develop.add_argument(
        "--expected-value", action="store_true",
        help="also decide on the exact expected value over each route's forecast spread, "
        "and score every plan on fresh scenarios",
    )
    p_develop.add_argument(
        "--risk-aversion", type=float, default=0.0,
        help="with --scenarios: weight (0-1) on the worst fifth of scenarios (default 0)",
    )
    p_develop.add_argument(
        "--announced", action="store_true",
        help="start from Air India's announced network on --date (data/announced_schedule.csv) "
        "rather than the model's re-plan of markets.csv",
    )
    p_develop.add_argument(
        "--known-on", type=_parse_date, default=None, metavar="YYYY-MM-DD",
        help="with the announced network, count only announcements made by this date, and "
        "set the plan against what the airline announced after it",
    )
    add_model(p_develop)
    p_develop.set_defaults(func=cmd_develop)

    p_unit = sub.add_parser(
        "unit-costs", help="cost per seat-km by stage length, against published figures"
    )
    p_unit.add_argument("--type", type=str, default="A320neo", help="aircraft type (default A320neo)")
    p_unit.add_argument(
        "--date", type=_parse_date, default=None, metavar="YYYY-MM-DD",
        help="also solve the network on this date and show whole-plan unit metrics",
    )
    add_model(p_unit)
    p_unit.set_defaults(func=cmd_unit_costs)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
