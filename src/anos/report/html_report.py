"""Render a solved plan as a self-contained HTML decision-support report.

The output is one file with no external dependencies -- it can be mailed, committed
or opened from a share. It is written for a network planner who wants to know, in
this order: what the plan earns and where the money goes; what the network looks
like; what would break it; and where the binding constraint actually is.

Charts are inline SVG and plain HTML, generated here, with a few lines of inline
script for hover read-outs. Every value a chart shows is also in a table on the page,
so nothing depends on hovering. Colours come from a small validated palette (two
categorical hues that stay distinct under colour-vision deficiency, a blue/red
diverging pair, and reserved status colours), defined once as CSS variables with
light and dark values.
"""

from __future__ import annotations

import html
import math
from datetime import datetime
from pathlib import Path

from anos.config import Params, load_params
from anos.costs.economics import economics_for_plan, market_distance_km
from anos.data.loaders import load_aircraft_types, load_airports, load_markets
from anos.models import FeasibilityReport, LegEconomics, NetworkPlan, format_frequency
from anos.report.geo import MapFrame, densify, land_rings

SEVERITY_ORDER = {"blocker": 0, "warning": 1, "info": 2}
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _usd(value: float) -> str:
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1_000_000_000:
        return f"{sign}${v / 1_000_000_000:,.2f}B"
    if v >= 1_000_000:
        return f"{sign}${v / 1_000_000:,.2f}M"
    if v >= 1_000:
        return f"{sign}${v / 1_000:,.1f}k"
    return f"{sign}${v:,.0f}"


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _tip(*lines: object) -> str:
    """A `data-tip` attribute: first line is the headline, the rest follow."""
    return f'data-tip="{_esc("|".join(str(line) for line in lines))}" tabindex="0"'


STYLE = """
:root{
  color-scheme:light;
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink-2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,0.10);
  --series-1:#2a78d6; --series-2:#eb6834; --track:#cde2fb; --land:#ecebe6;
  --loss:#e34948; --neutral:#c3c2b7; --closed:rgba(11,11,11,0.07);
  --good:#0ca30c; --warning:#fab219; --serious:#ec835a; --critical:#d03b3b;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink-2:#c3c2b7; --muted:#898781;
    --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
    --series-1:#3987e5; --series-2:#d95926; --track:#0d366b; --land:#262624;
    --loss:#e66767; --neutral:#52514e; --closed:rgba(255,255,255,0.09);
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
  --series-1:#3987e5; --series-2:#d95926; --track:#0d366b; --land:#262624;
  --loss:#e66767; --neutral:#52514e; --closed:rgba(255,255,255,0.09);
}
*{box-sizing:border-box;}
body{
  margin:0; background:var(--page); color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif; font-size:15px; line-height:1.5;
}
.wrap{max-width:1120px;margin:0 auto;padding:0 20px 64px;}
header{padding:40px 0 20px;}
.eyebrow{font-size:12px;letter-spacing:0.08em;text-transform:uppercase;color:var(--ink-2);}
h1{font-size:30px;line-height:1.15;margin:6px 0 8px;font-weight:650;text-wrap:balance;}
.sub{color:var(--ink-2);margin:0;max-width:72ch;}
nav{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:16px;font-size:13px;}
nav a{color:var(--ink-2);text-decoration:none;border-bottom:1px solid var(--axis);}
nav a:hover{color:var(--ink);}
section{margin-top:44px;scroll-margin-top:12px;}
h2{font-size:19px;margin:0 0 4px;font-weight:650;}
h3{font-size:14px;margin:24px 0 8px;font-weight:650;}
p.note{color:var(--ink-2);max-width:72ch;margin:0 0 16px;}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:18px 20px;}
.hero{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:16px;align-items:stretch;}
.hero-value{font-size:56px;line-height:1;font-weight:650;letter-spacing:-0.02em;margin:10px 0 6px;}
.hero-label{font-size:13px;color:var(--ink-2);}
.hero-foot{color:var(--ink-2);font-size:13px;max-width:44ch;}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(138px,1fr));gap:12px;margin-top:16px;}
.tile-label{font-size:12px;color:var(--ink-2);}
.tile-value{font-size:24px;font-weight:650;margin-top:2px;letter-spacing:-0.01em;}
.tile-foot{font-size:12px;color:var(--muted);margin-top:1px;}
.rows{display:grid;gap:9px;}
.row{display:grid;grid-template-columns:minmax(120px,15em) minmax(0,1fr) 9.5em;gap:12px;align-items:center;}
.row .name{font-size:13px;color:var(--ink);}
.row .name small{display:block;color:var(--muted);font-size:12px;}
.row .val{font-size:13px;text-align:right;font-variant-numeric:tabular-nums;color:var(--ink);}
.row .val small{color:var(--muted);}
.bar{height:14px;border-radius:0 4px 4px 0;background:var(--neutral);min-width:2px;}
.bar.accent{background:var(--series-1);}
.meter{height:10px;border-radius:5px;background:var(--track);overflow:hidden;}
.meter span{display:block;height:100%;background:var(--series-1);border-radius:5px 0 0 5px;}
.div{position:relative;height:14px;}
.div::before{content:"";position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:var(--axis);}
.div span{position:absolute;top:0;height:100%;background:var(--series-1);}
.div span.gain{left:50%;border-radius:0 4px 4px 0;margin-left:1px;}
.div span.loss{right:50%;border-radius:4px 0 0 4px;background:var(--loss);margin-right:1px;}
[data-tip]{outline:none;}
.rows [data-tip]:hover .bar,.rows [data-tip]:focus .bar,
.rows [data-tip]:hover .meter span,.rows [data-tip]:focus .meter span,
.rows [data-tip]:hover .div span,.rows [data-tip]:focus .div span{filter:brightness(1.12);}
.chip{
  display:inline-block;font-size:11px;padding:1px 7px;border-radius:999px;
  border:1px solid var(--border);color:var(--ink-2);white-space:nowrap;vertical-align:1px;
}
.chip i{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px;}
.chip.blocker i,.chip.critical i{background:var(--critical);}
.chip.warning i{background:var(--warning);}
.chip.serious i{background:var(--serious);}
.chip.info i{background:var(--series-1);}
.chip.good i{background:var(--good);}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:10px;background:var(--surface);}
table{border-collapse:collapse;width:100%;font-size:13px;}
thead th{
  text-align:left;font-weight:600;font-size:12px;color:var(--ink-2);padding:10px 12px;
  border-bottom:1px solid var(--axis);white-space:nowrap;
}
tbody td{padding:8px 12px;border-bottom:1px solid var(--grid);vertical-align:middle;}
tbody tr:last-child td{border-bottom:none;}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12px;color:var(--ink-2);margin-top:10px;}
.legend i{display:inline-block;width:18px;height:0;border-top:2px solid var(--series-1);margin-right:6px;vertical-align:4px;}
.legend i.two-c{border-color:var(--series-2);}
.legend i.box{height:10px;border:1px solid var(--axis);background:var(--closed);vertical-align:-1px;}
.legend i.dot{width:9px;height:9px;border:none;border-radius:50%;background:var(--ink);vertical-align:0;}
.legend i.ref{width:9px;height:9px;border:none;border-radius:50%;background:var(--series-2);vertical-align:0;}
svg{display:block;width:100%;height:auto;}
svg text{font-family:inherit;fill:var(--ink-2);}
.map .sea{fill:var(--surface);}
.map .land{fill:var(--land);}
.map .closed{fill:var(--closed);stroke:var(--axis);stroke-width:1;}
.map .route{fill:none;stroke:var(--series-1);stroke-opacity:0.55;stroke-linecap:round;}
.map .stop{fill:none;stroke:var(--series-2);stroke-width:2;stroke-linecap:round;}
.map .hit{fill:none;stroke:transparent;stroke-width:12;pointer-events:stroke;}
.map g[data-tip]:hover .route,.map g[data-tip]:focus .route{stroke-opacity:1;stroke-width:3;}
.map .port{fill:var(--ink);stroke:var(--surface);stroke-width:2;}
.map text{font-size:11px;fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:3px;}
.map text.zone{fill:var(--ink-2);font-size:10px;stroke:none;}
.plot .grid{stroke:var(--grid);stroke-width:1;}
.plot .axis{stroke:var(--axis);stroke-width:1;}
.plot .line{fill:none;stroke:var(--series-1);stroke-width:2;stroke-linejoin:round;stroke-linecap:round;}
.plot .pt{fill:var(--series-1);stroke:var(--surface);stroke-width:2;}
.plot .ref{fill:var(--series-2);stroke:var(--surface);stroke-width:2;}
.plot .hitpt{fill:transparent;}
.plot text{font-size:12px;fill:var(--muted);}
.plot text.lbl{fill:var(--ink-2);}
.finding{display:grid;grid-template-columns:7em 1fr;gap:12px;padding:10px 0;border-bottom:1px solid var(--grid);}
.finding:last-child{border-bottom:none;}
.finding .subject{font-weight:600;font-size:13px;}
.finding .detail{color:var(--ink-2);font-size:13px;}
.verdict{display:flex;align-items:baseline;gap:10px;margin-bottom:8px;}
details{margin-top:12px;}
summary{cursor:pointer;color:var(--ink-2);font-size:13px;}
.callout{border-left:3px solid var(--serious);padding:2px 0 2px 14px;margin:16px 0 0;max-width:72ch;color:var(--ink-2);}
.callout b{color:var(--ink);}
footer{margin-top:48px;border-top:1px solid var(--grid);padding-top:16px;color:var(--ink-2);font-size:13px;max-width:80ch;}
#tip{
  position:fixed;z-index:10;pointer-events:none;display:none;max-width:280px;
  background:var(--surface);color:var(--ink);border:1px solid var(--border);border-radius:8px;
  padding:8px 10px;font-size:12px;box-shadow:0 4px 18px rgba(0,0,0,0.18);
}
#tip b{display:block;font-size:13px;margin-bottom:2px;}
#tip span{display:block;color:var(--ink-2);}
@media (max-width:760px){
  .hero{grid-template-columns:1fr;} h1{font-size:24px;} .hero-value{font-size:44px;}
  .row{grid-template-columns:minmax(0,1fr) 7.5em;} .row .name{grid-column:1 / -1;}
  .finding{grid-template-columns:1fr;gap:4px;}
}
"""

SCRIPT = """
(function(){
  var tip=document.getElementById('tip');
  function show(el,x,y){
    var parts=(el.getAttribute('data-tip')||'').split('|');
    while(tip.firstChild){tip.removeChild(tip.firstChild);}
    parts.forEach(function(text,i){
      var node=document.createElement(i===0?'b':'span');
      node.textContent=text; tip.appendChild(node);
    });
    tip.style.display='block';
    var w=tip.offsetWidth,h=tip.offsetHeight;
    var left=Math.min(x+14,window.innerWidth-w-8);
    var top=y+16+h>window.innerHeight?y-h-12:y+16;
    tip.style.left=Math.max(8,left)+'px'; tip.style.top=Math.max(8,top)+'px';
  }
  function hide(){tip.style.display='none';}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('pointermove',function(e){show(el,e.clientX,e.clientY);});
    el.addEventListener('pointerleave',hide);
    el.addEventListener('focus',function(){
      var r=el.getBoundingClientRect(); show(el,r.left+r.width/2,r.top+r.height/2);
    });
    el.addEventListener('blur',hide);
  });
})();
"""


# -- small building blocks ----------------------------------------------------


def _tile(label: str, value: str, foot: str = "") -> str:
    foot_html = f'<div class="tile-foot">{_esc(foot)}</div>' if foot else ""
    return (
        f'<div class="card"><div class="tile-label">{_esc(label)}</div>'
        f'<div class="tile-value">{_esc(value)}</div>{foot_html}</div>'
    )


def _chip(kind: str, text: str) -> str:
    return f'<span class="chip {kind}"><i></i>{_esc(text)}</span>'


def _nice_ceiling(value: float) -> float:
    """The next round number at or above `value`, for an axis maximum."""
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 2.5, 5, 10):
        if step * magnitude >= value:
            return step * magnitude
    return 10 * magnitude


def _stops_on(plan_market, economics: dict[tuple[str, str], LegEconomics]) -> list[str]:
    """Technical-stop airports used by any type flying this market."""
    return sorted(
        {
            stop
            for code in plan_market.frequencies
            for stop in getattr(economics.get((plan_market.market_id, code)), "technical_stops", ())
        }
    )


# -- what the plan earns ------------------------------------------------------


def cost_breakdown(
    plan: NetworkPlan, economics: dict[tuple[str, str], LegEconomics]
) -> list[tuple[str, str, float]]:
    """Where the plan's revenue goes, as `(label, note, usd per day)` rows, largest
    first.

    Trip costs are rebuilt from the component breakdown each flown round trip
    carries; whatever is left of the plan's variable cost after those is the
    passenger- and cargo-driven part.
    """
    fuel = crew = charges = maintenance = allocated_ownership = carbon = 0.0
    for mp in plan.market_plans:
        for code, n in mp.frequencies.items():
            econ = economics.get((mp.market_id, code))
            if econ is None or econ.cost is None:
                continue
            fuel += econ.cost.fuel * n
            crew += econ.cost.crew * n
            charges += econ.cost.charges * n
            maintenance += econ.cost.maintenance * n
            carbon += econ.cost.carbon * n
            allocated_ownership += econ.cost.ownership * n

    in_routes = fuel + crew + charges + maintenance + carbon
    if not plan.fixed_ownership:
        in_routes += allocated_ownership
    passenger = max(0.0, plan.total_cost_usd - in_routes)

    rows = [
        ("Fuel", "trip and taxi burn", fuel),
        ("Airport and navigation", "landing, handling, en-route charges", charges + carbon),
        ("Passenger and cargo handling", "catering, distribution, freight handling", passenger),
        ("Crew", "flight and cabin crew by block hour", crew),
    ]
    if maintenance > 0:
        rows.append(("Maintenance", "by hours and cycles flown", maintenance))
    if plan.fixed_ownership:
        rows.append(
            (
                "Aircraft ownership",
                "every airframe on the books, flown or not",
                plan.fleet_ownership_usd_per_day,
            )
        )
    else:
        rows.append(("Aircraft ownership", "allocated to hours flown", allocated_ownership))
    return sorted(rows, key=lambda r: -r[2])


def _model_notes(plan: NetworkPlan) -> list[str]:
    notes = []
    if plan.mission_performance:
        closed = ", ".join(plan.airspace_closures) or "none"
        notes.append(f"mission-performance physics, airspace closed: {closed}")
    else:
        notes.append("classic model (flat brochure range and hourly burn)")
    notes.append("benchmark-calibrated costs" if plan.calibrated_costs else "placeholder costs")
    notes.append(
        "ownership as a fixed fleet cost" if plan.fixed_ownership else "ownership allocated per hour"
    )
    notes.append("demand varies day to day" if plan.demand_uncertainty else "point demand")
    if plan.belly_cargo:
        notes.append("belly cargo counted")
    if plan.cabin_revenue:
        notes.append("fares and seats by cabin")
    if plan.weekly_frequencies:
        notes.append("planned in round trips a week")
    return notes


def _summary_section(
    plan: NetworkPlan, economics: dict[tuple[str, str], LegEconomics], params: Params
) -> str:
    revenue = plan.total_revenue_usd
    result = plan.operating_result_usd
    measure = "Operating result per day" if plan.fixed_ownership else "Contribution per day"
    foot = (
        "Revenue less every cost in the model, including ownership of aircraft the plan "
        "leaves on the ground. Before overheads; not a profit forecast."
        if plan.fixed_ownership
        else "Revenue less route costs, with ownership allocated to the hours flown."
    )

    rows = cost_breakdown(plan, economics)
    peak = max([abs(result)] + [r[2] for r in rows]) or 1.0
    bars = []
    for label, note, value in rows:
        share = value / revenue if revenue else 0.0
        bars.append(
            f'<div class="row" {_tip(label, f"{_usd(value)} a day", f"{share:.1%} of revenue", note)}>'
            f'<div class="name">{_esc(label)}</div>'
            f'<div><div class="bar" style="width:{value / peak * 100:.1f}%"></div></div>'
            f'<div class="val">{_esc(_usd(value))} <small>{share:.0%}</small></div></div>'
        )
    share = result / revenue if revenue else 0.0
    bars.append(
        f'<div class="row" {_tip(measure, f"{_usd(result)} a day", f"{share:.1%} of revenue")}>'
        f'<div class="name"><b>What is left</b></div>'
        f'<div><div class="bar accent" style="width:{max(result, 0.0) / peak * 100:.1f}%"></div></div>'
        f'<div class="val"><b>{_esc(_usd(result))}</b> <small>{share:.0%}</small></div></div>'
    )

    tiles = [_tile("Revenue per day", _usd(revenue))]
    if plan.fixed_ownership:
        tiles.append(
            _tile("Contribution per day", _usd(plan.total_contribution_usd), "before aircraft ownership")
        )
    tiles += [
        _tile("Load factor", f"{plan.network_load_factor:.1%}", f"target {params.target_load_factor:.0%}"),
        _tile(
            "Markets served",
            f"{plan.markets_served()}",
            f"of {len(plan.market_plans)} flyable; {plan.total_departures:,.0f} departures a day",
        ),
        _tile("Passengers per day", f"{plan.total_pax * 2:,.0f}"),
    ]
    if plan.cabin_revenue:
        by_class = plan.revenue_by_fare_class()
        passenger = sum(by_class.values())
        if passenger > 0:
            premium = passenger - by_class.get("economy", 0.0)
            tiles.append(
                _tile(
                    "Premium cabins",
                    f"{premium / passenger:.0%}",
                    f"of passenger revenue; {_usd(premium)} a day",
                )
            )
    if plan.belly_cargo:
        tiles.append(
            _tile(
                "Belly cargo per day",
                _usd(plan.total_cargo_revenue_usd),
                f"{plan.total_cargo_kg / 1000:,.0f} t carried",
            )
        )
    if plan.fuel_kg_per_day > 0:
        co2_t = plan.fuel_kg_per_day * params.co2_per_kg_fuel / 1000.0
        tiles.append(
            _tile("Fuel burned per day", f"{plan.fuel_kg_per_day / 1000:,.0f} t", f"{co2_t:,.0f} t CO2")
        )

    return f"""
<section id="summary">
  <div class="hero">
    <div class="card">
      <div class="hero-label">{_esc(measure)}</div>
      <div class="hero-value">{_esc(_usd(result))}</div>
      <div class="hero-foot">{_esc(foot)} Annualised: {_esc(_usd(result * 365))}.</div>
    </div>
    <div class="card">
      <h3 style="margin-top:0">Where {_esc(_usd(revenue))} of daily revenue goes</h3>
      <div class="rows">{"".join(bars)}</div>
    </div>
  </div>
  <div class="tiles">{"".join(tiles)}</div>
</section>"""


def _unmet_floor_section(plan: NetworkPlan) -> str:
    """Service commitments the fleet cannot physically honour, and why."""
    if not plan.unmet_floors:
        return ""
    rows = "".join(
        f'<tr><td><b>{_esc(mid)}</b></td><td class="num">{short}</td>'
        f"<td>{_esc(plan.unmet_floor_reasons.get(mid, ''))}</td></tr>"
        for mid, short in sorted(plan.unmet_floors.items())
    )
    return f"""
<section id="unmet-floors">
  <h2>Service floors this fleet cannot meet</h2>
  <p class="note">Every other minimum-service commitment is honoured. The plan shown is
  the best one that breaks only these.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Market</th><th class="num">Daily round trips short</th><th>Why</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
</section>"""


# -- the network ---------------------------------------------------------------


def _map_section(plan: NetworkPlan, economics: dict[tuple[str, str], LegEconomics]) -> str:
    ports = load_airports()
    markets = {m.market_id: m for m in load_markets()}
    frame = MapFrame(1000.0)

    performance = None
    closure_shapes = ""
    if plan.mission_performance:
        from anos.costs.economics import build_performance_model
        from anos.performance.airspace import load_closures

        performance = build_performance_model(list(plan.airspace_closures))
        closures = load_closures()
        for code in plan.airspace_closures:
            polygon = list(closures[code].polygon)
            lat = sum(p[0] for p in polygon) / len(polygon)
            lon = sum(p[1] for p in polygon) / len(polygon)
            x, y = frame.project(lat, lon)
            closure_shapes += (
                f'<path class="closed" d="{frame.path(polygon, closed=True)}"/>'
                f'<text class="zone" x="{x:.0f}" y="{y:.0f}" text-anchor="middle">{_esc(code)}</text>'
            )

    def track(a: str, b: str) -> list[tuple[float, float]]:
        origin, destination = ports[a], ports[b]
        if performance is not None:
            try:
                return densify(list(performance.waypoints(origin, destination)))
            except ValueError:
                pass
        return densify([(origin.lat, origin.lon), (destination.lat, destination.lon)])

    routes, stops = [], []
    departures: dict[str, float] = {}
    served = sorted(
        (mp for mp in plan.market_plans if mp.total_frequency > 0 and mp.market_id in markets),
        key=lambda mp: mp.total_frequency,
    )
    for mp in served:
        market = markets[mp.market_id]
        for iata in (market.origin, market.destination):
            departures[iata] = departures.get(iata, 0) + mp.total_frequency
        weekly = plan.weekly_frequencies
        mix = ", ".join(
            f"{t} x{format_frequency(n, weekly=weekly)}" for t, n in sorted(mp.frequencies.items())
        )
        d = frame.path(track(market.origin, market.destination), closed=False)
        width = 0.9 + 0.22 * min(mp.total_frequency, 10)
        tip = _tip(
            mp.market_id,
            (
                f"{round(mp.total_frequency * 7)} round trips a week: {mix}"
                if weekly
                else f"{mp.total_frequency:.0f} daily round trips: {mix}"
            ),
            f"load factor {mp.load_factor:.0%}",
            f"contribution {_usd(mp.contribution_usd)} a day",
        )
        routes.append(
            f'<g {tip}><path class="route" style="stroke-width:{width:.2f}" d="{d}"/>'
            f'<path class="hit" d="{d}"/></g>'
        )
        # A technical stop is drawn through the airport it lands at.
        for stop in _stops_on(mp, economics):
            if stop not in ports:
                continue
            d = frame.path(
                track(market.origin, stop) + track(stop, market.destination)[1:], closed=False
            )
            tip = _tip(
                f"{mp.market_id} via {stop}",
                "technical stop to refuel",
                "no passengers join or leave",
            )
            stops.append(f'<g {tip}><path class="stop" d="{d}"/><path class="hit" d="{d}"/></g>')

    # Airports: a dot each, and a label for the ones that anchor the picture.
    dots, labels, placed = [], [], []
    ranked = sorted(departures, key=lambda i: -departures[i])
    for rank, iata in enumerate(ranked):
        port = ports[iata]
        x, y = frame.project(port.lat, port.lon)
        r = 2.4 + min(math.sqrt(departures[iata]) / 3.2, 3.2)
        tip = _tip(f"{iata} {port.city}", f"{departures[iata]:.0f} daily departures")
        dots.append(
            f'<g {tip}><circle class="port" cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>'
            f'<circle class="hit" style="pointer-events:all" cx="{x:.1f}" cy="{y:.1f}" r="12"/></g>'
        )
        # Label the busiest few and the international endpoints, skipping any that
        # would sit on top of a label already placed.
        if (rank < 4 or not port.is_domestic) and all(
            abs(x - px) > 34 or abs(y - py) > 13 for px, py in placed
        ):
            placed.append((x, y))
            labels.append(f'<text x="{x + r + 3:.1f}" y="{y + 4:.1f}">{_esc(iata)}</text>')

    land = "".join(frame.path(ring, closed=True) for ring in land_rings())
    outline = frame.outline()
    legend = "<span><i></i>Nonstop routing (thicker = more daily flights)</span>"
    if stops:
        legend += '<span><i class="two-c"></i>Routing through a technical stop</span>'
    if closure_shapes:
        legend += '<span><i class="box"></i>Airspace routed around</span>'
    legend += '<span><i class="dot"></i>Airport (larger = more departures)</span>'

    return f"""
<section id="network">
  <h2>The network</h2>
  <p class="note">Every route in the plan, drawn along the track it is actually flown on.
  Where airspace is closed the detour is the route. Hover or tab to a route for its
  schedule and economics; the same figures are in the route table below.</p>
  <div class="card map">
    <svg viewBox="0 0 {frame.width:.0f} {frame.height:.0f}" role="img"
         aria-label="Route map of the planned network">
      <defs><clipPath id="globe"><path d="{outline}"/></clipPath></defs>
      <path class="sea" d="{outline}"/>
      <g clip-path="url(#globe)">
        <path class="land" d="{land}"/>
        {closure_shapes}
        {"".join(routes)}
        {"".join(stops)}
        {"".join(dots)}
        {"".join(labels)}
      </g>
    </svg>
    <div class="legend">{legend}</div>
  </div>
</section>"""


# -- what would break it ------------------------------------------------------


def _scenario_section(results: list, plan: NetworkPlan) -> str:
    if not results:
        return ""
    measure = "operating result" if plan.fixed_ownership else "contribution"
    # With ownership fixed, a scenario that changes the fleet changes what it costs
    # to own as well as what it can fly -- which can make a delivery slip a gain.
    fleet_note = (
        " A scenario that delays aircraft also removes their ownership cost, so where "
        "slots rather than aircraft are scarce a slip can improve the result."
        if plan.fixed_ownership
        else ""
    )
    peak = max((abs(r.contribution_delta_usd) for r in results), default=1.0) or 1.0
    rows = []
    for r in sorted(results, key=lambda r: r.contribution_delta_usd):
        delta = r.contribution_delta_usd
        width = abs(delta) / peak * 50.0
        cls = "loss" if delta < 0 else "gain"
        flag = " " + _chip("serious", "floors unmet") if r.service_floors_unmeetable else ""
        tip = _tip(
            r.scenario.name,
            f"{_usd(delta)} a day ({r.contribution_delta_pct:+.1f}%)",
            r.scenario.description,
        )
        rows.append(
            f'<div class="row" {tip}>'
            f'<div class="name">{_esc(r.scenario.description)}{flag}'
            f"<small>{_esc(r.scenario.name)}</small></div>"
            f'<div class="div"><span class="{cls}" style="width:{width:.1f}%"></span></div>'
            f'<div class="val">{_esc(_usd(delta))} <small>{r.contribution_delta_pct:+.1f}%</small></div>'
            f"</div>"
        )

    breached = [r for r in results if r.service_floors_unmeetable]
    warning = ""
    if breached:
        lines = "".join(
            f"<li><b>{_esc(r.scenario.description)}</b>: {len(r.unmet_floors)} unmet &mdash; "
            f"{_esc(', '.join(r.unmet_floors[:10]))}"
            f"{f' (+{len(r.unmet_floors) - 10} more)' if len(r.unmet_floors) > 10 else ''}</li>"
            for r in breached
        )
        warning = f"""
  <div class="callout"><b>Service commitments at risk.</b> These scenarios cannot honour
  every minimum-service floor. The figure shown is the best network that breaks as few
  as possible; the commitments below would have to be renegotiated.
  <ul style="margin:6px 0 0;padding-left:18px;">{lines}</ul></div>"""

    return f"""
<section id="scenarios">
  <h2>What would move it</h2>
  <p class="note">Change in the daily {measure} when one assumption moves and the network
  is re-optimised around it. Losses run left, gains right.{fleet_note}</p>
  <div class="card"><div class="rows">{"".join(rows)}</div></div>
  {warning}
</section>"""


# -- where it binds -----------------------------------------------------------


def _fleet_card(plan: NetworkPlan) -> str:
    rows = []
    for code, ratio in sorted(plan.utilisation().items(), key=lambda kv: -kv[1]):
        available = plan.fleet_available.get(code, 0.0)
        if available <= 0:
            continue
        used = plan.fleet_used.get(code, 0.0)
        flag = " " + _chip("serious", "saturated") if ratio > 0.95 else ""
        tip = _tip(code, f"{used:,.0f} of {available:,.0f} aircraft-hours a day", f"{ratio:.1%} used")
        rows.append(
            f'<div class="row" {tip}>'
            f'<div class="name">{_esc(code)}{flag}</div>'
            f'<div class="meter"><span style="width:{min(ratio, 1.0) * 100:.1f}%"></span></div>'
            f'<div class="val">{ratio:.0%} <small>of {available:,.0f} h</small></div></div>'
        )
    return f"""
  <div class="card">
    <h3 style="margin-top:0">Fleet hours used</h3>
    <p class="note" style="font-size:13px">Aircraft-hours the plan flies against what is
    flyable on this date, after retrofit, heavy maintenance and unscheduled removals.</p>
    <div class="rows">{"".join(rows)}</div>
  </div>"""


def _slot_card(feasibility: FeasibilityReport) -> str:
    if not feasibility.slot_usage:
        return ""
    ports = load_airports()
    ranked = sorted(
        feasibility.slot_usage.items(),
        key=lambda kv: -(kv[1] / max(ports[kv[0]].daily_slot_cap, 1)),
    )[:12]
    rows = []
    for iata, used in ranked:
        port = ports[iata]
        ratio = used / max(port.daily_slot_cap, 1)
        flag = " " + _chip("serious", "full") if ratio >= 0.999 else ""
        tip = _tip(
            f"{iata} {port.city}",
            f"{used:.0f} of {port.daily_slot_cap} daily departure slots",
            f"{ratio:.0%} used",
        )
        rows.append(
            f'<div class="row" {tip}>'
            f'<div class="name">{_esc(iata)} <small style="display:inline">{_esc(port.city)}</small>{flag}</div>'
            f'<div class="meter"><span style="width:{min(ratio, 1.0) * 100:.1f}%"></span></div>'
            f'<div class="val">{ratio:.0%} <small>of {port.daily_slot_cap}</small></div></div>'
        )
    return f"""
  <div class="card">
    <h3 style="margin-top:0">Departure slots used</h3>
    <p class="note" style="font-size:13px">Daily departures against the airline's slot
    allocation at each airport. Where slots fill before aircraft do, more aircraft will
    not add flying.</p>
    <div class="rows">{"".join(rows)}</div>
  </div>"""


def _marginal_card(plan: NetworkPlan) -> str:
    """What one more slot or aircraft is worth, from the relaxation's shadow prices."""
    if not (plan.slot_values_usd or plan.fleet_hour_values_usd):
        return ""
    ports = load_airports()
    slot_rows = "".join(
        f"<tr><td><b>{_esc(iata)}</b> {_esc(ports[iata].city)}</td>"
        f'<td class="num">{_esc(_usd(value))}</td><td class="num">{_esc(_usd(value * 365))}</td></tr>'
        for iata, value in sorted(plan.slot_values_usd.items(), key=lambda kv: -kv[1])
    )
    aircraft_rows = "".join(
        f"<tr><td><b>{_esc(code)}</b> "
        f"{_chip('good', 'worth more than it costs') if value > ownership else ''}</td>"
        f'<td class="num">{_esc(_usd(value))}</td><td class="num">{_esc(_usd(ownership))}</td></tr>'
        for code, value, ownership in plan.marginal_aircraft(load_aircraft_types())
    )
    slots = (
        f"""<div class="table-wrap" style="border:none"><table>
      <thead><tr><th>One more daily slot at</th><th class="num">Adds per day</th>
      <th class="num">Per year</th></tr></thead><tbody>{slot_rows}</tbody></table></div>"""
        if slot_rows
        else ""
    )
    aircraft = (
        f"""<div class="table-wrap" style="border:none;margin-top:8px"><table>
      <thead><tr><th>One more aircraft</th><th class="num">Adds per day</th>
      <th class="num">Costs to own per day</th></tr></thead><tbody>{aircraft_rows}</tbody></table></div>"""
        if aircraft_rows
        else ""
    )
    return f"""
  <div class="card" style="margin-top:16px">
    <h3 style="margin-top:0">What one more is worth</h3>
    <p class="note" style="font-size:13px">Shadow prices: what one more unit of each
    exhausted resource would add to the result. They come from the model's linear
    relaxation, so they say which constraint to work on and roughly what it is worth,
    not what a large purchase would earn. Aircraft types are listed only where the plan
    has run out of their hours, or has none.</p>
    {slots}{aircraft}
  </div>"""


def _constraint_section(plan: NetworkPlan, feasibility: FeasibilityReport) -> str:
    return f"""
<section id="constraints">
  <h2>Where it binds</h2>
  <p class="note">The two things that cap the network. Read them together: a full
  airport beside an idle fleet says the constraint is slots, not aircraft.</p>
  <div class="two">{_fleet_card(plan)}{_slot_card(feasibility)}</div>
  {_marginal_card(plan)}
</section>"""


# -- unit economics -----------------------------------------------------------


def _unit_cost_section(plan: NetworkPlan) -> str:
    """Cost per seat-kilometre by stage length, against the published benchmark."""
    if not (plan.mission_performance and plan.calibrated_costs):
        return ""
    from anos.costs.unit_costs import check_against_benchmark, load_benchmarks, stage_length_table

    bench = load_benchmarks()
    fx = float(bench["fx_inr_per_usd"])
    ports = load_airports()
    check = check_against_benchmark(month=plan.month)
    rows = [
        r
        for r in stage_length_table(check.type_code, month=plan.month)
        if ports[r.market_id[:3]].is_domestic and ports[r.market_id[4:]].is_domestic
    ]
    if len(rows) < 3:
        return ""

    width, height, left, right, top, bottom = 520.0, 270.0, 34.0, 14.0, 14.0, 40.0
    x_max = _nice_ceiling(max(r.distance_km for r in rows))
    y_max = _nice_ceiling(max(r.cask for r in rows) * fx)

    def px(km: float) -> float:
        return left + km / x_max * (width - left - right)

    def py(inr: float) -> float:
        return top + (1 - inr / y_max) * (height - top - bottom)

    grid = ""
    for i in range(5):
        value = y_max * i / 4
        y = py(value)
        cls = "axis" if i == 0 else "grid"
        grid += (
            f'<line class="{cls}" x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}"/>'
            f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{value:g}</text>'
        )
    for i in range(5):
        km = x_max * i / 4
        # The last tick sits on the plot's right edge: anchor it so it is not cropped.
        anchor = "end" if i == 4 else "middle"
        grid += f'<text x="{px(km):.1f}" y="{height - 22}" text-anchor="{anchor}">{km:,.0f}</text>'
    grid += (
        f'<text class="lbl" x="{left}" y="{height - 4}">'
        "Sector length, km (horizontal) against INR per seat-km (vertical)</text>"
    )

    line = " ".join(f"{px(r.distance_km):.1f},{py(r.cask * fx):.1f}" for r in rows)
    points = ""
    for r in rows:
        cx, cy = px(r.distance_km), py(r.cask * fx)
        tip = _tip(
            r.market_id,
            f"INR {r.cask * fx:.2f} per seat-km",
            f"{r.distance_km:,.0f} km sector",
            f"of which fuel INR {r.fuel * fx:.2f}",
        )
        points += (
            f'<g {tip}><circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="4"/>'
            f'<circle class="hitpt" cx="{cx:.1f}" cy="{cy:.1f}" r="12"/></g>'
        )
    reference = next(r for r in rows if r.market_id == check.market_id)
    bx, by = px(reference.distance_km), py(check.benchmark_cask_inr)
    tip = _tip(
        "IndiGo FY2025",
        f"INR {check.benchmark_cask_inr:.2f} per seat-km",
        "published unit cost, low-cost carrier",
    )
    benchmark = (
        f'<g {tip}><circle class="ref" cx="{bx:.1f}" cy="{by:.1f}" r="5"/>'
        f'<circle class="hitpt" cx="{bx:.1f}" cy="{by:.1f}" r="12"/></g>'
        f'<text class="lbl" x="{bx + 9:.1f}" y="{by + 14:.1f}">IndiGo {check.benchmark_cask_inr:.2f}</text>'
    )
    first = rows[0]
    direct = (
        f'<text class="lbl" x="{px(first.distance_km) + 9:.1f}" y="{py(first.cask * fx) + 4:.1f}">'
        f"{_esc(first.market_id)} {first.cask * fx:.1f}</text>"
    )
    lo, hi = check.benchmark_fuel_cask_inr

    return f"""
<section id="unit-costs">
  <h2>Are the costs believable?</h2>
  <p class="note">A model whose unit costs are far from any real airline's produces
  numbers nobody should act on. This is the {_esc(check.type_code)}'s fully-allocated
  cost per seat-kilometre on every domestic sector, against the one large Indian
  operator that publishes unit costs. Short sectors cost far more per kilometre
  because every departure carries a landing, a turn and a maintenance cycle whatever
  the distance.</p>
  <div class="two">
    <div class="card plot">
      <svg viewBox="0 0 {width:.0f} {height:.0f}" role="img"
           aria-label="Cost per seat-kilometre by sector length">
        {grid}
        <polyline class="line" points="{line}"/>
        {points}{benchmark}{direct}
      </svg>
      <div class="legend"><span><i></i>Model, INR per seat-km</span>
      <span><i class="ref"></i>IndiGo, published</span></div>
    </div>
    <div class="card">
      <h3 style="margin-top:0">On a {_esc(check.market_id)}-length sector, at {check.seats} seats</h3>
      <div class="table-wrap" style="border:none"><table>
        <thead><tr><th></th><th class="num">Model</th><th class="num">IndiGo FY2025</th></tr></thead>
        <tbody>
          <tr><td>Cost per seat-km (INR)</td><td class="num">{check.model_cask_inr:.2f}</td>
              <td class="num">{check.benchmark_cask_inr:.2f}</td></tr>
          <tr><td>of which fuel</td><td class="num">{check.model_fuel_cask_inr:.2f}</td>
              <td class="num">{lo:.2f}&ndash;{hi:.2f}</td></tr>
          <tr><td>Revenue per seat-km</td><td class="num">{check.model_rask_inr:.2f}</td>
              <td class="num">{check.benchmark_rask_inr:.2f}</td></tr>
        </tbody>
      </table></div>
      <p class="note" style="font-size:13px;margin:12px 0 0">Compared at IndiGo's
      {check.seats}-seat layout, the model sits {check.cask_premium:+.0%} against a
      low-cost carrier. A full-service operator should sit above it; how far is a
      judgement, because Air India publishes no unit costs to check against. At the
      airline's own {check.own_layout_seats} seats the same sector costs INR
      {check.own_layout_cask_inr:.2f} per seat-km: fewer seats sharing the same trip.</p>
    </div>
  </div>
</section>"""


# -- route by route -----------------------------------------------------------


def _routes_section(plan: NetworkPlan, economics: dict[tuple[str, str], LegEconomics]) -> str:
    markets = {m.market_id: m for m in load_markets()}
    ranked = sorted(plan.market_plans, key=lambda p: -p.contribution_usd)
    served = [p for p in ranked if p.total_frequency > 0]
    peak = max((abs(p.contribution_usd) for p in served), default=1.0) or 1.0

    def row(p) -> str:
        market = markets.get(p.market_id)
        weekly = plan.weekly_frequencies
        mix = ", ".join(
            f"{_esc(t)}&times;{format_frequency(n, weekly=weekly)}"
            for t, n in sorted(p.frequencies.items())
        )
        flags = []
        if market is not None and market.strategic:
            flags.append(_chip("info", "strategic"))
        if market is not None and market.min_daily_freq > 0:
            flags.append(_chip("info", f"floor {market.min_daily_freq}"))
        stops = _stops_on(p, economics)
        if stops:
            flags.append(_chip("warning", f"stops at {'/'.join(stops)}"))
        cls = "loss" if p.contribution_usd < 0 else "gain"
        width = abs(p.contribution_usd) / peak * 50.0
        distance = f"{market_distance_km(market):,.0f}" if market is not None else ""
        return (
            f"<tr><td><b>{_esc(p.market_id)}</b> {' '.join(flags)}</td>"
            f'<td class="num">{distance}</td>'
            f'<td class="num">{format_frequency(p.total_frequency, weekly=weekly)}</td><td>{mix}</td>'
            f'<td class="num">{p.load_factor:.0%}</td>'
            f'<td class="num">{p.spilled_demand:,.0f}</td>'
            f'<td class="num">{p.cargo_kg / 1000:,.1f}</td>'
            f'<td style="min-width:120px"><div class="div">'
            f'<span class="{cls}" style="width:{width:.1f}%"></span></div></td>'
            f'<td class="num">{_esc(_usd(p.contribution_usd))}</td></tr>'
        )

    head = (
        '<thead><tr><th>Market</th><th class="num">km</th><th class="num">Frequency</th>'
        '<th>Fleet mix</th><th class="num">Load factor</th><th class="num">Spill/day</th>'
        '<th class="num">Cargo t/day</th><th></th><th class="num">Contribution/day</th></tr></thead>'
    )

    def table(entries) -> str:
        body = "".join(row(p) for p in entries)
        return f'<div class="table-wrap"><table>{head}<tbody>{body}</tbody></table></div>'

    losers = sorted((p for p in served if p.contribution_usd < 0), key=lambda p: p.contribution_usd)
    body = "<h3>Strongest routes</h3>" + table(served[:15])
    if losers:
        body += (
            "<h3>Routes that do not cover their own variable cost</h3>"
            '<p class="note" style="font-size:13px">Each is flown because a minimum-service '
            "floor requires it.</p>" + table(losers)
        )
    rest = [p for p in served[15:] if p.contribution_usd >= 0]
    if rest:
        body += (
            f"<details><summary>All {len(rest)} other routes</summary>"
            f'<div style="margin-top:10px">{table(rest)}</div></details>'
        )
    unserved = [p for p in ranked if p.total_frequency == 0]
    if unserved:
        names = ", ".join(_esc(p.market_id) for p in unserved)
        body += (
            f'<p class="note" style="margin-top:16px"><b>{len(unserved)} flyable market(s) '
            f"left unserved:</b> {names}</p>"
        )

    return f"""
<section id="routes">
  <h2>Route by route</h2>
  <p class="note">Contribution is revenue less the costs flying the route causes.
  Spill is demand the seats offered are expected to turn away.</p>
  {body}
</section>"""


def _feasibility_section(report: FeasibilityReport) -> str:
    verdict = "Operable" if report.is_feasible else "Not operable"
    chip = _chip("good" if report.is_feasible else "critical", verdict)
    notes = len(report.findings) - len(report.blockers) - len(report.warnings)
    detail = f"{len(report.blockers)} blocker(s), {len(report.warnings)} warning(s), {notes} note(s)"

    findings = sorted(
        report.findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.category, f.subject)
    )

    def item(f) -> str:
        return (
            f'<div class="finding"><div>{_chip(f.severity, f.severity)}</div>'
            f'<div><div class="subject">{_esc(f.subject)} '
            f'<span style="color:var(--muted);font-weight:400">&middot; {_esc(f.category)}</span></div>'
            f'<div class="detail">{_esc(f.detail)}</div></div></div>'
        )

    urgent = [f for f in findings if f.severity == "blocker"]
    rest = [f for f in findings if f.severity != "blocker"]
    body = "".join(item(f) for f in urgent)
    if rest:
        body += (
            f"<details{' open' if len(rest) <= 8 else ''}>"
            f"<summary>{len(rest)} warning(s) and note(s)</summary>"
            f'{"".join(item(f) for f in rest)}</details>'
        )
    if not findings:
        body = '<p class="note">No findings. The plan is operable as drawn.</p>'

    return f"""
<section id="feasibility">
  <h2>Can it be flown?</h2>
  <p class="note">Whether real airframes could fly this plan: utilisation headroom,
  maintenance load, slot allocations and fleet robustness. A blocker means the plan
  must go back to the optimiser.</p>
  <div class="card">
    <div class="verdict">{chip}<span style="color:var(--ink-2);font-size:13px">{_esc(detail)}</span></div>
    {body}
  </div>
</section>"""


# -- the document -------------------------------------------------------------


def render_report(
    plan: NetworkPlan,
    feasibility: FeasibilityReport,
    scenarios: list | None = None,
) -> str:
    """Build the full HTML document as a string."""
    params = load_params()
    economics = economics_for_plan(plan, params)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    month_name = MONTHS[plan.month - 1]
    results = scenarios or []

    sections = [
        ("summary", "Result", _summary_section(plan, economics, params)),
        ("unmet-floors", "Unmet floors", _unmet_floor_section(plan)),
        ("network", "Network", _map_section(plan, economics)),
        ("scenarios", "Scenarios", _scenario_section(results, plan)),
        ("constraints", "Constraints", _constraint_section(plan, feasibility)),
        ("unit-costs", "Unit costs", _unit_cost_section(plan)),
        ("routes", "Routes", _routes_section(plan, economics)),
        ("feasibility", "Feasibility", _feasibility_section(feasibility)),
    ]
    nav = "".join(f'<a href="#{anchor}">{_esc(label)}</a>' for anchor, label, body in sections if body)
    body = "".join(section for _, _, section in sections)
    notes = " &middot; ".join(_esc(n) for n in _model_notes(plan))
    # How sure the solver is of the answer, when it says.
    solved = f" Solved: {_esc(plan.solve_note)}." if plan.solve_note else ""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Air India network plan &mdash; {plan.as_of}</title>
<style>{STYLE}</style>
</head>
<body>
<div class="wrap">
<header>
  <div class="eyebrow">Network plan &middot; decision support</div>
  <h1>Air India network plan, {month_name} {plan.as_of.year}</h1>
  <p class="sub">Fleet as at {plan.as_of}, {month_name} demand and winds, scenario
  <b>{_esc(plan.scenario)}</b>. Built on: {notes}.{solved} Generated {generated}.</p>
  <nav>{nav}</nav>
</header>
{body}
<footer>
  <p><b>What these numbers are.</b> Every input is a public-source proxy: published
  schedules, traffic statistics, manufacturer data and the airline's fleet disclosures.
  Aircraft performance is checked against published fuel-burn figures and timetable
  block times, and unit costs against a published benchmark; demand, fares and cargo
  yields are estimates. The operating result leaves out overheads and anything outside
  the modelled markets, so it is not a profit forecast. Treat the ranking and direction
  of these results as the deliverable and the absolute figures as indicative until the
  model is rebuilt on the airline's own booking, revenue-accounting and engineering
  data. Land outlines: Natural Earth, public domain.</p>
</footer>
</div>
<div id="tip" role="tooltip"></div>
<script>{SCRIPT}</script>
</body>
</html>"""


def write_report(
    plan: NetworkPlan,
    feasibility: FeasibilityReport,
    scenarios: list | None,
    path: str | Path,
) -> Path:
    """Render and write the report, returning the path written."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(plan, feasibility, scenarios), encoding="utf-8")
    return out
