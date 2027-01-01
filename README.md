# Air India network optimiser (`anos`)

Decision support for Air India network planning: given the fleet the airline will
actually have on a date, decide **which markets to fly, how often, and with what**, to
maximise network contribution — then check the answer could survive contact with an
operations department.

This is the Phase 1–3 implementation of the planning brief: schedule design → fleet
assignment → tail-assignment feasibility → scenario engine. Crew rostering and
revenue management are deliberately out of scope; Air India already licenses systems
for both, and this model is designed to hand recommendations to them rather than
replace them.

---

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

```bash
.venv/bin/anos solve --date 2027-03-01
```

In VS Code: open the folder, pick `.venv/bin/python` as the interpreter, then use
**Run and Debug** (7 preconfigured launch targets) or **Terminal → Run Task**
(solve, feasibility, scenarios, report, tests, lint).

## Commands

| Command | What it does |
|---|---|
| `anos validate` | Cross-check the reference data for internal consistency |
| `anos fleet --date D` | Fleet availability on a date, after retrofit and maintenance downtime |
| `anos solve --date D` | Optimise the network; print route economics and fleet utilisation |
| `anos feasibility --date D` | Optimise, then check the plan can actually be flown |
| `anos scenarios --date D` | Stress the plan against the standard scenario suite |
| `anos report --date D` | Write a self-contained HTML report to `output/`: result, route map, scenarios, constraints, unit costs |
| `anos performance --market DEL-JFK` | What each type can lift on a sector, each way, in a given month |
| `anos performance --validate` | Check the physics against published fuel-burn and timetable figures |
| `anos unit-costs` | Cost per seat-km by stage length, against IndiGo's published unit costs |
| `anos backtest` | The frequencies the model chooses against Air India's published schedule |
| `anos figures` | Every figure this README quotes about the plan, measured in one run (`--hubs DEL,BOM` adds one-stop connections) |
| `anos develop` | What the idle fleet should fly: new routes and added frequency, with nothing cut (`--expected-value` decides on the exact expected value over each route's forecast spread; `--scenarios N` adds a scenario-based, optionally risk-averse plan; `--announced` starts from Air India's announced network, and `--known-on D` plans blind to later announcements and scores the plan against them) |

Useful flags: `--probabilistic` risk-adjusts delivery dates by programme confidence;
`--month N` applies a different month's seasonality (and winds) to the same fleet;
`--no-min-service` releases minimum service floors to expose their cost;
`--closures PAK,UKR,TIBET` chooses which airspace is closed (`none` for open skies);
`--classic` plans on the original flat model -- brochure range, placeholder costs,
ownership charged per hour flown -- instead of the models described below.

---

## How the model works

### 1. Fleet availability is a curve, not a number

Air India has roughly 190 aircraft in service against an order book of about 560, while
simultaneously running a cabin-retrofit programme that takes airframes out of service.
Treating "fleet size" as one number over-promises capacity in exactly the years the
airline is growing fastest.

`anos.data.fleet_timeline` answers: *on date D, how many type-T airframes can the plan
count on?*

```
nominal   = in-service at anchor + deliveries to date - retirements to date
available = nominal - retrofit downtime - heavy maintenance - unscheduled removals
```

Delivery dates are OEM **forecasts**, and both OEMs have already slipped dates on this
order book. `--probabilistic` blends each programme's nominal delivery curve with a
slipped one, weighted by a per-programme confidence in `data/fleet.yaml`. The 777X
sits at 0.45; the A320neo at 0.90.

**An aircraft's capacity is the hours a day it is in operation.** Utilisation is
quoted in block hours -- about 12 a day for an A320neo, 15 for an A350 -- but a round
trip takes two turnarounds as well as its flying, and both are charged to the
aircraft. So the capacity is counted the same way: the hours a day the aircraft is
flying *or* being turned round, which follows from its block utilisation, its turn
time and the length of sector it usually flies (16.5 hours for the A320neo, 17.6 for
the A350-900). On that basis an A320neo flies Delhi-Mumbai and back about three times
a day, as it does in practice.

### 2. Aircraft performance is physics, not a brochure number

A published range is one point on a curve, flown in still air by a factory-spec
aircraft. Planning on "brochure range x a safety factor" is how a model ends up
assigning an A321neo to Delhi-London -- which is what this one did until
`anos.performance` replaced the shortcut:

- **Mission model.** A Breguet-range model with the real mass limits -- MTOW, MZFW,
  tank capacity -- and regulatory reserves, giving the full payload-range diagram per
  type. Because burn is proportional to weight, carrying fuel costs fuel: a 14-hour
  sector burns far more per kilometre than a 2-hour one.
- **Winds.** A seasonal upper-wind climatology, integrated along the actual track. A
  sector is two different missions depending on direction and month.
- **Closed airspace.** Closures are polygons, and routes are the shortest path around
  them (a visibility graph). Pakistan's airspace has been closed to Indian carriers
  since April 2025; that is in the default closure set, alongside Ukraine and the
  Tibetan plateau.

Each type gets **one** fitted number -- its cruise range factor, solved so the model
reproduces the type's published design-range point. Everything else is then checked
against figures it was not fitted to (`anos performance --validate`):

| Check | Published source | Result |
|---|---|---|
| Fuel burn, 26 sector figures across 11 types | Manufacturer / trade-press tables | mean error 0.0%, mean absolute 6.5% |
| Block time, 14 sectors, both directions and seasons | Air India's 2026 timetable | mean error +0.4 min, mean absolute 16 min |

Delhi-New York westbound in January comes out at 17h34 against a published 17h30.
One network-wide in-service burn factor (1.03) and one schedule-padding factor (1.05)
were set against those same two tables; they are disclosed as such in
`data/aircraft_performance.yaml`, and the per-type scatter is the honest measure of
fit. The wind field is a parametric climatology, not a reanalysis extract.

What this buys the optimiser: eligibility and sellable seats come from the payload a
type can actually lift in the worse direction on a bad-wind day; block times match
what is published, so fleet hours are consumed at the right rate; fuel is the
mission's. A sector that needs seats blocked stays available with fewer seats to
sell, and the optimiser weighs that itself.

### 3. Costs are calibrated, and ownership is a fixed cost

**Ownership.** The fleet on a given date is a fact, and its leases are paid whether
an aircraft flies or sits. Charging ownership per hour flown -- as this model used
to -- makes the optimiser park aircraft whose flying would cover its real cost, and
double-counts scarcity that the fleet-hours constraint already prices. The optimiser
now maximises *contribution* (revenue less avoidable cost), and the plan reports an
*operating result* after paying for every airframe on the books, flown or idle.

**Inputs.** The original cost figures were placeholders. Against IndiGo's published
FY2025 unit costs -- the one clean public benchmark for Indian narrowbody flying --
they had crew at about twice and airport charges at two to three times what an
Indian operator pays, no maintenance cost at all, and domestic fuel under-priced.
The calibrated build-up (`cost_params.yaml`, `calibrated:`) charges maintenance by
hours and cycles, landing fees by weight, navigation by distance and weight, and
prices domestic and international fuel separately. `anos unit-costs` shows the
result:

| Delhi-Mumbai, A320neo, 86% load factor, at IndiGo's 186 seats | Model | IndiGo FY2025 |
|---|---|---|
| CASK (INR per seat-km) | 5.19 | 4.51 |
| Fuel CASK | 1.67 | 1.60-1.75 |
| RASK | 5.66 | 5.26 |

Compared at the same seat density, the model sits 15% above a low-cost carrier and
its fuel per seat-km falls inside the range IndiGo reports. That is a plausible
full-service premium, but it is a judgement: Air India publishes no unit costs to
check it against, and the inputs were chosen with this benchmark in view. At Air
India's own 164-seat layout the same sector costs INR 5.77 per seat-km -- the same
trip shared by fewer seats, which is what a premium cabin costs.

**The hold earns too.** How much freight a flight can carry is physics: the payload
left once the cabin is full, each direction, capped by hold volume after bags. A
787-9 to London carries about 13 tonnes each way; the same aircraft on a
payload-restricted sector carries none in the limiting direction. What fills that
space and at what yield (`data/cargo.yaml`) is a stated assumption at the order of
magnitude of published lane rates. Carrying it is charged handling and the fuel it
takes to lift it, from the mission model.

**Seats are the airline's, and they come in cabins.** Seat counts are Air India's
published layouts -- an A321neo is three classes and 188 seats, not the 220-plus of a
single-class low-cost operator. Each market's demand is split by the cabin it wants
to buy, and its blended fare is unpicked into cabin fares that blend back to it
exactly (Delhi-London: economy $465, business $1,858, first $3,252). A passenger who
cannot get their cabin may buy down to the next one at its fare, or occasionally be
upgraded at their own; the rest are lost. Those who move join the demand for the
cabin they move to and are seated on the same terms as its own passengers -- they do
not simply fill whatever seats it expected to fly empty. An aircraft then earns according to the
cabins it has, so which type flies a premium-heavy route is no longer just a question
of cost per seat. The demand shares and fare ratios are stated assumptions.

### 4. Demand responds to frequency

Frequency is a demand lever, not just a cost lever: a twice-daily market captures more
than twice what a daily one does, because time-sensitive travellers pick the airline
that can get them home. The effect saturates, is stronger in business-heavy markets,
and is damped where competitors will match the capacity.

**And it varies.** A forecast is a mean. Demand on any given day scatters around it,
and seats cannot be stockpiled: a quiet day's empty seats do not carry a busy day's
overflow. A model with point demand fills every aircraft it schedules -- this one
used to report load factors above 90%, with dozens of routes at exactly 100%.
Passengers carried are now the *expected* number on the seats offered, using the
standard airline spill model (`anos.forecast.spill`): capacity sized to the forecast
carries about 88% of it. The network settles in the mid 80s of percent with no
route at 100%, which is where real full-service networks run. The dispersion is a stated
assumption (a 30% coefficient of variation, the usual planning value), not measured
from bookings.

### 5. Fleet assignment is a MIP

```
maximise  Σ ( fare × passengers − passenger cost − cost of trips flown )

subject to  fleet capacity in aircraft-hours, by type
            range and airport compatibility
            passengers ≤ demand, and passengers ≤ seats offered
            minimum service floors
            per-airport departure slot allocations
```

Solved with OR-Tools CP-SAT. **Why it stays linear:** demand depends on frequency
non-linearly, which would normally make the objective non-convex. Because daily
frequency is a small integer, the model enumerates every feasible frequency level per
market as a one-hot set of booleans and reads demand straight off the curve — exact,
no linearisation error, and still a MIP. The 101-market network solves in under a
second.

**Frequency is planned in round trips a week.** Airlines fly thin routes three or
four times a week, not "daily or not at all". Each type on each market is a whole
number of weekly round trips, with a minimum pattern of three a week for any type
that flies a route; hours, slots, seats and passengers are daily averages of that
pattern. (`--classic` and the Python API default still plan in whole daily
frequencies.)

**Two formulations, each on the problem it suits.** The model is a few integer
decisions (how many round trips of each type on each market) on top of a large
continuous one (how many passengers are carried, and in which cabin). Constraint
programming (CP-SAT) searches over the passenger counts as integers: fine on the
plain model, slow once demand varies, and unable to close the gap once cabins make
the mix of types matter. So whenever demand varies, cabins are on or planning is
weekly, the fleet is decided by branch-and-cut instead and the plan is built from
its answer. Because demand rises with frequency along a concave curve, that
programme needs no frequency-level booleans at all: the curve's own chords pin
demand to it. Connections through a hub run in both. Rotation loops, fare
elasticity, interline sales and recapture onto a connection still run on CP-SAT
alone, on daily frequencies and the blended fare.

**Connections are passenger flows too.** With `anos solve --enable-connections --hubs
DEL,BOM` (or `anos figures --hubs DEL,BOM`) a market can also be sold one-stop through a hub, on two legs that are themselves markets -- Mumbai-London
through Delhi, say. A connecting passenger takes a seat on each leg, in its lowest
cabin, and joins the demand for that cabin on the same terms as its own passengers,
so a feeder flight earns from the people it carries onward. A market's nonstop and
one-stop passengers together cannot exceed its demand at its best schedule, and a
one-stop itinerary attracts at most 35% of the market's demand, a stated assumption.
Whether the two flights meet at the hub is not checked here; the CP-SAT bank
structure and the time-space solver are where timing lives.

**It says how sure it is, and it has a second way in when the first stalls.** Solve
times on this model are erratic with the open-source solvers: near-identical
instances take anywhere from four seconds to over half a minute, and on an earlier
version of the cabin model two of eight ran out the two-minute budget unproved --
because the solver was slow to find a good first answer, not because the bound was
weak. A good first answer can be had cheaply: solve the linear relaxation, then the
programme with every integer held next to its relaxed value, a far smaller search
that takes about three seconds and lands within 0.1% to 0.6% of the best answer
known.

That start is a fallback, not the first step, because measuring it said so. On eight
benchmark instances (the base case, one more Delhi slot, demand down 12% and up 10%,
each planned weekly and daily) HiGHS on its own proves all eight within 0.5%, in 4 to
35 seconds and 122 seconds in total; started from the relaxation's answer every time
it took 159, most of the difference on one instance. So HiGHS gets a plain first
run of up to 45 seconds; only if that has not proved its answer is the second start
found and SCIP given the rest of the budget from the better of the two. The plan
reports the gap actually proved rather than just "optimal".

**The model prices its own constraints.** The dual values of that programme's linear
relaxation say what one more unit of each exhausted resource would add: one more
daily departure slot at an airport, one more aircraft-hour of a type. `anos solve`
prints them, with each aircraft type's marginal value beside what it costs to own.
They are marginal values at the relaxed optimum -- a guide to which constraint to
work on, not a forecast of what a large purchase would earn.

**When a sector cannot be flown nonstop, it can stop.** A widebody that cannot lift a
commercial load over an ultra-long sector in one direction is routed through a
technical stop instead (`technical_stops` in `aircraft_performance.yaml`): two
sectors, each with its own payload limit, an hour and a quarter on the ground, a
second landing and maintenance cycle, and a crew change. It is chosen per direction,
so a flight can stop westbound against the wind and return nonstop.

**When floors cannot be met, the model says which.** A bare `INFEASIBLE` is useless
to a planner. If the minimum service floors cannot all be honoured, the solver
minimises the missing floor frequencies first (strategic markets protected ahead of
the rest), then maximises contribution without giving any of that back, and reports
each unmet floor with the reason.

### 6. Feasibility is a separate gate

The optimiser works in aggregate aircraft-hours, which is right for choosing types and
frequencies but will happily produce a plan no sequence of real tails can fly.
`anos.optimize.tail_feasibility` checks utilisation headroom, A-check load against
overnight ground time, slot allocations, fleet fragility, payload-range limits and
slot opportunity cost. Findings are graded **blocker / warning / info**.

### 7. Scenarios, because the assumptions are wrong

Each scenario mutates a *copy* of the inputs and re-solves. A scenario that cannot
meet the network's minimum service floors is not an error — it is the most important
result the suite produces, so those are re-solved with floors released and reported as
commitments at risk.

---

## What the model currently says

Running the shipped Tier-1 data for 1 March 2027 with the default closure set. Every
number in this section is printed by `anos figures` (the backtest's by `anos
backtest`); re-run them after changing the model or the data, because most of these
move.

| Per day | |
|---|---|
| Revenue | $20.2M |
| of which premium cabins | $5.5M (30% of passenger revenue) |
| of which belly cargo | $1.4M (about 1,380 t) |
| Variable cost | $13.5M |
| **Contribution** | **$6.7M** |
| Fleet ownership (fixed) | $4.26M |
| **Operating result, before overheads** | **$2.4M** |
| Load factor | 85.4% |

That is not a profit forecast. It excludes overheads and covers 101 markets rather
than the airline's whole network -- see the limitations below.

**Most of the realism took money out.** The original model reported $6.8M a day of
contribution with ownership already inside it; the comparable figure is now the $2.4M
operating result. Its top route had been five daily A321neos to Heathrow. Flying long
haul with aircraft that can do it, letting demand vary rather than filling every
seat, and counting the seats the airline actually has each lowered the answer;
cargo, technical stops, premium cabins and planning by the week raised it.

**The Pakistan closure is the largest single lever in the model.** Reopening it is
worth about $0.79M a day -- roughly $290M a year on this partial network, against the
~$600M a year Air India has stated publicly. The model reproduces how the airline
copes: the A350-900 flies Mumbai-New York and Delhi-Toronto nonstop with seats
blocked westbound and almost no cargo, while the 787s and the 777-300ER reach North
America only by landing at Copenhagen or Vienna to refuel -- mostly on the way out,
flying home nonstop, though the 777-300ER to Chicago stops in both directions and the
A350 from San Francisco stops on the way back. Eleven route-and-type pairs in the plan
use a stop. Without that option the Delhi-San Francisco service floor cannot be met
at all.

**Slots are not what holds the network back -- demand is.** Earlier versions of this
model said the opposite, on slot caps at Delhi and Mumbai that were guesses and turn
out to have been about three-quarters of what the airline already flies on these
routes. Capped instead at what it does fly (167 departures a day at Delhi, 94 at
Mumbai), the plan uses 140 and 77 of them and a further slot is worth nothing. What
stops the plan adding flights is that the next one does not cover its own variable
cost: Delhi-Mumbai is flown 123 times a week against the airline's 148.

**Narrowbodies are not scarce either.** The A321neo, the A350s and the 787s are used
in full, but the A320neo fleet runs at 42% of its hours and the 777-300ER at 26%. The
idle A320neo hours are not a finding about the airline: about 118 of its daily
departures from Delhi and Mumbai go to stations outside this model, and the aircraft
that fly them are in the model's fleet. The 777-300ER is different: a long-haul
round trip costs it $40,000 to $80,000 more than an A350-900, so the plan gives the
flying to the A350s and 787s wherever it can and leaves most of its largest type on
the ground. Every route it could fly would still cover its costs; there is simply not
enough long-haul demand in the model to need it.

**Connecting traffic closes the gap on the trunk, not everywhere.** The airline
flies about a fifth more departures from Delhi on these routes than the
point-to-point model thinks are worth flying. Selling one-stop itineraries through
Delhi and Mumbai as well (`anos figures --hubs DEL,BOM`) puts about 1,500 connecting
passengers each way a day on 22 markets -- Mumbai-London and Mumbai-New York through
Delhi, Bengaluru-London -- and takes Delhi-Mumbai from 123 flights a week to 150,
against the airline's 148. Delhi's departures rise from 140 to 149 of its 167, and
the operating result from $2.40M to $2.77M a day. But elsewhere the backtest gets
slightly worse with them (below): routes the model already over-flies get more. So
connections are an option, not the default, until the demand estimates behind them
are better.

**No aircraft already in the fleet is worth its ownership at the margin.** One more
A321neo would add about $3,000 a day against $13,000 to own; one more A350-900 about
$13,600 against $38,000. The one type the model wants more of is one it does not yet
have: an A321XLR would add about $40,500 a day against $15,000, on thin long-haul
routes the widebodies are too big for. These are shadow prices from the relaxation,
so read them as direction, not as a business case.

**The result is thin and highly geared.** Fuel up 25% or demand down 12% each take
about $1.3M a day -- more than half the operating result. A 12-month delivery slip
*improves* it by about $0.8M a day: with ownership a fixed cost, aircraft that arrive
into a network without the demand to fill them cost more to own than they add in
contribution. That is a statement about this model's demand estimates, not advice to
defer deliveries.

**Twenty-one routes do not cover their own variable cost.** All are short domestic
sectors with a service floor, flown at or within a flight a week of it, and the
largest loses $12k a day.

**Planning by the week is worth $0.14M a day.** Held to whole daily frequencies the
same model serves 90 markets and makes $2.26M a day; planned in round trips a week it
serves 93 and makes $2.40M. Seven routes fly less than daily: Bengaluru-San
Francisco, Delhi-Washington, Delhi-Gatwick, Delhi-Munich and Delhi-Zurich three
times a week, Mumbai-Newark four and Delhi-Melbourne six.

**One blended fare flatters the result.** Treating every seat as interchangeable puts
the operating result at $2.76M a day against $2.40M: an aircraft earns according to
the cabins it has, and they do not match the demand for them seat for seat. Cabins
also change which type suits a route -- sold at one fare, Delhi-Heathrow goes to the
A350-900 and the 777-300ER; with cabins some of it moves to the A350-1000 and its
first class.

**Read the totals, not the tail numbers.** The solver stops within 0.5% of the best
plan, and many different plans are that good. The totals above hold from one such
plan to the next; the detail does not. Across runs made while this document was
being written, Delhi-Heathrow's weekly split between the A350-900, A350-1000 and
777-300ER moved from 12, 8 and 3 to 15, 3 and 6, the routes flown less than daily
went from eight to seven and the loss-making routes from 22 to 21, with nothing in
the model changed but the order the solver's stages run in. The backtest's
unbounded run lands within one daily flight on 18 routes in some runs and 19 in
others for the same reason.

---

## What should the idle aircraft fly?

The default plan leaves most A320neos and 777-300ERs on the ground, and the question
that follows is not "which routes to cut" but "what to add". `anos develop` answers
it with three steps and one rule: **no existing route is dropped or flown less than
the plan already flies it.**

**1. Demand for routes the airline does not fly.** A gravity model -- the standard
tool for city pairs with no history -- is fitted to the 101 markets in the data:

```
log demand = constant + effect(origin) + effect(destination)
             + b · log distance + c · international
```

Each airport's effect is what it contributes across the markets it appears in. Most
airports appear in only one or two, so the effects are shrunk towards zero (ridge
regression) by an amount chosen by leaving each market out in turn and predicting it
from the rest. That leave-one-out error is the number to remember: a prediction is
typically off by a factor of 1.6 either way (R² 0.85 in sample). Fares are fitted
the same way on distance and whether the sector crosses a border (typically off by
a factor of 1.2). The model is fitted to Air India's *addressable* demand, not the
whole market, so it predicts what the airline could carry, which is what the
optimiser needs.

**2. Candidates.** Every pair of airports already in `airports.csv` that is not yet
a market, with an Indian end, a sector over 300 km and predicted demand of at least
80 a day each way: 120 of them, offered with no service floor. Schedule
sensitivity, competition and seasonality are borrowed from existing markets of the
same kind.

**3. The plan.** The network is re-solved with the candidates added and every
existing route held at least at its planned frequency. Slots, fleet hours, range,
payload, cabins and cargo all still bind. Then it is solved again with every new
route winning only 60% of its predicted demand, as a new route does in its first
year; routes opened in both runs are marked robust.

| Per day | Today | With new routes | New routes at 60% of demand |
|---|---|---|---|
| Operating result | $2.40M | $5.73M | $3.53M |
| Markets served | 93 | 171 | 138 |
| Load factor | 85.4% | 81.5% | 79.1% |
| A320neo hours used | 42% | 99% | 78% |
| 777-300ER hours used | 26% | 98% | 30% |
| Mumbai departures, of 94 | 77 | 94 | 93 |

**Where the idle narrowbodies go: the Gulf and South-East Asia from secondary
cities.** Of 78 routes opened, the 41 that survive the 60% test are almost all of
one kind: Kolkata, Pune, Guwahati, Ahmedabad, Patna, Goa, Lucknow, Srinagar and
Kochi to Dubai, Doha, Abu Dhabi and Singapore, plus Mumbai-Hong Kong, Hyderabad-
Singapore and Bengaluru-Doha. Kolkata-Dubai alone is worth about $280k a day; the
top ten about $1.3M between them. New domestic routes also open (Kolkata to Chennai,
Hyderabad and Kochi; Ahmedabad-Bengaluru; Bengaluru-Pune) but they are thin at
these fares -- a few thousand dollars a day each -- and are the first to go when
demand is discounted.

**The 777-300ERs find long-haul work only on the optimistic demand.** Mumbai-Paris,
Mumbai-San Francisco, Bengaluru-New York, Mumbai-Sydney, Mumbai-Chicago, Kolkata-
London and Hyderabad-London open at three a week and put the whole 777-300ER fleet
to work; at 60% of predicted demand none of them survives and the type falls back
to 30%. On this evidence the widebodies' idle hours are a demand question that
gravity-model estimates cannot settle, and the narrowbodies' are not.

**What to add to the fleet, once the new routes are flown.** With the idle hours
used, the aircraft worth adding are long-haul: an A321XLR would earn about $50k a
day against $15k of ownership, a 787-8 $20k against $24k, a 787-9 $26k against
$34k, an A350-1000 $38k against $45k. Another narrowbody still is not: one more
A321neo adds about $3k a day against $13k, because Mumbai's slots are now full and
the new routes have absorbed the demand the model can see. The long-haul types are
close enough that better demand data for the new long-haul routes would decide
them.

**How far to trust it.** The demand estimates are the weak point: a factor of 1.6
either way on each route, no competitor response on the new routes (competition is
set to the regional average), no connecting feed to or from them, and only airports
the model already knows. The robust list and the cautious column are the answer to
read; the $5.73M is what the model says if every estimate is right, which they will
not all be.

### Demand from what was actually flown

The gravity model above learns every airport's pull from the one or two markets it
appears in, and those markets' demand figures are themselves estimates. Since then
it has been replaced (`anos develop --demand-model traffic`, the default) by a model
that starts from what was actually flown, in two parts:

**Market size.** DGCA publishes passengers on every scheduled city pair, all
airlines, domestic monthly and international quarterly
(`data/validation/dgca_city_pairs.csv`, 2024 and 2025). Where any airline flies the
pair, that is its size. Where none does, a gravity model fitted to the 524 pairs
carrying at least 30 passengers a day each way supplies it, estimated by Poisson
pseudo-maximum likelihood (Santos Silva and Tenreyro, 2006), the standard for
gravity equations.

**The airline's share of it,** regressed on the kind of market, whether one end is
a hub, the market's size and the distance, and fitted to the airline's own markets.

Scored on the airline's own markets, left out one at a time and one airport at a
time (`anos.planning.demand_model.compare_with_gravity`):

| | Gravity on the airline's markets | DGCA size x share |
|---|---|---|
| A market it has not seen | off by x1.57 | **x1.37** |
| Every market at an airport it has not seen | x2.03 | **x1.38** |
| Truth inside its own 80% interval | 75% | 76% |
| An airport it has no data for at all | average guess | from DGCA traffic |

**What it found in the inputs.** Domestically, the airline's demand figures come to
12-60% of what flies each pair, as they should. On long haul they come to *more*
than everyone carries: Delhi-San Francisco is planned at 430 a day each way against
277 flown nonstop in 2025, Delhi-Washington at 290 against 76. That is not a
contradiction. DGCA counts only nonstop passengers, and most India-North America
travellers connect through the Gulf or Europe; the demand figures are the whole
city-pair market. The share model takes this as information, and it is the main
reason new long-haul routes come out so uncertain: their market has to be estimated
from a gravity model off by a factor of two, and their "share" is a multiple, not a
fraction. 2025 was also disrupted -- the June crash, the Pakistan closure, Tel Aviv
suspended -- which is why both years are averaged.

**What it changed.** Kolkata-Dubai fell from 552 a day each way to 282: the old
model had the airline carrying as many passengers as fly the route today on every
airline together. Routes from airports the model could not see before entered the
list on DGCA's evidence: Delhi-Bagdogra, Delhi-Ranchi, Delhi-Amritsar, Kozhikode-
Dubai, Thiruvananthapuram-Abu Dhabi, Tiruchirappalli-Singapore. Twenty-four Indian
airports were added for this (coordinates from OurAirports), and the coarse
closed-airspace outlines were corrected where they had put Amritsar and Jammu
inside Pakistan and Leh inside Tibet (no existing route's fuel or block time moved
by more than 0.04%).

**Re-planned on it** (`anos develop --expected-value`, full network, scored on 30
fresh scenarios drawn from this model):

| Plan made | Expected result a day | Worst fifth | Against the point forecast |
|---|---|---|---|
| On the point forecast | $5.99M | $5.32M | -- |
| On 60% of the forecast | $5.35M | $4.94M | −$0.64M ± 0.04M |
| **On the exact expected value** | **$6.10M** | **$5.42M** | **+$0.11M ± 0.03M** |

The idle narrowbodies go overwhelmingly to the Gulf and South-East Asia from South
and secondary Indian cities -- Kochi, Chennai, Bengaluru, Hyderabad, Kozhikode and
Thiruvananthapuram to Abu Dhabi, Dubai, Doha and Jeddah; Tiruchirappalli, Chennai,
Hyderabad and Kochi to Singapore and Kuala Lumpur; Mumbai to Hong Kong and Riyadh --
nearly all covering their costs in every one of the 30 scenarios. New long-haul from
Mumbai, Bengaluru and Kolkata (Sydney, Haneda, Birmingham, London, Toronto) does so
in only about half. Every aircraft type ends up fully used; Mumbai's slots run out,
and one more is worth $14,200 a day; the A321XLR is the one type worth buying.

**Read this against the airline group, not the airline.** DGCA's market sizes
include every carrier, Air India Express among them, and many of these routes --
Kerala and Tamil Nadu to the Gulf, Tiruchirappalli-Singapore -- are Air India
Express's today. The model plans Air India alone, so where its sister airline
already flies a route, part of what it finds is traffic the group already carries.
Planning the two airlines together is the next step for this question.

### Deciding under the uncertainty, not after it

A 60% haircut is a blunt way to handle a forecast that is off by a factor of 1.6: it
shrinks every route by the same amount, whether the model knows its airports well or
has seen them once. `anos develop --expected-value` replaces it, and
`--scenarios N` adds a risk-aware version. Four pieces:

**1. The demand model's own posterior.** Ridge regression is the Gaussian prior
`effect ~ N(0, σ²/λ)` on the airport effects, so the fitted coefficients have a
closed-form posterior `N(β̂, σ²(XᵀX + Λ)⁻¹)`. A new route's log demand then has a
predictive distribution whose spread is the residual scatter plus the uncertainty
in the coefficients it uses -- wider for an airport seen once than for Delhi. It is
calibrated: averaged over the known markets, the predicted spread (0.41 in log
terms) is close to the error actually made on each when it is left out (0.45).

**2. The exact expected value, with no sampling.** With connections off, each
route's passengers depend only on its own seats and demand, so a plan's expected
contribution is the sum over routes of each route's expected contribution, and that
depends only on the route's own forecast distribution. So the expected-value
problem is solved exactly, at the size of the ordinary model: each new route's
demand is its forecast mean, and its spill curve integrates over its own predictive
spread as well as day-to-day variation (`expected_carried_uncertain`, Gauss-Hermite
quadrature; it matches a 20,000-draw Monte Carlo to within 1%). A route the model is
unsure of carries less per seat on average, so it is sized more cautiously --
by exactly as much as its uncertainty warrants, no more.

**3. Scenarios and a risk measure.** For the bad cases, scenarios are drawn from the
posterior: each is one draw of the whole coefficient vector plus each route's own
residual, so routes sharing an airport rise and fall together (two Guwahati routes
correlate at about 0.3). The fleet is then decided once across them in a two-stage
stochastic programme -- frequencies first, passengers, cabins and connections per
scenario -- optionally maximising `(1 − r)·mean + r·CVaR₂₀%` in Rockafellar and
Uryasev's linear form. The solve starts from the point-forecast plan, so whatever it
manages in its time budget, it never hands back anything worse.

**4. Scored out of sample, in pairs.** Every plan is scored on 30 fresh scenarios
that no plan was made on, and plans are compared scenario by scenario, so the
difference comes with its own standard error.

Full network, 1 March 2027, 120 candidate routes:

| Plan made | Expected result a day | Worst fifth | Against the point forecast |
|---|---|---|---|
| On the point forecast | $5.62M | $5.12M | -- |
| On 60% of the forecast | $4.92M | $4.63M | −$0.70M ± 0.04M; worse in 30 of 30 scenarios |
| Across 10 sampled scenarios | $5.45M | $4.92M | −$0.17M (same 30 scenarios, separate run) |
| **On the exact expected value** | **$5.66M** | $5.10M | **+$0.035M ± 0.015M; better in 21 of 30** |

Three findings, in order of how much they matter:

- **The flat haircut is the expensive mistake.** It costs $0.70M a day -- about
  $260M a year -- against simply planning on the forecast, and it is worse in every
  one of the 30 scenarios. Being cautious by cutting every new route alike throws
  away routes that are near-certain winners.
- **Sampled scenarios overfit.** With only ten draws for 120 uncertain routes, the
  solver keeps the routes that happened to draw high and drops those that drew low,
  and the plan does $0.17M a day worse than the plain forecast on fresh scenarios.
  This is the optimizer's curse, and why the exact expected value -- which samples
  nothing -- is the method to use.
- **The exact expected value is the best plan, by a small, real margin:** $0.035M
  a day (about $13M a year), 2.3 standard errors, better in 21 of 30 scenarios. The
  point forecast was already close because most of what it opens -- the Gulf and
  South-East Asia from secondary cities -- covers its costs in nearly every scenario.

**Confidence by route** is the most useful output for a decision: the share of the
30 scenarios in which each new route covers its own cost. Kolkata-Dubai, Kolkata-
Singapore, Bengaluru-Doha, Hyderabad-Singapore and most of the Gulf routes do so in
all 30; Mumbai-Hong Kong in 28; Mumbai-Paris in 25; Mumbai-Sydney in 22; Bengaluru-
New York in 19; several new domestic routes in only 16 to 20.

### How this compares with published work

The pieces are standard. What is new here, as far as the work below shows, is
putting them together for this question:

- [Grosche, Rothlauf & Heinzl (2007)](https://download.uni-mainz.de/fb03-wi-isym/publikationen/franz/2007-gravity-model.pdf)
  estimate demand for unserved city pairs from population, income and distance, as
  a point estimate of the whole market. This model estimates one airline's
  addressable demand, and carries the estimate's uncertainty forward as a
  calibrated distribution rather than dropping it.
- [Listes & Dekker (2005)](https://trid.trb.org/View/759922) and
  [Repko & Lopes dos Santos (2017)](https://research.tudelft.nl/en/publications/scenario-tree-airline-fleet-planning-for-demand-uncertainty)
  decide fleet composition across demand scenarios, but the scenarios are assumed,
  not estimated, and fleet is the only decision.
- [Şafak, Çavuş & Aktürk (2022)](https://ideas.repec.org/a/eee/transb/v158y2022icp78-101.html)
  is the closest: a two-stage stochastic programme that expands an existing schedule
  with new flights, using the existing fleet or a leased aircraft. It is richer than
  this model in two ways -- demand depends on departure time, and it is solved
  exactly by decomposition -- but its demand distributions are assumed, it optimises
  the expectation only, and it is not validated out of sample.
- [Sherali et al. (2010)](https://vtechworks.lib.vt.edu/handle/10919/25832)
  integrate schedule design and fleet assignment with itinerary demand by fare
  class, deterministically.

So this model's contribution is narrow and specific: demand uncertainty
**estimated from the data** and calibrated; an **exact expected-value** formulation
for route selection that needs no sampling; risk handled by CVaR when wanted;
plans **compared out of sample, in pairs**; and the airline's constraints -- nothing
cut, slots, range and payload, cabins, cargo, weekly patterns -- all binding at
once. It is weaker than the best published work where those are strongest: no
departure-time choice, no hub-bank timing, no competitor response, no exact
decomposition for very large scenario sets, and demand for airports the data does
not contain cannot be estimated at all.

---

## Does it fly what the airline flies?

`anos backtest` compares the frequencies the model chooses with the ones Air
India published for 2026, on the 26 routes for which a figure could be found
(`data/validation/published_frequencies.csv`).

| Run | Mean abs. error (daily flights) | Bias | Correlation | Within one daily flight |
|---|---|---|---|---|
| As planned (floors and caps in place) | 0.87 | +0.27 | 0.95 | 22 of 26 |
| Economics only (floors released) | 0.92 | +0.27 | 0.95 | 22 of 26 |
| **Unbounded (floors off, caps doubled)** | **1.04** | **+0.46** | **0.95** | **19 of 26** |
| Naive: middle of each market's range | 1.09 | +0.29 | 0.91 | 19 of 26 |

**Read the first two rows with suspicion.** Every market in `markets.csv` carries a
minimum and maximum daily frequency, and those ranges were drawn from public
schedules. A "model" that just picks the middle of each range fits almost as well as
the optimiser does, so most of that agreement is the inputs agreeing with themselves.

**The unbounded row is the test.** With floors released and every cap doubled, only
demand, fares, costs, the fleet and the slot allocations decide the answer -- and the
model still lands within one daily flight on 19 of 26 routes. That is the same count
as the naive midpoint; the model is a little better on mean error (1.04 against 1.09)
and on correlation (0.95 against 0.91), and it over-flies on average, by half a
flight a day. The sample is small and the routes in it are ones where the airline's
choice is close to forced. (The slot caps at Delhi and Mumbai are themselves the sum
of those midpoints, so even this run knows how many departures the airline has at its
hubs -- though with slack at both, 139 of 167 and 76 of 94 used, they do not steer
it.)

**Where it misses is informative.** On the trunk it is close: Delhi-Mumbai 138 times
a week against a published 148. It over-flies Delhi-Dubai (54 a week against 28),
Delhi-Seoul (21 against 6), Mumbai-Bengaluru (78 against 49) and Delhi-Kolkata (49
against 35), where the demand estimates look generous. And it declines thin European
routes the airline does serve a few times a week (Copenhagen, Milan, Birmingham).
That is not for want of a way to fly them -- the model plans by the week and flies
other routes three or four times -- but because on its demand and cost estimates
those three do not cover their costs at any frequency.

**It also asks whether the fleet could fly the airline's schedule at all.** Taking
each modelled route at its published frequency, or the middle of its range, that
schedule needs 79% of the narrowbody hours the model has for October 2026 and 102%
of the widebody hours. The airline flies it, and more besides, so the check is on
the model: the narrowbody figure leaves about a fifth of the hours for the stations
outside it, and the widebody figure says its long-haul fleet is, if anything, still
slightly short -- in a year the airline cut long haul for want of capacity. This is
the check that exposed the capacity error listed under the corrections below.

**With connections the trunk fits and the rest does not.** Selling one-stop
itineraries through Delhi and Mumbai as well takes Delhi-Mumbai to 157 a week against
the published 148 and lifts the correlation to 0.96 in every run. But it adds flying
where the model already over-flies: the mean error rises to 0.93 as planned (from
0.87) and 1.10 unbounded (from 1.04), and the bias roughly doubles, to +0.53 and
+0.75.

The published figures are from 2026 and the comparison is run for October 2026. In
summer 2026 the airline temporarily cut much of its long-haul network, citing fuel
prices and airspace restrictions; the figures used are the planned frequencies it
returned to.

## Against what Air India announced

On 24 December 2026 Air India announced it would more than double international
flying from Mumbai: 14 new destinations by 10 April 2027, four more by September,
and more London, Newark and Dhaka -- 21 route changes in all, put down to the closure
of Pakistan's airspace, Mumbai's position for westbound flying and about a dozen
widebodies arriving in 2027, with nothing taken from Delhi. That is a test nobody set
up: the model had planned the same question before the announcement existed.

**What it took to make the test fair.** `data/announced_schedule.csv` records the
airline's 2026 announcements route by route -- 53 rows, each with its source: the
Mumbai expansion, all Mumbai-New York flights on new B787-9s, Mumbai-Tokyo Haneda,
Delhi-Hanoi, Delhi-Osaka, Delhi-Sydney to 11 a week, Mumbai-Toronto for the winter,
and the routes it stopped (Delhi-Chicago, -Washington, -Vienna, -Copenhagen,
-Birmingham; Mumbai- and Bengaluru-San Francisco). `anos develop --announced` plans
from that network instead of the model's own re-plan of `markets.csv`: routes with a
published frequency are pinned to it, suspended ones dropped, and announced routes
not in `markets.csv` added with demand from the DGCA model. `--known-on DATE` counts
only what was announced by then and sets the plan against everything announced
after. Eight airports were added for the destinations (Manchester, Johannesburg,
Manila, Phuket, Bali, Hanoi, Ho Chi Minh City, Osaka), the DGCA extract rebuilt for
them (`scripts/extract_dgca_city_pairs.py`, which reproduces the earlier extract
exactly), and three faults the first comparison exposed were fixed:

| Fault | Effect | Fix |
|---|---|---|
| Candidate routes were the 120 with the most passengers | Domestic routes the optimiser always turned down filled the list; Dhaka ranked 147th and Kathmandu 301st, never offered | Ranked by revenue per hour of aircraft time, the resource the plan runs out of; all of the airline's new Mumbai destinations but Ho Chi Minh City are now offered |
| A service flown only briefly was taken for the market | Mumbai-Melbourne (90 a day in 2024, 24 in 2025) came out at 57 a day, smaller than Mumbai-Sydney that nobody flies | A pair not flown steadily both years is sized at the larger of its best year and the gravity estimate (226 of 748 pairs); out-of-sample error unchanged (x1.36, x1.38) |
| The fleet had widebodies the airline will not have | 19 direct-order A350-900s were due through 2027; the airline's 2027 deliveries are eight A350-1000s and five B787-9s. April 2027 had 65.8 flyable widebodies; it is 57.7 | Orders re-timed to the airline's guidance: 66 widebodies at the end of 2026, 78 at the end of 2027 |

**The blind test.** Planned for 30 September 2027 on what was known by 23 December,
with the hub slots the airline went on to use (the question is where to fly, not how
much), on the exact expected value (`anos develop --date 2027-09-30 --announced
--known-on 2026-12-23 --expected-value`):

| Agrees (15) | announced | planned | | Differs (6) | announced | planned |
|---|---|---|---|---|---|---|
| London | 14 -> 21 | 21 | | Amsterdam | 7 | 3 |
| Dhaka | 7 -> 14 | 14 | | Newark | 3 -> 7 | 3 |
| Paris | 7 | 4 | | Melbourne | 7 | 0 |
| Hong Kong | 7 | 21 | | Sydney | 7 | 0 |
| Kuala Lumpur | 14 | 20 | | Zurich | 4 | 0 |
| Tel Aviv | 5 | 14 | | Ho Chi Minh City | 7 | not offered |
| Manila | 7 | 21 | | | | |
| Phuket, Kathmandu | 14, 14 | 14, 14 | | | | |
| Bali, Hanoi | 7, 7 | 14, 14 | | | | |
| Manchester, Johannesburg | 5, 4 | 6, 6 | | | | |
| Munich, Milan | 5, 4 | 3, 3 | | | | |

(Round trips a week; "agrees" means the plan moved the route the airline's way by at
least half as far.) Against the first comparison, made before these changes -- 9 of
the 14 routes it could judge, with 7 destinations missing altogether -- this is 15 of
21, every one of them now judged. Two patterns remain. Where the airline puts a
widebody on a 4,000-5,000 km route daily (Hong Kong, Manila, Tel Aviv), the model
flies a narrowbody two or three times as often: its widebodies are fully used, and
its spare hours are A320neos. And it still declines Melbourne, Sydney and Zurich.
It also wanted Mumbai routes the airline did not announce: Riyadh, Seoul, Tokyo
Narita beside Haneda, Osaka, Vienna, Copenhagen and Birmingham.

**Why it still declines Melbourne, Sydney and Zurich -- and a correction.** After the
first comparison the model's frequency curve was named as the main cause: demand is
quoted at twice daily and falls almost in proportion below it, so Zurich four times a
week was credited with 38% of its forecast. That curve is not simply wrong. It
matches the airline's own Mumbai-New York JFK: at seven a week it expects 275
passengers a day each way, and DGCA counted 236 flown in 2025. What the model lacks
is the reason a hub airline flies these routes: passengers connecting at Mumbai --
from Dhaka and Kathmandu to Europe, from Europe to Australia. Route development
counts only passengers starting or ending in Mumbai. Forced in at the airline's
frequencies, Zurich and Melbourne each cover their own costs and displace routes
worth more; with connecting demand they might not.

**The forward plan: everything announced, then the idle fleet.** Starting from the
network as announced for 30 September 2027, Mumbai expansion included (`anos develop
--date 2027-09-30 --announced --expected-value`):

| Per day | As announced | With new routes (expected value) |
|---|---|---|
| Operating result | $2.91M | $8.93M (worst fifth of scenarios $8.15M) |
| A320neo hours used | 28% | 100% |
| B737 MAX 8 hours used | 32% | 98% |
| B777-300ER hours used | 45% | 100% |
| Markets served | 96 | 192 |

The 96 new routes are mostly narrowbody flying to the Gulf and South-East Asia from
South Indian and secondary cities (Kochi, Chennai, Hyderabad, Bengaluru, Kozhikode
and Tiruchirappalli to Abu Dhabi, Doha, Jeddah, Singapore and Kuala Lumpur), plus
Delhi-Manila, Delhi-Phuket and Delhi-Ho Chi Minh City, and Delhi-Johannesburg and
Delhi-Manchester on widebodies. It would also fly more of what the airline
announced: Mumbai-Hong Kong and -Manila to three a day, Tel Aviv to two, Delhi-JFK to
two. With the fleet re-timed, every widebody type is now worth buying -- one more
B787-9 earns $56.8k a day against $34k of ownership, an A350-1000 $69.7k against $45k
-- as is the A321XLR ($75.8k against $15k). The expected-value plan beats the point
forecast by $0.05M a day (standard error $0.02M); planning on 60% of demand loses
$0.94M a day.

**Read the size of that jump with care.** Most of the $6M a day comes from
narrowbodies the model has idle: `markets.csv` holds about two-thirds of the
airline's domestic flying at Delhi and half at Mumbai, so "as announced" leaves
A320neos standing that in reality fly routes the model does not have; and the
narrowbody order book it counts is shared with Air India Express, which already flies
many of these Gulf routes. The ranking of routes is the result; the total is not.

---

## Data

Everything in `data/` is a **Tier-1 public-source proxy**, not a system of record:

| File | Contents | Source |
|---|---|---|
| `fleet.yaml` | In-service fleet, order book, retirements, retrofits | Air India monthly fleet disclosure, OEM order books |
| `aircraft_types.yaml` | Seats, range, burn, turn times, maintenance intervals | Manufacturer specs, published maintenance benchmarks |
| `airports.csv` | 91 airports with coordinates, slot caps, curfews | Published airport data; Delhi and Mumbai slot caps from the airline's scheduled departures (see the file's header); the 32 added for route development and the airline's announcements from OurAirports (public domain) |
| `announced_schedule.csv` | Air India's 2026 route announcements: frequency, aircraft, dates, one source each | Air India press releases as reported by the trade press (Live from a Lounge, One Mile at a Time, Aviation A2Z, Sydney Airport, Vol de Luxe) |
| `markets.csv` | 101 O&D markets with demand, fare and competition estimates | DGCA traffic statistics, published schedules, fare sampling |
| `cost_params.yaml` | Fuel, charges, demand behaviour, solver settings | ATF notifications, published tariff schedules |
| `aircraft_performance.yaml` | Mass limits, tank capacity, design-range points, mission policy | Manufacturer airport-planning data and type pages |
| `winds.yaml` | Seasonal upper-wind climatology | Parametric; shaped to standard reanalysis atlases |
| `airspace.yaml` | Closed-airspace polygons and their default state | NOTAM-reported closures; coarse FIR outlines |
| `cargo.yaml` | Hold volumes, cargo yields by region, fill and handling | Manufacturer hold volumes; yields are stated assumptions |
| `geo/land_110m.json` | Simplified land outlines for the report's route map | Natural Earth 1:110m, public domain |
| `validation/*.csv` | Published fuel-burn, timetable, frequency and airport-departure figures the model is checked against | Trade-press fuel tables; Air India's 2026 timetable, schedule announcements and press notes; Network Thoughts' schedule counts |
| `validation/dgca_city_pairs.csv` | Passengers flown on every scheduled city pair between the model's airports, all airlines, 2024 and 2025 | DGCA monthly domestic and quarterly international statistics, via [india-aviation-traffic](https://github.com/Vonter/india-aviation-traffic); **ODbL v1.0**, and this extract is too |

**Treat the ranking and the direction of results as the deliverable. Treat the absolute
dollar figures as indicative** until the model is rebuilt on Air India's own PSS/GDS
bookings, revenue accounting and engineering data.

Before using any absolute number, re-pull Air India's own monthly fleet PDF — the
figures here move every month.

---

## Corrections to earlier output

These errors were found and fixed. If you kept numbers from earlier runs, these are
the ones to discard:

- **The fleet had about eight widebodies too many in 2027.** `fleet.yaml` delivered
  19 direct-order A350-900s by the end of 2027; Air India's announced 2027 deliveries
  are eight A350-1000s and five B787-9s, and no A350-900. Every plan for 2027 had
  more long-haul capacity than the airline will -- 65.8 flyable widebodies in April
  2027 where there will be about 57.7. Route development and fleet-purchase answers
  for 2027 from before January 2027 should be rerun.
- **The frequency curve was blamed for the Melbourne and Zurich misses too quickly.**
  See "Against what Air India announced": it matches the airline's own New York
  traffic; the missing piece is connecting demand on new routes.

- **Seat counts were generic, not Air India's.** The A321neo was planned at 222
  seats (it is 188), the A320neo at 180 (164), the A350-1000 at 395 (about 325).
  Every result that depended on narrowbody or A350-1000 capacity was overstated.

- **Aircraft were less productive than they are -- narrowbodies by over a quarter.**
  A round trip was charged its flying time and two turnarounds, against a daily
  budget that counted flying time only. An A320neo could manage two Delhi-Mumbai
  round trips a day (it flies three), and for October 2026 the airline's own schedule
  on the modelled routes needed 109% of the narrowbody hours the model had and 120%
  of the widebody hours (now 79% and 102%; `anos backtest` prints the check). Capacity is now
  the hours a day an aircraft is in operation, the same hours a round trip is charged
  in. It added $0.13M a day to the operating result and one market, and took
  Delhi-Mumbai in the backtest from 116-122 flights a week to 138, against a
  published 148. In the original cost model a trip's share of ownership was
  overstated in the same proportion.
- **Slots were reported as the binding constraint. They are not.** The slot caps at
  Delhi and Mumbai (120 and 72 departures a day) were unsourced, and about
  three-quarters of what the airline flies on the modelled routes: Air India's own
  figure is 180 domestic departures a day at Delhi alone. At caps that match its
  flying (167 and 94) neither hub is full. The slot values quoted before ($3,800 to
  $5,500 a day at Delhi), the conclusion that slots rather than aircraft held the
  network back, and the explanation given for the delivery-slip result all came from
  those caps. The operating result itself moved by only $0.05M a day.
- **Under the cabin model, over-demanded routes flew exactly full.** Passengers who
  could not get their cabin were allowed to take every seat another cabin expected to
  fly empty, so Delhi-Mumbai showed a 100% load factor even though demand varies from
  day to day. They are now seated on the same terms as the cabin's own demand. On
  the current model that took $0.17M a day off contribution (2.6%), lowered the
  network load factor from 88% to 86%, and cut the value of one more Delhi slot from
  $5,600 a day to $3,800.
- **`anos expansion-plan` charged each candidate aircraft for its ownership twice**
  -- once per hour flown inside the route costs, then again in full when evaluating
  the order. Every order NPV it produced was biased against buying. Expansion
  planning now always treats ownership as fixed, so it is counted once.
- **`anos compare` overstated the benefit of rotation loops.** A loop's cost and
  aircraft-hours were left out of the plan totals, so the reported contribution
  exceeded the objective the solver had actually reached -- by $1.3M a day in one
  test case. The totals now reconcile with the objective.

---

## Known limitations

These are real and worth understanding before anyone quotes a number from this model.

**Connecting traffic is an option, and its demand is an assumption.** One-stop
itineraries through Delhi and Mumbai can be sold (`--hubs`), but only between cities
that are already markets in the model, at a capture rate that is a stated assumption
(35% of the market's demand), and without checking that the flights meet at the hub.
Air India's hubs also feed passengers from cities this model does not have at all;
that needs itinerary-level O&D data. Expect thin feeders such as Delhi-Madurai to be
under-valued.

**The operating result is not a profit.** It is contribution less aircraft
ownership. Overheads, non-aircraft depreciation and financing are not modelled, and
neither is any revenue outside the 101 markets. The real airline reports a loss; this
model reports a positive operating result, and those omissions are a large part of
the gap. The cost inputs are public-source proxies calibrated to one benchmark
carrier, not Air India's own rates.

**Technical stops are all-or-nothing and carry no demand penalty.** A stop is used
only where a direction cannot be flown nonstop at all; a type that can go nonstop
with seats blocked always does, even where stopping with a full cabin would earn
more. Passengers are assumed indifferent to the stop, which flatters it against a
competitor's nonstop. The crew-change cost is an assumption.

**Cabin demand and fares are assumptions.** The seat layouts are published; the
share of passengers wanting each cabin, the fare ratios between cabins and how many
spilled passengers accept another cabin are not sourced from the airline. Three
layouts (A321XLR, A350-1000, 777-9) are estimates because none has been announced.
There are no fare classes within a cabin, so a revenue-management system's ability
to spill the cheapest fares first is not modelled. Demand dispersion is an assumed
30%, not measured. Rotations and fare elasticity work on the blended fare, so `anos
compare` runs without the cabin model.

**Cargo yields and fill are assumptions.** Capacity is physical; the yield per kilo
and the 60% fill are not sourced from the airline, and cargo demand is not allowed to
saturate as frequency is added. The time-space solver uses neither cargo nor demand
variation.

**Performance model limits.** No runway- or obstacle-limited take-off weights (hot
and high departures are not penalised), no step-climb or cost-index optimisation, and
winds are a parametric climatology rather than route-specific statistical winds. The
Delhi-Tokyo block time is about 40 minutes short in both directions -- Chinese
airway structure adds distance the coarse Tibet barrier does not capture. Rotation
loops (`--enable-rotations`) are still costed on the flat model, and `--classic`
retains the old behaviour of pricing range-limited sectors at full seat count.

**No crew feasibility.** DGCA flight-duty-time limits can make a schedule unflyable
even when the airframe is free. Crew is an interface, not a constraint, in this version.

**Aggregate hours, not rotations.** Fleet capacity is modelled as aircraft-hours by
type. Real tail rotations must also close geographically — an aircraft has to end the
day somewhere it can start tomorrow. The feasibility gate approximates this; it does
not build rotations.

**Weekly planning did not fix the thin European routes.** The model can now fly a
route three times a week, and does on several, but it still declines Copenhagen,
Milan and Birmingham, which the airline serves: on this model's demand and cost
estimates those routes do not cover their costs at any frequency.

**One representative day per month.** Day-of-week variation is not modelled, and
weekend/weekday demand differs materially in business markets.

**Slot caps cover the modelled routes only, and hold the airline to what it has.**
At Delhi and Mumbai the cap is the departures Air India already flies on the routes
in `markets.csv`, estimated from each route's published frequency range and checked
against the airline's own count of 180 domestic departures a day at Delhi and a
schedule count of 128 at Mumbai (`data/validation/airport_departures.csv`). The
modelled routes are about two-thirds of its Delhi domestic flying and a little over
half of Mumbai's; the rest goes to stations outside the model, and so does part of
the fleet, which the model nonetheless has in full. No published total of the
airline's international departures by airport was found.

---

## Layout

```
data/                         Tier-1 reference data (YAML + CSV)
src/anos/
  models.py                   Domain objects; great-circle and block-time maths
  config.py                   Paths and typed parameter access
  data/loaders.py             Loading and cross-validation
  data/fleet_timeline.py      Fleet availability over time
  forecast/demand.py          Seasonality and schedule-quality curves
  forecast/spill.py           Expected passengers carried when demand varies day to day
  costs/economics.py          Per-round-trip unit economics and eligibility
  costs/unit_costs.py         Cost and revenue per seat-km, against published benchmarks
  costs/cargo.py              Belly cargo: capacity from the mission model, yield from data
  performance/mission.py      Breguet mission model: mass limits, reserves, calibration
  performance/winds.py        Seasonal upper winds and equivalent still-air distance
  performance/airspace.py     Closed airspace and shortest-path routing around it
  performance/sector.py       What one type does on one market, each way, in one month
  performance/validation.py   The physics against published fuel-burn and timetable data
  optimize/fleet_assignment.py  The CP-SAT model
  optimize/fleet_decision.py  Fleet decision by branch-and-cut: weekly frequencies, cabins, one-stop connections, shadow prices
  optimize/tail_feasibility.py  Operational feasibility gate
  scenarios/engine.py         What-if engine
  planning/backtest.py        The model's frequencies against the published schedule
  planning/route_development.py  Gravity-model demand for routes not flown; new routes for the idle fleet
  planning/demand_model.py    Demand from DGCA traffic: market size (Poisson gravity) x the airline's share
  planning/announcements.py   Air India's announced schedule: the network to plan from, and the test
  report/html_report.py       Self-contained HTML report: charts, route map, tables
  report/geo.py               Map projection and land outlines for the route map
  report/figures.py           Every figure this README quotes, measured from the model
  cli.py                      Command line interface
tests/                        569 tests
scripts/extract_dgca_city_pairs.py  Rebuilds the DGCA extract from the open dataset
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

The suite checks the things that would otherwise fail silently: that the optimiser
never exceeds fleet capacity or slot allocations, never assigns an ineligible
aircraft, never carries more passengers than seats or demand; that relaxing a
constraint cannot worsen the objective and more aircraft cannot make the network
worse (mis-specification canaries); that scenarios never mutate shared state; and
that the report escapes untrusted text and fetches nothing externally.

The report is tested for being self-contained (nothing fetched), for escaping every
piece of text that reaches it, and for its figures reconciling with the plan.

The performance model has its own accuracy guards: thresholds on its error against
the published fuel-burn and timetable figures sit just above what it achieves today,
so a change that makes the physics materially worse fails rather than passing
unnoticed. The full suite is solver-heavy and takes about eight minutes. Solves that
several test modules look at are run once a session (`tests/conftest.py`).

## Next

The roadmap's Phase 4 is a shadow-mode pilot: run this against real data alongside
live planning, change nothing, and log the gap between recommendation and reality
weekly. Nothing here should touch a published schedule until that gap is understood.
