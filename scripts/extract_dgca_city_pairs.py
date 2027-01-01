"""Rebuild data/validation/dgca_city_pairs.csv from the india-aviation-traffic dataset.

    curl -O https://raw.githubusercontent.com/Vonter/india-aviation-traffic/main/aggregated/domestic/city.csv
    python scripts/extract_dgca_city_pairs.py domestic-city.csv international-city.csv

Sums DGCA's monthly domestic and quarterly international city-pair passengers (both
directions) to the year, for 2024 and 2025, keeping pairs where both cities are
airports in airports.csv (by way of dgca_cities.csv). The output keeps the file's
header, which carries the ODbL attribution.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "validation" / "dgca_city_pairs.csv"
YEARS = ("2024", "2025")


def _cities() -> set[str]:
    with open(ROOT / "data" / "validation" / "dgca_cities.csv", encoding="utf-8", newline="") as fh:
        return {row["dgca_city"] for row in csv.DictReader(line for line in fh if not line.startswith("#"))}


def _sum(path: str, domestic: bool, cities: set[str], totals: dict) -> None:
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            year = row["Year"] if len(row["Year"]) == 4 else "20" + row["Year"]
            a, b = row["City1"], row["City2"]
            # A few rows pair a city with itself, a handful of passengers each: not a route.
            if year not in YEARS or a not in cities or b not in cities or a == b:
                continue
            try:
                passengers = float(row["PaxToCity2"] or 0) + float(row["PaxFromCity2"] or 0)
            except ValueError:
                continue
            totals[(year, *sorted((a, b)), "yes" if domestic else "no")] += passengers


def main(domestic: str, international: str) -> None:
    cities = _cities()
    totals: dict[tuple[str, str, str, str], float] = defaultdict(float)
    _sum(domestic, True, cities, totals)
    _sum(international, False, cities, totals)
    header = [line for line in OUT.read_text(encoding="utf-8").splitlines(keepends=True) if line.startswith("#")]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.writelines(header)
        fh.write("year,city_a,city_b,domestic,passengers\n")
        for (year, a, b, dom), passengers in sorted(totals.items()):
            if passengers > 0:
                fh.write(f'{year},"{a}","{b}",{dom},{round(passengers)}\n')


if __name__ == "__main__":
    main(*sys.argv[1:3])
