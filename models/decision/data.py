"""Shared units and file access. All expenditures are in 1/20,000,000 GBP, exposure in 1/20 MWh."""
import csv
from collections import defaultdict

from models.paths import DECISION as here
from models.paths import INTERVAL as method

caps = (50, 100, 200, 500, 1000)  # basis points
values = (0, 50, 100, 200, 500, 1000)  # GBP per MWh
money = 20_000_000
scale = 1_000_000
policies = ("ordinary", "exception", "slot", "combined")


def local(row, bp):
    return row["floor"] == "inf" or int(row["floor"]) * 10000 > bp * int(row["base"])


def rows(name, folder=method):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(name, records):
    records = iter(records)
    first = next(records)
    with (here / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def books():
    curves = defaultdict(lambda: defaultdict(list))
    bases = {}
    dates = {}
    for r in rows("spend"):
        e = int(r["event"])
        c, a = int(r["increment"]), int(r["R"])
        book = curves[e][r["policy"]]
        assert (not book and c == 0) or (book and book[-1][0] < c and book[-1][1] > a)
        assert bases.setdefault(e, int(r["base"])) == int(r["base"]) and 10 * c <= bases[e]
        assert dates.setdefault(e, r["date"]) == r["date"]
        book.append((c, a))
    assert len(curves) == 114 and len(set(dates.values())) == 106
    assert all(
        set(q) == set(policies) and len({p[0] for p in q.values()}) == 1 for q in curves.values()
    )
    return curves, bases, dates
