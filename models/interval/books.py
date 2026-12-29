"""Rebuild mandatory cells from the public NESO bids. All volumes are ticks (0.05 MWh)."""
import csv
from collections import Counter, defaultdict

from models.auction.model import load, read
from models.paths import DATA


def books():
    rows = list(read(DATA / "offers.csv"))
    zone = {k: int(r["Zone"]) for k, r in enumerate(rows, 2)}
    for e, x in load().items():
        if not x.mix:
            continue
        assert all(
            (e, b.h, b.i)
            == tuple(
                rows[b.line - 2][j] for j in ["Event ID", "From_UTC", "Registered DFS Participant"]
            )
            for b in x.b
        )
        yield x, zone


class Book:
    def __init__(self, x, zone, n=4, bp=500):
        self.x = x
        self.bp = bp
        self.budget = x.H * (10000 + bp) // 10000
        self.locked = Counter()
        self.local = Counter()
        self.groups = {}
        self.locked_cost = 0
        volume = Counter()
        groups = defaultdict(list)
        for b in x.b:
            volume[b.i] += b.v
            groups[b.h, zone[b.line]].append(b)
        self.roster = sorted(volume, key=lambda i: (-volume[i], i))[:n]
        for c, g in sorted(groups.items()):
            d = sum(b.a for b in g)
            if 0 < d < sum(b.v for b in g):
                self.groups[c] = g
            else:
                for b in g:
                    self.locked[b.i] += b.a
                    self.local[b.h, b.i] += b.a
                    self.locked_cost += b.a * b.p
        self.size = len(self.groups)
        self.end = self.size + 1
        self.quota = len(x.mix) + 1

    def verify(self, plan, k, expected=None, waiver=None, required=()):
        local = self.local.copy()
        quantity = self.locked.copy()
        cost = self.locked_cost
        count = 0
        special = []
        for c, g in self.groups.items():
            a = plan[c]
            assert len(a) == len(g) and sum(a) == sum(b.a for b in g)
            splits = 0
            for v, b in zip(a, g):
                assert int(v) == v and 0 <= v <= b.v
                if 0 < v < b.v:
                    assert b.i in self.roster
                    splits += 1
                quantity[b.i] += v
                local[b.h, b.i] += v
                cost += v * b.p
            if splits > 1:
                assert splits == 2
                special.append(c)
            count += splits
        assert count <= k
        if required:
            assert set(special) == set(required)
        else:
            assert not special or special == [waiver]
        assert cost <= self.budget and all(q <= self.x.peak[h] for (h, i), q in local.items())
        r = max(quantity.values())
        assert expected is None or r == expected, (self.x.e, k, expected, r)
        return r, count, cost


def export(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(first))
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)
