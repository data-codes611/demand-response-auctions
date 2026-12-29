"""Exact cost breakpoints on [0,10%]. Compare to the location and capacity methods at all five budgets."""
import ctypes as C
import os
import sys
import time
from array import array

from models.interval.books import Book, Counter, books, export
from models.interval.geometry import Geometry, menus
from models.interval.support import Prices
from models.interval.validate import grid, verify
from models.paths import INTERVAL as here

policies = ["ordinary", "exception", "slot", "combined"]
from models.paths import NATIVE

dll = C.CDLL(str(NATIVE / ("costs.dll" if os.name == "nt" else "costs.so")))
word = C.c_int64
dll.costs_with_locations.argtypes = [C.POINTER(word), C.POINTER(word), C.c_int]
dll.costs_with_locations.restype = C.c_int


def solve(b, z, q, raw=False, locations=None, allowed=None, mode=3):
    g = Geometry(b, z)
    hi = b.x.R
    lo = g.lb
    if lo == hi:
        return [[(0, lo)] for _ in policies], 0, 0
    if not raw:
        p = Prices(g).solve(min(q + 1, b.size))[0]
        lo = max(lo, p.lower(min(q + 1, b.size)))
    assert 0 <= lo <= hi and b.x.Q < 2**29 and b.budget < 2**60
    budget = b.budget - b.x.H
    data = array("q", [b.size, len(g.axes), g.firms, q, lo, hi, budget, *g.right[1:]])
    batches = []
    for i, c in enumerate(g.cells):
        points, lines = (
            menus(b, c, g.axes, Counter(), False) if raw else (g.ordinary[i], g.edges[i])
        )
        if allowed is not None and c[1] not in allowed:
            lines = []
        base = sum(j.p * j.a for j in b.groups[c])
        local = {}
        for a in points + lines:
            for t in range(a.length + 1):
                money = a.use[0] + t * a.step[0] - base
                if money > budget:
                    continue
                assert money >= 0
                key = (a.splits,) + tuple(v + t * d for v, d in zip(a.use[1:], a.step[1:]))
                if money < local.get(key, budget + 1):
                    local[key] = money
        peak = max((max(key[g.firms + 1 :], default=0) for key in local), default=0)
        batches.append(((not peak, c[0] if peak else "", -peak, i), local))
    for order, local in sorted(batches):
        data.extend((order[-1], len(local)))
        for key, v in local.items():
            data.extend((key[0], v, *key[1:]))
    delta = hi - lo + 1
    out = (word * (2 + 8 * delta))()
    status = dll.costs_with_locations((word * len(data)).from_buffer(data), out, mode)
    if status != 0:
        raise OverflowError((b.x.e, status))
    steps = []
    for j in range(4):
        low = budget + 1
        rows = []
        for i, v in enumerate(out[2 + j * delta : 2 + (j + 1) * delta]):
            if 0 < v <= low:
                low = v - 1
                rows.append((low, i + lo))
        assert low == 0
        steps.append(rows[::-1])
    if locations is not None:
        for j in [1, 3]:
            ordinary = iter(steps[j - 1])
            point = next(ordinary, None)
            for price, r in steps[j]:
                while point and point[0] <= price:
                    reference = point[1]
                    point = next(ordinary, None)
                assert reference >= r
                if reference == r:
                    continue
                mask = out[2 + (4 + j) * delta + r - lo]
                assert 0 < mask < 1 << b.size
                locations[j, price, r] = tuple(i for i in range(b.size) if mask >> i & 1)
    return steps, out[0], out[1]


def solve_all(ids):
    sample = list(books())
    prior = {}
    for label in ["dual50", "dual100", "dual200", "screened", "dual1000"]:
        for b, S, T, J in verify(label, *grid[label], sample):
            q = min(b.quota, b.end)
            r = min(q + 1, b.end)
            prior[b.x.e, b.bp] = [S[q], J[q], S[r], J[r]]
    profiles = []
    stats = []
    support = []
    for x, z in sample:
        if ids and x.e not in ids:
            continue
        print("start", x.e, flush=True)
        start = time.perf_counter()
        b = Book(x, z, 4, 1000)
        locations = {}
        steps, count, width = solve(b, z, b.quota, locations=locations)
        cells = list(b.groups)
        for (j, c, r), indices in locations.items():
            names = sorted(set(cells[i][1] for i in indices))
            support.append(
                dict(
                    event=x.e,
                    date=x.date,
                    policy=policies[j],
                    k=b.quota + j // 2,
                    increment=c,
                    base=x.H,
                    R=r,
                    zones=" ".join(map(str, names)),
                    cells=" ".join(map(str, indices)),
                )
            )
        for bp in [50, 100, 200, 500, 1000]:
            got = [min(r for price, r in row if price * 10000 <= x.H * bp) for row in steps]
            assert got == prior[x.e, bp], (x.e, bp, got, prior[x.e, bp])
        for col, row in zip(policies, steps):
            profiles.extend(
                dict(event=x.e, date=x.date, policy=col, increment=c, base=x.H, R=r) for c, r in row
            )
        stats.append(dict(event=x.e, labels=count, width=width, steps=sum(map(len, steps))))
        print("done", x.e, stats[-1], round(time.perf_counter() - start, 3), flush=True)
    if not ids:
        export(here / "support_steps.csv", support)
        export(here / "spend.csv", profiles)
        export(here / "stages.csv", stats)
    print("complete", len(stats), len(profiles))


if __name__ == "__main__":
    solve_all(sys.argv[1:])
