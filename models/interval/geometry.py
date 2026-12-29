"""Whole and one-partial awards are points. Every second split lies on an integer segment."""
from collections import Counter
from itertools import combinations
from typing import NamedTuple

from models.auction.model import Problem
from models.market.zonal import flow_ok


class Option(NamedTuple):
    splits: int
    use: tuple
    step: tuple
    length: int
    quantities: tuple
    pair: tuple

    def at(self, y=0):
        assert 0 <= y <= self.length
        if not y:
            return self.quantities
        i, j = self.pair
        q = list(self.quantities)
        q[i] += y
        q[j] -= y
        return tuple(q)


def menus(book, cell, axes, stats, reduce=True):
    group = book.groups[cell]
    d = sum(b.a for b in group)
    size = len(group)
    v = [b.v for b in group]
    coef = [(b.p,) + tuple(int(b.i == a or (b.h, b.i) == a) for a in axes) for b in group]
    eligible = [i for i, b in enumerate(group) if b.i in book.roster and b.v > 1]
    zero = (0,) * (1 + len(axes))
    points = []
    edges = []

    def use(q):
        return tuple(sum(n * w for n, w in zip(q, col)) for col in zip(*coef))

    for mask in range(1 << size):
        q = [v[i] if (mask >> i) & 1 else 0 for i in range(size)]
        r = d - sum(q)
        if r < 0:
            continue
        if not r:
            points.append(Option(0, use(q), zero, 0, tuple(q), ()))
            continue
        free = [i for i in eligible if not q[i]]
        for i in free:
            if r < v[i]:
                q[i] = r
                points.append(Option(1, use(q), zero, 0, tuple(q), ()))
                q[i] = 0
        for i, j in combinations(free, 2):
            lo = max(1, r - v[j] + 1)
            hi = min(v[i] - 1, r - 1)
            if lo > hi:
                continue
            stats["raw_edges"] += 1
            stats["raw_ticks"] += hi - lo + 1
            delta = tuple(a - b for a, b in zip(coef[i], coef[j]))
            if reduce and (min(delta) >= 0 or max(delta) <= 0):
                continue
            q[i] = lo
            q[j] = r - lo
            edges.append(Option(2, use(q), delta, hi - lo, tuple(q), (i, j)))
            q[i] = q[j] = 0
    stats["raw_vertices"] += len(points)
    if reduce:
        front = []
        for a in sorted(points, key=lambda y: (y.splits, y.use)):
            if not any(all(i <= j for i, j in zip(b.use, a.use)) for b in front):
                front.append(a)
        points = front
    stats["vertices"] += len(points)
    stats["edges"] += len(edges)
    stats["ticks"] += sum(a.length + 1 for a in edges)
    assert any(a.splits == 0 for a in points)
    return points, edges


class Geometry:
    def __init__(self, book, zone, build=True):
        self.book = book
        x = book.x
        hi = Counter(book.local)
        lo = Counter(book.locked)
        for (t, _), g in book.groups.items():
            d = sum(b.a for b in g)
            gap = sum(b.v for b in g) - d
            volume = Counter()
            for b in g:
                volume[b.i] += b.v
            for i, n in volume.items():
                hi[t, i] += min(n, d)
                lo[i] += max(0, n - gap)
        lower = max((x.Q + len(x.base) - 1) // len(x.base), max(lo.values(), default=0))
        upper = x.R
        if lower < upper:
            p = Problem(x)
            while lower < upper:
                r = (lower + upper) // 2
                if flow_ok(p, zone, r, book.bp):
                    upper = r
                else:
                    lower = r + 1
        self.lb = lower
        e = [i for i in sorted(x.base) if sum(min(hi[t, i], x.peak[t]) for t in x.d) > lower]
        peaks = [(t, i) for (t, i), v in sorted(hi.items()) if v > x.peak[t]]
        self.firms = len(e)
        self.axes = e + peaks
        self.right = (
            (book.budget - book.locked_cost,)
            + tuple(-book.locked[i] for i in e)
            + tuple(x.peak[t] - book.local[t, i] for t, i in peaks)
        )
        self.cells = list(book.groups)
        self.stats = Counter()
        self.ordinary = []
        self.edges = []
        if not build or self.lb == x.R:
            return
        for c in self.cells:
            points, lines = menus(book, c, self.axes, self.stats)
            self.ordinary.append(points)
            self.edges.append(lines)

    def limits(self, target):
        return tuple(v + (target if 1 <= j <= self.firms else 0) for j, v in enumerate(self.right))
