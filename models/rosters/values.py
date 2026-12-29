"""Exact local permission values by monotone interval partition."""
import csv
from time import perf_counter

from models.auction.compact import solve_fixed
from models.auction.model import Problem, load, read
from models.paths import AUCTIONS as BASE
from models.paths import ROSTERS as here


def export(name, rows):
    with (here / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def resolve(x, F, W, order):
    p = Problem(x)
    n = len(order)
    full = (1 << n) - 1
    calls = 0

    def cost(bits, lo, hi):
        nonlocal calls
        allow = {v for j, v in enumerate(order) if bits >> j & 1}
        while lo < hi:
            m = (lo + hi) // 2
            calls += 1
            if solve_fixed(p, m, False, 0, x.H * 105, allowed=allow, max_exceptions=1) is None:
                lo = m + 1
            else:
                hi = m
        return lo

    assert cost(full, F, W) == F
    nodes = []
    v = [None] * (1 << n)

    def visit(a, b, ra, rb, j):
        assert rb <= ra
        if ra == rb or a == b:
            assert ra == rb
            nodes.append(dict(event=x.e, low=a, high=b, R=ra))
            for i in range(a, b + 1):
                assert v[i] is None
                v[i] = ra
            return
        mask = 1 << j
        assert b - a == 2 * mask - 1
        # These two queries bound the children. Each leaf spans a contiguous range.
        left = b ^ mask
        right = a | mask
        visit(a, left, ra, ra if a == left else cost(left, rb, ra), j - 1)
        visit(right, b, rb if b == right else cost(right, rb, ra), rb, j - 1)

    visit(0, full, W, F, n - 1)
    assert v[0] == W and v[-1] == F
    assert all(v[i] >= v[i | (1 << j)] for j in range(n) for i in range(full + 1))
    return nodes, v, calls


def run():
    E = load()
    z = list(read(here / "firm.csv"))
    tests = list(read(BASE / "joint.csv"))
    nodes = []
    meta = []
    for r in read(BASE / "events_panel.csv"):
        e = r["event"]
        x = E[e]
        f = int(r["flex500"])
        w = int(r["whole500"])
        names = sorted(
            (u for u in z if u["event"] == e),
            key=lambda u: (int(u["blocked"]) - int(u["only"]), u["firm"]),
        )
        order = [u["firm"] for u in names]
        assert set(order) == set(x.base)
        start = perf_counter()
        a, v, calls = resolve(x, f, w, order)
        for u in names:
            bit = 1 << order.index(u["firm"])
            assert (v[bit], v[len(v) - 1 - bit]) == (int(u["only"]), int(u["blocked"]))
        for t in tests:
            if t["event"] == e:
                s = set(t["allowed"].split("|"))
                mask = sum(1 << j for j, i in enumerate(order) if i in s)
                assert v[mask] == int(t["one_extra"]), (e, s, v[mask], t)
        nodes.extend(a)
        meta.append(
            dict(
                event=e,
                order="|".join(order),
                n=len(order),
                lists=len(v),
                leaves=len(a),
                calls=calls,
                seconds=round(perf_counter() - start, 5),
            )
        )
        print(meta[-1]["event"], len(order), len(a), calls, meta[-1]["seconds"], flush=True)
        if len(meta) % 10 == 0 or len(meta) == 114:
            export("blocks.csv", nodes)
            export("index.csv", meta)


if __name__ == "__main__":
    run()
