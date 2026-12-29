"""Integrate the staircases on [0, 10%] by exact rational breakpoints."""
import sys
from collections import defaultdict
from fractions import Fraction as F

from models.auction.model import ROOT as BASE
from models.auction.model import Counter, read
from models.auction.model import save as write

ranges = [F(0), F(1, 100), F(5, 100), F(1, 10)]


def run(old):
    pre = "archive_" if old else ""
    G = defaultdict(list)
    for r in read(BASE / (pre + "costs.csv")):
        G[r["event"]].append(r)
    assert len(G) == (142 if old else 114)
    E = {r["event"]: r for r in read(BASE / (pre + "events_panel.csv"))}
    policies = ("whole", "slot", "flex")
    delta = defaultdict(Counter)
    byevent = []
    hist = []
    for e, A in G.items():
        rec = E[e]
        x0 = int(rec["R_hist"])
        base = int(rec["raw_hist"])
        assert x0 == int(A[-1]["M"])
        last = [base] * 3
        total = [F(0)] * 3
        prev = F(0)
        bad = F(0)
        events = defaultdict(Counter)
        for n, r in enumerate(reversed(A)):
            assert int(r["M"]) == x0 - n
            c = [int(r[k]) for k in policies]
            assert c[0] >= c[1] >= c[2] and all(v >= t for v, t in zip(c, last))
            last = c
            if not n:
                continue
            for j, v in enumerate(c):
                z = F(v - base, base)
                assert z > 0
                if z > ranges[-1]:
                    continue
                delta[z][j] += 1
                events[z][j] += 1
                total[j] += ranges[-1] - z
        sol = [0] * 3
        maxgap = 0
        maxat = 0
        for b in sorted(set(events) | set(ranges)):
            if sol[1] < sol[2]:
                bad += b - prev
            prev = b
            for j in range(3):
                sol[j] += events[b][j]
            assert sol[0] <= sol[1] <= sol[2]
            if sol[2] - sol[1] > maxgap:
                maxgap = sol[2] - sol[1]
                maxat = b
            if b in ranges[1:]:
                label = str(int(b * 10000))
                for j, pol in enumerate(policies):
                    name = pol + label
                    if b == ranges[2] and pol == "slot":
                        name = "slot_5"
                    if name in rec:
                        assert int(rec[name]) == x0 - sol[j], (e, name, x0 - sol[j], rec[name])
        byevent.append(
            dict(
                event=e,
                increment=float((total[2] - total[0]) / 2),
                gap_avg=float((total[2] - total[1]) / 2),
                gap_pct=float(1000 * bad),
                max_gap=maxgap / 20,
                first_pct=float(100 * maxat),
            )
        )
    br = sorted(set(delta) | set(ranges))
    cur = [0, 0, 0]
    last = 0
    values = []
    integrals = []
    for i, b in enumerate(br):
        for j in range(3):
            cur[j] += delta[b][j]
        y = [q / 20 for q in cur]
        values.append(
            dict(
                percent=float(100 * b),
                n=b.numerator,
                d=b.denominator,
                whole=y[0],
                slot=y[1],
                flex=y[2],
                gap=(cur[2] - cur[1]) / 20,
                inc=(cur[2] - cur[0]) / 20,
            )
        )
        if i < len(br) - 1:
            integrals.append((b, br[i + 1], cur.copy()))
    for l, u in [*zip(ranges, ranges[1:]), (ranges[0], ranges[-1])]:
        parts = [(b - a, m) for a, b, m in integrals if a >= l and b <= u]
        w, s, f = [sum(dt * m[j] for dt, m in parts) / (20 * (u - l)) for j in range(3)]
        gap = max(m[2] - m[1] for dt, m in parts) / 20
        hist.append(
            dict(
                start_pct=float(100 * l),
                end_pct=float(100 * u),
                whole=float(w),
                slot=float(s),
                flex=float(f),
                gap=float(f - s),
                extra=float(f - w),
                pct=float((s - w) / (f - w) * 100),
                peak=gap,
            )
        )
    print(pre, len(br), hist, flush=True)
    print(
        "any, total, max",
        sum(v["max_gap"] > 0 for v in byevent),
        sum(v["gap_pct"] for v in byevent) / 100,
        max(byevent, key=lambda v: v["max_gap"]),
        max(values, key=lambda v: v["gap"]),
    )
    write(pre + "integrals.csv", hist)
    write(pre + "steps.csv", values)
    write(pre + "event_intervals.csv", byevent)


if __name__ == "__main__":
    run(sys.argv[1] == "archive")
