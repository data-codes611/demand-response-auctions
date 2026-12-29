"""All budget thresholds within +10%. Integer accounting, no interpolation in quantity."""
import sys

import numpy as np

from models.auction.knapsack import INF, ZERO, cell, merge
from models.auction.model import ROOT as BASE
from models.auction.model import Counter, Problem, load, read
from models.auction.model import save as write


def project_all(p, h):
    x = p.x
    lim = x.R - p.fixed[h]
    U = Counter(p.fixed)
    s = [ZERO, ZERO]
    for t, c in p.c.items():
        o = ZERO
        d = x.d[t]
        for (r, i), bids in p.S.items():
            if r != t or i == h:
                continue
            U[i] += min(c, sum(b.v for b in bids))
            o = merge(o, cell([(b.v, b.p) for b in bids], c), d)[:2]
        a = cell([(b.v, b.p) for b in p.S.get((t, h), [])], min(lim, c))
        z = np.arange(max(0, d + 1 - o.shape[1]), a.shape[1])
        for k in (0, 1):
            m = np.full((1, a.shape[1]), INF, dtype="int64")
            for j in range(min(k + 1, len(a))):
                m[0, z] = np.minimum(m[0, z], o[: k + 1 - j, d - z].min(axis=0) + a[j, z])
            s[k] = merge(s[k], m, lim)
    other = max(U[i] for i in p.firms if i != h) if len(p.firms) > 1 else 0
    out = []
    for A in s:
        y = np.arange(A.shape[1]) + p.fixed[h]
        costs = np.where(A[0] < INF, A[0] + p.fixed_cost, INF)
        lo = np.full(x.R + 1, INF, "int64")
        hi = lo.copy()
        lo[y] = costs
        bound = np.maximum(y, np.minimum(other, x.Q - y))
        take = bound <= x.R
        np.minimum.at(hi, bound[take], costs[take])
        out.append((np.minimum.accumulate(lo), np.minimum.accumulate(hi)))
    return out


def stage(old):
    E = load(old)
    pre = "archive_" if old else ""
    initial = {
        r["event"]: int(r["R"])
        for r in read(BASE / (pre + "flexible.csv"))
        if r["policy"] == "flex1000"
    }
    result = []
    stats = []
    known = {r["event"]: r for r in read(BASE / (pre + "events_panel.csv"))}
    for e, bottom in initial.items():
        x = E[e]
        p = Problem(x)
        cut = x.H * 110 // 100 + 1
        (wlo, whi), (slo, shi) = project_all(p, x.info["dominant"])
        a = []
        vlast = cut
        for m in range(bottom, x.R + 1):
            f = p.flow(m)
            cost = f["raw"]
            assert cost <= vlast and cost < cut
            vlast = cost
            wl = max(cost, min(int(wlo[m]), cut))
            wu = min(int(whi[m]), cut)
            sl = max(cost, min(int(slo[m]), cut))
            su = min(wu, int(shi[m]), cut)
            if f["max_k"] <= 1:
                su = cost
            if f["k"] == 0:
                wu = cost
            if m == x.R:
                wu = su = x.H
            assert cost <= sl <= su <= wu and sl <= wl <= wu, (e, m)
            a.append(dict(event=e, H=x.H, R=x.R, M=m, flex=cost, wl=wl, wu=wu, sl=sl, su=su))
        assert a[-1]["wu"] == a[-1]["su"] == x.H
        # Tighter M feasible implies all looser targets can reuse the same allocation.
        for v in ["wu", "su"]:
            price = cut
            for t in a:
                price = t[v] = min(price, t[v])
        result.extend(a)
        stats.append(
            dict(
                event=e,
                H=x.H,
                R=x.R,
                N=len(a),
                whole=sum(r["wl"] != r["wu"] for r in a),
                slot=sum(r["sl"] != r["su"] for r in a),
            )
        )
        for col, policy in [("w", "whole500"), ("s", "slot_5")]:
            vals = [next(r["M"] for r in a if 100 * r[col + c] <= 105 * x.H) for c in ["l", "u"]]
            assert vals[0] <= int(known[e][policy]) <= vals[1]
        if len(stats) % 20 == 0:
            print(
                len(stats),
                len(result),
                sum(r["whole"] for r in stats),
                sum(r["slot"] for r in stats),
                flush=True,
            )
    write(pre + "profile.csv", result)
    write(pre + "profile_stats.csv", stats)
    print(
        "done",
        len(stats),
        len(result),
        sum(r["whole"] for r in stats),
        sum(r["slot"] for r in stats),
    )


if __name__ == "__main__":
    stage(sys.argv[1] == "archive")
