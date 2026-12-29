"""Conditional partial delivery menus. Costs in hundredths of the original raw units."""
from functools import reduce
from math import gcd

from models.auction.model import ROOT as BASE
from models.auction.model import Problem, cp, defaultdict, load, read
from models.auction.model import save as write


def solve(p, kind, pct, slot, lower, upper):
    x = p.x
    B = x.H * 105
    if lower == upper:
        return lower, "SANDWICH"
    m = cp.CpModel()
    q = {}
    z = {}
    parts = []
    offset = 100 * p.fixed_cost
    for t, C in p.c.items():
        r = min(b.p for b in x.groups[t])
        offset += r * x.d[t] * 100
        for b in x.groups[t]:
            v = min(C, b.v)
            y = m.new_int_var(0, v, "")
            q[b] = y
            parts.append((100 * (b.p - r), y))
            if b.v == 1:
                continue
            a = m.new_bool_var("")
            f = m.new_bool_var("")
            z[b] = a
            m.add(a + f <= 1)
            m.add(y >= a + b.v * f)
            m.add(y <= (b.v - 1) * a + b.v * f)
            if kind == "used":
                parts.extend([(pct * b.p, y), (-pct * b.p * b.v, f)])
            else:
                parts.extend([(pct * b.p * b.v, a + f), (-pct * b.p, y)])
        m.add(sum(q[b] for b in x.groups[t]) == x.d[t])
        if slot:
            m.add(sum(z[b] for b in x.groups[t] if b in z) <= 1)
    by = defaultdict(list)
    for (t, i), bs in p.S.items():
        m.add(sum(q[b] for b in bs) <= p.c[t])
        m.add(sum(z[b] for b in bs if b in z) <= 1)
        by[i].extend(q[b] for b in bs)
    R = m.new_int_var(lower, upper, "R")
    for i in p.firms:
        m.add(sum(by[i]) + p.fixed[i] <= R)
    div = reduce(gcd, (w for w, a in parts), 0) or 1
    cash = sum((w // div) * a for w, a in parts)
    m.add(cash <= (B - offset) // div)
    m.minimize(R)
    s = cp.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.linearization_level = 2
    s.parameters.max_time_in_seconds = 12
    status = s.solve(m)
    if status not in [cp.OPTIMAL, cp.INFEASIBLE]:
        print("retry", x.e, kind, pct, slot, lower, upper, s.best_objective_bound, flush=True)
        s.parameters.num_search_workers = 4
        s.parameters.max_time_in_seconds = 180
        status = s.solve(m)
    assert status == cp.OPTIMAL, (x.e, kind, pct, slot, s.status_name(status))
    sol = p.metrics({b: s.value(v) for b, v in q.items()})
    fee = sum(
        b.p * (v if kind == "used" else b.v - v) for b, v in sol["alloc"].items() if 0 < v < b.v
    )
    cost = 100 * sol["raw"] + pct * fee
    assert cost <= B and cost == s.value(cash) * div + offset and s.value(R) == sol["R"]
    assert not slot or sol["max_k"] <= 1
    return sol["R"], "OPTIMAL"


def run(kind):
    rows = []
    E = load()
    for r in read(BASE / "events_panel.csv"):
        x = E[r["event"]]
        p = Problem(x)
        W = int(r["whole500"])
        F = int(r["flex500"])
        S = int(r["slot_5"])
        a, b = F, S
        for pct in [0, 1, 2, 5, 10, 20, 50, 100]:
            if pct == 0:
                sa = sb = "BASELINE"
            else:
                a, sa = solve(p, kind, pct, False, a, W)
                b, sb = solve(p, kind, pct, True, max(b, a), W)
            assert F <= a <= b <= W <= x.R
            rows.append(
                dict(
                    event=x.e,
                    menu=kind,
                    pct=pct,
                    R0=x.R,
                    whole=W,
                    flex=a,
                    slot=b,
                    flex_cert=sa,
                    slot_cert=sb,
                )
            )
        if kind == "cut":
            print(kind, x.e, a, b, flush=True)
        if len(rows) % 160 == 0:
            print(kind, len(rows), flush=True)
    write("premium_" + kind + ".csv", rows)
    print(kind, len(rows))


if __name__ == "__main__":
    run("used")
