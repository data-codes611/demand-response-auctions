"""Hold each historical half-hour zone total fixed. Supported by National Energy SO Open Data."""
import csv
from collections import Counter, defaultdict

from ortools.graph.python.min_cost_flow import SimpleMinCostFlow

from models.auction.model import Problem, cp, load, read
from models.paths import AUCTIONS as work
from models.paths import DATA
from models.paths import MARKET as here


def optimise(
    p, z, scheme, lower, upper, top, by_zone=False, cap=None, count=False, bp=500, cuts=None
):
    if lower == upper and not count:
        return lower
    m = cp.CpModel()
    x = p.x
    q = {}
    a = defaultdict(list)
    groups = defaultdict(list)
    for b in p.B:
        groups[b.h, z[b.line]].append(b)
    for key, g in groups.items():
        d = sum(b.a for b in g)
        all_fixed = d in (0, sum(b.v for b in g))
        for b in g:
            if all_fixed:
                q[b] = b.a
            elif scheme == "W" or b.v == 1 or (top is not None and b.i not in top):
                q[b] = b.v * m.new_bool_var("")
            elif scheme == "F":
                q[b] = m.new_int_var(0, b.v, "")
            else:
                full = m.new_bool_var("")
                split = m.new_bool_var("")
                q[b] = m.new_int_var(0, b.v, "")
                m.add(q[b] >= b.v * full + split)
                m.add(q[b] <= b.v * full + (b.v - 1) * split)
                a[key if by_zone else b.h].append(split)
        m.add(sum(q[b] for b in g) == d)
    e = []
    for t, flags in a.items():
        if scheme == "S":
            m.add(sum(flags) <= 1)
        if scheme == "J":
            flag = m.new_bool_var("")
            e.append(flag)
            m.add(sum(flags) <= 1 + flag)
            if cuts:
                m.add(sum(flags) >= 2 * flag)
                for bids, a0, a1, a2 in cuts[t]:
                    m.add(
                        sum(q[b] for b in bids)
                        >= a0 - (a0 - a1) * sum(flags) + (a0 - 2 * a1 + a2) * flag
                    )
    m.add(sum(e) <= 1)
    K = sum(v for group in a.values() for v in group)
    if cap is not None:
        m.add(K <= cap)
    totals = defaultdict(list)
    for (h, i), bids in p.S.items():
        v = sum(q[b] for b in bids)
        m.add(v <= p.c[h])
        totals[i].append(v)
    R = m.new_int_var(lower, upper, "")
    for i in p.firms:
        m.add(sum(totals[i]) + p.fixed[i] <= R)
    budget = x.H * (10000 + bp) // 10000
    m.add(sum(b.p * q[b] for b in p.B) + p.fixed_cost <= budget)
    m.minimize(K if count else R)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.linearization_level = 2
    assert solver.solve(m) == cp.OPTIMAL
    y = {b: solver.value(v) for b, v in q.items()}
    r = p.metrics(y)
    assert r["R"] == solver.value(R) and r["raw"] <= budget
    assert all(sum(y[b] - b.a for b in g) == 0 for g in groups.values())
    k = Counter((b.h, z[b.line]) if by_zone else b.h for b in y if 0 < y[b] < b.v)
    assert scheme != "S" or max(k.values(), default=0) <= 1
    assert scheme != "W" or not k
    assert scheme != "J" or (
        max(k.values(), default=0) <= 2 and sum(n == 2 for n in k.values()) <= 1
    )
    assert top is None or all(b.i in top for b in y if 0 < y[b] < b.v)
    if cap is not None:
        assert r["k"] <= cap
    if count:
        assert r["k"] == solver.value(K)
        return r["k"]
    return r["R"]


def flow_ok(p, z, target, bp=500):
    # Suppliers' period caps apply after all zonal flows are combined.
    if any(target < p.fixed[i] for i in p.firms):
        return False
    g = SimpleMinCostFlow()
    keys = {}
    d = Counter()

    def node(*v):
        return keys.setdefault(v, len(keys))

    for b in p.B:
        origin = node("s", b.h, z[b.line])
        d[origin] += b.a
        g.add_arc_with_capacity_and_unit_cost(origin, node("a", b.h, b.i), b.v, b.p)
    for h, i in p.S:
        g.add_arc_with_capacity_and_unit_cost(node("a", h, i), node("i", i), p.c[h], 0)
    for i in p.firms:
        g.add_arc_with_capacity_and_unit_cost(node("i", i), node("t"), target - p.fixed[i], 0)
    for n, v in d.items():
        g.set_node_supply(n, v)
    g.set_node_supply(node("t"), -sum(d.values()))
    status = g.solve()
    assert status in {g.INFEASIBLE, g.OPTIMAL}
    return status == g.OPTIMAL and (g.optimal_cost() + p.fixed_cost) * 10000 <= (10000 + bp) * p.x.H


def run():
    events = load()
    rows = list(read(DATA / "offers.csv"))
    zone = {k: r["Zone"] for k, r in enumerate(rows, 2)}
    profiles = {r["event"]: r for r in read(work / "events_panel.csv")}
    joint = {r["event"]: r for r in read(work / "joint.csv") if r["rule"] == "offer4"}
    with (here / "zonal.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(
            out,
            [
                "event",
                "W",
                "S",
                "F",
                "J",
                "all_one",
                "top_free",
                "top_local",
                "all_local",
                "zones",
                "mixed_zones",
            ],
        )
        writer.writeheader()
        for e in profiles:
            x = events[e]
            r = profiles[e]
            p = Problem(x)
            assert all(
                rows[b.line - 2]["Event ID"] == e
                and rows[b.line - 2]["From_UTC"] == b.h
                and rows[b.line - 2]["Registered DFS Participant"] == b.i
                for b in x.b
            )
            top = set(joint[e]["allowed"].split("|"))
            w, s, f, j = map(int, [r["whole500"], r["slot_5"], r["flex500"], joint[e]["one_extra"]])
            F = optimise(p, zone, "F", f, x.R, None)
            assert flow_ok(p, zone, F) and not flow_ok(p, zone, F - 1)
            W = optimise(p, zone, "W", max(w, F), x.R, None)
            S = optimise(p, zone, "S", max(s, F), W, None)
            J = optimise(p, zone, "J", max(j, F), W, top)
            all_one = optimise(p, zone, "J", F, min(J, S), None)
            top_free = optimise(p, zone, "F", F, J, top)
            top_local = optimise(p, zone, "J", top_free, J, top, True)
            all_local = optimise(p, zone, "J", F, min(top_local, all_one), None, True)
            assert F <= S <= W <= x.R and F <= J <= W
            assert (
                F <= all_local <= all_one <= min(J, S)
                and F <= top_free <= top_local <= J
                and all_local <= top_local
            )
            groups = defaultdict(set)
            for b in p.B:
                groups[b.h, zone[b.line]].add(bool(b.a))
            writer.writerow(
                dict(
                    event=e,
                    W=W,
                    S=S,
                    F=F,
                    J=J,
                    all_one=all_one,
                    top_free=top_free,
                    top_local=top_local,
                    all_local=all_local,
                    zones=len({zone[b.line] for b in x.b}),
                    mixed_zones=sum(len(g) > 1 for g in groups.values()),
                )
            )
            out.flush()
            print(e, W, S, F, J, flush=True)


if __name__ == "__main__":
    run()
