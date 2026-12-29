"""Conditional payment for unused units, using equal-price subsets and a residual price bound."""
from math import gcd

from models.auction.model import ROOT as BASE
from models.auction.model import Counter, Problem, cp, defaultdict, load, read
from models.auction.model import save as write


def potentials(p, M, A):
    n = p.id
    arcs = []

    def arc(i, j, c, v, q):
        if q < v:
            arcs.append((n[i], n[j], c))
        if q > 0:
            arcs.append((n[j], n[i], -c))

    accum = Counter()
    for (t, i), B in p.S.items():
        q = sum(A[b] for b in B)
        accum[i] += q
        arc(t, (t, i), 0, p.c[t], q)
        for b in B:
            arc((t, i), i, b.p, b.v, A[b])
    for i in p.firms:
        arc(i, None, 0, M - p.fixed[i], accum[i])
    h = [0] * len(n)
    for _ in range(len(h)):
        changed = False
        for u, v, w in arcs:
            if h[u] + w < h[v]:
                h[v] = h[u] + w
                changed = True
        if not changed:
            return {k: h[j] for k, j in n.items()}
    raise AssertionError("negative cycle")


def solve_fixed(p, M, slot, pct, cap, objective=False, allowed=None, max_exceptions=None):
    f = p.flow(M)
    if not f or f["raw"] * 100 > cap:
        return None
    h = potentials(p, M, f["alloc"])
    s = cp.CpSolver()
    m = cp.CpModel()
    periods = defaultdict(list)
    firms = defaultdict(list)
    flags = defaultdict(list)
    terms = []
    costs = []
    slack = cap - f["raw"] * 100

    def arc(c, v, q):
        if c:
            z = q if c > 0 else v - q
            terms.append((100 * abs(c), z))
            m.add(z <= slack // (100 * abs(c)))

    for (t, i), bs in p.S.items():
        groups = defaultdict(list)
        pieces = []
        for b in bs:
            groups[b.p].append(b.v)
        for price, V in groups.items():
            vol = sum(V)
            sums = {0}
            for v in V:
                sums.update([v + a for a in sums])
            dom = cp.Domain.from_values(sorted(sums))
            u = m.new_int_var_from_domain(dom, "")
            if max(V) == 1 or (allowed is not None and i not in allowed):
                q = u
            else:
                q = m.new_int_var(0, min(p.c[t], vol), "")
                a = m.new_bool_var("")
                m.add(q == u).only_enforce_if(a.Not())
                m.add(u > q).only_enforce_if(a)
                m.add(q >= a)
                flags[t].append(a)
                if pct:
                    m.add(u - q <= slack // (pct * price))
                    terms.append((price * pct, u - q))
            pieces.append(q)
            costs.append(price * (100 * q + pct * (u - q)))
            arc(price + h[t, i] - h[i], vol, q)
        w = sum(pieces)
        m.add(w <= p.c[t])
        periods[t].append(w)
        firms[i].append(w)
        arc(h[t] - h[t, i], p.c[t], w)
    exception = []
    for t in p.c:
        m.add(sum(periods[t]) == p.x.d[t])
        if slot:
            m.add(sum(flags[t]) <= 1)
        if max_exceptions is not None:
            a = m.new_bool_var("")
            exception.append(a)
            m.add(sum(flags[t]) <= 2)
            m.add(sum(flags[t]) <= 1).only_enforce_if(a.Not())
            m.add(sum(flags[t]) >= 2).only_enforce_if(a)
    if max_exceptions is not None:
        m.add(sum(exception) <= max_exceptions)
    for i in p.firms:
        size = M - p.fixed[i]
        w = sum(firms[i])
        m.add(w <= size)
        arc(h[i] - h[None], size, w)
    g = gcd(*(w for w, q in terms)) or 1
    extra = sum((w // g) * q for w, q in terms)
    m.add(extra <= slack // g)
    if objective:
        m.minimize(extra)
    s.parameters.num_search_workers = 1
    s.parameters.linearization_level = 2
    # Keep the non-contiguous subset-sum domains intact during feasibility tests.
    s.parameters.keep_all_feasible_solutions_in_presolve = allowed is not None
    status = s.solve(m)
    if status == cp.INFEASIBLE:
        return None
    assert status == cp.OPTIMAL
    value = s.value(sum(costs)) + 100 * p.fixed_cost
    assert value == f["raw"] * 100 + g * s.value(extra) and value <= cap
    return value


def search(p, pct, slot, lo, hi):
    while lo < hi:
        m = (lo + hi) // 2
        if solve_fixed(p, m, slot, pct, p.x.H * 105) is None:
            lo = m + 1
        else:
            hi = m
    return lo


def run():
    rows = []
    E = load()
    for r in read(BASE / "events_panel.csv"):
        x = E[r["event"]]
        p = Problem(x)
        W = int(r["whole500"])
        a = int(r["flex500"])
        b = int(r["slot_5"])
        for pct in [0, 1, 2, 5, 10, 20, 50, 100]:
            if pct:
                a = search(p, pct, False, a, W)
                b = search(p, pct, True, max(b, a), W)
            rows.append(dict(event=x.e, menu="cut", pct=pct, R0=x.R, whole=W, flex=a, slot=b))
        print(x.e, a, b, flush=True)
    write("cut_compact.csv", rows)


if __name__ == "__main__":
    run()
