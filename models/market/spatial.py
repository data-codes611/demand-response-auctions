"""Bound per-period cross-zone reassignment. Supported by National Energy SO Open Data."""
from decimal import Decimal

from models.market.zonal import (
    DATA,
    Counter,
    Problem,
    cp,
    csv,
    defaultdict,
    here,
    load,
    read,
    work,
)


def bounded(p, z, pct, rule, top, lo, hi, seconds=1, price=None, cuts=None):
    if lo == hi:
        return lo, hi, ""
    assert lo < hi
    m = cp.CpModel()
    x = p.x
    q = {}
    cells = defaultdict(list)
    flags = defaultdict(list)
    for b in p.B:
        if price and b.h != price:
            q[b] = b.a
            continue
        c = b.h, z[b.line]
        cells[c].append(b)
        if rule == "W" or b.v == 1 or (rule in ("J", "top_local") and b.i not in top):
            q[b] = b.v * m.new_bool_var("")
        elif rule == "F":
            q[b] = m.new_int_var(0, b.v, "")
        else:
            q[b] = m.new_int_var(0, b.v, "")
            full = m.new_bool_var("")
            split = m.new_bool_var("")
            m.add(q[b] >= b.v * full + split)
            m.add(q[b] <= b.v * full + (b.v - 1) * split)
            flags[c if rule == "top_local" else b.h].append(split)
    exceptions = []
    for h, a in flags.items():
        e = m.new_bool_var("")
        m.add(sum(a) <= 1 + e)
        exceptions.append(e)
        if price or cuts:
            first, second = sorted(p.firms, key=lambda i: -sum(b.v for b in p.B if b.i == i))[:2]
            A, B, C, D = weights
            v = A * sum(q[b] for b in p.S[h, first]) + B * sum(q[b] for b in p.S[h, second])
            val = v + C * sum(q[b] * b.p for b in x.groups[h]) + D * e
            if cuts:
                m.add(val >= cuts[h])
                m.add(
                    val <= cuts[h] + hi * (A + B) + C * (x.H * 105 // 100) + D - sum(cuts.values())
                )
    m.add(sum(exceptions) <= 1)
    for h in p.c:
        m.add(sum(q[b] for b in x.groups[h]) == x.d[h])
        limit = x.d[h] * pct // 100
        dev = []
        for (t, _), g in cells.items():
            if t != h:
                continue
            u = m.new_int_var(0, limit, "")
            change = sum(q[b] - b.a for b in g)
            m.add(change <= u)
            m.add(change >= -limit)
            dev.append(u)
        m.add(sum(dev) <= limit)
    totals = defaultdict(list)
    for (h, i), bids in p.S.items():
        v = sum(q[b] for b in bids)
        m.add(v <= p.c[h])
        totals[i].append(v)
    R = m.new_int_var(lo, hi, "")
    for i in p.firms:
        m.add(sum(totals[i]) + p.fixed[i] <= R)
    budget = x.H * 105 // 100
    if price:
        m.minimize(val)
    else:
        m.add(sum(b.p * q[b] for b in p.B) + p.fixed_cost <= budget)
        m.minimize(R)
    s = cp.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.linearization_level = 2
    s.parameters.max_deterministic_time = seconds
    status = s.solve(m)
    if price:
        assert status == cp.OPTIMAL
        return s.value(val)
    assert status in (cp.OPTIMAL, cp.FEASIBLE, cp.UNKNOWN)
    lower = max(lo, round(s.best_objective_bound))  # integral exposure, CP-SAT integer lower bound
    if status == cp.UNKNOWN:
        return lower, hi, ""
    y = {b: s.value(v) for b, v in q.items()}
    r = p.metrics(y)
    assert r["R"] == s.value(R) and r["raw"] <= budget
    tv = Counter()
    for (h, _), g in cells.items():
        tv[h] += abs(sum(y[b] - b.a for b in g))
    assert all(v <= 2 * (x.d[h] * pct // 100) for h, v in tv.items())
    k = Counter((b.h, z[b.line]) if rule == "top_local" else b.h for b in y if 0 < y[b] < b.v)
    assert rule != "W" or not k
    assert rule == "F" or sum(max(0, v - 1) for v in k.values()) <= 1
    assert rule not in ("J", "top_local") or all(b.i in top for b in y if 0 < y[b] < b.v)
    assert lower <= r["R"] <= hi
    assert status != cp.OPTIMAL or lower == r["R"], (
        x.e,
        pct,
        rule,
        lower,
        r["R"],
        s.best_objective_bound,
    )
    return lower, r["R"], " ".join(f"{b.line}:{v}" for b, v in y.items() if v != b.a)


def inputs():
    events = load()
    bids = list(read(DATA / "offers.csv"))
    z = {k: r["Zone"] for k, r in enumerate(bids, 2)}
    caps = {
        (r["Event ID"], r["From_UTC"]): dict(v.split(":") for v in r["Zonal Cap"].split(","))
        for r in read(DATA / "requirements.csv")
        if r["Service Requirement Type"] == "Live"
    }
    start = {r["event"]: r for r in read(here / "zonal.csv")}
    end = {r["event"]: r for r in read(work / "joint.csv") if r["rule"] == "offer4"}
    assert len(start) == 114 and start.keys() == end.keys()
    for e, row in start.items():
        x = events[e]
        p = Problem(x)
        assert set(x.mix) == set(p.c)
        for h in p.c:
            offers = Counter()
            for b in x.groups[h]:
                r = bids[b.line - 2]
                assert (r["Event ID"], r["From_UTC"], r["Registered DFS Participant"]) == (
                    e,
                    h,
                    b.i,
                )
                offers["Z" + z[b.line]] += b.v
            assert all(q <= 10 * Decimal(caps[e, h][c]) for c, q in offers.items())
        assert end[e]["F"] == end[e]["one_extra"]
        yield p, z, set(end[e]["allowed"].split("|")), row, end[e]


rules = ["F", "W", "J", "all_one", "top_local"]
grid = [0, 1, 5, 10, 20, 100]


def panel():
    for p, z, top, a, b in inputs():
        sol = {}
        for k in rules:
            start = int(a[k])
            end = int(b[k if k in ("W", "F") else "one_extra"])
            sol[0, k] = (start, start, "")
            sol[100, k] = (end, end, "")
        for pct0, pct in zip(grid, grid[1:-1]):
            for k in rules:
                lo = max(sol[100, k][0], sol.get((pct, "F"), (0,))[0])
                hi = sol[pct0, k][1]
                if k in ("J", "all_one", "top_local"):
                    hi = min(hi, sol[pct, "W"][1])
                if k in ("all_one", "top_local"):
                    hi = min(hi, sol[pct, "J"][1])
                sol[pct, k] = bounded(p, z, pct, k, top, lo, hi)
        # Valid lower bounds propagate from more permissive policies and larger mobility.
        for idx in range(len(grid) - 1, -1, -1):
            pct = grid[idx]
            for k in ("F", "top_local", "all_one", "J", "W"):
                lo, hi, witness = sol[pct, k]
                if idx + 1 < len(grid):
                    lo = max(lo, sol[grid[idx + 1], k][0])
                if k == "J":
                    lo = max(lo, sol[pct, "all_one"][0], sol[pct, "top_local"][0])
                if k == "W":
                    lo = max(lo, sol[pct, "J"][0])
                assert lo <= hi
                sol[pct, k] = lo, hi, witness
        for pct in grid:
            for k in rules:
                lo, hi, w = sol[pct, k]
                if lo < hi:
                    print("interval", p.x.e, pct, k, lo, hi, flush=True)
                yield dict(
                    event=p.x.e, tag=p.x.tag, pct=pct, rule=k, R0=p.x.R, lo=lo, hi=hi, witness=w
                )


def initial():
    with (here / "spatial.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, "event tag pct rule R0 lo hi witness".split())
        writer.writeheader()
        for r in panel():
            writer.writerow(r)
            if r["pct"] == 100 and r["rule"] == "top_local":
                out.flush()
                print(r["event"], flush=True)


# Nonnegative multipliers from exploratory column generation. The certificate
# only needs integer minima and a common feasible allocation.
weights = (5415000000, 4585000000, 39, 115170000000)


def close260(p, z, top, raw):
    assert not p.fixed_cost and len(p.c) == 8 and p.x.e == "260"
    cuts = {h: bounded(p, z, 5, "all_one", top, 0, p.x.Q, 2, price=h) for h in p.c}
    A, B, C, D = weights
    bound = sum(cuts.values()) - C * (p.x.H * 105 // 100) - D
    target = (bound + A + B - 1) // (A + B)
    assert bound == 8792803140500 and target == 880
    _, u, w = bounded(p, z, 5, "J", top, target - 1, target, 5, cuts=cuts)
    assert w and u == target
    for k in ("J", "all_one"):
        r = raw["260", 5, k]
        assert int(r["lo"]) <= target <= int(r["hi"])
        r.update(lo=target, hi=target, witness=w)


def refine():
    raw = {(r["event"], int(r["pct"]), r["rule"]): r for r in read(here / "spatial.csv")}
    assert len(raw) == 114 * len(grid) * len(rules)
    for p, z, top, a, b in inputs():
        e = p.x.e
        if e == "260":
            close260(p, z, top, raw)
        for pct in grid:
            for k in rules:
                r = raw[e, pct, k]
                lo, hi = int(r["lo"]), int(r["hi"])
                if lo == hi:
                    continue
                if k in ("J", "top_local", "all_one"):
                    hi = min(hi, int(raw[e, pct, "W"]["hi"]))
                if k in ("top_local", "all_one"):
                    hi = min(hi, int(raw[e, pct, "J"]["hi"]))
                l, u, w = bounded(p, z, pct, k, top, lo, hi, 2)
                assert lo <= l <= u <= hi
                if w or u < int(r["hi"]):
                    r["witness"] = w
                r["lo"], r["hi"] = l, u
                print("refined", e, pct, k, l, u, flush=True)
    with (here / "spatial_final.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, "event tag pct rule R0 lo hi witness".split())
        writer.writeheader()
        writer.writerows(raw.values())


def summary():
    raw = {(r["event"], int(r["pct"]), r["rule"]): r for r in read(here / "spatial_final.csv")}
    assert len(raw) == 114 * len(grid) * len(rules)
    totals = Counter()
    for p, z, top, a, b in inputs():
        x = p.x
        for j, t in enumerate(grid):
            for k in rules:
                r = raw[x.e, t, k]
                lo, hi = int(r["lo"]), int(r["hi"])
                assert lo == hi, (x.e, t, k, lo, hi)
                if k == "J":
                    assert int(raw[x.e, t, "all_one"]["lo"]) == lo
                assert int(r["R0"]) == x.R and int(a[k]) >= hi >= lo >= int(
                    b[k if k in ("F", "W") else "one_extra"]
                )
                f = raw[x.e, t, "F"]
                assert int(f["lo"]) == int(f["hi"]) <= lo
                if t in (0, 100):
                    assert (
                        lo == hi == int(a[k] if not t else b[k if k in ("F", "W") else "one_extra"])
                    )
                elif r["witness"]:
                    edits = dict(map(int, s.split(":")) for s in r["witness"].split())
                    assert edits.keys() <= {b.line for b in p.B}
                    y = {b: edits.get(b.line, b.a) for b in p.B}
                    metrics = p.metrics(y)
                    assert metrics["R"] == hi and 100 * metrics["raw"] <= 105 * x.H
                    changes = Counter()
                    flags = Counter()
                    for bid, v in y.items():
                        c = bid.h, z[bid.line]
                        changes[c] += v - bid.a
                        if 0 < v < bid.v:
                            assert k != "W" and (k not in ("J", "top_local") or bid.i in top)
                            flags[c if k == "top_local" else bid.h] += 1
                    assert k == "F" or sum(max(0, n - 1) for n in flags.values()) <= 1
                    assert all(
                        sum(abs(v) for (h, _), v in changes.items() if h == u)
                        <= 2 * (x.d[u] * t // 100)
                        for u in p.c
                    )
                elif hi < x.R:
                    sources = [raw[x.e, grid[j - 1], k]]
                    if k in ("J", "top_local", "all_one"):
                        sources.append(raw[x.e, t, "W"])
                    if k in ("top_local", "all_one"):
                        sources.append(raw[x.e, t, "J"])
                    assert any(int(s["hi"]) <= hi for s in sources)
                for col, v in dict(
                    lo=lo,
                    hi=hi,
                    base=x.R,
                    hits=int(hi == int(f["lo"])),
                    possible=int(lo == int(f["lo"])),
                    open=int(lo < hi),
                ).items():
                    totals[t, k, col] += v
    rows = []
    for t in grid:
        w, W = totals[t, "W", "lo"], totals[t, "W", "hi"]
        f = totals[t, "F", "lo"]
        for k in rules:
            l, u = totals[t, k, "lo"], totals[t, k, "hi"]
            h = totals[t, k, "base"]
            rows.append(
                dict(
                    pct=t,
                    rule=k,
                    reduction_lo=(h - u) / 20,
                    reduction_hi=(h - l) / 20,
                    retained_lo=0 if k == "W" else 100 * (w - u) / (w - f),
                    retained_hi=0 if k == "W" else 100 * (W - l) / (W - f),
                    gap_lo=(l - f) / 20,
                    gap_hi=(u - f) / 20,
                    matches=totals[t, k, "hits"],
                    possible=totals[t, k, "possible"],
                    open=totals[t, k, "open"],
                )
            )
    with (here / "spatial_summary.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    initial()
    refine()
    summary()
