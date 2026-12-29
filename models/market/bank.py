"""Non-borrowing replay and exact allocation bounds for the same event frontiers."""
import csv
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from itertools import groupby

from models.paths import DATA
from models.paths import MARKET as base


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (base / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def envelope(g):
    hull = []
    for k, v in enumerate(g):
        while len(hull) > 1:
            i, j = hull[-2:]
            if (g[j] - g[i]) * (k - j) > (v - g[j]) * (j - i):
                break
            hull.pop()
        hull.append(k)
    for i, j in zip(hull, hull[1:]):
        yield i, j, Fraction(g[j] - g[i], j - i)


def allocate(order, g, quota, protected, credit):
    # A state is the exact number used. Store the best prefix and one predecessor.
    cap = sum(quota[e] for e in order)
    limit = 0 if credit else cap
    values = {0: (0, 0)}
    parents = []
    for e in order:
        if credit:
            limit += quota[e]
        u = g[e]
        ref = u[min(quota[e], len(u) - 1)]
        floor = ref if protected else 0
        new = {}
        parent = {}
        for k, v in enumerate(u):
            if v < floor or (k and u[k - 1] == v):
                continue
            for count, prior in values.items():
                s = count + k
                candidate = (prior[0] + v, prior[1] - int(v < ref))
                if s <= limit and new.get(s, (-1, 0)) < candidate:
                    new[s] = candidate
                    parent[s] = k
        values = new
        parents.append(parent)
    n = max(values, key=lambda q: (values[q], -q))
    selected = {}
    for e, par in zip(reversed(order), reversed(parents)):
        selected[e] = par[n]
        n -= par[n]
    assert n == 0
    return selected, {k: v[0] for k, v in values.items()}


def replay(order, g, quota, prices=None):
    used = {}
    bank = 0
    for e in order:
        bank += quota[e]
        u = g[e]
        k0 = u.index(u[min(quota[e], len(u) - 1)])
        price = prices[e] if prices else 0
        used[e] = max(range(k0, min(bank + 1, len(u))), key=lambda k: u[k] - k * price)
        bank -= used[e]
        assert bank >= 0
    return used


def run():
    stamps = {}
    for row in read(DATA / "requirements.csv"):
        e = int(row["Event ID"])
        t = datetime.strptime(row["DFS Submission Time_Local"].replace("/", "-"), "%d-%m-%Y %H:%M")
        assert stamps.setdefault(e, t) == t
    counts = read(base / "counts.csv")
    quota = {int(r["event"]): int(r["periods"]) + 1 for r in counts}
    n = sum(quota.values())
    order = sorted(quota, key=lambda e: (stamps[e], e))
    g = defaultdict(list)
    data = read(base / "workload.csv")
    for row in data:
        e = int(row["event"])
        assert int(row["k"]) == len(g[e]) and int(row["R"]) >= int(row["group_floor"])
        g[e].append(int(row["gain"]))
    assert len(g) == 114 and n == 657 and len(data) == 1051
    for r in counts:
        u = g[int(r["event"])]
        assert len(u) == int(r["top_local"]) + 1 and u[0] == 0 and sorted(u) == u

    def gain(a):
        return sum(g[e][a[e]] for e in a)

    home = {e: g[e].index(g[e][min(quota[e], len(g[e]) - 1)]) for e in order}
    maxk = {e: len(g[e]) - 1 for e in order}
    assert (gain(home), gain(maxk), sum(maxk.values())) == (10959, 13692, 937)
    plans = {"expire": home}
    prices = {}
    past = []
    released = 0
    for _, events in groupby(order, key=lambda e: stamps[e].date()):
        price = sorted(past, reverse=True)[released] if len(past) > released else Fraction(0)
        for e in events:
            prices[e] = price
            released += quota[e] - home[e]
            for i, j, s in envelope(g[e][home[e] :]):
                past.extend([s] * (j - i))
    for reset in ["month", "season"]:
        now = {}
        safe = {}
        best = {}
        priced = {}
        for _, events in groupby(order, key=lambda e: stamps[e].month if reset == "month" else 0):
            group = list(events)
            for p, sub in [
                (now, replay(group, g, quota)),
                (priced, replay(group, g, quota, prices)),
                (safe, allocate(group, g, quota, True, True)[0]),
                (best, allocate(group, g, quota, False, True)[0]),
            ]:
                p.update(sub)
                balance = 0
                for e in group:
                    balance += quota[e] - p[e]
                    assert balance >= 0
        assert gain(home) <= gain(now) <= gain(safe) <= gain(best)
        plans[reset + "_now"] = now
        assert gain(home) <= gain(priced) <= gain(safe)
        plans[reset + "_price"] = priced
        plans[reset + "_protected"] = safe
        plans[reset + "_best"] = best
    plans["pool_protected"] = allocate(order, g, quota, True, False)[0]
    plans["pool"], values = allocate(order, g, quota, False, False)
    plans["unlimited"] = maxk
    assert gain(plans["pool"]) == max(values.values()) >= gain(plans["season_best"])
    alt = sorted(quota, key=lambda e: (stamps[e], -e))
    for f in [
        lambda seq: replay(seq, g, quota),
        lambda seq: replay(seq, g, quota, prices),
        lambda seq: allocate(seq, g, quota, True, True)[0],
        lambda seq: allocate(seq, g, quota, False, True)[0],
    ]:
        print("simultaneous tie order", gain(f(order)), gain(f(alt)))
    rows = []
    summary = []
    for policy, a in plans.items():
        diff = [g[e][a[e]] - g[e][home[e]] for e in order]
        if policy.endswith(("_protected", "_now", "_price")):
            assert min(diff) >= 0
        summary.append(
            dict(
                policy=policy,
                used=sum(a.values()),
                gain=gain(a) / 20,
                share=100 * gain(a) / 13695,
                better=sum(x > 0 for x in diff),
                worse=sum(x < 0 for x in diff),
                worst=min(diff) / 20,
                full=sum(g[e][a[e]] == g[e][-1] for e in order),
            )
        )
        for e in order:
            rows.append(
                dict(
                    policy=policy,
                    event=e,
                    timestamp=stamps[e].isoformat(),
                    quota=quota[e],
                    used=a[e],
                    gain=g[e][a[e]],
                    change=g[e][a[e]] - g[e][home[e]],
                    price_ticks=str(prices[e]),
                )
            )
    write("allocation", rows)
    write("allocation_summary", summary)
    for r in summary:
        print(r)
    # All aggregate budgets, independent LP by slopes and feasible one-event repair.
    _, dp = allocate(order, g, maxk, False, False)
    segments = []
    diag = []
    for e in order:
        u = g[e]
        gaps = [Fraction(0)] * len(u)
        for i, j, s in envelope(u):
            segments.append((-s, e, i, j))
            for k in range(i + 1, j):
                gaps[k] = u[i] + (k - i) * s - u[k]
        assert min(gaps) >= 0
        for k, v in enumerate(u):
            diag.append(
                dict(
                    event=e,
                    k=k,
                    gain=v,
                    gap=float(gaps[k]),
                    efficient=int(k > 0 and v > u[k - 1]),
                    unsupported=int(gaps[k] > 0),
                )
            )
    write("support", diag)
    # Exact integer knapsack is independent of the sorted hull expansion.
    capacity = total = best = 0
    pts = [dict(q=0, optimum=0, relax=0, repair=0, cut=0)]
    for minus, e, i, j in sorted(segments):
        for k in range(i + 1, j + 1):
            capacity += 1
            best = max(best, dp.get(capacity, 0))
            lp = total - (k - i) * minus
            repair = total + g[e][k] - g[e][i]
            assert repair <= best <= lp
            pts.append(dict(q=capacity, optimum=best, relax=float(lp), repair=repair, cut=e))
        total += g[e][j] - g[e][i]
    assert total == gain(maxk) and pts[n]["optimum"] == gain(plans["pool"])
    write("pooled_curve", pts)
    print(
        "efficient exceptions",
        sum(x["efficient"] * x["unsupported"] for x in diag),
        "of",
        sum(x["efficient"] for x in diag),
        "max gap",
        max(x["gap"] for x in diag),
    )
    print(
        "pooled",
        pts[n],
        "max relax",
        max(r["relax"] - r["optimum"] for r in pts),
        "max repair",
        max(r["optimum"] - r["repair"] for r in pts),
    )


if __name__ == "__main__":
    run()
