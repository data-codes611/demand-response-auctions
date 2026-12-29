"""One forward hull per book. Keep the entry rates of points even after they leave the hull."""
from fractions import Fraction as F
from math import inf

from models.decision.data import books, defaultdict, money, rows, save, scale, values
from models.interval.requirements import compress, minimum

ALL = 2**12 - 1
rates = (*values[1:], "volume")


def codes(m):
    return " ".join(str(j + 1) for j in range(12) if m >> j & 1)


def mark(s):
    return sum(1 << (int(i) - 1) for i in s.split())


def paths(curves, policy):
    """Merge with any ordinary fallback at each cost, including simultaneous ties."""
    key = "combined" if policy == "combined" else "exception"
    back = "ordinary" if policy == "exception" else "slot"
    marks = {
        (int(r["event"]), int(r["increment"])): mark(r["zones"])
        for r in rows("support_steps")
        if r["policy"] == key
    }
    for e, q in curves.items():
        chain = []
        records = []
        low = inf
        for c, r, j in sorted([(c, r, 0) for c, r in q[back]] + [(c, r, 1) for c, r in q[key]]):
            if r >= low:
                continue
            low = r
            while chain:
                start, b, a = chain[-1]
                t = F(c - b, scale * (a - r))
                if t > start:
                    break
                chain.pop()
            chain.append((t if chain else F(0), c, r))
            if j:
                records.append((c, r, marks[e, c], t))
        final = {c for _, c, _ in chain}
        yield e, back, key, [(c, r, m, t, c in final) for c, r, m, t in records]


def rights(entries):
    # For every omitted set, the earliest strict activation of one of its subsets.
    x = [inf] * (ALL + 1)
    for mask, t in entries:
        x[mask] = min(x[mask], t)
    for j in range(12):
        bit = 1 << j
        for m in range(ALL + 1):
            if m & bit:
                x[m] = min(x[m], x[m ^ bit])
    return x[::-1]


def vectors(q, local, steps):
    # Running minima over all affordable ordinary and per-zone schedules.
    best = [[inf] * 13 for _ in rates]
    it = iter(sorted([(c, r, 0) for c, r in q] + local))
    cur = next(it, None)
    for c, r, m, t, final in steps:
        while cur and cur[0] <= c:
            p, a, j = cur
            for v, u in zip(rates, best):
                u[j] = min(u[j], a if v == "volume" else p + scale * v * a)
            cur = next(it, None)
        for v, u in zip(rates, best):
            y = r if v == "volume" else c + scale * v * r
            losses = [max(0, min(u[0], x) - y) for x in u]
            assert min(losses) == 0 and all(x <= losses[0] for x in losses)
            if losses[0]:
                yield v, c, losses


def aggregate(policy, curves, bases, dates, zones):
    steps = []
    by = defaultdict(list)
    for e, back, key, points in paths(curves, policy):
        for c, r, m, t, final in points:
            steps.append(
                dict(
                    policy=policy,
                    event=e,
                    increment=c,
                    base=bases[e],
                    R=r,
                    mask=m,
                    entry=t,
                    terminal=int(final),
                )
            )
        if not points:
            continue
        for v, c, d in vectors(curves[e][back], zones[e, key], points):
            by[v].append((e, c, d))
    safe = rights((r["mask"], r["entry"]) for r in steps)
    naive = rights((r["mask"], r["entry"]) for r in steps if r["terminal"])
    print(
        policy,
        "prefix / terminal / lists with overstated thresholds",
        len(steps),
        sum(r["terminal"] for r in steps),
        sum(x > y for x, y in zip(naive, safe)),
    )
    groups = [[m for m in range(ALL + 1) if m.bit_count() == k] for k in range(13)]
    detail = []
    short = []
    terms = []
    for k, g in enumerate(groups):
        th = max(safe[m] for m in g)
        winners = [m for m in g if safe[m] == th]
        if k <= 8:
            print(k, "rate", th, float(th), codes(winners[0]), len(winners))
    for v in rates:
        losses = {}
        witness = {}
        for period in ["all", "early", "late"]:
            req = (
                by[v]
                if period == "all"
                else [r for r in by[v] if (dates[r[0]] < "2026-10-07") == (period == "early")]
            )
            _, _, top = compress(req)
            w = {m: u[0] for m, u in top.items()}
            losses[period] = [
                max((d for m, d in w.items() if not m & x), default=0) for x in range(ALL + 1)
            ]
            if period == "all":
                witness = w
                terms.extend(
                    dict(policy=policy, v=v, mask=m, loss=d, event=e, increment=c, base=bases[e])
                    for m, (d, e, c) in top.items()
                )
        a, b, h = (losses[j] for j in ["all", "early", "late"])
        for m, x in enumerate(a):
            assert max(b[m], h[m]) == x
            assert (safe[m] == inf if v == "volume" else safe[m] >= v) == (x == 0)
            detail.append(
                dict(
                    policy=policy,
                    v=v,
                    mask=m,
                    safe=safe[m],
                    terminal_only=naive[m],
                    loss=x,
                    early=b[m],
                    late=h[m],
                )
            )
        assert minimum(witness, 0).bit_count() == min(
            m.bit_count() for m, x in enumerate(a) if not x
        )

        def zero(th):
            return th == inf if v == "volume" else th >= v

        for k, g in enumerate(groups):
            opt = min(a[m] for m in g)
            win = [m for m in g if a[m] == opt]
            train = min(b[m] for m in g)
            pre = [m for m in g if b[m] == train]
            th = max(safe[m] for m in g)
            short.append(
                dict(
                    policy=policy,
                    v=v,
                    k=k,
                    best=opt,
                    first=codes(win[0]),
                    ties=len(win),
                    zero=sum(not a[m] for m in g),
                    false_zero=sum(zero(naive[m]) and a[m] > 0 for m in g),
                    worst_false=max((a[m] for m in g if zero(naive[m])), default=0),
                    max_rate=th,
                    rate_list=codes(next(m for m in g if safe[m] == th)),
                    early=train,
                    early_first=codes(pre[0]),
                    early_ties=len(pre),
                    test=h[pre[0]],
                    test_best=min(h[m] for m in pre),
                    test_worst=max(h[m] for m in pre),
                )
            )
        print(
            "V",
            v,
            "size",
            minimum(witness, 0).bit_count(),
            "worst",
            *(min(a[m] for m in g) / (20 if v == "volume" else money) for g in groups[:6]),
            "false zero",
            sum(zero(t) and x > 0 for t, x in zip(naive, a))
        )
    return steps, detail, short, terms


def main():
    curves, bases, dates = books()
    zones = defaultdict(list)
    for r in rows("zone_steps"):
        zones[int(r["event"]), r["policy"]].append(
            (int(r["increment"]), int(r["R"]), int(r["zone"]))
        )
    out = [[], [], [], []]
    for p in ["exception", "contingent", "combined"]:
        for a, b in zip(out, aggregate(p, curves, bases, dates, zones)):
            a.extend(b)
    reference = {(r["policy"], int(r["mask"])): int(r["loss"]) for r in rows("list_losses")}
    for r in out[1]:
        if r["v"] == "volume":
            assert reference[r["policy"], r["mask"]] == r["loss"]
    for table, n in zip(out, ["entry", "lists", "certificates", "requirements"]):
        save(n, table)


if __name__ == "__main__":
    main()
