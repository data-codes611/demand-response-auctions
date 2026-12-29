"""Minimum common allowance tests for known schedules, at the valuation endpoint."""
from bisect import bisect_right
from fractions import Fraction as F
from itertools import groupby
from math import ceil, inf
from operator import itemgetter

import numpy as np

from models.decision.certificates import (
    ALL,
    books,
    compress,
    defaultdict,
    minimum,
    rates,
    rows,
    save,
    scale,
)
from models.decision.data import here

CAP = F(1, 10)
END = F(1)  # sentinel strictly beyond the closed endpoint
masks = np.arange(ALL + 1)


def paths(curves, bases, zones, policy, v):
    """At an identical premium process all ties before recording the 13 objectives."""
    back = "ordinary" if policy == "exception" else "slot"
    key = "combined" if policy == "combined" else "exception"
    for e, q in curves.items():
        s = [inf] * 13
        book = sorted([(c, r, 0) for c, r in q[back]] + zones[e, key])
        for c, points in groupby(book, itemgetter(0)):
            for _, r, j in points:
                s[j] = min(s[j], r if v == "volume" else c + v * scale * r)
            if min(s) < s[0]:
                yield e, F(c, bases[e]), [min(s[0], x) - min(s) for x in s]
            else:
                yield e, F(c, bases[e]), None


def intervals(path, req, exact):
    # For a test that only distinguishes zero from positive discard strict supersets.
    need = [m for m in req if exact or not any(n != m and n & m == n for n in req)]
    ix = {m: [0] + [j + 1 for j in range(12) if not (m >> j & 1)] for m in need}
    spans = defaultdict(list)
    for e, series in path.items():
        active = {}
        for t, g in series + [(END, None)]:
            for m in need:
                d = min(g[j] for j in ix[m]) if g else 0
                assert d <= req[m]
                if d == req[m] if exact else d > 0:
                    active.setdefault(m, t)
                elif m in active:
                    spans[m].append((active.pop(m), t))
    for m in need:
        out = []
        for l, r in sorted(spans[m]):
            if out and l <= out[-1][1]:
                out[-1] = (out[-1][0], max(r, out[-1][1]))
            else:
                out.append((l, r))
        assert out
        yield m, out


def regions(families):
    # Each family is a union of disjoint witness intervals.
    changes = defaultdict(int)
    for j, f in enumerate(families):
        for l, r in f:
            changes[l] ^= 1 << j
            changes[r] ^= 1 << j
    hit = 0
    prev = None
    for t in sorted(changes):
        if hit:
            yield hit, prev, t
        hit ^= changes[t]
        prev = t
    assert not hit


def select(cells, h):
    # Retain a widest representative per mask. Remove strictly inferior masks.
    by = {}
    for m, l, r in cells:
        width = min(r, CAP) - l
        if m not in by or width > by[m][0]:
            by[m] = width, l, r
    cols = []
    for m in sorted(by, key=int.bit_count, reverse=True):
        if not any(m & b == m for b in cols):
            cols.append(m)
    hits = [sum(1 << i for i, b in enumerate(cols) if b >> j & 1) for j in range(h)]
    assert all(hits)
    if h <= 18:
        pick = minimum(dict.fromkeys(hits, 1), 0)
    else:
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        y = [model.new_bool_var(str(i)) for i in range(len(cols))]
        for a in sorted(set(hits)):
            model.add_bool_or([x for i, x in enumerate(y) if a >> i & 1])
        model.minimize(sum(y))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        assert solver.solve(model) == cp_model.OPTIMAL
        pick = sum(1 << i for i, x in enumerate(y) if solver.value(x))
    assert all(pick & a for a in hits)
    chosen = sorted((by[m][1], by[m][2], m) for i, m in enumerate(cols) if pick >> i & 1)
    return len(cols), chosen


def measured(vectors):
    # Directly minimize over approved zones for every one of the 4,096 lists.
    obs = np.zeros(ALL + 1, dtype=np.int64)
    for g in vectors:
        loss = np.full(ALL + 1, g[0], dtype=np.int64)
        for j, x in enumerate(g[1:]):
            if x < g[0]:
                np.minimum(loss, x, out=loss, where=(masks >> j & 1) != 0)
        np.maximum(obs, loss, out=obs)
    return obs


def record(label, percent, seen, export):
    # The worst loss on this finite set also has a weighted set representation.
    _, _, top = compress((0, 0, x) for x in seen)
    values = np.zeros(ALL + 1, dtype=np.int64)
    for m, (d, _, _) in sorted(top.items()):
        export.append(dict(**label, percent=percent, mask=m, loss=d))
        np.maximum(values, d, out=values, where=(masks & m) == 0)
    assert top and np.array_equal(values, measured(seen))


def coarse(path, true, policy, v, export):
    # Every basis point, 0 to 1,000 inclusive. Skip repeated loss vectors.
    seen = set()
    for steps in path.values():
        for (l, g), (r, _) in zip(steps, steps[1:] + [(END, None)]):
            if g and ceil(l * 10000) < r * 10000:
                seen.add(tuple(g))
    record(dict(policy=policy, v=v, goal="grid"), "all", seen, export)
    loss = measured(seen)
    assert np.all(loss <= true)
    return (
        int(np.sum(loss != true)),
        int(np.sum((loss == 0) & (true > 0))),
        int(np.max(true - loss)),
    )


def observe(path, points):
    seen = set()
    for daily in path.values():
        for t in points:
            g = daily[bisect_right(daily, t, key=itemgetter(0)) - 1][1]
            if g:
                seen.add(tuple(g))
    return seen


def sample(path, points):
    return measured(observe(path, points))


def verify(path, points, true, exact):
    obs = sample(path, points)
    assert np.all(obs <= true) and np.array_equal(
        obs if exact else obs > 0, true if exact else true > 0
    )


def report(label, families, exam, exact, summary, points):
    cells = list(regions(families))
    cols, chosen = select(cells, len(families))

    def count(denom):
        hit = 0
        for m, l, r in cells:
            if ceil(l * denom) < r * denom:
                hit |= m
        return hit.bit_count()

    d = 0
    while count(100 * 10**d) < len(families):
        d += 1
    p = d
    while any(ceil(l * 100 * 10**p) >= r * 100 * 10**p for l, r, m in chosen):
        p += 1
    den = 100 * 10**p
    b = []
    for l, r, m in chosen:
        mid = (l + min(r, CAP)) / 2
        t = F(max(ceil(l * den), min(ceil(r * den) - 1, round(mid * den))), den)
        assert l <= t < r and t <= CAP
        b.append(t)
        points.append(
            dict(
                **label,
                left=l,
                right=min(r, CAP),
                closed=int(r == END),
                test=t,
                percent=f"{float(100*t):.{p}f}",
                hits=m.bit_count(),
            )
        )
    for path, truth in exam:
        verify(path, b, truth, exact)
    summary.append(
        dict(
            **label,
            terms=len(families),
            regions=len(cells),
            maximal=cols,
            tests=len(b),
            attainable_bp=count(10000),
            percent_decimals=d,
            used_decimals=p,
            lists=(ALL + 1) * len(exam),
        )
    )
    print(*label.values(), len(families), len(b), count(10000), d, p)


def complements(path, req):
    # Uniform underestimation over every list, with or without exact detection.
    knots = sorted({t for x in path.values() for t, g in x} | {CAP})
    ix = {t: i for i, t in enumerate(knots)}
    profiles = np.zeros((len(knots), len(req)), dtype=np.int64)
    keep = [[0] + [j + 1 for j in range(12) if not (m >> j & 1)] for m in req]
    for daily in path.values():
        for (t, g), (end, _) in zip(daily, daily[1:] + [(END, None)]):
            if not g:
                continue
            part = profiles[ix[t] : ix.get(end, len(knots))]
            x = [min(g[i] for i in inds) for inds in keep]
            np.maximum(part, x, out=part)
    w = np.array(list(req.values()), dtype=np.int64)
    assert np.array_equal(profiles.max(axis=0), w)
    return knots, profiles, w


def frontier(path, req, true, policy, v, results, examples, checks):
    knots, profiles, w = complements(path, req)
    useful = np.array([not any(n != m and n & m == n for n in req) for m in req])
    errors = w - profiles
    levels = np.unique(errors)
    bits = 1 << np.arange(len(w))
    if policy == "exception" and v == 100:
        cells = [
            i
            for i, l in enumerate(knots)
            if i + 1 == len(knots) or ceil(l * 10000) < knots[i + 1] * 10000
        ]
        tests = [x for x in checks if x["policy"] == policy and x["v"] == v]
        for j, m in enumerate(req):
            scores = {x["percent"]: profiles[bisect_right(knots, x["test"]) - 1, j] for x in tests}
            examples.append(
                dict(zone=m.bit_length(), **scores, grid=max(profiles[cells, j]), worst=w[j])
            )
    for safe in [False, True]:

        def solve(bound):
            target = w - bound
            if safe:
                target = np.maximum(target, useful.astype(int))
            mask = (profiles >= target) @ bits
            ix = np.r_[0, np.flatnonzero(np.diff(mask)) + 1]
            cells = [
                (int(mask[i]), knots[i], knots[j] if j < len(knots) else END)
                for i, j in zip(ix, [*ix[1:], len(knots)])
                if mask[i]
            ]
            return select(cells, len(w))[1]

        for k in range(1, len(w) + 1):
            lo = -1
            hi = len(levels) - 1
            if safe and len(solve(levels[hi])) > k:
                continue
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if len(solve(levels[mid])) <= k:
                    hi = mid
                else:
                    lo = mid
            chosen = solve(levels[hi])
            pts = [(l + min(r, CAP)) / 2 for l, r, m in chosen]
            assert len(pts) <= k
            obs = sample(path, pts)
            miss = np.sum((obs == 0) & (true > 0))
            assert (not safe or not miss) and max(true - obs) == levels[hi]
            results.append(
                dict(
                    policy=policy,
                    v=v,
                    detect=int(safe),
                    cap=k,
                    used=len(pts),
                    error=levels[hi],
                    missed=miss,
                    wrong=np.sum(obs != true),
                    tests=" ".join(map(str, pts)),
                )
            )
            if levels[hi] == 0:
                break


def main():
    curves, bases, _ = books()
    truth = defaultdict(lambda: np.zeros(ALL + 1, dtype=np.int64))
    for r in rows("lists", here):
        truth[r["policy"], r["v"]][int(r["mask"])] = int(r["loss"])
    zones = defaultdict(list)
    for r in rows("zone_steps"):
        zones[int(r["event"]), r["policy"]].append(
            (int(r["increment"]), int(r["R"]), int(r["zone"]))
        )
    req = defaultdict(dict)
    for r in rows("requirements", here):
        req[r["policy"], r["v"]][int(r["mask"])] = int(r["loss"])
    margins = []
    examples = []
    export = []
    pooled = defaultdict(list)
    exam = []
    meshes = []
    summary = []
    points = []
    windows = []
    for policy in ["exception", "contingent", "combined"]:
        for v in rates:
            q = policy, str(v)
            path = defaultdict(list)
            for e, t, g in paths(curves, bases, zones, policy, v):
                if g or (path[e] and path[e][-1][1]):
                    path[e].append((t, g))
            for x in path.values():
                x.insert(0, (F(0), None))
            exam.append((path, truth[q]))
            x, y, z = coarse(path, truth[q], policy, v, export)
            meshes.append(dict(policy=policy, v=v, wrong=x, false_pass=y, max_gap=z))
            for goal in ["flag", "loss"]:
                label = dict(policy=policy, v=v, goal=goal)
                families = []
                for m, f in intervals(path, req[q], goal == "loss"):
                    families.append(f)
                    for l, r in f:
                        windows.append(
                            dict(**label, mask=m, left=l, right=min(r, CAP), closed=int(r == END))
                        )
                start = len(points)
                report(label, families, exam[-1:], goal == "loss", summary, points)
                for test in points[start:]:
                    record(label, test["percent"], observe(path, [test["test"]]), export)
                pooled[goal].extend(families)
            frontier(path, req[q], truth[q], policy, v, margins, examples, points)
    for goal, f in pooled.items():
        report(dict(policy="pooled", v="all", goal=goal), f, exam, goal == "loss", summary, points)
    save("audits", summary)
    save("audit_grid", meshes)
    save("audit_points", points)
    save("audit_intervals", windows)
    save("audit_frontier", margins)
    save("audit_example", examples)
    save("audit_terms", export)


if __name__ == "__main__":
    main()
