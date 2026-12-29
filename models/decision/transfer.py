"""Carry tests from the first 61 auctions to the last 53, including all minimum ties."""
from fractions import Fraction as F
from functools import lru_cache, reduce
from operator import or_
from statistics import median

import numpy as np

from models.decision.audits import (
    ALL,
    CAP,
    books,
    complements,
    compress,
    defaultdict,
    here,
    intervals,
    paths,
    rates,
    regions,
    rows,
    sample,
    save,
    select,
)


@lru_cache(None)
def missing(m):
    # Bit i stands for approval list i. Generate every subset of the allowed complement.
    allowed = ALL ^ m
    j = allowed
    out = 1
    while j:
        out |= 1 << j
        j = (j - 1) & allowed
    return out


def effects(test, true, exact):
    pos = defaultdict(int)
    for x, w in enumerate(true):
        if w:
            pos[int(w)] |= 1 << x
    target = reduce(or_, pos.values(), 0)
    changes = defaultdict(dict)
    for e, series in test.items():
        last = 0
        for t, g in series:
            hit = 0
            if g:
                for d in set(g) & pos.keys() if exact else (1,):
                    m = sum(1 << j for j, x in enumerate(g[1:]) if x < d)
                    hit |= missing(m) & (pos[d] if exact else target)
            if hit != last:
                changes[t][e] = last = hit
    active = {}
    seen = 0
    out = {F(0): 0}
    for t, delta in sorted(changes.items()):
        active.update(delta)
        hit = reduce(or_, active.values(), 0)
        if hit != out[next(reversed(out))]:
            out[t] = hit
        seen |= hit
    assert seen == target
    return target, out


def possible(families, tag):
    cells = list(regions(families))
    _, chosen = select(cells, len(families))
    k = len(chosen)
    fixed = tuple((l + min(r, CAP)) / 2 for l, r, m in chosen)
    early = {t: 0 for m, l, t in cells if t <= CAP}
    early.update({l: m for m, l, r in cells})
    a = b = 0
    patterns = {}
    for t in sorted(set(early) | set(tag)):
        a = early.get(t, a)
        b = tag.get(t, b)
        if a:
            patterns.setdefault((a, b), t)
    # For each reached mask, a longer partial cover cannot belong to a minimum cover.
    full = (1 << len(families)) - 1
    state = {0: {0: ()}}
    depth = {0: 0}
    for x in range(full):
        if x not in depth or depth[x] >= k:
            continue
        for (a, b), t in patterns.items():
            z = x | a
            d = depth[x] + 1
            if z == x or depth.get(z, d) < d or (d == k and z != full):
                continue
            if d < depth.get(z, k + 1):
                depth[z] = d
                state[z] = {}
            for y, p in state[x].items():
                state[z].setdefault(y | b, p + (t,))
    ties = state[full]
    assert depth[full] == k
    return ties, len(patterns), fixed


def extent(families, test, true, exact):
    target, tag = effects(test, true, exact)
    ties, n, fixed = possible(families, tag)
    best = max(ties, key=int.bit_count)
    worst = min(ties, key=int.bit_count)
    return (
        target,
        n,
        len(ties),
        fixed,
        {
            name: (target ^ m, tuple(sorted(ties[m])))
            for name, m in [("best", best), ("worst", worst)]
        },
    )


def weights(path):
    _, _, terms = compress((e, t, g) for e, q in path.items() for t, g in q if g)
    return {m: w[0] for m, w in terms.items()}


def marks(path, exact):
    return [f for m, f in intervals(path, weights(path), exact)]


def count(families):
    return len(select(list(regions(families)), len(families))[1]) if families else 0


def worst_error(families, test, true):
    # Same shortest covers. For each tolerance track which late complements it satisfies.
    req = weights(test)
    knots, profiles, w = complements(test, req)
    error = w - profiles
    levels = np.unique(error)
    bits = 1 << np.arange(len(w))
    target = (1 << len(w)) - 1

    def table(bound):
        mask = (error <= bound) @ bits
        idx = np.r_[0, np.flatnonzero(np.diff(mask)) + 1]
        return possible(families, {knots[j]: int(mask[j]) for j in idx})[0]

    ans = []
    for all_ties in (False, True):
        lo = -1
        hi = len(levels) - 1
        while hi > lo + 1:
            mid = (lo + hi) // 2
            sets = table(levels[mid])
            if target in sets and (not all_ties or len(sets) == 1):
                hi = mid
            else:
                lo = mid
        if all_ties and lo >= 0:
            ties = table(levels[lo])
            points = next(w for y, w in ties.items() if y != target)
        else:
            points = table(levels[hi])[target]
        assert max(true - sample(test, points)[: len(true)]) == levels[hi]
        ans.append((int(levels[hi]), tuple(sorted(points))))
    return ans


def selfcheck():
    from itertools import combinations
    from random import Random

    rng = Random(28816)
    tested = 0
    for j in range(100):
        # Two independent small period portfolios sharing five allowance intervals.
        arrays = []
        direct = []
        for group in range(2):
            book = {}
            brute = np.zeros((5, 8), dtype=int)
            for e in range(2):
                book[e] = [(F(0), None)]
                for i in range(5):
                    g = [rng.randrange(5) for z in range(3)]
                    g[rng.randrange(3)] = 0
                    g = [max(g)] + g + [max(g)] * 9
                    book[e].append((F(i + 1, 50), g))
                    for m in range(8):
                        d = min([g[0]] + [g[z + 1] for z in range(3) if m >> z & 1])
                        brute[i, m] = max(brute[i, m], d)
            arrays.append(book)
            direct.append(brute)
        for flag in range(2):
            a, b = (x > 0 if flag else x for x in direct)
            possible = []
            sizes = []
            for k in range(1, 6):
                for subset in combinations(range(5), k):
                    if np.array_equal(a[list(subset)].max(axis=0), a.max(axis=0)):
                        sizes.append(
                            max(direct[1].max(axis=0) - direct[1][list(subset)].max(axis=0))
                        )
                        possible.append(tuple(b[list(subset)].max(axis=0) < b.max(axis=0)))
                if possible:
                    break
            forms = marks(arrays[0], not flag)
            _, _, distinct, fixed, limits = extent(
                forms, arrays[1], direct[1].max(axis=0), not flag
            )
            assert len(fixed) == k and len(set(possible)) == distinct
            assert min(map(sum, possible)) == limits["best"][0].bit_count()
            assert max(map(sum, possible)) == limits["worst"][0].bit_count()
            assert [x for x, w in worst_error(forms, arrays[1], direct[1].max(axis=0))] == [
                min(sizes),
                max(sizes),
            ]
            tested += 1
    print("verified all shortest test ties in", tested, "small transfer problems", flush=True)


def main():
    curves, bases, dates = books()
    assert sum(day < "2026-10-07" for day in dates.values()) == 61
    zones = defaultdict(list)
    for r in rows("zone_steps"):
        zones[int(r["event"]), r["policy"]].append(
            (int(r["increment"]), int(r["R"]), int(r["zone"]))
        )
    truth = defaultdict(lambda: np.zeros((2, ALL + 1), dtype=np.int64))
    for r in rows("lists", here):
        truth[r["policy"], r["v"]][:, int(r["mask"])] = int(r["early"]), int(r["late"])
    out = []
    ties = []
    impact = []
    ranges = []
    for p in ("exception", "contingent", "combined"):
        for v in rates:
            early, late = defaultdict(list), defaultdict(list)
            train, true = truth[p, str(v)]
            for e, t, g in paths(curves, bases, zones, p, v):
                path = early if dates[e] < "2026-10-07" else late
                if g or (path[e] and path[e][-1][1]):
                    path[e].append((t, g))
            for q in [early, late]:
                for series in q.values():
                    series.insert(0, (F(0), None))
            for goal in ["flag", "loss"]:
                exact = goal == "loss"
                before = marks(early, exact)
                after = marks(late, exact)
                target, n, r, fixed, limits = extent(before, late, true, exact)
                scores = {}
                low, high = worst_error(before, late, true)
                for d, w in [low, high]:
                    ref = sample(early, w)
                    assert (
                        np.array_equal(ref, train) if exact else np.array_equal(ref > 0, train > 0)
                    )
                ranges.append(
                    dict(
                        policy=p,
                        v=v,
                        goal=goal,
                        smallest=low[0],
                        largest=high[0],
                        best=" ".join(map(str, low[1])),
                        worst=" ".join(map(str, high[1])),
                    )
                )
                for name, (mistake, w) in dict(typical=(None, fixed), **limits).items():
                    a = sample(early, w)
                    b = sample(late, w)
                    assert np.all(b <= true) and np.all(a <= train)
                    assert np.array_equal(a, train) if exact else np.array_equal(a > 0, train > 0)
                    diff = np.flatnonzero(b < true if exact else (b == 0) & (true > 0))
                    if mistake is not None:
                        assert int(mistake) == sum(1 << int(j) for j in diff)
                    scores[name] = len(diff)
                    if name == "typical":
                        short = true - b
                        assert low[0] <= max(short) <= high[0]
                        missed = np.flatnonzero((true > 0) & (b == 0))
                        i = int(np.argmax(short))
                        positive = short[true > 0]
                        impact.append(
                            dict(
                                policy=p,
                                v=v,
                                goal=goal,
                                positive=len(positive),
                                zero=len(missed),
                                max_undetected=max(true[missed], default=0),
                                under=np.sum(positive > 0),
                                median=F(median(map(int, positive))),
                                largest=short[i],
                                mask=i,
                                actual=true[i],
                                measured=b[i],
                            )
                        )
                    ties.append(
                        dict(
                            policy=p,
                            v=v,
                            goal=goal,
                            selection=name,
                            wrong=len(diff),
                            tests=" ".join(map(str, w)),
                        )
                    )
                assert scores["best"] <= scores["typical"] <= scores["worst"]
                extra = count(
                    [q for q in after if not any(a <= t < b for a, b in q for t in fixed)]
                )
                joint = count(before + after)
                assert max(len(fixed), count(after)) <= joint <= len(fixed) + extra
                out.append(
                    dict(
                        policy=p,
                        v=v,
                        goal=goal,
                        early=len(fixed),
                        late=count(after),
                        vulnerable=target.bit_count(),
                        patterns=n,
                        sets=r,
                        **scores,
                        add=extra,
                        joint=joint
                    )
                )
                print(*out[-1].values(), flush=True)
    save("transfer", out)
    save("transfer_size", impact)
    save("transfer_error", ranges)
    save("transfer_tests", ties)


if __name__ == "__main__":
    selfcheck()
    main()
