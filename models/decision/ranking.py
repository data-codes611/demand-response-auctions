"""Direct budget enumeration. Compare the decision sets, including every optimal tie."""
from collections import defaultdict
from fractions import Fraction

import numpy as np

from models.decision.data import books, here, rows, save, scale

N = 1 << 12


def schedules(events, bases, zones, policy, v):
    # Form cumulative minima independently in each zone. The fallback is always usable.
    base = "ordinary" if policy == "exception" else "slot"
    local = "combined" if policy == "combined" else "exception"
    for e, book in events.items():
        lines = book[base]
        opt = zones[e, local]
        if not opt:
            continue
        c, r, j = np.asarray([(a, b, 0) for a, b in lines] + opt, np.int64).T
        assert min(c) == 0 and 10 * max(c) <= bases[e] and bases[e] > 0
        cost, i = np.unique(c, return_inverse=True)
        a = np.full((len(cost), 13), np.iinfo(np.int64).max)
        np.minimum.at(a, (i, j), r if v == "volume" else c + r * (v * scale))
        np.minimum.accumulate(a, axis=0, out=a)
        np.minimum(a, a[:, 0:1], out=a)
        yield e, cost, a - a.min(axis=1, keepdims=True)


def all_lists(g):
    # Each successive block adds one new zone to every list in the preceding block.
    out = np.empty((len(g), N), np.int64)
    out[:, 0] = g[:, 0]
    for j in range(12):
        k = 1 << j
        np.minimum(out[:, :k], g[:, j + 1 : j + 2], out=out[:, k : 2 * k])
    return out


def worst(data):
    out = np.zeros(N, np.int64)
    for g in data:
        g = g[g[:, 0] > 0]
        for j in range(0, len(g), 128):
            np.maximum(out, all_lists(g[j : j + 128]).max(axis=0), out=out)
    return out


def inputs():
    events, bases, dates = books()
    zones = defaultdict(list)
    for x in rows("zone_steps"):
        zones[int(x["event"]), x["policy"]].append(
            tuple(int(x[n]) for n in ["increment", "R", "zone"])
        )
    return events, bases, dates, zones


def main():
    events, bases, dates, zones = inputs()
    assert max(bases.values()) * 1000 < 2**63
    grid_terms = defaultdict(list)
    for r in rows("audit_terms", here):
        if r["goal"] == "grid":
            grid_terms[r["policy"], r["v"]].append((int(r["mask"]), int(r["loss"])))
    truth = defaultdict(lambda: np.full((3, N), -1, np.int64))
    for x in rows("lists", here):
        truth[x["policy"], x["v"]][:, int(x["mask"])] = [
            int(x[i]) for i in ["loss", "early", "late"]
        ]
    pts = defaultdict(list)
    for x in rows("audit_points", here):
        if x["goal"] == "loss":
            pts[x["policy"], x["v"]].append(Fraction(x["test"]))
    old = {
        (x["policy"], x["v"]): list(map(Fraction, x["tests"].split()))
        for x in rows("transfer_tests", here)
        if x["goal"] == "loss" and x["selection"] == "typical"
    }
    transfer = {
        (x["policy"], x["v"]): x for x in rows("transfer_size", here) if x["goal"] == "loss"
    }
    masks = np.arange(N)
    size = np.array([i.bit_count() for i in range(N)])
    result = []
    for row in rows("audit_grid", here):
        p, rate = key = row["policy"], row["v"]
        v = rate if rate == "volume" else int(rate)
        curves = list(schedules(events, bases, zones, p, v))

        def measure(rates, early=None):
            return worst(
                g[
                    np.unique(
                        np.searchsorted(c, [(t * bases[e]) // 1 for t in rates], side="right") - 1
                    )
                ]
                for e, c, g in curves
                if early is None or early == (dates[e] < "2026-10-07")
            )

        full, start, end = truth[key]
        assert np.array_equal(worst(g for e, c, g in curves), full)
        assert np.array_equal(measure(pts[key]), full)
        assert np.array_equal(measure(old[key], True), start)
        late = measure(old[key], False)
        assert np.all(late <= end)
        assert [np.sum(late < end), np.sum((late == 0) & (end > 0)), max(end - late)] == [
            int(transfer[key][n]) for n in ["under", "zero", "largest"]
        ]
        # All 1,001 budgets explicitly, using the event's own integer expenditure cap.
        mesh = worst(
            g[
                np.unique(
                    np.searchsorted(
                        c, np.arange(1001, dtype=np.int64) * bases[e] // 10000, side="right"
                    )
                    - 1
                )
            ]
            for e, c, g in curves
        )
        coded = np.zeros(N, np.int64)
        for m, d in grid_terms[key]:
            np.maximum(coded, d, out=coded, where=(masks & m) == 0)
        assert np.array_equal(mesh, coded) and np.all(mesh <= full)
        delta = max(full - mesh)
        assert [np.sum(mesh < full), np.sum((mesh == 0) & (full > 0)), delta] == [
            int(row[n]) for n in ["wrong", "false_pass", "max_gap"]
        ]
        for k in range(13):
            pool = masks[size == k]
            a, b = full[pool].min(), mesh[pool].min()
            opt, grid = (pool[y[pool] == z] for y, z in [(full, a), (mesh, b)])
            overlap = np.intersect1d(opt, grid)
            highest = full[grid].max()
            assert 0 <= highest - a <= highest - b <= delta
            result.append(
                dict(
                    policy=p,
                    v=rate,
                    k=k,
                    lists=len(pool),
                    under=np.sum(mesh[pool] < full[pool]),
                    best=a,
                    grid_best=b,
                    optimal=len(opt),
                    grid_optimal=len(grid),
                    common=len(overlap),
                    opt_mask=opt[0],
                    grid_mask=grid[0],
                    grid_at_opt=mesh[opt[0]],
                    true_at_grid=full[grid[0]],
                    low=full[grid].min(),
                    high=highest,
                    regret=highest - a,
                )
            )
    assert len(result) == 18 * 13
    save("ranking", result)
    for tag in ("same", "partial", "disjoint"):
        print(
            tag,
            sum(
                (
                    "same"
                    if r["optimal"] == r["grid_optimal"] == r["common"]
                    else "partial"
                    if r["common"]
                    else "disjoint"
                )
                == tag
                for r in result
            ),
        )
    print(
        len(truth) * N,
        "full schedules, basis-point grids, tailored tests and midpoint transfers checked",
    )


if __name__ == "__main__":
    main()
