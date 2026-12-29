"""Smallest fixed zone lists for the grid and for every spending limit in [0,10%]."""
from bisect import bisect_right
from collections import defaultdict
from itertools import combinations

from models.interval.budgets import rows, save
from models.interval.validate import books, grid, verify


def join(s):
    return " ".join(map(str, sorted(s)))


def mask(s):
    return sum(1 << (i - 1) for i in set(s))


def zones(m):
    return [i for i in range(1, 13) if m >> (i - 1) & 1]


lists = [mask(s) for q in range(13) for s in combinations(range(1, 13), q)]


def cover(requirements):
    # Repeated and superseding requests impose no new restrictions.
    keep = []
    for s in sorted(requirements, key=lambda v: (v.bit_count(), v)):
        if not any((s & t) == t for t in keep):
            keep.append(s)
    good = []
    for m in lists:
        if good and m.bit_count() > good[0].bit_count():
            break
        if all(m & v for v in keep):
            good.append(m)
    assert good and all(all(m & v for v in requirements) for m in good)
    return keep, good


def fixed():
    sample = list(books())
    result = []
    for label in ["dual50", "dual100", "dual200", "proposed", "dual1000"]:
        for b, S, T, J in verify(label, *grid[label], sample):
            ids = [z for t, z in b.groups]
            for k, (s, t, r) in enumerate(zip(S, T, J)):
                if s == r:
                    continue
                result.append(
                    dict(
                        event=b.x.e,
                        date=b.x.date,
                        bp=b.bp,
                        k=k,
                        usual=int(k == min(b.end, b.quota)),
                        R=r,
                        gain=s - r,
                        zones=join(set(z for z, v in zip(ids, t) if v == r)),
                    )
                )
    save("support_grid", result)


def study():
    gridrows = list(rows("support_grid"))
    assert len(gridrows) == sum(
        int(r["opportunities"]) for r in rows("policy") if r["roster"] == "4"
    )
    steps = list(rows("support_steps"))
    extra = defaultdict(list)
    for r in rows("spend"):
        if r["policy"] == "slot":
            extra[r["event"]].append((int(r["increment"]), int(r["R"])))

    def beats_slot(r):
        curve = extra[r["event"]]
        at = bisect_right(curve, (int(r["increment"]), float("inf"))) - 1
        return r["policy"] == "exception" and int(r["R"]) < curve[at][1]

    regular = [r for r in gridrows if int(r["usual"])]
    expected = {
        (r["event"], r["bp"]): int(r["double_gain"])
        for r in rows("decisions")
        if r["roster"] == "4" and int(r["double_gain"])
    }
    assert {(r["event"], r["bp"]): int(r["gain"]) for r in regular} == expected
    samples = {
        "reference": [r for r in regular if r["bp"] == "500"],
        "grid": regular,
        "reference_all_k": [r for r in gridrows if r["bp"] == "500"],
        "grid_all_k": gridrows,
        "continuous": [r for r in steps if r["policy"] == "exception"],
        "continuous_plus": [r for r in steps if r["policy"] == "combined"],
        "continuous_both": steps,
        "contingent": [r for r in steps if beats_slot(r)],
    }
    summary = []
    cert = []
    answers = []
    for name, scenarios in samples.items():
        for period in ["all", "early", "late"]:
            by = defaultdict(list)
            for r in scenarios:
                if period != "all" and (r["date"] < "2026-10-07") != (period == "early"):
                    continue
                v = mask(map(int, r["zones"].split()))
                assert 0 < v < 4096
                by[v].append(r)
            keep, ok = cover(by)
            ordered = sorted(ok, key=lambda m: zones(m))
            code = ordered[0]
            if period == "early":
                frozen = code
            test = frozen if period == "late" else code
            missed = {r["event"] for s, items in by.items() if not test & s for r in items}
            active = {r["event"] for group in by.values() for r in group}
            summary.append(
                dict(
                    design=name,
                    period=period,
                    positive_events=len(active),
                    requests=sum(map(len, by.values())),
                    distinct=len(by),
                    minimal=len(keep),
                    slots=code.bit_count(),
                    optima=len(ok),
                    first=join(zones(code)),
                    tested=join(zones(test)),
                    missed_events=len(missed),
                    missed=join(map(int, missed)),
                )
            )
            if period == "all" or name == "continuous":
                print(summary[-1])
            for m in ordered:
                answers.append(dict(design=name, period=period, zones=join(zones(m))))
            for m in keep:
                r = min(
                    by[m],
                    key=lambda z: (
                        z["date"],
                        int(z["event"]),
                        int(z.get("bp", z.get("increment"))),
                        int(z["k"]),
                    ),
                )
                cert.append(
                    dict(
                        design=name,
                        period=period,
                        zones=join(zones(m)),
                        event=r["event"],
                        date=r["date"],
                        k=r["k"],
                        R=r["R"],
                        num=r.get("bp", r.get("increment")),
                        den=r.get("base", 10000),
                    )
                )
    save("approval", summary)
    save("approval_sets", answers)
    save("approval_cert", cert)


if __name__ == "__main__":
    fixed()
    study()
