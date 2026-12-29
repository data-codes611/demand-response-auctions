"""Exact money/volume trade-offs for fixed, contingent and simultaneous permissions."""
from collections import Counter
from fractions import Fraction as F

from models.decision.data import (
    books,
    caps,
    defaultdict,
    here,
    local,
    money,
    policies,
    rows,
    save,
    scale,
    values,
)


def hull(points):
    # Increasing premium, strictly decreasing R. u is the value in micro-GBP per MWh.
    lines = []
    for c, r in points:
        while lines:
            start, b, a = lines[-1]
            assert c > b and r < a
            u = F(c - b, a - r)
            if u > start:
                break
            lines.pop()
        lines.append((u if lines else F(0), c, r))
    return lines


def scopes(day):
    return ("all", "day " + day, "month " + day[:7], "early" if day < "2026-10-07" else "late")


def switches(curves, bases, dates, bp):
    # Build the exact J_slot - J_exception for each date and the pooled sample.
    delta = defaultdict(lambda: defaultdict(Counter))
    for e, q in curves.items():
        for j, sign in (("slot", 1), ("exception", -1)):
            prev = (0, 0)
            for t, c, r in hull((c, r) for c, r in q[j] if c * 10000 <= bases[e] * bp):
                for g in scopes(dates[e]):
                    delta[g][t].update(C=sign * (c - prev[0]), R=sign * (r - prev[1]))
                prev = c, r
    pieces = []
    stats = []
    for g, p in delta.items():
        omit = g.startswith(("day ", "month "))
        steps = delta["all"] if omit else p
        knots = sorted(set(steps) | set(p))
        c = r = 0
        cuts = []
        before = None

        def record(x, sign):
            if not cuts or cuts[-1][1] != sign:
                cuts.append((x, sign))

        for t, end in zip(knots, knots[1:] + [None]):
            c += steps[t]["C"] - (p[t]["C"] if omit else 0)
            r += steps[t]["R"] - (p[t]["R"] if omit else 0)
            y = c + r * t
            assert before is None or y == before
            before = c + r * end if end is not None else None
            z = y if y else r
            record(t, (z > 0) - (z < 0))
            # Retain all roots, including isolated equalities on the same-sign side.
            if y == 0 and r and len(cuts) > 1 and cuts[-1][0] != t:
                cuts.extend([(t, 0), (t, (r > 0) - (r < 0))])
            if r and y * r < 0 and (end is None or -F(c, r) < end):
                record(-F(c, r), 1 if r > 0 else -1)
            if g == "all":
                pieces.append(dict(bp=bp, start=t / scale, intercept=c, slope=r))
        assert cuts[0] == (0, 0)
        stats.extend(
            dict(bp=bp, scope=g, start=x / scale, decimal=f"{float(x/scale):.10f}", right_sign=s)
            for x, s in cuts
        )
    assert len(delta) == 118
    print(
        bp,
        "knots",
        len(pieces),
        "full/early/late",
        [
            (r["scope"], r["start"], r["right_sign"])
            for r in stats
            if r["scope"] in ("all", "early", "late")
        ],
    )
    for prefix in ("day", "month"):
        keep = [r for r in stats if r["scope"].startswith(prefix) and r["right_sign"] == 1]
        if keep:
            z = sorted((float(r["decimal"]), r["scope"]) for r in keep)
            print(prefix, len(z), z[0], z[-1])
    return pieces, stats


def evaluate(curves, bases, dates, bp, access, output=True):
    per = []
    totals = []
    for v in (*values, "volume"):
        sums = Counter()
        for e, q in sorted(curves.items()):
            s = access[e]

            def score(item):
                c, r = item
                return r if v == "volume" else c + v * scale * r

            costs = {
                j: min(score(x) for x in q[j] if x[0] * 10000 <= bases[e] * bp) for j in policies
            }
            o, a, b, t = (costs[j] for j in policies)
            assert t <= min(a, b) <= max(a, b) <= o
            cap = int(s["cap_rule"])
            low = local(s, bp)
            if cap:
                assert low
            if low:
                assert b == o
            gains = dict(
                exception=o - a,
                slot=o - b,
                cap=o - (a if cap else b),
                tag=o - (a if int(s["tag_rule"]) else b),
                local=o - (a if low else b),
                adaptive=o - min(a, b),
                both=o - t,
                win=int(a < b),
                loss=int(a > b),
                tie=int(a == b),
            )
            assert gains["slot"] <= gains["cap"] <= gains["local"] <= gains["adaptive"]
            per.append(dict(bp=bp, v=v, event=e, date=dates[e], ordinary=o, **gains))
            sums.update(gains)
        sums["vs_fixed"] = sums["adaptive"] - max(sums["slot"], sums["exception"])
        for j in ("cap", "local"):
            sums["vs_" + j] = sums["adaptive"] - sums[j]
        sums["joint"] = sums["both"] - sums["adaptive"]
        totals.append(dict(bp=bp, v=v, **sums))
        if output and (bp == 500 or v == "volume"):
            print(
                bp,
                v,
                *(
                    f'{sums[j]/(20 if v=="volume" else money):.5f}'
                    for j in [
                        "exception",
                        "slot",
                        "cap",
                        "local",
                        "adaptive",
                        "both",
                        "vs_fixed",
                        "vs_cap",
                        "vs_local",
                        "joint",
                    ]
                ),
            )
    return per, totals


def main():
    curves, bases, dates = books()
    access = {int(r["event"]): r for r in rows("screens", here)}
    lines = []
    regimes = []
    out = []
    summary = []
    for bp in caps:
        lp, r = switches(curves, bases, dates, bp)
        per, total = evaluate(curves, bases, dates, bp, access)
        for row in total[:-1]:
            v = row["v"]
            p = next(p for p in reversed(lp) if p["start"] <= v)
            assert p["intercept"] + p["slope"] * scale * v == row["exception"] - row["slot"]
        lines.extend(lp)
        regimes.extend(r)
        out.extend(per)
        summary.extend(total)
    save("segments", lines)
    save("regimes", regimes)
    save("event_value", out)
    save("value", summary)


if __name__ == "__main__":
    main()
