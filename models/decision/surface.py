"""Two-parameter comparisons. Insert cost steps into a lower envelope and maintain slope changes."""
from bisect import bisect_left, insort
from collections import Counter
from fractions import Fraction as F

from models.decision.data import books, caps, defaultdict, here, rows, save, scale


def market():
    curves, bases, dates = books()
    access = {int(r["event"]): r for r in rows("screens", here)}
    gates = defaultdict(set)
    changes = defaultdict(list)
    for e, q in curves.items():
        if access[e]["floor"] != "inf":
            t = F(int(access[e]["floor"]), bases[e])
            if t <= F(1, 10):
                gates[t].add(e)
        for j, steps in q.items():
            for c, r in steps:
                changes[F(c, bases[e])].append((e, j, c, r))
    return access, changes, gates


def sweep():
    access, changes, gates = market()
    screen = set(access)
    curves = defaultdict(list)
    active = defaultdict(dict)
    total = Counter()
    slopes = Counter()
    keys = []

    def gain(e):
        p = active[e]
        if not p:
            return Counter()
        a = p["ordinary"] - p["exception"]
        b = p["ordinary"] - p["slot"]
        assert not b or e not in screen
        return Counter(
            exception=a,
            slot=b,
            cap=a if int(access[e]["cap_rule"]) else b,
            local=a if e in screen else b,
            adaptive=max(a, b),
            both=p["ordinary"] - p["combined"],
        )

    def adjust(x, w):
        if not slopes[x]:
            insort(keys, x)
        slopes[x] += w
        if not slopes[x]:
            keys.pop(bisect_left(keys, x))
            del slopes[x]

    def push(e, j, c, r):
        # The two policies start at an identical zero-premium point.
        h = curves[e, j]
        sign = 1 if j == "slot" else -1
        while h:
            start, b, a = h[-1]
            u = F(c - b, a - r)
            if u > start:
                break
            h.pop()
            adjust(start, sign * (h[-1][2] - a))
        if h:
            adjust(u, sign * (r - a))
        h.append((u if h else F(0), c, r))

    def regions():
        # Return open bands of strict preference, split at isolated equalities.
        a = b = 0
        last = F(0)
        parts = [(last, 0)]

        def add(x, s):
            if not parts or parts[-1][1] != s:
                parts.append((x, s))

        for x in keys:
            start = b * last.denominator + a * last.numerator
            end = b * x.denominator + a * x.numerator
            if start * end < 0:
                add(-F(b, a), 1 if a > 0 else -1)
            if not end:
                add(x, 0)
            a += slopes[x]
            step = slopes[x] * x.numerator
            assert step % x.denominator == 0
            b -= step // x.denominator
            if not end:
                add(x, (a > 0) - (a < 0))
            last = x
        if a and (b * last.denominator + a * last.numerator) * a < 0:
            add(-F(b, a), 1 if a > 0 else -1)
        assert a == total["exception"] - total["slot"]
        return parts

    output = []
    panels = []
    last = None
    checked = 0
    for t in sorted(set(changes) | set(gates) | {F(1, 10)}):
        todo = gates[t] | {e for e, j, c, r in changes[t]}
        for e in todo:
            total.subtract(gain(e))
        screen -= gates[t]
        for e, j, c, r in changes[t]:
            active[e][j] = r
            if j in ("exception", "slot"):
                push(e, j, c, r)
        for e in todo:
            total.update(gain(e))
        assert total["slot"] <= total["cap"] <= total["local"] <= total["adaptive"] <= total["both"]
        parts = regions()
        checked += len(keys)
        if parts != last:
            panels.extend(dict(allowance=t, start=x / scale, right_sign=s) for x, s in parts)
            last = parts
        output.append(
            dict(
                allowance=t,
                pct=f"{100*float(t):.12g}",
                screened=len(screen),
                **total,
                exc_any=int(any(s > 0 for x, s in parts)),
                slot_any=int(any(s < 0 for x, s in parts)),
                knots=len(keys),
            )
        )
    assert len(output) == 20144
    return output, panels, checked


def main():
    output, panels, n = sweep()
    save("allowances", output)
    save("bands", panels)
    print("thresholds, band rows, active knot checks", len(output), len(panels), n)
    for name in ("slot", "cap", "local"):
        last = max(i for i, r in enumerate(output) if r[name] <= r["exception"])
        w = min((F(r[name], r["adaptive"]), r["pct"]) for r in output if r["adaptive"])
        print(
            "always higher from",
            name,
            output[last + 1]["pct"],
            "worst ratio",
            w,
            "gap",
            max(r["adaptive"] - r[name] for r in output) / 20,
        )
    last = max(i for i, r in enumerate(output) if r["exc_any"])
    print(
        "last beta with any strict exception preference",
        output[last]["pct"],
        "none from",
        output[last + 1]["pct"],
        output[last + 1]["allowance"],
    )
    print(Counter((r["exc_any"], r["slot_any"]) for r in output))
    # Rejoin independently built one-parameter schedules at each reported allowance.
    for bp in caps:
        t = F(bp, 10000)
        start = next(r["allowance"] for r in reversed(panels) if r["allowance"] <= t)
        z = [(r["start"], r["right_sign"]) for r in panels if r["allowance"] == start]
        ref = [
            (F(r["start"]), int(r["right_sign"]))
            for r in rows("regimes", here)
            if r["scope"] == "all" and int(r["bp"]) == bp
        ]
        assert ref == z, (bp, ref, z)
        o = next(r for r in reversed(output) if r["allowance"] <= t)
        expected = next(r for r in rows("value", here) if r["v"] == "volume" and int(r["bp"]) == bp)
        assert all(
            o[j] == int(expected[j])
            for j in ("slot", "cap", "local", "exception", "adaptive", "both")
        )


if __name__ == "__main__":
    main()
