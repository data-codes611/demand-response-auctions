"""Independent tangent and sparse-allowance checks against all 4,096 lists."""
from fractions import Fraction as F
from math import inf

from models.decision.certificates import ALL, codes, mark, rights
from models.decision.data import (
    books,
    caps,
    defaultdict,
    here,
    money,
    rows,
    save,
    scale,
    values,
)
from models.decision.valuation import hull


def critical(prev, c, r):
    # Direct maximum over EVERY earlier point, with exact cross products.
    p = q = 0
    for b, a in prev:
        assert a > r and b < c
        if not q or (c - b) * q > p * (a - r):
            p, q = c - b, a - r
    return F(p, scale * q)


def compare():
    curves, bases, dates = books()
    entry = defaultdict(dict)
    for r in rows("entry", here):
        entry[r["policy"], int(r["event"])][int(r["increment"])] = (
            int(r["R"]),
            int(r["mask"]),
            F(r["entry"]),
        )
    loss = defaultdict(list)
    for r in rows("lists", here):
        q = loss[r["policy"], r["v"]]
        assert len(q) == int(r["mask"])
        q.append(int(r["loss"]))
    result = []
    rates = []
    coverage = []
    combined = 0
    for p in ("exception", "contingent", "combined"):
        sets = defaultdict(list)
        count = 0
        for e, q in curves.items():
            key = "combined" if p == "combined" else "exception"
            table = sorted(q[key] + (q["slot"] if p == "contingent" else []))
            profile = []
            for c, r in table:
                if profile and r >= profile[-1][1]:
                    continue
                if c in entry[p, e]:
                    a, m, t = entry[p, e][c]
                    assert r == a and t == critical(profile, c, r)
                    sets["full"].append((m, t))
                    count += 1
                profile.append((c, r))
            for bp in caps:
                affordable = [(c, a) for c, a in profile if c * 10000 <= bp * bases[e]]
                for micro, c, r in hull(affordable):
                    if c not in entry[p, e]:
                        continue
                    v = micro / scale
                    a, m, t = entry[p, e][c]
                    assert r == a and t == v
                    sets["five"].append((m, v))
                    if bp == 1000:
                        sets["last"].append((m, v))
                    if bp == 500:
                        sets["reference"].append((m, v))
        assert count == sum(len(d) for (name, _), d in entry.items() if name == p)
        combined += count
        exact = rights(sets["full"])
        for scenario in ["full", "last", "reference", "five"]:
            guide = rights(sets[scenario])
            assert all(x <= y for x, y in zip(exact, guide))
            for k in range(13):
                t = max(guide[m] for m in range(ALL + 1) if m.bit_count() == k)
                coverage.append(dict(policy=p, scenario=scenario, k=k, maximum=t))
            for v in (*values[1:], "unbounded"):
                real = loss[p, str(v) if v != "unbounded" else "volume"]
                keep = [
                    m for m, t in enumerate(guide) if (t >= v if v != "unbounded" else t == inf)
                ]
                errors = [m for m in keep if real[m]]
                worst = max(keep, key=lambda m: real[m])
                minimum = min(m.bit_count() for m in keep)
                choices = [m for m in keep if m.bit_count() == minimum]
                result.append(
                    dict(
                        policy=p,
                        scenario=scenario,
                        v=v,
                        steps=len(set(sets[scenario])),
                        exact_min=minimum,
                        lists=len(keep),
                        false_safe=len(errors),
                        worst=real[worst],
                        witness=codes(worst),
                        ties=len(choices),
                        first=codes(choices[0]),
                        best_of_min=min(real[m] for m in choices),
                        worst_of_min=max(real[m] for m in choices),
                    )
                )
                if scenario == "full":
                    assert not errors and len(keep) == real.count(0)
            if p == "exception":
                print(scenario, "V=100", result[-5], "unbounded", result[-1])
        for k in range(9):
            masks = [m for m in range(ALL + 1) if m.bit_count() == k]
            v = max(exact[m] for m in masks)
            best = [m for m in masks if exact[m] == v]
            pivot = next(
                (
                    (e, c, r, mask)
                    for (name, e), d in entry.items()
                    if name == p
                    for c, (r, mask, t) in d.items()
                    if t == v and not mask & best[0]
                ),
                (0, 0, 0, 0),
            )
            e, c, r, mask = pivot
            rates.append(
                dict(
                    policy=p,
                    k=k,
                    rate=v,
                    best=codes(best[0]),
                    ties=len(best),
                    event=e,
                    increment=c,
                    base=bases.get(e, 0),
                    R=r,
                    missed=codes(mask),
                )
            )
    print("checked direct tangents", combined)
    for code in ("4 6 8 10 12", "6 8 10 11 12", "5 6 10 11 12", "4 5 6 10 12"):
        print(
            code,
            *(
                loss["exception", str(v)][mark(code)] / (20 if v == "volume" else money)
                for v in (*values[1:], "volume")
            )
        )
    save("grid", result)
    save("rate", rates)
    save("coverage", coverage)


if __name__ == "__main__":
    compare()
