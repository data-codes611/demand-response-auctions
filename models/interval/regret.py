"""Exact worst event loss over the spending interval and chronological checks."""
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction

import numpy as np

from models.interval.approval import books, grid, join, lists, rows, save, verify, zones
from models.interval.requirements import compress, minimum


def lookup(curve, c):
    i = bisect_right(curve, (c, float("inf")))
    return curve[i - 1][1] if i else 10**10


def study():
    full = defaultdict(list)
    by = defaultdict(list)
    bases = {}
    dates = {}
    for r in rows("spend"):
        e = r["event"]
        bases[e] = int(r["base"])
        dates[e] = r["date"]
        full[e, r["policy"]].append((int(r["increment"]), int(r["R"])))
    for r in rows("zone_steps"):
        by[r["event"], r["policy"], int(r["zone"])].append((int(r["increment"]), int(r["R"])))

    def losses(e, p, c):
        key = "exception" if p == "contingent" else p
        other = "ordinary" if p == "exception" else "slot"
        base = lookup(full[e, other], c)
        target = lookup(full[e, key], c)
        if p == "contingent":
            target = min(base, target)
        v = [base - target] + [min(base, lookup(by[e, key, i], c)) - target for i in range(1, 13)]
        assert min(v) == 0
        return v

    # At each grid point the independent location profiles give all twelve zone values.
    sample = list(books())
    checked = 0
    for name in ["dual50", "dual100", "dual200", "proposed", "dual1000"]:
        for b, S, T, J in verify(name, *grid[name], sample):
            e = b.x.e
            for j, p in enumerate(["exception", "combined"]):
                k = min(b.end, b.quota + j)
                expected = [S[k] - J[k]] * 13
                for (_, i), v in zip(b.groups, T[k]):
                    expected[i] = min(expected[i], v - J[k])
                assert expected == losses(e, p, b.budget - b.x.H)
                checked += 12
    print("grid checked", checked)
    cases = defaultdict(list)
    for r in rows("support_steps"):
        e = r["event"]
        c = int(r["increment"])
        p = r["policy"]
        val = losses(e, p, c)
        assert val[0] > 0 and join(i for i, v in enumerate(val) if v == 0) == r["zones"]
        cases[p].append((e, c, val))
        if p == "exception":
            val = losses(e, "contingent", c)
            if val[0]:
                cases["contingent"].append((e, c, val))
    names = {"exception": "continuous", "combined": "continuous_plus", "contingent": "contingent"}
    answers = {(r["design"], r["period"]): r for r in rows("approval")}
    best = []
    table = []
    frozen = []
    compressed = []
    audit = []
    for policy, requests in cases.items():
        design = names[policy]
        assert len(requests) == int(answers[design, "all"]["requests"])
        v = np.array([r[-1] for r in requests], dtype="int32")
        assert (v >= 0).all()
        unique = np.unique(v, axis=0)
        values = {m: int(unique[:, zones(m) or [0]].min(axis=1).max()) for m in lists}
        raw, distinct, kept = compress(requests)
        weights = {m: u[0] for m, u in kept.items()}
        for m, (d, e, c) in kept.items():
            compressed.append(
                dict(
                    policy=policy,
                    mask=m,
                    zones=join(zones(m)),
                    loss=d,
                    event=e,
                    increment=c,
                    base=bases[e],
                )
            )
            without = 4095 ^ m
            assert values[without] == d and all(
                values[without | 1 << (i - 1)] < d for i in zones(m)
            )
        errors = []
        for mask0, real in values.items():
            assert real == max((d for m, d in weights.items() if not mask0 & m), default=0)
            errors.append(
                real
                - max(
                    (d for m, d in weights.items() if m.bit_count() == 1 and not mask0 & m),
                    default=0,
                )
            )
        audit.append(
            dict(
                policy=policy,
                requests=len(requests),
                unique_vectors=len(unique),
                raw=raw,
                distinct=distinct,
                retained=len(weights),
                undercount=sum(d > 0 for d in errors),
                gap=max(errors),
            )
        )
        for d in range(max(values.values()) + 1):
            result = minimum(weights, d)
            assert values[result] <= d and result.bit_count() == min(
                m.bit_count() for m, w in values.items() if w <= d
            )
        print("requirements", audit[-1])
        assert min(m.bit_count() for m, v0 in values.items() if not v0) == int(
            answers[design, "all"]["slots"]
        )
        for m in lists:
            table.append(dict(policy=policy, mask=m, loss=values[m]))
        for j in range(13):
            val = min(v0 for m, v0 in values.items() if m.bit_count() == j)
            ties = [m for m in lists if m.bit_count() == j and values[m] == val]
            m = ties[0]
            gap = v[:, zones(m) or [0]].min(axis=1)
            e, c, _ = requests[int(gap.argmax())]
            assert gap.max() == val
            best.append(
                dict(
                    policy=policy,
                    n=j,
                    loss=val,
                    ties=len(ties),
                    first=join(zones(m)),
                    event=e if val else "",
                    increment=c if val else "",
                    base=bases[e] if val else "",
                )
            )
        print(
            policy, len(requests), len(unique), [r["loss"] for r in best if r["policy"] == policy]
        )
        # Recover loss intervals at exact common percentages, including all intermediate drops.
        trials = [
            ("early", answers[design, "early"]["first"]),
            ("five_grid", answers["grid", "all"]["first"]),
            ("reference", answers["reference", "all"]["first"]),
        ]
        for label, ids in trials:
            chosen = list(map(int, ids.split()))
            active = {
                e
                for e, c, vector in requests
                if (label != "early" or dates[e] >= "2026-10-07")
                and min(vector[i] for i in chosen) > 0
            }
            if label == "early":
                assert join(map(int, active)) == answers[design, "late"]["missed"]
            changes = defaultdict(int)
            top = 0
            duration = Fraction()
            largest = 0
            for e in sorted(active):
                shifts = {
                    c for p in ("ordinary", "slot", "exception", "combined") for c, r in full[e, p]
                }
                key = policy if policy != "contingent" else "exception"
                shifts.update(c for i in chosen for c, r in by[e, key, i])
                last = 0
                for c in sorted(shifts):
                    diff = min(losses(e, policy, c)[i] for i in chosen)
                    if diff == last:
                        continue
                    changes[Fraction(c, bases[e])] += diff - last
                    frozen.append(
                        dict(
                            policy=policy,
                            design=label,
                            zones=ids,
                            event=e,
                            increment=c,
                            base=bases[e],
                            loss=diff,
                        )
                    )
                    last = diff
                    largest = max(largest, diff)
            prev = Fraction()
            level = 0
            for t in sorted(set(changes) | {Fraction(1, 10)}):
                if level > 0:
                    duration += t - prev
                level += changes[t]
                prev = t
                top = max(level, top)
                assert level >= 0
            print(
                policy,
                label,
                ids,
                "missed",
                len(active),
                "worst event",
                largest,
                "worst pooled",
                top,
                "width (%)",
                round(float(duration * 100), 6),
            )
            yield dict(
                policy=policy,
                design=label,
                zones=ids,
                missed=len(active),
                worst=largest,
                pooled=top,
                width_num=duration.numerator,
                width_den=duration.denominator,
                affected=join(map(int, active)),
            )
    save("radius", best)
    save("list_losses", table)
    save("frozen_steps", frozen)
    save("requirements", compressed)
    save("compression", audit)


if __name__ == "__main__":
    save("frozen", list(study()))
