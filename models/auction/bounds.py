"""Independent target-wise certification with reduced costs. """
import sys

from models.auction.compact import (
    BASE,
    Problem,
    defaultdict,
    load,
    read,
    solve_fixed,
    write,
)


def compute(e, A, x):
    p = Problem(x)
    for policy, i in [("whole", "w"), ("slot", "s")]:
        last = x.H
        for k, a in enumerate(reversed(A)):
            lo = max(a[i + "l"], last)
            hi = a[i + "u"]
            if i == "s":
                hi = min(hi, a["whole"])
            assert lo <= hi
            tag = "sandwich"
            if lo < hi:
                slack = 10000000 if i == "s" else hi - lo
                while lo < hi:
                    cap = min(hi - 1, lo + slack)
                    v = solve_fixed(
                        p, a["M"], i == "s", 0, 100 * cap, True, None if i == "s" else set()
                    )
                    tag = "reduced"
                    if v is not None:
                        assert v % 100 == 0 and lo <= v // 100 <= cap
                        lo = v // 100
                        break
                    lo = cap + 1
                    slack *= 8
            last = a[policy] = lo
            a[i + "method"] = tag
            if tag != "sandwich" and k % 20 == 0:
                print(e, policy, k, lo, flush=True)
    return [dict(event=e, **a) for a in A]


def run(old):
    prefix = "archive_" if old else ""
    groups = defaultdict(list)
    events = load(old)
    for r in read(BASE / (prefix + "profile.csv")):
        groups[r["event"]].append({k: int(v) for k, v in r.items() if k != "event"})
    rows = []
    for e, group in groups.items():
        rows.extend(compute(e, group, events[e]))
    assert len(rows) == (37693 if old else 19813)
    write(prefix + "costs.csv", rows)


if __name__ == "__main__":
    run(sys.argv[1] == "archive")
