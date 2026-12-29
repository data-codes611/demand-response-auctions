"""Test timing of the eligibility list and the split cap jointly."""
from models.auction.compact import (
    BASE,
    Counter,
    Problem,
    defaultdict,
    load,
    read,
    solve_fixed,
    write,
)
from models.paths import DATA


def run():
    e0 = load()
    look = {}
    past = defaultdict(Counter)
    for r in read(DATA / "requirements.csv"):
        e = r["Event ID"]
        if e in e0:
            names = set(n.strip() for n in r["Participant Bids Eligible"].split(","))
            assert look.setdefault(e, names) == names
    for x in e0.values():
        past[x.date].update(x.base)
    raw = []
    for r in read(BASE / "events_panel.csv"):
        e = r["event"]
        x = e0[e]
        p = Problem(x)
        offer = Counter()
        lag = Counter()
        for b in x.b:
            offer[b.i] += b.v
        for day in past:
            if day < x.date:
                lag.update(past[day])
        order = sorted(offer, key=lambda i: (-offer[i], i))
        pre = sorted(look[e], key=lambda i: (-lag[i], i))
        M = int(r["flex500"])
        S = int(r["slot_5"])
        W = int(r["whole500"])
        schemes = {"offer3": order[:3], "offer4": order[:4], "prior4": pre[:4], "all": order}
        cache = {}
        for rule, names in schemes.items():
            enabled = frozenset(names) & set(p.firms)

            def target(ex):
                if M == W:
                    return W
                lo = M if ex else S
                hi = W
                key = (enabled, ex)
                if key in cache:
                    return cache[key]

                def ok(m):
                    return (
                        solve_fixed(p, m, False, 0, x.H * 105, allowed=enabled, max_exceptions=ex)
                        is not None
                    )

                if ok(lo):
                    hi = lo
                else:
                    lo += 1
                    while lo < hi:
                        m = (lo + hi) // 2
                        if ok(m):
                            hi = m
                        else:
                            lo = m + 1
                cache[key] = hi
                return hi

            a = target(0)
            b = target(1)
            assert M <= b <= a <= W
            if rule == "all":
                assert (a, b) == (S, M)
            raw.append(
                dict(event=e, rule=rule, allowed="|".join(names), W=W, F=M, slot=a, one_extra=b)
            )
        if len(raw) % 50 == 0:
            print(len(raw), flush=True)
    write("joint.csv", raw)
    results = []
    for rule in schemes:
        v = [r for r in raw if r["rule"] == rule]
        for pol in ["slot", "one_extra"]:
            a = sum(r["W"] - r[pol] for r in v)
            results.append(
                dict(
                    rule=rule,
                    cap=pol,
                    extra=a / 20,
                    share=100 * a / 2298,
                    hits=sum(r["F"] == r[pol] for r in v),
                    miss="|".join(r["event"] for r in v if r["F"] < r[pol]),
                )
            )
            print(results[-1], flush=True)
    write("joint_totals.csv", results)


if __name__ == "__main__":
    run()
