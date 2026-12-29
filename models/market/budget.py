"""Fixed zones at all five spending limits. No reranking or retuning."""
import sys
from functools import partial

from models.market.zonal import (
    DATA,
    Problem,
    csv,
    flow_ok,
    here,
    load,
    optimise,
    read,
    work,
)


def test(bp):
    events = load()
    zone = {k: r["Zone"] for k, r in enumerate(read(DATA / "offers.csv"), 2)}
    joint = {
        r["event"]: set(r["allowed"].split("|"))
        for r in read(work / "joint.csv")
        if r["rule"] == "offer4"
    }
    f0 = {r["event"]: int(r["M"]) for r in read(work / "transfer.csv") if int(r["bp"]) == bp}
    caps = {r["event"]: r for r in read(here / "capacity.csv")}
    with (here / f"bp{bp}.csv").open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, "event bp R0 W J pool both local F".split())
        w.writeheader()
        for n, a in enumerate(read(here / "zonal.csv")):
            e = a["event"]
            x = events[e]
            p = Problem(x)
            opt = partial(optimise, p, zone, bp=bp)
            F = opt("F", f0[e], x.R, None)
            assert flow_ok(p, zone, F, bp) and not flow_ok(p, zone, F - 1, bp)
            W = opt("W", F, x.R, None)
            top = joint[e]
            cap = len(x.mix) + 1
            J = opt("J", F, W, top)
            pool = opt("pool", F, J, top, cap=cap)
            local = opt("J", F, J, top, True)
            both = opt("J", max(pool, local), J, top, True, cap)
            if bp == 500:
                assert [W, J, pool, both, local, F] == list(
                    map(
                        int,
                        [
                            a["W"],
                            a["J"],
                            caps[e]["top_pool"],
                            caps[e]["top_both"],
                            a["top_local"],
                            a["F"],
                        ],
                    )
                )
            w.writerow(
                dict(event=e, bp=bp, R0=x.R, W=W, J=J, pool=pool, both=both, local=local, F=F)
            )
            if n % 20 == 0:
                print(n, e, flush=True)
    print("done", bp)


if __name__ == "__main__":
    test(int(sys.argv[1]))
