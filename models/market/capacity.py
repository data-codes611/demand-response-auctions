"""Test split counts and split placement separately under zonal preservation."""
import sys

from models.market.zonal import DATA, Problem, csv, here, load, optimise, read, work


def check(count):
    events = load()
    zone = {k: r["Zone"] for k, r in enumerate(read(DATA / "offers.csv"), 2)}
    joint = {
        r["event"]: set(r["allowed"].split("|"))
        for r in read(work / "joint.csv")
        if r["rule"] == "offer4"
    }
    with (here / ("counts.csv" if count else "capacity.csv")).open(
        "w", encoding="utf-8-sig", newline=""
    ) as out:
        writer = csv.DictWriter(
            out,
            ["event", "periods", "cells", "all_local", "top_local"]
            if count
            else [
                "event",
                "periods",
                "cells",
                "all_local_s",
                "top_local_s",
                "all_pool",
                "top_pool",
                "all_both",
                "top_both",
            ],
        )
        writer.writeheader()
        for row in read(here / "zonal.csv"):
            r = {k: int(v) for k, v in row.items()}
            e = row["event"]
            x = events[e]
            p = Problem(x)
            top = joint[e]
            cap = len(x.mix) + 1
            F = r["F"]
            W = r["W"]
            t = r["top_local"]
            a = dict(event=e, periods=cap - 1, cells=r["mixed_zones"])
            if count:
                a["all_local"] = optimise(p, zone, "J", F, F, None, True, count=True)
                a["top_local"] = optimise(p, zone, "J", t, t, top, True, count=True)
                assert t != F or a["top_local"] >= a["all_local"]
            else:
                a["all_local_s"] = optimise(p, zone, "S", F, r["S"], None, True)
                a["top_local_s"] = optimise(p, zone, "S", max(t, a["all_local_s"]), W, top, True)
                a["all_pool"] = optimise(p, zone, "pool", F, r["all_one"], None, cap=cap)
                a["top_pool"] = optimise(
                    p, zone, "pool", max(a["all_pool"], r["top_free"]), r["J"], top, cap=cap
                )
                a["all_both"] = optimise(p, zone, "J", a["all_pool"], r["all_one"], None, True, cap)
                a["top_both"] = optimise(
                    p, zone, "J", max(a["all_both"], a["top_pool"], t), r["J"], top, True, cap
                )
            writer.writerow(a)
            out.flush()
            print(e, a, flush=True)


if __name__ == "__main__":
    check(sys.argv[1] == "count")
