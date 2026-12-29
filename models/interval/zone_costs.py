"""Independent single-zone curves. The ordinary choice is available to every list."""
from bisect import bisect_right
from collections import defaultdict

from models.interval.budgets import rows, save
from models.interval.costs import Book, Geometry, books, policies, solve


def lookup(curve, c):
    return curve[bisect_right(curve, (c, float("inf"))) - 1][1]


def loadcurves():
    curve = defaultdict(list)
    for r in rows("spend"):
        curve[r["event"], r["policy"]].append((int(r["increment"]), int(r["R"])))
    return curve


def run():
    allcosts = loadcurves()
    needed = defaultdict(list)
    for r in rows("support_steps"):
        needed[r["event"]].append(r)
    curves = []
    counts = []
    for x, z in books():
        name = x.e
        if name not in needed:
            continue
        b = Book(x, z, 4, 1000)
        g = Geometry(b, z)
        places = sorted({c[1] for c, e in zip(g.cells, g.edges) if e})
        sets = defaultdict(list)
        print("start", name, places, flush=True)
        for code in places:
            steps, _, _ = solve(b, z, b.quota, allowed={code})
            assert all(steps[j] == allcosts[name, policies[j]] for j in (0, 2))
            for j in (1, 3):
                for c, v in steps[j]:
                    assert v >= lookup(allcosts[name, policies[j]], c)
                    if v < lookup(steps[j - 1], c):
                        curves.append(
                            dict(event=name, policy=policies[j], zone=code, increment=c, R=v)
                        )
            for r in needed[name]:
                c, v = int(r["increment"]), int(r["R"])
                if lookup(steps[policies.index(r["policy"])], c) == v:
                    sets[r["policy"], c].append(code)
        for r in needed[name]:
            got = sets[r["policy"], int(r["increment"])]
            assert got == list(map(int, r["zones"].split())), (r, got)
        counts.append(dict(event=name, runs=len(places), location_sets=len(needed[name])))
        print("done", name, len(needed[name]), flush=True)
    assert len(needed) == len(counts) and sum(r["location_sets"] for r in counts) == 9473
    save("zone_steps", curves)
    save("zone_checks", counts)
    print(
        "matched",
        sum(r["runs"] for r in counts),
        "restricted schedules",
        len(curves),
        "extra breakpoints",
    )


if __name__ == "__main__":
    run()
