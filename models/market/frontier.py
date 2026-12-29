"""Fixed-zone workload frontier. Supported by National Energy SO Open Data."""
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from models.market.zonal import DATA, Problem, here, load, optimise, read, work


def bounds(p, z, A, m, owners, cuts):
    # Drop prices and firm limits. Minimize the incumbent's supply cell by cell.
    cells = defaultdict(list)
    for b in p.B:
        cells[b.h, z[b.line]].append(b)
    baseline = sum(p.fixed[h] for h in owners)
    reductions = []
    for key, bids in cells.items():
        d = sum(b.a for b in bids)
        if d in (0, sum(b.v for b in bids)):
            baseline += sum(b.a for b in bids if b.i in owners)
            continue

        def possible(same):
            whole = forced = 1
            divisible = 0
            for b in bids:
                if (b.i in owners) != same:
                    continue
                whole |= whole << b.v
                if b.i in A:
                    divisible += b.v
                else:
                    forced |= forced << b.v
            # One partial bid fills every prefix of the divisible volume.
            flex = 0
            for j in range(min(divisible, d) + 1):
                flex |= forced << j
            return whole, flex

        u, v = possible(True), possible(False)

        def need(i, j):
            return next(a for a in range(d + 1) if (u[i] >> a) & (v[j] >> (d - a)) & 1)

        a, b, c = need(0, 0), min(need(1, 0), need(0, 1)), need(1, 1)
        if a:
            cuts[key].append(([bid for bid in bids if bid.i in owners], a, b, c))
        baseline += a
        if a != c:
            reductions.append((a - b, a - c))
    drops = sorted([d for d, _ in reductions], reverse=True)
    savings = [sum(drops[:k]) for k in range(m + 1)]
    for j, (_, c) in enumerate(reductions):
        rest = sorted([d for i, (d, _) in enumerate(reductions) if i != j], reverse=True)
        for k in range(2, m + 1):
            savings[k] = max(savings[k], c + sum(rest[: k - 2]))
    return [(baseline - s + len(owners) - 1) // len(owners) for s in savings]


def solve(args):
    p, z, A, m, W, L, base = args
    e = p.x.e
    cuts = defaultdict(list)
    firms = [i for i, _ in p.x.base.most_common()]
    groups = [firms[:1]]
    if m > 12:
        groups += [firms[:1] + [i] for i in firms[1:]]
    lb = list(map(max, zip(*(bounds(p, z, A, m, S, cuts) for S in groups))))
    prev = W
    records = []
    for k in range(m + 1):
        lo = max(lb[k], L + int(k < m))
        if k == min(m, len(p.x.mix) + 1):
            assert lo <= base <= prev
        print(e, k, lo, prev, flush=True)
        R = optimise(p, z, "J", lo, prev, A, True, cap=k, cuts=cuts)
        assert L <= R <= prev and (R == L) == (k == m)
        if k == 0:
            assert R == W
        if k == min(m, len(p.x.mix) + 1):
            assert R == base
        records.append([e, k, R, W - R, lb[k]])
        prev = R
    return records


def run():
    events = load()
    z = {k: r["Zone"] for k, r in enumerate(read(DATA / "offers.csv"), 2)}
    top = {
        r["event"]: set(r["allowed"].split("|"))
        for r in read(work / "joint.csv")
        if r["rule"] == "offer4"
    }
    limit = {r["event"]: int(r["top_local"]) for r in read(here / "counts.csv")}
    base = {r["event"]: int(r["top_both"]) for r in read(here / "capacity.csv")}

    def tasks():
        for row in read(here / "zonal.csv"):
            e = row["event"]
            p = Problem(events[e])
            yield p, {b.line: z[b.line] for b in p.B}, top[e], limit[e], int(row["W"]), int(
                row["top_local"]
            ), base[e]

    with ProcessPoolExecutor(3) as pool, (here / "workload.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["event", "k", "R", "gain", "group_floor"])
        for records in pool.map(solve, tasks()):
            w.writerows(records)
            out.flush()


if __name__ == "__main__":
    run()
