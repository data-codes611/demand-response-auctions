"""Replay award changes and compare the resulting optima to independent solutions."""
import sys
from collections import defaultdict
from hashlib import sha256

from models.auction.model import read
from models.interval.books import Book, books
from models.paths import AUCTIONS as work
from models.paths import INTERVAL as here
from models.paths import MARKET as market

grid = {
    "proposed": (4, 500),
    "screened": (4, 500),
    **{"dual" + str(bp): (4, bp) for bp in [50, 100, 200, 1000]},
    **{"other" + str(n): (n, 500) for n in [3, 50]},
}


def restore(b, plans):
    ordinary = []
    table = []
    best = []
    baseline = {key: [j.a for j in group] for key, group in b.groups.items()}
    loc = {j.line: (key, t) for key, group in b.groups.items() for t, j in enumerate(group)}
    cells = list(b.groups)
    values = [b.x.R] * b.size
    r = None
    for k in range(b.end + 1):
        if k in plans:
            seen = set()
            for row in plans[k]:
                c, v = int(row["cell"]), int(row["R"])
                assert -1 <= c < b.size and c not in seen
                seen.add(c)
                plan = {key: lst.copy() for key, lst in baseline.items()}
                for token in row["edits"].split():
                    line, q = map(int, token.split(":"))
                    key, t = loc[line]
                    assert plan[key][t] == baseline[key][t] != q
                    plan[key][t] = q
                assert b.verify(plan, k, v, cells[c] if c >= 0 else None) == (
                    v,
                    int(row["used"]),
                    int(row["raw"]),
                )
                if c < 0:
                    assert r is None or v < r
                    r = v
                else:
                    assert r is not None and v < min(r, values[c])
                    assert sum(0 < q < j.v for q, j in zip(plan[cells[c]], b.groups[cells[c]])) == 2
                    values[c] = v
        assert r is not None
        ordinary.append(r)
        table.append(tuple(min(r, v) for v in values))
        best.append(min(table[-1], default=r))
        assert best[-1] <= r and (not k or best[-1] <= best[-2])
    assert best[:2] == ordinary[:2] and ordinary[-1] == ordinary[-2]
    return ordinary, table, best


def index(file):
    rows = list(read(file))
    byid = {r["event"]: r for r in rows}
    assert len(rows) == len(byid) == 114
    return byid


def verify(label, n, bp, sample):
    records = defaultdict(lambda: defaultdict(list))
    for r in read(here / (label + "_plans.csv")):
        records[r["event"]][int(r["k"])].append(r)
    info = index(here / (label + "_events.csv"))
    base = index(market / f"bp{bp}.csv")
    end = index(market / "capacity.csv")
    ref = index(here / "screened_events.csv")
    old = defaultdict(list)
    for r in read(market / "workload.csv"):
        assert int(r["k"]) == len(old[r["event"]])
        old[r["event"]].append(int(r["R"]))
    assert sum(map(len, old.values())) == 1051
    perms = {
        r["event"]: set(r["allowed"].split("|"))
        for r in read(work / "joint.csv")
        if r["rule"] == {3: "offer3", 4: "offer4", 50: "all"}[n]
    }
    count = points = witnesses = 0
    assert len(sample) == len(records) == 114
    for x, z in sample:
        e = x.e
        b = Book(x, z, n, bp)
        assert set(b.roster) == perms[e]
        assert (b.size, b.quota, len(x.b)) == tuple(
            int(info[e][t]) for t in ["size", "quota", "offers"]
        )
        assert all(0 <= k <= b.end for k in records[e])
        S, T, J = restore(b, records[e])
        digest = sha256(str((S, T)).encode()).hexdigest()
        assert info[e]["digest"] == digest
        assert S[0] == int(base[e]["W"]) and J[-1] >= int(base[e]["F"])
        q = min(b.quota, b.end)
        if n == 4:
            assert (J[q], J[-1]) == (int(base[e]["both"]), int(base[e]["local"]))
            if bp == 500:
                assert info[e]["digest"] == ref[e]["digest"]
                assert (S[-1], J[q]) == (int(end[e]["top_local_s"]), int(end[e]["top_both"]))
                assert J[: len(old[e])] == old[e] and J[len(old[e]) - 1] == J[-1]
        if n == 50:
            assert (S[-1], J[q], J[-1]) == (
                int(end[e]["all_local_s"]),
                int(end[e]["all_both"]),
                int(base[e]["F"]),
            )
        count += len(S)
        points += len(S) * b.size
        witnesses += sum(map(len, records[e].values()))
        yield b, S, T, J
    assert (count, points) == (2405, 79803)
    print(label, n, bp, count, points, witnesses, "OK", flush=True)


if __name__ == "__main__":
    sample = list(books())
    for label in sys.argv[1:] or grid:
        for _ in verify(label, *grid.get(label, (4, 500)), sample):
            pass
