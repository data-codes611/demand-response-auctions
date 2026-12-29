"""Fixed-offer procurement with one participant allowed or one exception. Supported by National Energy SO Open Data."""
import csv
from collections import Counter

from models.auction.model import ROOT, Problem, load, read
from models.paths import ROSTERS as HERE


def solve():
    cases = {r["event"]: r for r in read(ROOT / "events_panel.csv")}
    assert len(cases) == 114
    with (HERE / "firm.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "event",
                "date",
                "firm",
                "award",
                "offer",
                "splittable_bids",
                "only",
                "blocked",
                "only_status",
                "blocked_status",
            ]
        )
        for key, x in load().items():
            if not x.mix:
                continue
            r = cases[key]
            p = Problem(x)
            B = x.H * 105 // 100
            R0 = int(r["whole500"])
            F = int(r["flex500"])
            assert x.H == int(r["raw_hist"]) and x.R == int(r["R_hist"])
            assert F <= R0 <= x.R
            offers = Counter(b.i for b in p.B if b.v > 1)
            q = Counter()
            for b in x.b:
                q[b.i] += b.v
            n = 0
            for i in sorted(x.base):
                if R0 == F or not offers[i]:
                    a, c = R0, F
                    sa = sc = "EQUAL" if R0 == F else "NO_SPLITTABLE"
                else:
                    y = p.solve(only=i, lb=F, budget=B, limit=16)
                    z = p.solve(blocked=i, lb=F, budget=B, limit=16)
                    sa, sc = y["status"], z["status"]
                    assert sa == sc == "OPTIMAL"
                    a, c = y["R"], z["R"]
                    assert all(b.i == i for b, v in y["alloc"].items() if 0 < v < b.v)
                    assert all(b.i != i for b, v in z["alloc"].items() if 0 < v < b.v)
                    n += 2
                assert F <= min(a, c) <= max(a, c) <= R0
                w.writerow([key, x.date, i, x.base[i], q[i], offers[i], a, c, sa, sc])
            f.flush()
            print(key, n, flush=True)


if __name__ == "__main__":
    solve()
