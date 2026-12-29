"""Reproduce the complete ordinary and location-specific curves, with award witnesses."""
import csv
import hashlib
import platform
import sys
import time

import ortools
import psutil

from models.interval import curves, direct
from models.interval.books import Book, books
from models.paths import INTERVAL as here

fields = "active peaks lower raw_vertices vertices raw_edges raw_ticks edges ticks ordinary_ip rounded eligible potential live plain lag short_edges short_ticks survived exception_ip records".split()


def evaluate(b, S, steps):
    cells = list(b.groups)
    full = [b.x.R] * b.size
    records = []
    best = []
    table = []
    ordinary = []
    events = {}
    for k, w in steps:
        events.setdefault(k, []).append(w)

    def record(k, solution):
        r, p, c = solution
        count, cost = b.verify(p, k, r, None if c is None else cells[c])[1:]
        changes = " ".join(
            f"{j.line}:{q}"
            for key, group in b.groups.items()
            for j, q in zip(group, p[key])
            if j.a != q
        )
        records.append([b.x.e, k, -1 if c is None else c, r, count, cost, changes])

    assert len(S) == b.end + 1
    for k, sol in enumerate(S):
        r = sol[0]
        assert sol[2] is None and (not ordinary or r <= ordinary[-1])
        if not ordinary or r < ordinary[-1]:
            record(k, sol)
        ordinary.append(r)
        for w in events.get(k, []):
            value, plan, c = w
            # A terminal witness may use more slots than a later-discovered tie.
            if value == full[c]:
                b.verify(plan, k, value, cells[c])
                continue
            assert value < min(r, full[c]), (b.x.e, k, value, c, r, full[c])
            full[c] = value
            record(k, w)
        row = tuple(min(v, r) for v in full)
        best.append(min(row, default=r))
        table.append(row)
    key = hashlib.sha256(str((ordinary, table)).encode()).hexdigest()
    return key, records, best, table


def run(label, method, n, bp, ids=None):
    proc = psutil.Process()
    keys = fields + ("passes labels width fallback".split() if method == "labels" else [])
    print(
        "environment",
        sys.version,
        platform.platform(),
        ortools.__version__,
        n,
        bp,
        method,
        flush=True,
    )
    with (here / (label + "_events.csv")).open("w", newline="") as events, (
        here / (label + "_plans.csv")
    ).open("w", newline="") as plans:
        ew = csv.writer(events)
        pw = csv.writer(plans)
        ew.writerow("event size quota offers digest wall cpu peak_mb".split() + keys)
        pw.writerow("event k cell R used raw edits".split())
        start = time.perf_counter()
        for x, z in books():
            if ids and x.e not in ids:
                continue
            b = Book(x, z, n, bp)
            print("start", x.e, flush=True)
            tc = time.process_time()
            t = time.perf_counter()
            if method == "direct":
                S, steps, stats = direct.solve(b, z)
            else:
                assert method in ("screen", "ablate", "labels")
                S, steps, stats = curves.solve(
                    b, z, screen=method != "ablate", profile=method == "labels"
                )
            wall = time.perf_counter() - t
            cpu = time.process_time() - tc
            digest, records, best, table = evaluate(b, S, steps)
            peak = proc.memory_info()
            peak = round(getattr(peak, "peak_wset", peak.rss) / 2**20, 2)
            ew.writerow(
                [x.e, b.size, b.quota, len(x.b), digest, round(wall, 6), round(cpu, 6), peak]
                + [stats[f] for f in keys]
            )
            pw.writerows(records)
            events.flush()
            plans.flush()
            print(
                "done",
                x.e,
                round(wall, 3),
                round(cpu, 3),
                stats["ordinary_ip"],
                stats["exception_ip"],
                len(steps),
                flush=True,
            )
        print("complete", label, round(time.perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    label, method, n, bp, *ids = sys.argv[1:]
    run(label, method, int(n), int(bp), ids)
