"""Cost schedules at both slot limits, with and without quota bounds and supplier elimination."""
import csv
import sys
import time
from hashlib import sha256
from statistics import median

from models.auction.model import read
from models.interval.books import Book, books
from models.interval.budgets import save
from models.paths import INTERVAL, TIMINGS

methods = ("base", "quota", "leader", "both")


def measure():
    from models.interval.costs import solve

    sample = list(books())
    answers = {}
    with (INTERVAL / "projection.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("event bids trial order method wall labels width steps supports digest".split())
        for trial in range(4):
            for x, z in sample:
                b = Book(x, z, 4, 1000)
                for order in range(4):
                    mode = (trial + order) % 4
                    places = {}
                    start = time.perf_counter_ns()
                    curves, labels, width = solve(b, z, b.quota, locations=places, mode=mode)
                    elapsed = time.perf_counter_ns() - start
                    digest = sha256(str((curves, sorted(places.items()))).encode()).hexdigest()
                    assert answers.setdefault(x.e, digest) == digest, (x.e, methods[mode])
                    writer.writerow([x.e, len(x.b), trial + 1, order + 1, methods[mode],
                                     elapsed / 1e9, labels, width, sum(map(len, curves)), len(places), digest])
                file.flush()
            print("completed rotation", trial + 1, flush=True)


def study(fresh):
    if fresh:
        measure()
    rows = list(read((INTERVAL if fresh else TIMINGS) / "projection.csv"))
    events = {x.e: len(x.b) for x, _ in books()}
    runs = {(r["event"], r["method"], int(r["trial"])): r for r in rows}
    assert len(runs) == len(rows) == len(events) * 16
    for e, bids in events.items():
        assert len({r["digest"] for r in rows if r["event"] == e}) == 1
        for mode in methods:
            rr = [runs[e, mode, t] for t in range(1, 5)]
            assert {int(r["order"]) for r in rr} == {1, 2, 3, 4}
            assert all(int(r["bids"]) == bids and float(r["wall"]) > 0 for r in rr)
            assert len({(r["labels"], r["width"]) for r in rr}) == 1
    summary = []
    for low, high in [(1, 100), (101, 200), (201, 414), (1, 414)]:
        group = [e for e, bids in events.items() if low <= bids <= high]
        for mode in methods:
            one = [runs[e, mode, 1] for e in group]
            trials = [[float(runs[e, mode, t]["wall"]) for e in group] for t in range(1, 5)]
            ms = sorted(1000 * median(values) for values in zip(*trials))
            summary.append(dict(
                low=low, high=high, events=len(group), method=mode,
                entries=sum(int(r["steps"]) for r in one),
                supports=sum(int(r["supports"]) for r in one),
                labels=sum(int(r["labels"]) for r in one),
                peak=max(int(r["width"]) for r in one),
                total_ms=1000 * median(map(sum, trials)),
                median_ms=median(ms), p95_ms=ms[-1-len(group)//20], maximum_ms=max(ms),
            ))
    for row in summary[-4:]:
        assert (row["events"], row["entries"], row["supports"]) == (114, 49455, 9473)
        print(row["method"], row["labels"], row["peak"], row["total_ms"])
    save("projection_summary", summary)
    individual = []
    for e in sorted(events, key=int):
        item = dict(event=e, bids=events[e], entries=runs[e, "base", 1]["steps"])
        for mode in ("base", "both"):
            row = runs[e, mode, 1]
            item[mode + "_labels"] = int(row["labels"])
            item[mode + "_peak"] = int(row["width"])
            item[mode + "_ms"] = 1000 * median(float(runs[e, mode, t]["wall"]) for t in range(1, 5))
        item["reduction_pct"] = 100 * (1 - item["both_labels"] / item["base_labels"]) if item["base_labels"] else 0
        individual.append(item)
    save("projection_events", individual)


if __name__ == "__main__":
    study("--measure" in sys.argv)
