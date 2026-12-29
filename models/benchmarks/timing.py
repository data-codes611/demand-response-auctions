"""Audit complete timing records, produce the timing table and paired event medians."""
import sys
from itertools import product
from statistics import median

from models.auction.model import read
from models.interval.budgets import rows, save
from models.paths import DECISION, INTERVAL, TIMINGS


def study(fresh):
    folder = INTERVAL if fresh else TIMINGS
    source = {r["event"]: r["digest"] for r in rows("screened_events")}
    paired = list(read(folder / "paired.csv"))
    methods = ["bid", "price", "labels"]
    keys = {(r["event"], r["trial"], r["method"]) for r in paired}
    assert keys == set(product(source, "123", methods)) and len(keys) == len(paired) == 1026
    assert all(r["digest"] == source[r["event"]] and not int(r["fallbacks"]) for r in paired)
    assert {(r["event"], r["order"], r["method"]) for r in paired} == keys
    assert {(r["event"], r["trial"], r["order"]) for r in paired} == set(
        product(source, "123", "123")
    )
    groups = {m: [r for r in paired if r["method"] == m] for m in methods}
    separate = list(read(folder / "separate.csv"))
    for name in ["active", "ablated", "row", "proposed"]:
        groups[name] = []
        for s in [""] if name == "proposed" else "123":
            data = [r for r in separate if r["method"] == name and r["trial"] == (s or "1")]
            assert len(data) == 114 and {r["event"]: r["digest"] for r in data} == source
            groups[name].extend(data)
    events = []
    for e in source:
        time = {m: median(float(r["wall"]) for r in groups[m] if r["event"] == e) for m in methods}
        events.append(dict(event=e, **time))
    save("paired_event", events)
    assert len(events) == 114
    times = []
    summary = {}
    for m, d in groups.items():
        for r in sorted(set(int(row["trial"]) for row in d)):
            part = [row for row in d if int(row["trial"]) == r]
            assert len(part) == 114
            out = dict(method=m, trial=r)
            for t in ["cpu", "wall"]:
                out[t] = round(sum(float(x[t]) for x in part), 6)
                out[t + "_except260"] = round(
                    sum(float(x[t]) for x in part if x["event"] != "260"), 6
                )
            a, b = ("ordinary", "exceptions") if m in methods else ("ordinary_ip", "exception_ip")
            out.update(
                ordinary=sum(int(row[a]) for row in part),
                exception=sum(int(row[b]) for row in part),
            )
            times.append(out)
        j = [t for t in times if t["method"] == m]
        summary[m] = {c: median(row[c] for row in j) for c in list(j[0])[2:]}
        print(m, summary[m], flush=True)
    save("performance", times)
    dense = list(read((DECISION if fresh else TIMINGS) / "dense.csv"))
    assert len(dense) == 135
    for f, c, trial in product((4, 6, 8, 10, 12), (6, 10, 14), range(3)):
        subset = [
            r for r in dense if (int(r["firms"]), int(r["cells"]), int(r["trial"])) == (f, c, trial)
        ]
        assert {r["method"] for r in subset} == set(methods) and len(
            {r["digest"] for r in subset}
        ) == 1


if __name__ == "__main__":
    study("--measure" in sys.argv)
