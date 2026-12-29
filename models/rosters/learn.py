"""Historical-value contracts. Learn on earlier delivery dates only."""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations, groupby

import numpy as np

from models.paths import DATA
from models.rosters.values import BASE, export, here, load, read


def run():
    G = {r["event"]: r for r in read(BASE / "events_panel.csv")}
    E = load()
    D = {}
    A = defaultdict(Counter)
    for r in read(DATA / "requirements.csv"):
        e = r["Event ID"]
        if e not in G:
            continue
        assert (
            datetime.strptime(r["DFS Submission Time_Local"].replace("/", "-"), "%d-%m-%Y %H:%M")
            .date()
            .isoformat()
            == G[e]["date"]
        )
        names = {u.strip() for u in r["Participant Bids Eligible"].split(",")}
        assert D.setdefault(e, names) == names
    for x in E.values():
        A[x.date].update(x.base)
    local = {r["event"]: r["order"].split("|") for r in read(here / "index.csv")}
    U = sorted(set().union(*[set(l) for l in local.values()]))
    lists = [s for j in range(5) for s in combinations(U, j)]
    ids = {s: i for i, s in enumerate(lists)}
    assert len(U) == 20 and set(G) == set(local) == set(D)
    v = {e: np.full(1 << len(l), -1, dtype=int) for e, l in local.items()}
    for r in read(here / "blocks.csv"):
        e = r["event"]
        v[e][int(r["low"]) : int(r["high"]) + 1] = int(r["R"])
    mask = {i: np.array([int(i in t) for t in lists]) for i in U}
    extra = {}
    for e, l in local.items():
        assert min(v[e]) >= 0 and set(l) <= D[e]
        idx = sum((1 << j) * mask[i] for j, i in enumerate(l))
        extra[e] = int(G[e]["whole500"]) - v[e][idx]
    # U is only a coordinate system: names not in earlier bid sets contribute zero.
    rows = []
    cum = np.zeros(len(lists), dtype=int)
    for day, group in groupby(sorted(G, key=lambda e: G[e]["date"]), key=lambda e: G[e]["date"]):
        events = list(group)
        past = Counter()
        for d in A:
            if d < day:
                past.update(A[d])
        for e in events:
            w = int(G[e]["whole500"])
            f = int(G[e]["flex500"])

            def record(k, rule, s):
                s = set(s)
                key = sum(1 << j for j, i in enumerate(local[e]) if i in s)
                r = int(v[e][key])
                assert f <= r <= w and len(s) <= k
                rows.append(
                    dict(
                        event=e,
                        date=day,
                        k=k,
                        rule=rule,
                        roster="|".join(sorted(s)),
                        W=w,
                        F=f,
                        R=r,
                        extra=w - r,
                        gap=r - f,
                        hit=int(r == f),
                    )
                )

            volume = Counter()
            for b in E[e].b:
                volume[b.i] += b.v
            prior = sorted(D[e], key=lambda i: (-past[i], i))
            offer = sorted(volume, key=lambda i: (-volume[i], i))
            for k in range(1, 5):
                # Only names already seen in earlier positive-volume auctions can have positive past value.
                active = sorted(set(past) & D[e] & set(U))
                fill = [i for i in prior if i not in active]
                n = min(k, len(D[e]))

                def choices():
                    for j in range(max(0, n - len(fill)), min(n, len(active)) + 1):
                        for s in combinations(active, j):
                            t = tuple(sorted(s + tuple(fill[: n - j])))
                            yield (-int(cum[ids[s]]), -sum(past[i] for i in t), t)

                best = min(choices())[-1]
                record(k, "past_value", best)
                record(k, "past_volume", prior[:k])
                record(k, "offer", offer[:k])
                record(
                    k,
                    "best_event",
                    lists[int(extra[e][: sum(1 for t in lists if len(t) <= k)].argmax())],
                )
        for e in events:
            cum += extra[e]
    for k in range(1, 5):
        opt = lists[int(cum[: sum(1 for t in lists if len(t) <= k)].argmax())]
        for e in G:
            w = int(G[e]["whole500"])
            f = int(G[e]["flex500"])
            day = G[e]["date"]
            record(k, "fixed_hindsight", opt)
    export("replay.csv", rows)
    sums = []
    for (k, rule), z in groupby(
        sorted(rows, key=lambda r: (r["k"], r["rule"])), key=lambda r: (r["k"], r["rule"])
    ):
        z = list(z)
        assert len(z) == 114
        gain = sum(r["extra"] for r in z)
        sums.append(
            dict(
                k=k,
                rule=rule,
                gain=gain / 20,
                share=gain / 22.98,
                hits=sum(r["hit"] for r in z),
                worst=max(r["gap"] for r in z) / 20,
            )
        )
    export("replay_summary.csv", sums)
    orig = {(r["event"], r["rule"]): int(r["one_extra"]) for r in read(BASE / "joint.csv")}
    for r in rows:
        key = {"past_volume": "prior4", "offer": "offer4"}.get(r["rule"])
        if r["k"] == 4 and key:
            assert orig[r["event"], key] == r["R"]
    print(
        "contracts", len(lists), "days", len(set(x["date"] for x in G.values())), "events", len(G)
    )


if __name__ == "__main__":
    run()
