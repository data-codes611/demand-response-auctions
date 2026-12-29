"""Four permissions with delayed bid reports and a fixed roster at the October transition."""
from collections import defaultdict
from datetime import date, datetime, timedelta
from itertools import combinations

import numpy as np

from models.auction.model import scale
from models.paths import DATA
from models.rosters.values import BASE, export, here, read


def run():
    H = {r["event"]: r for r in read(BASE / "events_panel.csv")}
    orders = {r["event"]: r["order"].split("|") for r in read(here / "index.csv")}
    original = {(r["event"], r["rule"]): r for r in read(here / "replay.csv") if r["k"] == "4"}
    days = {}
    eligible = {}
    for r in read(DATA / "requirements.csv"):
        if r["Service Requirement Type"] != "Live":
            continue
        e = r["Event ID"]
        d = datetime.strptime(
            r["DFS Submission Time_Local"].replace("/", "-"), "%d-%m-%Y %H:%M"
        ).date()
        D = tuple(sorted(i.strip() for i in r["Participant Bids Eligible"].split(",")))
        assert (
            days.setdefault(e, d)
            == d
            == datetime.strptime(r["Delivery Date"].replace("/", "-"), "%d-%m-%Y").date()
        )
        assert eligible.setdefault(e, D) == D and len(set(D)) == len(D)
    # Indices span all names only for convenience. Each choice uses the then-eligible names.
    people = sorted(set().union(*eligible.values()))
    col = {i: j for j, i in enumerate(people)}
    choices = [
        t for k in sorted({min(4, len(eligible[e])) for e in H}) for t in combinations(people, k)
    ]
    mat = np.zeros((len(choices), len(people)), dtype=int)
    for j, t in enumerate(choices):
        mat[j, [col[i] for i in t]] = 1
    candidates = {
        D: np.array(
            [j for j, t in enumerate(choices) if len(t) == min(4, len(D)) and set(t) <= set(D)]
        )
        for D in {eligible[e] for e in H}
    }
    assert sum(len(candidates[eligible[e]]) for e in H) == 513011
    books = defaultdict(lambda: np.zeros((2, len(people)), dtype=int))
    events = set()
    for r in read(DATA / "offers.csv"):
        if r["Service Requirement Type"] != "Live":
            continue
        e = r["Event ID"]
        i = r["Registered DFS Participant"]
        events.add(e)
        assert (
            i in eligible[e] and days[e] == datetime.strptime(r["Delivery Date"], "%d/%m/%Y").date()
        )
        assert r["Status"] in ("Accepted", "Rejected")
        v = scale(r["DFS Procured MW"], 10)
        books[days[e]][0, col[i]] += v
        if r["Status"] == "Accepted":
            books[days[e]][1, col[i]] += v
    assert len(events) == 227 and set(H) == set(orders)
    values = {e: np.full(1 << len(o), -1, dtype=int) for e, o in orders.items()}
    for r in read(here / "blocks.csv"):
        values[r["event"]][int(r["low"]) : int(r["high"]) + 1] = int(r["R"])
    gains = {}
    for e, o in orders.items():
        assert days[e].isoformat() == H[e]["date"] and values[e].min() == int(H[e]["flex500"])
        idx = sum(mat[:, col[i]] << j for j, i in enumerate(o))
        gains[e] = int(H[e]["whole500"]) - values[e][idx]

    def decide(D, start, end):
        ids = candidates[D]
        offers, awards = sum(
            (v for d, v in books.items() if start <= d <= end),
            np.zeros((2, len(people)), dtype=int),
        )
        value = sum(
            (v for e, v in gains.items() if start <= days[e] <= end),
            np.zeros(len(choices), dtype=int),
        )
        short = ids[value[ids] == value[ids].max()]
        return {
            "past_volume": ids[(mat[ids] @ awards).argmax()],
            "past_value": short[(mat[short] @ awards).argmax()],
            "past_offers": ids[(mat[ids] @ offers).argmax()],
        }

    change = date(2026, 10, 7)
    last = max((d, e) for e, d in days.items() if d < change)
    assert last == (date(2026, 10, 6), "142")
    frozen = decide(eligible[last[1]], date.min, last[0])
    rows = []
    summaries = []
    for label, lag, span in [
        ("lag1", 1, None),
        ("lag7", 7, None),
        ("lag28", 28, None),
        ("recent28", 1, 28),
        ("frozen", 1, None),
    ]:
        for e in sorted(H, key=lambda e: (days[e], int(e))):
            d = days[e]
            if label == "frozen" and d < change:
                continue
            start = d - timedelta(days=span) if span else date.min
            end = last[0] if label == "frozen" else d - timedelta(days=lag)
            selected = frozen if label == "frozen" else decide(eligible[e], start, end)
            full = int(H[e]["whole500"]) - int(H[e]["flex500"])
            for rule, j in selected.items():
                t = choices[j]
                gain = int(gains[e][j])
                assert 0 <= gain <= full and end < d
                if label == "lag1":
                    prev = original[e, rule] if rule != "past_offers" else None
                    if prev:
                        assert "|".join(t) == prev["roster"] and gain == int(prev["extra"])
                rows.append(
                    dict(
                        event=e,
                        date=d.isoformat(),
                        scenario=label,
                        through=end.isoformat(),
                        rule=rule,
                        roster="|".join(t),
                        eligible=len(set(t) & set(eligible[e])),
                        active=len(set(t) & set(orders[e])),
                        gain_ticks=gain,
                        available_ticks=full,
                    )
                )
    export("advance.csv", rows)
    for period in ("full", "post"):
        for label in ("lag1", "lag7", "lag28", "recent28", "frozen"):
            if label == "frozen" and period == "full":
                continue
            group = [
                r
                for r in rows
                if r["scenario"] == label and (period == "full" or r["date"] >= change.isoformat())
            ]
            for rule in frozen:
                subset = [r for r in group if r["rule"] == rule]
                assert len(subset) == (114 if period == "full" else 53)
                summaries.append(
                    dict(
                        period=period,
                        scenario=label,
                        rule=rule,
                        gain_MWh=sum(r["gain_ticks"] for r in subset) / 20,
                        available_MWh=sum(r["available_ticks"] for r in subset) / 20,
                        matches=sum(r["gain_ticks"] == r["available_ticks"] for r in subset),
                        largest_gap_MWh=max(r["available_ticks"] - r["gain_ticks"] for r in subset)
                        / 20,
                    )
                )
                print(*summaries[-1].values())
    export("advance_summary.csv", summaries)
    bymonth = defaultdict(int)
    for r in rows:
        if r["scenario"] == "lag1" and r["rule"] != "past_offers":
            bymonth[r["date"][:7]] += r["gain_ticks"] * (1 if r["rule"] == "past_value" else -1)
    assert sum(bymonth.values()) == 43
    print("Value minus awards, MWh by month:", {m: g / 20 for m, g in bymonth.items()})
    print("Fixed rosters:", {rule: choices[j] for rule, j in frozen.items()})


if __name__ == "__main__":
    run()
