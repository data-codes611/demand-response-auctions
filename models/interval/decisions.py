"""Processing decisions in integer ticks. Zone lists are hypothetical, conditional on a fixed roster."""
from itertools import combinations, groupby

from models.interval.books import Counter, export
from models.interval.validate import books, grid, here, index, market, verify

zones = tuple(range(1, 13))


def decision(b, S, T, J, F):
    q = min(b.quota, b.end)
    r = min(q + 1, b.end)
    g = Counter()
    supply = Counter()
    room = Counter()
    scale = Counter()
    for j, ((time, z), bids) in enumerate(b.groups.items()):
        assert z in zones
        g[z] = max(g[z], S[q] - T[q][j])
        filled = sum(j.a for j in bids)
        idle = sum(j.v - j.a for j in bids)
        supply[z] += filled
        room[z] += min(filled, idle)
    d = S[q] - J[q]
    extra = S[q] - S[r]
    assert max(g.values(), default=0) == d
    winners = [j for j, v in enumerate(T[q]) if v == J[q] and d > 0]
    hit = []
    flex = 0
    for k, row in enumerate(T):
        if J[k] < S[k]:
            hit.append({j for j, v in enumerate(row) if v == J[k]})
            flex += 1
        for v in row:
            scale["positive"] += v < S[k]
    x = b.x
    record = dict(
        n=len(b.roster),
        bp=b.bp,
        event=x.e,
        date=x.date,
        way=x.way,
        tag=x.tag,
        cells=b.size,
        quota=b.quota,
        W=S[0],
        F=F,
        ordinary=S[q],
        waiver=J[q],
        slot=S[r],
        both=J[r],
        ordinary_end=S[-1],
        waiver_end=J[-1],
        double_gain=d,
        slot_gain=extra,
        choose_gain=max(d, extra),
        interaction=J[q] + S[r] - S[q] - J[r],
        winner_count=len(winners),
        winner_zones=sum(v == d and d > 0 for v in g.values()),
        opportunities=flex,
        positive=scale["positive"],
        switch=int(bool(hit) and not set.intersection(*hit)),
        stable=int(bool(hit) and bool(set.intersection(*hit))),
        never=int(not hit),
        best_cell_sum=max(
            (sum(S[k] - row[j] for k, row in enumerate(T)) for j in range(b.size)), default=0
        ),
        sum_gain=sum(s - v for s, v in zip(S, J)),
        max_gain=max(s - v for s, v in zip(S, J)),
        winners=" ".join(str(j) for j in winners),
    )
    return record, tuple(g[z] for z in zones), supply, room


def rollout(n, bp, events, slots):
    # Enumerate the 12 numeric zone codes. Exact tie break by lexicographic order.
    # The dated exercise may use only strictly earlier delivery days.
    choices = list(combinations(range(12), slots))
    score = [0] * len(choices)
    full = earned = by_size = by_room = 0
    for date, day in groupby(events, lambda item: item[0]["date"]):
        prior = max(range(len(score)), key=score.__getitem__)
        for r, w, supply, room in day:

            def capture(measure):
                codes = sorted(zones, key=lambda j: (-measure[j], j))[:slots]
                return max(w[j - 1] for j in codes)

            full += max(w)
            by_size += capture(supply)
            by_room += capture(room)
            if max(w) == 0:
                continue
            earned += max(w[j] for j in choices[prior])
            for i, subset in enumerate(choices):
                score[i] += max(w[j] for j in subset)
    exact = max(score)
    ties = score.count(exact)
    ids = " ".join(str(j + 1) for j in choices[score.index(exact)])
    assert max(by_size, by_room, earned, exact) <= full
    if slots == 12:
        assert exact == earned == by_size == by_room == full
    return dict(
        roster=n,
        bp=bp,
        places=slots,
        offline=exact,
        earlier=earned,
        filled=by_size,
        transfer=by_room,
        adaptive=full,
        ties=ties,
        list=ids,
    )


def totals(n, bp, events):
    rows = [r for r, *_ in events]

    def total(key):
        return sum(r[key] for r in rows)

    diffs = sorted(r["double_gain"] - r["slot_gain"] for r in rows)
    d = Counter()
    month = Counter()
    for r in rows:
        d[r["date"]] += r["double_gain"] - r["slot_gain"]
        month[r["date"][:7]] += r["double_gain"] - r["slot_gain"]
    return dict(
        roster=n,
        bp=bp,
        W_F=total("W") - total("F"),
        W_S=total("W") - total("ordinary"),
        double=total("double_gain"),
        slot=total("slot_gain"),
        choice=total("choose_gain"),
        both=total("ordinary") - total("both"),
        double_end=total("ordinary_end") - total("waiver_end"),
        win=sum(v > 0 for v in diffs),
        tie=diffs.count(0),
        lose=sum(v < 0 for v in diffs),
        double_events=sum(r["double_gain"] > 0 for r in rows),
        unique=sum(r["winner_count"] == 1 for r in rows),
        joint_gain=sum(min(r["double_gain"], r["slot_gain"]) for r in rows),
        improve_any=114 - total("never"),
        nonconstant=total("switch"),
        positive=total("positive"),
        opportunities=total("opportunities"),
        static=total("best_cell_sum"),
        adaptive=total("sum_gain"),
        day_low=sum(diffs) - max(d.values()),
        day_high=sum(diffs) - min(d.values()),
        month_low=sum(diffs) - max(month.values()),
        month_high=sum(diffs) - min(month.values()),
        two_days_low=sum(diffs) - sum(sorted(d.values())[-2:]),
        two_days_high=sum(diffs) - sum(sorted(d.values())[:2]),
        max_double=max(r["double_gain"] for r in rows),
    )


def study(labels):
    sample = list(books())
    details = []
    summary = []
    zone = []
    profiles = []
    cells = []
    for label in labels:
        n, bp = grid[label]
        old = index(market / f"bp{bp}.csv")
        events = []
        for b, S, T, J in verify(label, n, bp, sample):
            result = decision(b, S, T, J, int(old[b.x.e]["F"]))
            events.append(result)
            r, scores, _, _ = result
            details.append(dict(roster=n, **r, **{f"z{i}": w for i, w in zip(zones, scores)}))
            if label == "screened":
                for j, ((t, z), group) in enumerate(b.groups.items()):
                    cells.append(
                        dict(
                            event=b.x.e,
                            cell=j,
                            time=t,
                            zone=z,
                            lines=" ".join(str(v.line) for v in group),
                            filled=sum(v.a for v in group),
                            rejected=sum(v.v - v.a for v in group),
                        )
                    )
                for k, row in enumerate(T):
                    profiles.append(
                        dict(
                            event=b.x.e,
                            k=k,
                            S=S[k],
                            J=J[k],
                            wins=sum(v < S[k] for v in row),
                            fixed=" ".join(map(str, row)),
                        )
                    )
        events.sort(key=lambda item: (item[0]["date"], item[0]["event"]))
        agg = totals(n, bp, events)
        print(agg, flush=True)
        summary.append(agg)
        zone.extend(rollout(n, bp, events, k) for k in range(1, 13))
    for name, rows in zip(
        ["decisions", "policy", "zones", "profiles", "cells"],
        [details, summary, zone, profiles, cells],
    ):
        if rows:
            export(here / (name + ".csv"), rows)


if __name__ == "__main__":
    study(["dual50", "dual100", "dual200", "screened", "dual1000", "other3", "other50"])
