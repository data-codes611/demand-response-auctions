"""Institutional audit and two sufficient tests for an unused extra slot."""
from collections import Counter
from decimal import Decimal as D

from models.decision.data import caps, defaultdict, local, rows, save
from models.interval.books import Book, books
from models.interval.geometry import menus


def key(r):
    return r["Event ID"], r["From_UTC"]


from models.paths import DATA as snapshot


def public(name):
    return (
        r
        for r in rows(name, snapshot)
        if r["Service Requirement Type"] == "Live" and r["Event ID"] != "82"
    )


def run():
    ann = {key(r): r for r in public("requirements")}
    settled = {
        key(r) for r in public("settlements") if r["Settled Volume MW"] and r["Settled Cost GBP"]
    }
    assert len(ann) == 2458
    capacity = defaultdict(dict)
    gates = defaultdict(set)
    for (e, h), r in ann.items():
        limits = {int(z[1:]): D(a) for z, a in (s.split(":") for s in r["Zonal Cap"].split(","))}
        assert sorted(limits) == list(range(1, 13)) and min(limits.values()) >= 0
        capacity[e][h] = sum(v > 0 for v in limits.values())
        gates[e].add(r["DFS Submission Time_Local"])
    frac = 0
    live = 0
    for r in public("offers"):
        q = ann[key(r)]
        assert r["Registered DFS Participant"].strip() in {
            s.strip() for s in q["Participant Bids Eligible"].split(",")
        }
        live += 1
        frac += int(D(r["Utilisation Price GBP per MWh"]) % D(".01") != 0)
    assert live == 28349
    screens = []
    record = []
    opening = defaultdict(list)
    for x, z in books():
        e = x.e
        b = Book(x, z)
        assert len(gates[e]) == 1
        gate = next(iter(gates[e]))
        opening[gate].append(int(e))
        u = sum(max(n - 1, 0) for n in capacity[e].values())
        assert b.size <= len(x.mix) + u
        one = []
        for c, g in b.groups.items():
            price = sum(j.p * j.a for j in g)
            points, _ = menus(b, c, (), Counter(), False)
            assert min(p.use[0] for p in points) == price
            cost = [p.use[0] - price for p in points if p.splits == 1]
            if cost:
                one.append(min(cost))
        one.sort()
        assert not one or one[0] > 0
        k = b.quota
        minimum = sum(one[: k + 1]) if len(one) > k else None
        for h in capacity[e]:
            g = x.groups.get(h, [])
            a = [i.p for i in g if i.a]
            r = [i.p for i in g if not i.a]
            mixed = int(h in x.mix)
            req = ann[e, h]
            assert req["Event Tag"] == x.tag and req["Event Type"] == x.way
            spread = min(r) - max(a) if mixed else ""
            if mixed:
                assert spread > 0 and x.d[h] < 10 * D(req["Service Requirement MW"])
            record.append(
                dict(
                    event=e,
                    period=h,
                    gate=gate,
                    tag=x.tag,
                    way=x.way,
                    zones=capacity[e][h],
                    mixed=mixed,
                    bids=len(g),
                    purchase_ticks=x.d.get(h, 0),
                    requested_MW=req["Service Requirement MW"],
                    spread_micro=spread,
                    fractional=sum(i.p % 10000 != 0 for i in g),
                    frac_accepted=sum(i.p % 10000 != 0 and i.a > 0 for i in g),
                    settled=int((e, h) in settled),
                )
            )
        screens.append(
            dict(
                event=e,
                date=x.date,
                tag=x.tag,
                way=x.way,
                extra_zones=u,
                quota=k,
                cells=b.size,
                one=len(one),
                floor=minimum if minimum is not None else "inf",
                base=x.H,
                cap_rule=int(u <= 1),
                tag_rule=int(x.tag == "System"),
            )
        )
    assert (
        len(screens) == 114 and len(record) == 1130 and sum(r["bids"] > 0 for r in record) == 1120
    )
    overlaps = [sorted(g) for g in opening.values() if len(g) > 1]
    print("same gate", overlaps, "all live fractional", frac)
    for subset in (record, [r for r in record if r["mixed"]]):
        print(
            len(subset),
            {k: sum(r[k] for r in subset) for k in ["fractional", "frac_accepted", "settled"]},
            "last settled",
            max(int(r["event"]) for r in subset if r["settled"]),
        )
    print(
        "min spread",
        min((r["spread_micro"], r["event"], r["period"]) for r in record if r["mixed"]),
    )
    print("cap rule", [r["event"] for r in screens if r["cap_rule"]])
    save("merit", record)
    save("screens", screens)
    for bp in caps:
        print(bp, "screened events", sum(local(s, bp) for s in screens))


if __name__ == "__main__":
    run()
