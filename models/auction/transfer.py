"""Transport the four-offerer/one-exception policy without retuning."""
import sys

from models.auction.compact import (
    BASE,
    Counter,
    Problem,
    load,
    read,
    solve_fixed,
    write,
)


def run(old):
    E = load(old)
    pre = "archive_" if old else ""
    prices = list(read(BASE / (pre + "flexible.csv")))
    rows = []
    for r in prices:
        if r["policy"] not in ("flex50", "flex100", "flex200", "flex500", "flex1000"):
            continue
        x = E[r["event"]]
        p = Problem(x)
        bp = int(r["policy"][4:])
        M = int(r["R"])
        C = int(r["raw"])
        B = (x.H * (10000 + bp)) // 10000
        offer = Counter()
        for b in x.b:
            offer[b.i] += b.v
        order = sorted(offer, key=lambda i: (-offer[i], i))
        permitted = set(order[:4])
        price = budget = 1
        if M < x.R:
            price = int(
                solve_fixed(p, M, False, 0, 100 * C, allowed=permitted, max_exceptions=1) != None
            )
            budget = int(
                price
                or solve_fixed(p, M, False, 0, 100 * B, allowed=permitted, max_exceptions=1) != None
            )
        rows.append(
            dict(
                event=x.e,
                bp=bp,
                price=price,
                budget=budget,
                active=int(M < x.R),
                many=int(len(order) > 4),
                n=len(order),
                tie=int(len(order) > 4 and offer[order[3]] == offer[order[4]]),
                M=M,
                unit_cost=C,
            )
        )
        if len(rows) % 100 == 0:
            print(len(rows), flush=True)
    write(pre + "transfer.csv", rows)
    sums = []
    for bp in [50, 100, 200, 500, 1000]:
        sub = [r for r in rows if r["bp"] == bp]
        sums.append(
            dict(
                bp=bp,
                n=len(sub),
                price=sum(r["price"] for r in sub),
                budget=sum(r["budget"] for r in sub),
                active=sum(r["active"] for r in sub),
                many=sum(r["many"] for r in sub),
                miss_many=sum(r["many"] and not r["budget"] for r in sub),
                ties=sum(r["tie"] for r in sub),
            )
        )
    write(pre + "trans_summary.csv", sums)
    print(sums)


if __name__ == "__main__":
    run(sys.argv[1] == "archive")
