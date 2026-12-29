"""Compare every breakpoint and every tied placement with direct enumeration of bid quantities."""
from collections import Counter
from itertools import product
from random import Random

from models.auction.model import Bid, Event
from models.interval.books import Book
from models.interval.costs import solve


def enumerate_curves(b, k):
    menus = []
    for group in b.groups.values():
        options = []
        for row in product(*(range(a.v + 1) for a in group)):
            if sum(row) != sum(a.a for a in group):
                continue
            partial = [a for a, y in zip(group, row) if 0 < y < a.v]
            if len(partial) <= 2 and all(a.i in b.roster for a in partial):
                options.append((len(partial), list(zip(group, row))))
        menus.append(options)
    costs = [{} for _ in range(4)]
    checked = 0
    for plan in product(*menus):
        checked += 1
        splits = [count for count, row in plan]
        if sum(splits) > k + 1 or splits.count(2) > 1:
            continue
        totals = Counter()
        periods = Counter()
        paid = 0
        for count, row in plan:
            for a, y in row:
                totals[a.i] += y
                periods[a.h, a.i] += y
                paid += y * a.p
        if paid > b.budget or any(v > b.x.peak[h] for (h, _), v in periods.items()):
            continue
        r = max(totals.values())
        for j, menu in enumerate(costs):
            if sum(splits) <= k + j // 2 and max(splits) <= 1 + j % 2:
                if r not in menu or paid < menu[r][0]:
                    menu[r] = (paid, set())
                if paid == menu[r][0] and 2 in splits:
                    menu[r][1].add(splits.index(2))
    curves = []
    ties = {}
    for j, menu in enumerate(costs):
        curve = []
        best = b.budget + 1
        for r, (paid, cells) in sorted(menu.items()):
            if paid >= best:
                continue
            best = paid
            premium = paid - b.x.H
            curve.append((premium, r))
            if j % 2 and all(v > r or c > premium for c, v in curves[j-1]):
                assert cells
                ties[j, premium, r] = tuple(sorted(cells))
        curves.append(curve[::-1])
    return checked, curves, ties


def main():
    rng = Random(62279)
    checked = records = supports = ties = 0
    for t in range(500):
        x = Event(str(t), "constructed", "", "")
        zones = {}
        for cell in range(rng.randint(1, 4)):
            for a, firm in enumerate(rng.sample(range(4), rng.randint(2, 3))):
                v = rng.randint(1, 4)
                line = len(x.b) + 1
                zones[line] = cell % 2
                price = 100 if not a else 100 + rng.randint(1, 4)
                x.b.append(Bid(f"h{cell // 2}", f"s{firm}", v, price * 10**6, v if not a else 0, line))
        x.prepare()
        b = Book(x, zones, rng.randint(2, 4), rng.choice([50, 200, 500, 1000]))
        k = rng.randint(1, b.size + 1)
        count, expected, cells = enumerate_curves(b, k)
        checked += count
        records += sum(map(len, expected))
        supports += len(cells)
        ties += sum(len(s) > 1 for s in cells.values())
        for mode in range(4):
            actual = {}
            curves, _, _ = solve(b, zones, k, locations=actual, mode=mode)
            assert curves == expected and actual == cells, (t, mode, curves, expected, actual, cells)
    print("500 constructed auctions", checked, "plans", records, "records", supports, "supports", ties, "ties")


if __name__ == "__main__":
    main()
