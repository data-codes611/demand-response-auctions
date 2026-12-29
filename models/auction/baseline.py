"""Minimum-exposure awards at historical prices and at each spending allowance."""
from models.auction.compact import solve_fixed
from models.auction.model import Problem, load, save


def minimum(p, floor, upper, *, slot=False):
    cap = 105 * p.x.H

    def price(m):
        return solve_fixed(p, m, slot, 0, cap, allowed=None if slot else set())

    while floor < upper:
        mid = (floor + upper) // 2
        if price(mid) is None:
            floor = mid + 1
        else:
            upper = mid
    assert price(floor) is not None
    return floor


def baseline(old):
    prefix = "archive_" if old else ""
    panel, flexible, spending = [], [], []
    for x in load(old).values():
        if not x.mix:
            continue
        p = Problem(x)
        for bp in (50, 100, 200, 500, 1000):
            sol = p.frontier(x.H * (10_000 + bp) // 10_000)
            flexible.append(dict(event=x.e, policy=f"flex{bp}", R=sol["R"], raw=sol["raw"]))
            if bp == 500:
                full = sol["R"]
                whole = minimum(p, full, x.R)
                single = minimum(p, full, whole, slot=True)
                panel.append(dict(**x.info, flex500=full, whole500=whole, slot_5=single))
                if not old:
                    cost = solve_fixed(p, whole, False, 0, x.H * 105, objective=True, allowed=set())
                    assert cost is not None and cost % 100 == 0
                    for policy, value in [
                        ("hist", x.H),
                        ("whole", cost // 100),
                        ("flex", sol["raw"]),
                    ]:
                        spending.append(dict(event=x.e, policy=policy, raw=value))
        print(prefix, x.e, whole, single, full, flush=True)
    assert len(panel) == (142 if old else 114)
    if not old:
        assert sum(r["R_hist"] - r["whole500"] for r in panel) == 14169
        assert sum(r["whole500"] - r["flex500"] for r in panel) == 2298
        save("spending.csv", spending)
    save(prefix + "events_panel.csv", panel)
    save(prefix + "flexible.csv", flexible)


if __name__ == "__main__":
    baseline(False)
    baseline(True)
