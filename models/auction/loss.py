"""Equal-budget loss for the transferred permissions. Supported by National Energy SO Open Data."""
from models.auction.compact import BASE as OUT
from models.auction.compact import Counter, Problem, load, read, solve_fixed, write


def exact(p, lo, hi, B, S, J):
    def ok(v):
        return solve_fixed(p, v, False, 0, 100 * B, allowed=S, max_exceptions=J) is not None

    base = lo
    while lo < hi:
        q = (lo + hi) // 2
        if ok(q):
            hi = q
        else:
            lo = q + 1
    assert ok(lo) and (lo == base or not ok(lo - 1))
    return lo


def run():
    rows = []
    totals = []
    inputs = {
        pre: (load(bool(pre)), list(read(OUT / (pre + "transfer.csv")))) for pre in ["", "archive_"]
    }
    for bp in [500, 50, 100, 200, 1000]:
        for pre, (E, A) in inputs.items():
            group = "archive" if pre else "current"
            modes = (
                ["both_limits", "all_firms", "no_slot_limit", "unrestricted"]
                if bp == 500
                else ["both_limits"]
            )
            for r in A:
                if int(r["bp"]) != bp:
                    continue
                x = E[r["event"]]
                M = int(r["M"])
                hit = int(r["budget"])
                B = x.H * (10000 + bp) // 10000
                values = {mode: M for mode in modes}
                if not hit:
                    p = Problem(x)
                    size = Counter()
                    for b in x.b:
                        size[b.i] += b.v
                    S = set(sorted(size, key=lambda i: (-size[i], i))[:4])
                    v = exact(p, M, x.R, B, S, 1)
                    assert v > M
                    values["both_limits"] = v
                    if bp == 500:
                        values["all_firms"] = exact(p, M, v, B, None, 1)
                        values["no_slot_limit"] = exact(p, M, v, B, S, None)
                for mode, R in values.items():
                    rows.append(
                        dict(
                            group=group,
                            event=x.e,
                            bp=bp,
                            mode=mode,
                            R0=x.R,
                            M=M,
                            R=R,
                            loss=(R - M) / 20,
                            match=int(R == M),
                            tie=int(r["tie"]),
                        )
                    )
            for mode in modes:
                sub = [
                    r for r in rows if r["group"] == group and r["bp"] == bp and r["mode"] == mode
                ]
                assert len(sub) == (142 if pre else 114)
                W = max(r["R"] - r["M"] for r in sub)
                L = sum(r["R"] - r["M"] for r in sub)
                gain = sum(r["R0"] - r["M"] for r in sub)
                total = dict(
                    group=group,
                    bp=bp,
                    mode=mode,
                    n=len(sub),
                    match=sum(r["match"] for r in sub),
                    full_gain=gain / 20,
                    policy_gain=(gain - L) / 20,
                    loss=L / 20,
                    max_loss=W / 20,
                    worst="|".join(r["event"] for r in sub if W and r["R"] - r["M"] == W),
                    pct_retained=round(100 * (gain - L) / gain, 5),
                )
                totals.append(total)
                print(total, flush=True)
            write("loss.csv", rows)
            write("loss_totals.csv", totals)


if __name__ == "__main__":
    run()


def tiecheck():
    from itertools import combinations

    for old in [False, True]:
        E = load(old)
        nt = 0
        high = low = 0
        for r in read(OUT / ("archive_transfer.csv" if old else "transfer.csv")):
            if r["tie"] != "1" or r["bp"] != "500":
                continue
            nt += 1
            x = E[r["event"]]
            M = int(r["M"])
            B = x.H * 105 // 100
            p = Problem(x)
            size = Counter()
            for b in x.b:
                size[b.i] += b.v
            cutoff = sorted(size.values(), reverse=True)[3]
            fixed = {i for i, v in size.items() if v > cutoff}
            tied = [i for i, v in size.items() if v == cutoff]
            vals = []
            for group in combinations(tied, 4 - len(fixed)):
                S = fixed | set(group)
                val = (
                    M
                    if solve_fixed(p, M, False, 0, 100 * B, allowed=S, max_exceptions=1) is not None
                    else exact(p, M, x.R, B, S, 1)
                )
                vals.append(val - M)
            if max(vals):
                print(x.e, "tie range", min(vals) / 20, max(vals) / 20)
            low += min(vals)
            high += max(vals)
        print("archive" if old else "current", nt, low / 20, high / 20)


if __name__ == "__main__":
    tiecheck()
