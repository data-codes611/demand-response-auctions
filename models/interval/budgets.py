"""Compare policies at every actual cost threshold. Never interpolate between budget grid points."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby

from models.paths import INTERVAL as here


def rows(name):
    with (here / (name + ".csv")).open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def save(name, table):
    with (here / (name + ".csv")).open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def envelope():
    changes = defaultdict(list)
    date = {}
    for r in rows("spend"):
        t = Fraction(int(r["increment"]), int(r["base"]))
        assert 0 <= t <= Fraction(1, 10)
        e = r["event"]
        date[e] = r["date"]
        changes[t].append((e, r["policy"], int(r["R"])))
    records = defaultdict(dict)
    curve = []
    gains = Counter()
    day = Counter()

    def contribution(e):
        a = records[e]
        if not a:
            return Counter()
        x = a["ordinary"] - a["exception"]
        y = a["ordinary"] - a["slot"]
        z = a["ordinary"] - a["combined"]
        assert min(x, y) >= 0 and z >= max(x, y)
        return Counter(
            double=x,
            slot=y,
            choice=max(x, y),
            both=z,
            win=int(x > y),
            loss=int(x < y),
            overlap=int(min(x, y) > 0),
        )

    for t in sorted(set(changes) | {Fraction(1, 10)}):
        ids = set(e for e, j, r in changes[t])
        for e in ids:
            row = contribution(e)
            gains.subtract(row)
            day[date[e]] -= row["double"] - row["slot"]
        for e, j, r in changes[t]:
            assert r < records[e].get(j, r + 1)
            records[e][j] = r
        for e in ids:
            row = contribution(e)
            gains.update(row)
            day[date[e]] += row["double"] - row["slot"]
        diff = gains["double"] - gains["slot"]
        assert len(records) == 114 and len(day) == 106 and sum(day.values()) == diff
        ordered = sorted(day.values())
        curve.append(
            dict(
                num=t.numerator,
                den=t.denominator,
                pct=f"{100*float(t):.12g}",
                **dict(gains),
                difference=diff,
                leave_low=diff - ordered[-1],
                leave_high=diff - ordered[0],
                two_low=diff - sum(ordered[-2:]),
                two_high=diff - sum(ordered[:2]),
                adaptive_gain=gains["choice"] - max(gains["double"], gains["slot"]),
                loss_both=gains["both"] - gains["choice"],
            )
        )
    assert curve[0]["difference"] == 0
    return curve


def fraction(row):
    return Fraction(row["num"], row["den"])


def sign(v):
    return int(v > 0) - int(v < 0)


def main():
    curve = envelope()
    for r in rows("policy"):
        if int(r["roster"]) != 4:
            continue
        old = max((v for v in curve if fraction(v) <= Fraction(int(r["bp"]), 10000)), key=fraction)
        for key in ("double", "slot", "choice", "both", "win"):
            assert int(r[key]) == old[key], (key, r["bp"], old)
        assert int(r["lose"]) == old["loss"]
        assert int(r["day_low"]) == old["leave_low"] and int(r["day_high"]) == old["leave_high"]
    save("budget_curve", curve)
    groups = []
    for pref, seq in groupby(range(len(curve)), lambda i: sign(curve[i]["difference"])):
        idx = list(seq)
        left = curve[idx[0]]
        right = curve[min(len(curve) - 1, idx[-1] + 1)]
        groups.append(
            dict(
                preference=pref,
                left_num=left["num"],
                left_den=left["den"],
                right_num=right["num"],
                right_den=right["den"],
                start_pct=left["pct"],
                end_pct=right["pct"],
                last_included=int(idx[-1] == len(curve) - 1),
            )
        )
    save("regimes", groups)
    duration = Counter()
    for a, b in zip(curve, curve[1:]):
        length = 100 * float(fraction(b) - fraction(a))
        duration[sign(a["difference"])] += length
        for j in ("leave_low", "two_low", "leave_high", "two_high", "overlap", "adaptive_gain"):
            duration[j] += length * int(a[j] > 0 if "high" not in j else a[j] < 0)
    print(
        "breaks including endpoints",
        len(curve),
        "regimes",
        len(groups),
        "percentage points",
        duration,
    )
    worst = min((r for r in curve if r["both"] > 0), key=lambda r: Fraction(r["choice"], r["both"]))
    print("worst positive retention", worst["choice"], worst["both"], worst["pct"])
    for key in ["adaptive_gain", "difference", "overlap", "loss_both"]:
        print(
            key,
            [
                (r[key], r["pct"])
                for r in [min(curve, key=lambda x: x[key]), max(curve, key=lambda x: x[key])]
            ],
        )
    for r in groups[:10] + groups[10:][-5:]:
        print(r["preference"], r["start_pct"], r["end_pct"])


if __name__ == "__main__":
    main()
