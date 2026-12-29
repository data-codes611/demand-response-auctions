"""Dense constructed books. Equalizable without processing limits. Separate from empirical timings."""
import csv
import random
import time
from collections import Counter

from models.auction.model import Bid, Event
from models.decision.data import here, scale
from models.interval.books import Book
from models.interval.geometry import Geometry
from models.interval.run import curves, direct, evaluate


def dense(m, n, trial):
    rng = random.Random(8122026 + 10000 * m + 100 * n + trial)
    x = Event(f"{m}-{n}-{trial}", "synthetic", "synthetic", "synthetic")
    z = {}
    targets = Counter()

    def add(h, i, v, p, won, y):
        line = len(x.b) + 1
        x.b.append(Bid(f"h{h:02d}", f"i{i:02d}", v, p * scale, v if won else 0, line))
        z[line] = 1
        targets[i] += y

    first = m // 3
    for t in range(n):
        d = rng.randint(5, 9)
        add(t, t % first, d, 100, True, d - 2)
        for a in [2 * t, 2 * t + 1]:
            add(t, first + a % (m - first), rng.randint(2, d), 100 + rng.randint(1, 9), False, 1)
    assert len(targets) == m
    level = max(targets.values()) + 1
    for i in range(m):
        add(n + i, i, level - targets[i], 100, True, level - targets[i])
    x.prepare()
    b = Book(x, z, m, 500)
    g = Geometry(b, z, False)
    assert g.lb == level and g.firms == m and len(g.axes) == m and x.Q == m * level
    return b, z


def main():
    cols = "firms cells trial method digest lower records queries passes width fallbacks cpu wall".split()
    solvers = [
        ("bid", direct.solve),
        ("price", curves.solve),
        ("labels", lambda b, z: curves.solve(b, z, profile=True)),
    ]
    with (here / "dense.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for n in [6, 10, 14]:
            for m in [4, 6, 8, 10, 12]:
                for trial in range(3):
                    b, z = dense(m, n, trial)
                    answer = None
                    for label, solve in solvers[trial:] + solvers[:trial]:
                        a = time.perf_counter()
                        t = time.process_time()
                        S, L, stats = solve(b, z)
                        cpu = time.process_time() - t
                        wall = time.perf_counter() - a
                        digest, records, _, _ = evaluate(b, S, L)
                        if answer is not None:
                            assert digest == answer, b.x.e
                        answer = digest
                        writer.writerow(
                            [
                                m,
                                n,
                                trial,
                                label,
                                digest,
                                b.x.Q // m,
                                len(records),
                                stats["ordinary_ip"] + stats["exception_ip"],
                                stats["passes"],
                                stats["width"],
                                stats["fallback"],
                                round(cpu, 6),
                                round(wall, 6),
                            ]
                        )
                        f.flush()
                    print("matched", b.x.e, flush=True)


if __name__ == "__main__":
    main()
