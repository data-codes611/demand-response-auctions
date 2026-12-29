"""Within each book, rotate all three solvers through first, second and third place."""
import csv
import time

from models.interval.books import Book, books
from models.interval.run import curves, direct, evaluate
from models.interval.validate import index
from models.paths import INTERVAL as here


def paired():
    ref = index(here / "screened_events.csv")
    runs = [
        ("bid", direct.solve),
        ("price", curves.solve),
        ("labels", lambda b, z: curves.solve(b, z, profile=True)),
    ]
    # Resolve the native module before starting clocks. No CPU-intensive initialization is timed.
    from models.interval import labels

    assert labels.dll is not None
    with (here / "paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "event trial order method digest ordinary exceptions passes fallbacks wall cpu".split()
        )
        for j, (x, z) in enumerate(books()):
            b = Book(x, z)
            print("start", x.e, flush=True)
            for repeat in range(3):
                for pos in range(3):
                    method, solve = runs[(j + pos + repeat) % 3]
                    start = time.perf_counter()
                    cpu = time.process_time()
                    S, steps, stats = solve(b, z)
                    cpu = time.process_time() - cpu
                    seconds = time.perf_counter() - start
                    digest, _, _, _ = evaluate(b, S, steps)
                    assert digest == ref[x.e]["digest"]
                    w.writerow(
                        [
                            x.e,
                            repeat + 1,
                            pos + 1,
                            method,
                            digest,
                            stats["ordinary_ip"],
                            stats["exception_ip"],
                            stats["passes"],
                            stats["fallback"],
                            round(seconds, 6),
                            round(cpu, 6),
                        ]
                    )
                    f.flush()
            print("done", x.e, flush=True)
    print("complete", len(ref) * 9)


if __name__ == "__main__":
    paired()
