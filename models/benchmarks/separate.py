import csv

from models.auction.model import read
from models.interval.run import run
from models.paths import INTERVAL


def measure():
    bid, screened, unpruned = ("row", "direct"), ("active", "screen"), ("ablated", "ablate")
    orders = [(bid, screened, unpruned), (screened, bid, unpruned), (unpruned, bid, screened)]
    fields = "method trial event digest wall cpu ordinary_ip exception_ip".split()
    with (INTERVAL / "separate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for trial, order in enumerate(orders, 1):
            for name, mode in order:
                run(name, mode, 4, 500)
                for row in read(INTERVAL / (name + "_events.csv")):
                    writer.writerow(dict(row, method=name, trial=trial))
        for row in read(INTERVAL / "proposed_events.csv"):
            writer.writerow(dict(row, method="proposed", trial=1))


if __name__ == "__main__":
    measure()
