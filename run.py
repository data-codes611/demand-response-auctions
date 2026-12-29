# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "ortools==9.12.4544", "pandas==2.3.0", "psutil==6.0.0"]
# ///
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALLOWANCES = (50, 100, 200, 500, 1000)


def run(module, *args):
    print(module, *args, flush=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "models." + module, *map(str, args)], check=True, cwd=ROOT
    )


def procurement():
    run("auction.baseline")
    run("rosters.joint")
    for sample in ("current", "archive"):
        run("auction.transfer", sample)
    run("auction.loss")


def market():
    run("market.zonal")
    for mode in ("count", "pool"):
        run("market.capacity", mode)
    for bp in ALLOWANCES:
        run("market.budget", bp)
    run("market.spatial")
    run("market.frontier")
    run("market.bank")


def intervals():
    run("native.build")
    run("interval.run", "screened", "screen", 4, 500)
    for bp in ALLOWANCES:
        run("interval.run", "proposed" if bp == 500 else f"dual{bp}", "labels", 4, bp)
    for n in (3, 50):
        run("interval.run", f"other{n}", "labels", n, 500)
    for step in ("validate", "decisions", "costs", "budgets", "zone_costs", "approval", "regret"):
        run("interval." + step)


def decisions():
    for step in (
        "access",
        "valuation",
        "surface",
        "certificates",
        "grid",
        "audits",
        "transfer",
        "ranking",
    ):
        run("decision." + step)


def rosters():
    for step in ("permissions", "values", "learn", "advance"):
        run("rosters." + step)


def budgets():
    for sample in ("current", "archive"):
        for step in ("profile", "bounds", "staircase"):
            run("auction." + step, sample)


def charges():
    for step in ("fees", "compact", "premium", "menus"):
        run("auction." + step)


def benchmarks(measure):
    if measure:
        run("benchmarks.enumeration")
        run("benchmarks.paired")
        run("benchmarks.separate")
        run("benchmarks.dense")
        run("benchmarks.timing", "--measure")
    else:
        run("benchmarks.timing")
    run("benchmarks.projection", *(["--measure"] if measure else []))


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    stages = (procurement, market, intervals, decisions, rosters, budgets, charges, benchmarks)
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=[fn.__name__ for fn in stages])
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    for stage in stages:
        if args.stage is None or stage.__name__ == args.stage:
            if stage is benchmarks:
                benchmarks(args.measure)
            else:
                stage()
