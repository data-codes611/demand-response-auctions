from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "market"
TIMINGS = ROOT / "data" / "measurements"
RESULTS = ROOT / "results"
AUCTIONS = RESULTS / "auction"
ROSTERS = RESULTS / "rosters"
MARKET = RESULTS / "market"
INTERVAL = RESULTS / "interval"
DECISION = RESULTS / "decision"
NATIVE = RESULTS / "native"

for folder in (AUCTIONS, ROSTERS, MARKET, INTERVAL, DECISION, NATIVE):
    folder.mkdir(parents=True, exist_ok=True)
