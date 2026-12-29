"""Fixed charge per partially accepted row, quoted procurement cost included.
Supported by National Energy SO Open Data.
"""
from models.auction.model import MONEY
from models.auction.model import ROOT as SRC
from models.auction.model import Problem, load, read
from models.auction.model import save as writer

FEES = (0, 1, 5, 10, 25, 50, 100)


def test():
    data = {r["event"]: r for r in read(SRC / "events_panel.csv")}
    assert len(data) == 114
    rows = []
    for e, x in load().items():
        if not x.mix:
            continue
        a = data[e]
        B = x.H * 105 // 100
        p = Problem(x)
        W = int(a["whole500"])
        last = {"flex": p.frontier(B), "slot": None}
        assert last["flex"]["R"] == int(a["flex500"]) and W <= x.R
        for fee in FEES:
            g = fee * MONEY
            baseline = dict(R=W, k=0, raw=None, max_k=0)
            result = {}
            for policy in ["flex", "slot"]:
                prev = last[policy]
                lower = max(
                    prev["R"] if prev else int(a["slot_5"]), result.get("flex", {}).get("R", 0)
                )
                if lower == W:
                    s = baseline
                    status = "whole_bound"
                elif policy == "slot" and result["flex"]["max_k"] <= 1:
                    s = result["flex"]
                    status = "flex_witness"
                elif prev and prev["raw"] + g * prev["k"] <= B:
                    s = prev
                    status = "flow" if fee == 0 else "fee_bound"
                else:
                    s = p.solve(policy=policy, lb=lower, budget=B, fee=g, limit=20)
                    status = s["status"]
                    assert status == "OPTIMAL"
                if s.get("raw") is not None:
                    assert s["raw"] + g * s["k"] <= B
                assert lower <= s["R"] <= W
                if not fee:
                    assert s["R"] == int(a["slot_5" if policy == "slot" else "flex500"])
                result[policy] = dict(s)
                result[policy]["label"] = status
            last = result
            f, s = last["flex"], last["slot"]
            rows.append(
                dict(
                    event=e,
                    date=x.date,
                    tag=x.tag,
                    way=x.way,
                    fee=fee,
                    hist=x.R,
                    whole=W,
                    flex=f["R"],
                    slot=s["R"],
                    gap=s["R"] - f["R"],
                    flex_status=f["label"],
                    slot_status=s["label"],
                )
            )
        if len(rows) % (10 * len(FEES)) == 0:
            print(len(rows) // len(FEES), e, flush=True)
        writer("fee_by_event.csv", rows)
    assert len(rows) == 114 * len(FEES)
    out = []
    for fee in FEES:
        records = [r for r in rows if r["fee"] == fee]
        w = sum(r["hist"] - r["whole"] for r in records)
        assert w == 14169
        f = sum(r["whole"] - r["flex"] for r in records)
        s = sum(r["whole"] - r["slot"] for r in records)
        out.append(
            dict(
                fee=fee,
                whole_mwh=w / 20,
                flex_mwh=(w + f) / 20,
                slot_mwh=(w + s) / 20,
                extra_flex_mwh=f / 20,
                extra_slot_mwh=s / 20,
                retained_pct=100 * s / f if f else "",
                same_events=sum(r["gap"] == 0 for r in records),
                gap_mwh=(f - s) / 20,
                flex_beats_whole=sum(r["whole"] > r["flex"] for r in records),
                slot_beats_whole=sum(r["whole"] > r["slot"] for r in records),
            )
        )
    writer("fee_summary.csv", out)
    print(out)


if __name__ == "__main__":
    test()
