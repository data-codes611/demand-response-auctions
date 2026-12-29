import numpy as np
import pandas as pd

from models.paths import AUCTIONS as root


def read(n):
    return pd.read_csv(root / (n + ".csv"), dtype={"event": str})


base = read("events_panel").set_index("event")
assert len(base) == 114 and base.index.is_unique
menus = []
for name in ["premium_used", "cut_compact"]:
    z = read(name)
    assert len(z) == 912 and not z.duplicated(["event", "pct"]).any()
    assert set(z.pct) == {0, 1, 2, 5, 10, 20, 50, 100} and set(z.event) == set(base.index)
    assert ((z.flex <= z.slot) & (z.slot <= z.whole) & (z.whole <= z.R0)).all()
    assert (
        (z.sort_values("pct").groupby("event")[["slot", "flex"]].diff().fillna(0) >= 0).all().all()
    )
    for k, b in [("slot", "slot_5"), ("whole", "whole500"), ("flex", "flex500"), ("R0", "R_hist")]:
        assert (z[z.pct == 0].set_index("event")[k].reindex(base.index) == base[b]).all()
    for pct, d in z.groupby("pct"):
        assert len(d) == 114
        a = (d.whole - d.flex).sum()
        s = (d.whole - d.slot).sum()
        menus.append(
            dict(
                menu=d.menu.iloc[0],
                pct=pct,
                flex=a / 20,
                slot=s / 20,
                retained=100 * s / a if a else np.nan,
                flex_events=(d.whole > d.flex).sum(),
                slot_events=(d.whole > d.slot).sum(),
                hits=(d.flex == d.slot).sum(),
            )
        )
m = pd.DataFrame(menus)
print(m.to_string(index=False))
m.to_csv(root / "menus.csv", index=False)
