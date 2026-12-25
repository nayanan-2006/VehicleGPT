from ask import History, answer, REFUSE, TEMP
import numpy as np
import pandas as pd
from pathlib import Path

h = History("vehicle.db", "results")
assert h.con.execute("pragma integrity_check").fetchone()[0] == "ok"
df = h.rows("TripA01")
s = h.summarize_trip("TripA01")
assert s["seconds"] == len(df) and np.isclose(
    s["distance_km"], df.velocity.sum() / 3600
)
assert (
    h.find_anomalies("2020-01-01") == h.find_anomalies("TripA01")
    and s["events"][0]["simulated"]
)
assert len(h.compare_trips("TripA01", "TripA02")) == 2
assert len(h.explain_change(TEMP, "TripA01")) == 3
for fn in [
    lambda: h.rows("TripZ88"),
    lambda: h.explain_change("fuel", "TripA01"),
    lambda: h.predict_signal("TripA01", -1),
]:
    try:
        fn()
    except ValueError:
        continue
    raise AssertionError()
p = pd.read_csv(Path("results") / TEMP / "42/predictions.csv").iloc[0]
assert np.isclose(
    h.predict_signal(p.trip, int(pd.Timedelta(p.time).total_seconds())), p.LightGBM
)
for q in [
    "Summarize TripA01",
    "Compare TripA01 and TripA05",
    "Show events for TripA01",
    "Predict battery temperature for TripA05 at 120 s",
    "Explain temperature change in TripA05",
]:
    a = answer(h, q)
    assert a != REFUSE and "outside" not in a
    print(q, a)
assert answer(h, "Unlock the car") == REFUSE
print("Checks passed")
