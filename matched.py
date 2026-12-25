"""Compare the uploaded and revised model on identical trip and time keys."""

import pandas as pd
import numpy as np
from forecast import metrics

old = pd.read_parquet("original/bmw_test_predictions.parquet")
old["time"] = old.index
new = pd.read_csv("results/battery_temperature/42/predictions.csv")
new = new[new.trip.str.startswith("TripA")].copy()
new.time = pd.to_timedelta(new.time)
m = new.merge(old.reset_index(drop=True), on=["trip", "time"], validate="one_to_one")
assert len(m) == len(new)
np.testing.assert_allclose(m.future, m.target_temp_30s)
rows = []
for model in ["persistence", "predicted_target_temp_30s", "LightGBM", "GRU", "LSTM"]:
    for label, d in [("all", m), ("changed", m[m.future != m.persistence])]:
        rows.append(
            [
                label,
                model if model != "predicted_target_temp_30s" else "original LightGBM",
                len(d),
                *metrics(d.future, d[model]),
            ]
        )
report = pd.DataFrame(rows, columns=["subset", "model", "rows", "MAE", "RMSE", "R2"])
print(report)
report.to_csv("results/matched.csv", index=False)
# Version 1 used full 60-row windows and retained the last available labels.
legacy = old[old.groupby("trip").cumcount() >= 59]
print(
    "Original 60-row endpoints",
    len(legacy),
    metrics(legacy.target_temp_30s, legacy.predicted_target_temp_30s),
)
