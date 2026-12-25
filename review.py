"""Verify the v1 artifacts and export the recorded one-second signals."""

from forecast import BASE, TEMP, metrics, split
import lightgbm as lgb
import pandas as pd
import numpy as np
from pathlib import Path
import json, sys


def review(root, dest):
    def file(name):
        matches = list(root.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Expected one {name}, found {matches}")
        return matches[0]

    dest.mkdir(exist_ok=True, parents=True)
    parts = json.loads(file("bmw_split.json").read_text())
    trips = {}
    for key in ["train", "val", "test"]:
        frame = pd.read_parquet(file("bmw_" + key + ".parquet"))
        assert set(frame.trip) == set(parts[key])
        for name, d in frame.groupby("trip"):
            assert name not in trips
            trips[name] = len(d)
            data = d[BASE].copy()
            data.insert(0, "time", d.index.total_seconds())
            assert data.time.diff().dropna().eq(1).all()
            np.testing.assert_allclose(
                d[TEMP].shift(-30).iloc[:-30], d.target_temp_30s.iloc[:-30]
            )
            data.to_csv(dest / (name + ".csv"), sep=";", index=False)
    assert split(trips, 42) == [parts[k] for k in ["train", "val", "test"]]
    saved = pd.read_parquet(file("bmw_test_predictions.parquet"))
    assert saved.index.equals(frame.index) and saved.trip.equals(frame.trip)
    model = lgb.Booster(model_file=str(file("lgbm_model.txt")))
    preds = model.predict(frame[model.feature_name()], num_threads=2)
    np.testing.assert_allclose(preds, saved.predicted_target_temp_30s, atol=1e-6)
    for name, p in [("Persistence", frame[TEMP]), ("LightGBM", preds)]:
        print(name, len(frame), metrics(frame.target_temp_30s, p))
    print(len(trips), sum(trips.values()))


if __name__ == "__main__":
    review(Path(sys.argv[1]), Path(sys.argv[2]))
