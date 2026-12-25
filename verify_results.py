"""Independently check every forecast against the stored one-second signals."""

import sqlite3
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score


def verify():
    db = sqlite3.connect("file:vehicle.db?mode=ro", uri=True)
    df = pd.read_sql_query("select * from samples order by trip,t", db)
    db.close()
    results = Path("results")
    scores = pd.read_csv(results / "scores.csv")
    assert len(scores) == 24
    rows = []
    for (target, seed), group in scores.groupby(["target", "seed"]):
        folder = results / target / str(seed)
        split = json.loads((folder / "split.json").read_text())
        names = [n for part in split.values() for n in part]
        assert len(names) == len(set(names)) == df.trip.nunique()
        pred = pd.read_csv(folder / "predictions.csv")
        assert set(pred.trip) == set(split["test"])
        pred["t"] = pd.to_timedelta(pred.time).dt.total_seconds().astype(int)
        assert not pred.duplicated(["trip", "t"]).any()
        samples = df.set_index(["trip", "t"])[target]
        for offset, col in [(0, "persistence"), (30, "future")]:
            idx = pd.MultiIndex.from_arrays([pred.trip, pred.t + offset])
            np.testing.assert_allclose(samples.loc[idx], pred[col], atol=1e-8)
        for row in group.itertuples():
            diff = pred[row.model] - pred.future
            assert row.rows == len(pred)
            np.testing.assert_allclose(
                [row.MAE, row.RMSE, row.R2],
                [
                    diff.abs().mean(),
                    np.sqrt((diff**2).mean()),
                    r2_score(pred.future, pred[row.model]),
                ],
                atol=1e-8,
            )
        train = df[df.trip.isin(split["train"])]
        mean = train.groupby("trip")[target].shift(-30).mean()
        err = pred.future - mean
        rows.append([target, seed, mean, err.abs().mean(), np.sqrt((err**2).mean())])
    table = pd.DataFrame(
        rows, columns=["target", "seed", "training_mean", "MAE", "RMSE"]
    )
    table.to_csv(results / "constant.csv", index=False)
    print(table)
    print("All 24 model evaluations verified")


if __name__ == "__main__":
    verify()
