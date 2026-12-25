"""Reconstruct a prediction from each saved checkpoint."""

import json
from pathlib import Path
import sqlite3
import torch
from torch import nn
import lightgbm as lgb
import pandas as pd
import numpy as np

torch.set_num_threads(1)
db = sqlite3.connect("file:vehicle.db?mode=ro", uri=True)
folders = list(Path("results").glob("*/*/predictions.csv"))
assert len(folders) == 6
for path in folders:
    row = pd.read_csv(path).iloc[0]
    t = int(pd.Timedelta(row.time).total_seconds())
    folder = path.parent
    config = json.loads((folder / "scaling.json").read_text())
    df = pd.read_sql_query(
        "SELECT * FROM samples WHERE trip=? AND t BETWEEN ? AND ? ORDER BY t",
        db,
        params=[row.trip, t - config["length"] + 1, t],
    )
    cols = config["features"]
    x = df[cols]
    booster = lgb.Booster(model_file=str(folder / "lgb_model.txt"))
    np.testing.assert_allclose(
        booster.predict(x.tail(1), num_threads=1)[0] + row.persistence,
        row.LightGBM,
        atol=1e-6,
    )
    seq = torch.tensor(
        (x.values - config["mean"]) / config["std"], dtype=torch.float32
    ).unsqueeze(0)
    for cell in [nn.LSTM, nn.GRU]:
        net = nn.ModuleList([cell(len(cols), 16, batch_first=True), nn.Linear(16, 1)])
        net.load_state_dict(
            torch.load(
                folder / (cell.__name__ + ".pt"), map_location="cpu", weights_only=True
            )
        )
        net.eval()
        with torch.no_grad():
            delta = net[1](net[0](seq)[0][:, -1]).item() * config["delta_std"]
        np.testing.assert_allclose(
            delta + row.persistence, row[cell.__name__], atol=1e-4
        )
db.close()
print("All 18 saved models reproduced their first test forecast")
