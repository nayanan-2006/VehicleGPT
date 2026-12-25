"""VehicleGPT forecast experiments, PDF steps 1–4."""

import argparse
import copy
import json
import re
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

TEMP = "battery_temperature"
POWER = "batt_power_kw"
BASE = ["velocity", TEMP, "battery_voltage", "battery_current"]


def read_trip(path):
    raw = pd.read_csv(path, sep=";", encoding="latin1", low_memory=False)
    values = {}
    for col in raw:
        key = re.sub("[^a-z0-9]+", "_", col.lower().split("[")[0]).strip("_")
        if key.startswith(("velocity", "vehicle_speed")):
            key = "velocity"
        if key not in ["time", *BASE]:
            continue
        if key in values:
            raise ValueError(f"ambiguous {key}")
        values[key] = pd.to_numeric(
            raw[col].astype(str).str.replace(",", "."), errors="coerce"
        )
    if missing := {"time", *BASE} - values.keys():
        raise ValueError(f"missing {missing}, headers {list(raw)}")
    df = pd.DataFrame(values).dropna(subset=["time"]).sort_values("time")
    df.index = pd.to_timedelta(df.pop("time"), unit="s")
    df = df[BASE].resample("1s").mean().ffill(limit=2)
    df[POWER] = df.battery_voltage * df.battery_current / 1000
    for col in [TEMP, "velocity", POWER]:
        df[col + "_avg"] = df[col].rolling(10, min_periods=1).mean()
    df["trip"] = path.stem
    return df.reset_index()


def split(trips, seed):
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for letter in "AB":
        names = sorted(k for k in trips if k.startswith("Trip" + letter))
        if not names:
            continue
        rng.shuffle(names)
        a, b = int(0.7 * len(names)), int(0.85 * len(names))
        if not 0 < a < b < len(names):
            raise ValueError("Need more trips in season " + letter)
        for part, group in zip(parts, [names[:a], names[a:b], names[b:]]):
            part.extend(group)
    assert sum(map(len, parts)) == len(set(sum(parts, []))) == len(trips)
    return parts


def prepare(df, target):
    df = df.copy()
    df["future"] = df.groupby("trip")[target].shift(-30)
    df["delta"] = df.future - df[target]
    valid = df[BASE].notna().all(axis=1)
    df = df[valid & df.future.notna()].copy()
    df["segment"] = (
        df.trip.ne(df.trip.shift()) | df.time.diff().ne(pd.Timedelta(seconds=1))
    ).cumsum()
    return df.reset_index(drop=True)


def metrics(actual, pred):
    diff = np.asarray(actual) - pred
    return [np.abs(diff).mean(), np.sqrt(np.mean(diff**2)), r2_score(actual, pred)]


def run(trips, args, seed, target):
    folder = args.output / target / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    parts = split(trips, seed)
    (folder / "split.json").write_text(
        json.dumps(dict(zip(["train", "validation", "test"], parts)), indent=2)
    )
    frames = [
        prepare(pd.concat([trips[n] for n in part], ignore_index=True), target)
        for part in parts
    ]
    train, val, test = frames
    features = BASE + [POWER, TEMP + "_avg", "velocity_avg", POWER + "_avg"]
    if target == POWER:
        features = ["velocity", TEMP, TEMP + "_avg", "velocity_avg"]
    candidates = {}
    for objective in ["regression", "mae"]:
        model = lgb.LGBMRegressor(
            objective=objective,
            n_estimators=args.trees,
            learning_rate=0.02,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=2,
            verbosity=-1,
            metric="rmse",
        )
        model.fit(
            train[features],
            train.delta,
            eval_set=[(val[features], val.delta)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        candidates[objective] = (
            metrics(val.delta, model.predict(val[features]))[1],
            model,
        )
    chosen = min(candidates, key=lambda k: candidates[k][0])
    model = candidates[chosen][1]
    model.booster_.save_model(str(folder / "lgb_model.txt"))
    (folder / "selection.json").write_text(
        json.dumps(
            dict(
                chosen=chosen, validation_rmse={k: v[0] for k, v in candidates.items()}
            )
        )
    )
    pd.Series(
        model.booster_.feature_importance("gain"), index=features
    ).sort_values().plot.barh()
    plt.xlabel("LightGBM gain")
    plt.tight_layout()
    plt.savefig(folder / "importance.png")
    plt.close()
    predictions = {}
    idx = test.index
    if not args.tree_only:
        idx, predictions = recurrent(frames, features, folder, seed, args.epochs)
    data = test.loc[idx]
    current = data[target].to_numpy()
    predictions.update(
        persistence=current, LightGBM=current + model.predict(data[features])
    )
    output = data[["trip", "time", "future"]].copy()
    rows = []
    changed = data.delta.ne(0).to_numpy()
    for name, pred in predictions.items():
        output[name] = pred
        error = np.abs(data.future.to_numpy() - pred)
        rows.append(
            [
                seed,
                target,
                name,
                len(data),
                *metrics(data.future, pred),
                changed.sum(),
                error[changed].mean() if changed.any() else np.nan,
            ]
        )
    output.to_csv(folder / "predictions.csv", index=False)
    output[output.trip == output.trip.iloc[0]].set_index("time").drop(
        columns="trip"
    ).plot(figsize=(10, 4))
    plt.ylabel("30 s forecast (°C)" if target == TEMP else "30 s forecast (kW)")
    plt.tight_layout()
    plt.savefig(folder / "forecast.png")
    plt.close()
    return rows


def recurrent(frames, features, folder, seed, epochs):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, test = frames
    mu = train[features].mean()
    std = train[features].std().replace(0, 1)
    scale = train.delta.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training change has no variation")
    length = 30
    (folder / "scaling.json").write_text(
        json.dumps(
            dict(
                features=features,
                mean=mu.tolist(),
                std=std.tolist(),
                delta_std=scale,
                length=length,
            )
        )
    )
    loaders = []
    for i, df in enumerate(frames):
        ends = df.index[df.groupby("segment").cumcount() >= length - 1].to_numpy()
        if i < 2:
            ends = ends[::5]  # training and validation only, dense test endpoints
        if not len(ends):
            raise ValueError("No complete sequences")
        x = torch.tensor(((df[features] - mu) / std).values, dtype=torch.float32)
        y = torch.tensor(df.delta.values / scale, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(
            x.unfold(0, length, 1).transpose(1, 2)[ends - length + 1], y[ends]
        )
        loaders.append(
            torch.utils.data.DataLoader(dataset, batch_size=1024, shuffle=i == 0)
        )
    predictions = {}
    for cell in [nn.LSTM, nn.GRU]:
        net = nn.ModuleList(
            [cell(len(features), 16, batch_first=True), nn.Linear(16, 1)]
        ).to(device)

        def predict(x):
            return net[1](net[0](x.to(device))[0][:, -1]).flatten()

        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        best = float("inf")
        weights = None
        for epoch in range(epochs):
            net.train()
            for x, y in loaders[0]:
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(predict(x), y.to(device))
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                score = sum(
                    ((predict(x).cpu() - y) ** 2).sum().item() for x, y in loaders[1]
                )
            if score < best:
                best, at, weights = score, epoch, copy.deepcopy(net.state_dict())
            elif weights is None:
                raise ValueError("Nonfinite validation loss")
            elif epoch - at >= 5:
                break
        net.load_state_dict(weights)
        print(folder, cell.__name__, epoch + 1, at + 1, flush=True)
        (folder / (cell.__name__ + ".json")).write_text(
            json.dumps({"epochs": epoch + 1, "best_epoch": at + 1})
        )
        torch.save(weights, folder / (cell.__name__ + ".pt"))
        with torch.no_grad():
            delta = torch.cat([predict(x).cpu() for x, y in loaders[2]]).numpy() * scale
        predictions[cell.__name__] = (test.future - test.delta).values[ends] + delta
    return ends, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--trees", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--tree-only", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    trips, errors = {}, {}
    for path in sorted(args.data.rglob("Trip[AB]*.[cC][sS][vV]")):
        if path.stem in trips:
            raise ValueError(f"Duplicate trip {path}")
        try:
            df = read_trip(path)
            if len(prepare(df, TEMP)) < 30:
                raise ValueError("Insufficient usable rows")
            trips[path.stem] = df
        except Exception as exc:
            errors[str(path)] = str(exc)
    audit = dict(loaded={k: len(v) for k, v in trips.items()}, errors=errors)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2))
    print(len(trips), "trips loaded, failures:", errors, flush=True)
    if len(trips) < 69:
        print("Below PDF acceptance threshold of 69 trips")
    rows = []
    for seed in args.seeds:
        for target in [TEMP, POWER]:
            rows.extend(run(trips, args, seed, target))
            table = pd.DataFrame(
                rows,
                columns=[
                    "seed",
                    "target",
                    "model",
                    "rows",
                    "MAE",
                    "RMSE",
                    "R2",
                    "changed",
                    "changed_MAE",
                ],
            )
            table.to_csv(args.output / "scores.csv", index=False)
    summary = table.groupby(["target", "model"])[["MAE", "RMSE"]].agg(["mean", "std"])
    summary.to_csv(args.output / "summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
