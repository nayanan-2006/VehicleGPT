"""Evaluate simulated faults against the saved temperature experiment."""

import argparse
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    precision_recall_curve,
)
from forecast import TEMP, POWER, BASE, read_trip

FAULTS = ["temp_spike", "stuck_sensor", "dropout", "current_spike"]
SIGNALS = BASE + [POWER] + [c + "_avg" for c in [TEMP, "velocity", POWER]]


def inject(source, kind, start):
    d = source.copy()
    rows = d.index[start : start + 60]
    if len(rows) != 60 or kind not in FAULTS:
        raise ValueError("Invalid fault or interval")
    d["label"] = False
    d.loc[rows, "label"] = True
    if kind == "temp_spike":
        d.loc[rows, TEMP] += 8
    elif kind == "dropout":
        d.loc[rows, "battery_voltage"] = 0
    elif kind == "stuck_sensor":
        d.loc[rows, "battery_voltage"] = d.loc[rows[0], "battery_voltage"]
    else:
        d.loc[rows, "battery_current"] *= 4
    d[POWER] = d.battery_current * d.battery_voltage / 1000
    for col in [TEMP, "velocity", POWER]:
        d[col + "_avg"] = d[col].rolling(10, min_periods=1).mean()
    return d


def windows(d, model):
    pred = d[TEMP] + model.predict(d[model.feature_name()], num_threads=2)
    err = (d[TEMP] - pred.shift(30)).abs()
    group = np.arange(len(d)) // 60
    x = d[SIGNALS].groupby(group).agg(["mean", "std", "min", "max"])
    x.columns = ["_".join(pair) for pair in x.columns]
    x["error"] = err.groupby(group).max()
    x["label"] = d.label.groupby(group).any()
    x["trip"] = d.trip.iloc[0]
    x["second"] = 60 * x.index
    return x[(d[BASE].notna().all(axis=1).groupby(group).sum() == 60)].dropna()


def evaluate(data, folder, seed):
    parts = json.loads((folder / "split.json").read_text())
    names = [k for group in parts.values() for k in group]
    if len(names) != len(set(names)):
        raise ValueError("Trip overlap")
    paths = [p for p in data.rglob("Trip[AB]*.[cC][sS][vV]") if p.stem in names]
    if sorted(p.stem for p in paths) != sorted(names):
        raise ValueError("Missing or duplicate input trips")
    trips = {p.stem: read_trip(p) for p in paths}
    model = lgb.Booster(model_file=str(folder / "lgb_model.txt"))
    rng = np.random.default_rng(seed)

    def collect(part):
        frames = []
        for name in parts[part]:
            d = trips[name]
            clean = windows(d.assign(label=False), model)
            frames.append(clean.assign(kind="clean"))
            if part == "train":
                continue
            starts = clean.second[clean.second >= 60]
            if starts.empty:
                continue
            start = int(rng.choice(starts))
            for kind in FAULTS:
                altered = inject(d, kind, start)
                if altered[BASE].equals(d[BASE]):
                    continue
                frames.append(windows(altered, model).assign(kind=kind))
        return pd.concat(frames, ignore_index=True)

    train = collect("train")
    cols = train.columns.drop(["error", "label", "trip", "second", "kind"])
    scaler = StandardScaler().fit(train[cols])
    x = scaler.transform(train[cols])
    forest = IsolationForest(random_state=seed).fit(x)
    ae = MLPRegressor(
        hidden_layer_sizes=(32, 8, 32), max_iter=500, random_state=seed
    ).fit(x, x)

    def score(part):
        table = collect(part)
        z = scaler.transform(table[cols])
        table["forest"] = -forest.score_samples(z)
        table["flatline"] = (
            (table.battery_voltage_min > 0)
            & (table.battery_voltage_min == table.battery_voltage_max)
            & (table.battery_current_max > table.battery_current_min)
        ).astype(float)
        table["autoencoder"] = np.mean((ae.predict(z) - z) ** 2, axis=1)
        if set(table.kind) != set(FAULTS + ["clean"]):
            raise ValueError(f"Need longer varied {part} trips for all injections")
        return table

    val = score("validation")
    thresholds = {"error": 3 * val.loc[val.kind == "clean", "error"].mean()}
    for detector in ["forest", "autoencoder"]:
        p, r, t = precision_recall_curve(val.label, val[detector])
        f = 2 * p * r / (p + r + 1e-12)
        thresholds[detector] = np.nextafter(t[np.argmax(f[:-1])], -np.inf)
    if not val.loc[(val.kind == "stuck_sensor") & val.label, "flatline"].any():
        raise ValueError("No validation support for flatline detector")
    thresholds["flatline"] = 0.5
    test = score("test")
    results = []
    for detector, cut in thresholds.items():
        test[detector + "_flag"] = test[detector] > cut
        for kind in FAULTS:
            sample = test[test.kind.isin(["clean", kind])]
            p, r, f, _ = precision_recall_fscore_support(
                sample.label,
                sample[detector + "_flag"],
                average="binary",
                zero_division=0,
            )
            results.append(
                [
                    kind,
                    detector,
                    cut,
                    sample.label.sum(),
                    len(sample),
                    p,
                    r,
                    f,
                    roc_auc_score(sample.label, sample[detector]),
                ]
            )
    pd.DataFrame(
        results,
        columns="fault detector threshold positives windows precision recall F1 AUC".split(),
    ).to_csv(folder / "faults.csv", index=False)
    test.to_csv(folder / "windows.csv", index=False)
    hits = test[test.label & test[[k + "_flag" for k in thresholds]].any(axis=1)]
    row = (hits if len(hits) else test[test.label]).iloc[0]
    g = test[(test.trip == row.trip) & (test.kind == row.kind)]
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for ax, (key, cut) in zip(axes, thresholds.items()):
        ax.axvspan(row.second, row.second + 60, color="orange", alpha=0.25)
        ax.axhline(cut, color="red", ls="--")
        ax.plot(g.second + 30, g[key], "o-")
        ax.set_ylabel(key)
    axes[0].set_title(
        f"{row.trip} simulated {row.kind} (orange) and validation thresholds (red)"
    )
    axes[-1].set_xlabel("Window midpoint (seconds)")
    fig.tight_layout()
    fig.savefig(folder / "fault.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.data, args.output / TEMP / str(args.seed), args.seed)
