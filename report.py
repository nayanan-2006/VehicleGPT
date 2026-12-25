"""Summarize the repeat runs and plot individual split scores."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json
from verify_results import verify

verify()
root = Path("results")
scores = pd.read_csv(root / "scores.csv")
fixed = pd.read_csv(root / "constant.csv").assign(model="Training mean")
all_scores = pd.concat([scores, fixed])
names = ["persistence", "LightGBM", "LSTM", "GRU", "Training mean"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
fig.subplots_adjust(
    left=0.14, right=0.97, bottom=0.13, top=0.82, hspace=0.6, wspace=0.42
)
fig.text(
    0.04,
    0.94,
    "BMW i3   /   30-second forecasts",
    size=21,
    weight="bold",
    color="#193249",
)
fig.text(
    0.04,
    0.885,
    "70 BMW trips     •     Dots show individual splits     •     Bars show the three-split mean     •     Lower is better",
    size=11,
)
lines = [
    "# VehicleGPT results",
    "",
    "The 32 summer excerpts and 38 winter recordings contain 106,657 one-second samples. Each split has 48 training, 11 validation and 11 test trips. Seed 42 retains the original summer groups and adds winter trips. Seeds 1 and 2 reshuffle whole trips. The test sets may overlap across seeds.",
    "",
    "## Forecast errors",
    "",
    "Values are means ± sample standard deviations. The training mean is an additional constant reference calculated from future training values.",
    "",
]
for i, (key, title, unit) in enumerate(
    [
        ("battery_temperature", "Battery temperature", "°C"),
        ("batt_power_kw", "Battery power", "kW"),
    ]
):
    data = all_scores[all_scores.target.eq(key)]
    lines.extend(
        [f"### {title} ({unit})", "", "| Model | MAE | RMSE |", "|---|---:|---:|"]
    )
    for name in names:
        d = data[data.model == name]
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                f"{d[k].mean():.5f} ± {d[k].std():.5f}" for k in ["MAE", "RMSE"]
            )
            + " |"
        )
    lines.append("")
    for j, metric in enumerate(["MAE", "RMSE"]):
        ax = axes[i, j]
        subset = names[:4] if i == 0 else names
        for y, name in enumerate(subset):
            x = data.loc[data.model.eq(name), metric]
            ax.barh(y, x.mean(), height=0.55, color="#98d4cb" if y else "#adbfce")
            ax.scatter(x, [y - 0.08, y, y + 0.08], s=24, color="#173e51", zorder=3)
        ax.set_yticks(range(len(subset)), subset)
        ax.set_title(
            f"{title}  /  {metric} ({unit})", loc="left", size=12, weight="bold"
        )
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x", alpha=0.2)
fig.text(
    0.04,
    0.035,
    "The constant temperature reference is omitted from the chart to keep the smaller errors legible.",
    fontsize=10,
)
fig.savefig(root / "comparison.png", dpi=160)
lines.extend(
    [
        "## Simulated fault detection",
        "",
        "Eleven positive windows per fault on seed 42. The same clean windows recur in different comparisons. The results cannot estimate real fault prevalence.",
        "",
        "| Fault | Detector | Precision | Recall | F1 | ROC AUC |",
        "|---|---|---:|---:|---:|---:|",
    ]
)
for r in pd.read_csv(root / "battery_temperature/42/faults.csv").itertuples():
    lines.append(
        f"| {r.fault} | {r.detector} | {r.precision:.3f} | {r.recall:.3f} | {r.F1:.3f} | {r.AUC:.3f} |"
    )
lines.extend(
    [
        "",
        "## Seasonal error by target",
        "",
        "These are means across the three experiments. Samples within each season receive equal weight inside a run. Summer excerpts exclude some early and late observations. Winter recordings use the full available span.",
        "",
    ]
)
seasons = []
for key in ["battery_temperature", "batt_power_kw"]:
    for seed in [42, 1, 2]:
        folder = root / key / str(seed)
        split = json.loads((folder / "split.json").read_text())
        for k, n in zip(["train", "validation", "test"], [48, 11, 11]):
            assert len(split[k]) == n and {a[4] for a in split[k]} == set("AB")
        df = pd.read_csv(folder / "predictions.csv")
        for group, label in [("A", "Summer"), ("B", "Winter")]:
            d = df[df.trip.str.startswith("Trip" + group)]
            for name in names[:4]:
                e = d[name] - d.future
                seasons.append(
                    [
                        key,
                        seed,
                        label,
                        name,
                        len(d),
                        e.abs().mean(),
                        (e.pow(2).mean()) ** 0.5,
                    ]
                )
season = pd.DataFrame(
    seasons, columns=["target", "seed", "season", "model", "rows", "MAE", "RMSE"]
)
season.to_csv(root / "seasonal.csv", index=False)
lines += ["| Target | Season | Model | MAE | RMSE |", "|---|---|---|---:|---:|"]
for (target, group, name), r in (
    season.groupby(["target", "season", "model"])[["MAE", "RMSE"]].mean().iterrows()
):
    unit = "Temperature (°C)" if target == "battery_temperature" else "Power (kW)"
    lines.append(f"| {unit} | {group} | {name} | {r.MAE:.4f} | {r.RMSE:.4f} |")
Path("RESULTS.md").write_text("\n".join(lines) + "\n")

metrics = json.loads(Path("router/edge_metrics.json").read_text())
lines += [
    "",
    "## What the results support",
    "",
    "For temperature, persistence has the smallest three-run mean absolute error. The LSTM cuts mean RMSE from 0.302 to 0.268 °C, an 11.2% reduction. On rows where temperature changed, its MAE averaged 0.844 °C versus 1.020 °C for persistence. Choose the metric before deciding which model to use.",
    "",
    "For power, the GRU had the lowest mean RMSE at 16.86 kW, down 10.5% from persistence. Its advantage over the LSTM was just 0.12 kW. The LSTM had the lowest mean absolute error. The constant training mean varied much more between splits, so the results do not establish a universal winner.",
    "",
    "Winter had larger temperature errors than summer. Among the learned models, summer RMSE was lowest for the LSTM at 0.1694 °C. Winter RMSE was lowest for LightGBM at 0.2956 °C. The two seasons have different source trimming, so these are descriptive comparisons.",
    "",
    "On the 5,968 matched summer test endpoints from seed 42, the original LightGBM model had 0.309 °C RMSE and the revised mixed-season model had 0.091 °C. On the 67 rows with an actual change, the original model had the lower MAE, 0.548 versus 0.695 °C. The revised model uses a different target and feature set, so the comparison cannot isolate the effect of adding winter data.",
    "",
    "The nonzero voltage rule flagged all 11 stuck simulations without any false positives in this test. This is a direct match to how the synthetic fault was made. The autoencoder caught every simulated temperature spike but had 44% precision for this fault. Unconfirmed alerts should not be interpreted as diagnoses.",
    "",
    "## Quantized language routing",
    "",
    "The final Qwen model merges the LoRA update and stores linear weights as per-channel INT8. It converts one matrix at a time to floating point using a reusable buffer. An earlier trial that quantized activations also matched only 99 of 315 requests. The delivered implementation keeps activations in floating point. This is a PyTorch CPU implementation. It does not require GGUF or llama.cpp.",
    "",
    "The original model with application checks matched 270 of 315 synthetic requests. The final INT8 router matched 273 of 315 (86.7%) and refused all 45 unsupported examples. These are only 105 distinct inputs after masking IDs and timestamps. The additional 30 assistant-written questions yielded 28 correct requests. One question about kilowatts routed to temperature, and one temperature forecast was refused. Classmate-written questions remain untested.",
    "",
    "## Local CPU response times",
    "",
    "These 50 requests include all five supported operations, five summer trips and five winter trips. Measurements use the local x86-64 Linux host with two CPU cores. Timings include the router and data lookup but exclude startup and rendering. Memory is peak process RSS, excluding the browser. The requested ARM device remains untested.",
    "",
    "| Run | Setup (s) | Median (s) | 95th percentile (s) | Maximum (s) | Over 2 s | Peak (MiB) |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for file, label in [
    ("edge_benchmark", "Training active"),
    ("idle_benchmark", "After training"),
]:
    path = Path("router") / (file + ".json")
    if path.exists():
        data = json.loads(path.read_text())
        d = data["summary"]
        count = sum(row["seconds"] > 2 for row in data["queries"])
        lines.append(
            f"| {label} | {d['setup_seconds']:.2f} | {d['median']:.2f} | {d['p95']:.2f} | {d['slowest']:.2f} | {count}/50 | {d['peak_process_mib']:.0f} |"
        )
lines += [
    "",
    "## Remaining evidence",
    "",
    "The two seasons belong to the same BMW i3 dataset. See second_vehicle/README.md for a separate exploratory TUM power experiment. Comparisons between seasons also reflect the trimmed summer inputs. Validate transfer across vehicles and collect real fault labels before deployment. See README.md for the data path, privacy limitations and reproduction instructions.",
]
Path("RESULTS.md").write_text("\n".join(lines) + "\n")
