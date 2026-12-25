import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import POWER, TEMP, prepare, read_trip

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    t = np.arange(120)
    for season in "AB":
        for i in range(7):
            name = f"Trip{season}{i + 1:02}"
            speed = "Velocity [km/h]" if i else " Velocity[km/h]"
            df = pd.DataFrame(
                {
                    "Time [s]": t,
                    speed: t % 60,
                    "Battery Temperature [°C]": i + t // 40,
                    "Battery Voltage [V]": 350 + t / 10,
                    "Battery Current [A]": np.sin(t + i),
                    "Temperature Vent right [°C]": 20,
                }
            )
            if season == "B":
                df["Temperature Vent right [C]"] = 21
            path = root / (name + ".csv")
            df.to_csv(path, index=False, sep=";", decimal=",", encoding="latin1")
            trip = read_trip(path)
            assert (
                len(prepare(trip, TEMP)) == 90 and trip.battery_voltage.iloc[1] == 350.1
            )
    dest = root / "out"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("forecast.py")),
            str(root),
            "--output",
            str(dest),
            "--epochs",
            "2",
            "--trees",
            "5",
        ],
        check=True,
    )
    scores = pd.read_csv(dest / "scores.csv")
    assert (
        len(scores) == 24
        and scores.rows.eq(244).all()
        and np.isfinite(scores.RMSE).all()
    )
    for seed in ["42", "1", "2"]:
        folder = dest / POWER / seed
        parts = json.loads((folder / "split.json").read_text())
        assert all({name[4] for name in group} == set("AB") for group in parts.values())
        assert len(set(sum(parts.values(), []))) == 14
        assert json.loads((folder / "scaling.json").read_text())["features"] == [
            "velocity",
            TEMP,
            TEMP + "_avg",
            "velocity_avg",
        ]
    print("Synthetic smoke test passed")
    from anomaly import evaluate

    folder = dest / TEMP / "42"
    evaluate(root, folder, 42)
    faults = pd.read_csv(folder / "faults.csv")
    assert len(faults) == 16 and faults.AUC.between(0, 1).all()
    assert (folder / "fault.png").stat().st_size > 0
    print("Fault pipeline passed")
