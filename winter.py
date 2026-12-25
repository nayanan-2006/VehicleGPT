"""Reduce winter CSVs to the same one-second signals as the summer excerpts."""

from pathlib import Path
import sys
import pandas as pd
from forecast import BASE, read_trip


def winter(src, dest):
    paths = sorted(src.rglob("TripB??.csv"), key=lambda x: x.name)
    assert [p.stem for p in paths] == [f"TripB{i:02}" for i in range(1, 39)]
    dest.mkdir(exist_ok=True, parents=True)
    audit = []
    for path in paths:
        with path.open(encoding="latin1") as f:
            header = f.readline()
            count = sum(1 for row in f if row.strip())
        d = read_trip(path)
        data = d[BASE].copy()
        data.insert(0, "time", d.time.dt.total_seconds())
        data.to_csv(dest / path.name, index=False, sep=";")
        audit.append(
            [
                path.stem,
                header.split(";")[1],
                header.count("Temperature Vent right"),
                count,
                len(data),
                data.isna().any(axis=1).sum(),
                d.battery_temperature.min(),
                d.battery_temperature.max(),
            ]
        )
    table = pd.DataFrame(
        audit,
        columns="trip velocity_header right_vents raw_rows seconds missing_seconds min_C max_C".split(),
    )
    table.to_csv("winter_audit.csv", index=False)
    print(table.to_string(index=False), flush=True)
    assert not table.missing_seconds.sum()


if __name__ == "__main__":
    winter(Path(sys.argv[1]), Path(sys.argv[2]))
