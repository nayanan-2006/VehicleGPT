"""SQLite history for processed trip excerpts. Times are original elapsed seconds."""

import sqlite3
from pathlib import Path
import json
import pandas as pd
import lightgbm as lgb
from forecast import read_trip, TEMP, POWER


def build(data, results, db):
    con = sqlite3.connect(db)
    trips = []
    events = []
    samples = []
    for i, name in enumerate(
        sorted(json.loads((results / "audit.json").read_text())["loaded"])
    ):
        df = read_trip(next(data.rglob(name + ".csv")))
        df["t"] = df.pop("time").dt.total_seconds().astype(int)
        samples.append(df)
        day = (pd.Timestamp("2020-01-01") + pd.Timedelta(days=i)).date().isoformat()
        trips.append(
            (name, day, True, df.velocity.sum() / 3600, -df[POWER].sum() / 3600)
        )
        if i < 3:
            events.append(
                (
                    name,
                    int(df.t.iloc[len(df) // 2]),
                    "ADAS disengagement",
                    "Simulated example",
                    True,
                )
            )
    windows = pd.read_csv(results / TEMP / "42/windows.csv")
    for w in windows[windows.kind.eq("clean")].itertuples():
        flags = [
            k
            for k in ("forest", "autoencoder", "error", "flatline")
            if getattr(w, k + "_flag")
        ]
        if flags:
            offset = next(d.t.iloc[0] for d in samples if d.trip.iloc[0] == w.trip)
            events.append(
                (
                    w.trip,
                    int(offset + w.second),
                    "model alert",
                    ",".join(flags) + " on 60 s window, unconfirmed",
                    False,
                )
            )
    for table, frame in [
        ("samples", pd.concat(samples)),
        (
            "trips",
            pd.DataFrame(
                trips, columns="trip date simulated_date distance_km net_kwh".split()
            ),
        ),
        (
            "events",
            pd.DataFrame(events, columns="trip t type detail simulated".split()),
        ),
    ]:
        frame.to_sql(table, con, index=False, if_exists="replace")
    con.executescript(
        "CREATE UNIQUE INDEX sample_key ON samples(trip,t);CREATE UNIQUE INDEX trip_key ON trips(trip); CREATE INDEX event_key ON events(trip,t);"
    )
    con.close()


class History:
    def __init__(self, db, results):
        self.con = sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
        self.results = Path(results)

    def rows(self, trip):
        df = pd.read_sql_query(
            "SELECT * FROM samples WHERE trip=? ORDER BY t", self.con, params=[trip]
        )
        if df.empty:
            raise ValueError("Unknown trip " + trip)
        return df

    def model(self, signal):
        if signal not in (TEMP, POWER):
            raise ValueError("Unknown signal " + signal)
        return lgb.Booster(model_file=str(self.results / signal / "42/lgb_model.txt"))

    def predict_signal(self, trip, time):
        d = self.rows(trip)
        row = d[d.t == time]
        if row.empty:
            raise ValueError("Time outside the recorded excerpt")
        m = self.model(TEMP)
        return float(
            row[TEMP].iloc[0] + m.predict(row[m.feature_name()], num_threads=1)[0]
        )

    def explain_change(self, signal, trip):
        d = self.rows(trip)
        # Bound TreeSHAP work for the local question path.
        if len(d) > 32:
            d = d.iloc[[(i * (len(d) - 1)) // 31 for i in range(32)]]
        m = self.model(signal)
        c = m.predict(d[m.feature_name()], pred_contrib=True, num_threads=1)
        return (
            pd.Series(abs(c[:, :-1]).mean(axis=0), index=m.feature_name())
            .nlargest(3)
            .to_dict()
        )

    def find_anomalies(self, key):
        if not self.con.execute(
            "SELECT 1 FROM trips WHERE trip=? OR date=?", (key, key)
        ).fetchone():
            raise ValueError("Unknown trip or date " + key)
        return pd.read_sql_query(
            "SELECT e.*,date,simulated_date FROM events e JOIN trips USING(trip) WHERE trip=? OR date=? ORDER BY t",
            self.con,
            params=[key, key],
        ).to_dict("records")

    def summarize_trip(self, trip):
        d = self.rows(trip)
        km, kwh = self.con.execute(
            "SELECT distance_km,net_kwh FROM trips WHERE trip=?", (trip,)
        ).fetchone()
        return dict(
            seconds=len(d),
            mean_kmh=float(d.velocity.mean()),
            max_kmh=float(d.velocity.max()),
            distance_km=km,
            net_kwh=kwh,
            kwh_per_km=kwh / km if km else None,
            temp_range_C=[float(d[TEMP].min()), float(d[TEMP].max())],
            events=self.find_anomalies(trip),
        )

    def compare_trips(self, a, b):
        return {k: self.summarize_trip(k) for k in [a, b]}


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
