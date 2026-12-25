"""Local question answering over a read-only trip database."""

import re
import sys
from history import History, TEMP, POWER

REFUSE = "I cannot answer that from vehicle data."


def answer(h, question):
    q = question.strip().lower().rstrip("?.")
    q = re.sub(r"\btrip\s*([ab]\d{2})\b", lambda m: "Trip" + m[1].upper(), q)
    trip = r"(Trip[AB]\d{2})"
    try:
        if m := re.fullmatch(r"(?:summarize|summary of) " + trip, q):
            d = h.summarize_trip(m[1])
            return f"{m[1]} excerpt covers {d['seconds']} s and {d['distance_km']:.2f} km. Mean and peak speeds were {d['mean_kmh']:.1f} and {d['max_kmh']:.1f} km/h. Net discharge was {d['net_kwh']:.3f} kWh. Recorded events including simulations: {len(d['events'])}."
        if m := re.fullmatch(r"compare " + trip + r" (?:and|with|vs) " + trip, q):
            out = []
            for name, d in h.compare_trips(m[1], m[2]).items():
                energy = (
                    "undefined" if d["kwh_per_km"] is None else f"{d['kwh_per_km']:.3f}"
                )
                lo, hi = d["temp_range_C"]
                out.append(
                    f"{name} excerpt covered {d['distance_km']:.2f} km, {energy} kWh/km and {lo:.1f}–{hi:.1f} °C."
                )
            return " ".join(out)
        if m := re.fullmatch(
            r"(?:show |find )?(?:anomalies|events|warnings) (?:for |in |on )?(Trip[AB]\d{2}|\d{4}-\d{2}-\d{2})",
            q,
        ):
            rows = h.find_anomalies(m[1])
            return (
                "\n".join(
                    f"{d['trip']} at {d['t']} s, {d['type']} ({d['detail']})"
                    for d in rows
                )
                or "No stored events. Only seed 42 test trips were screened for model alerts."
            )
        if m := re.fullmatch(
            r"predict (?:battery )?temperature (?:for |in )?"
            + trip
            + r" at (\d+) ?(?:s|seconds)?",
            q,
        ):
            return f"At {int(m[2]) + 30} s the forecast is {h.predict_signal(m[1], int(m[2])):.3f} °C."
        if m := re.fullmatch(
            r"(?:explain|why did) (?:battery )?(temperature|power) change (?:for |in )?"
            + trip,
            q,
        ):
            scores = h.explain_change(TEMP if m[1] == "temperature" else POWER, m[2])
            if not any(scores.values()):
                return "The model gave no feature a nonzero contribution."
            return (
                "Largest mean absolute model contributions on up to 32 evenly spaced samples in "
                + ("°C" if m[1] == "temperature" else "kW")
                + " (associations only) — "
                + ", ".join(f"{k} {v:.5g}" for k, v in scores.items() if v)
            )
    except ValueError as e:
        return str(e)
    return REFUSE


if __name__ == "__main__":
    h = History("vehicle.db", "results")
    print(answer(h, " ".join(sys.argv[1:])))
