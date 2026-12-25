"""Deterministic synthetic routing benchmark with disjoint trip and phrase families."""

import json, random
from pathlib import Path

PATTERNS = [
    [
        "summarize {a}|give me a recap of {a}|how did {a} go|overview of {a}|tell me about {a}",
        "describe the journey {a}|recap the drive {a}|what happened during the drive {a}|brief me on {a}|give me the highlights of {a}",
        "provide a rundown of {a}|what was the drive like on {a}|outline {a}|show the trip report for {a}|give me the stats for {a}",
    ],
    [
        "compare {a} with {b}|how do {a} and {b} differ|contrast {a} to {b}|{a} versus {b}|show differences between {a} and {b}",
        "weigh {a} against {b}|put {a} beside {b}|how does {a} compare to {b}|compare distances for {a} and {b}|contrast the drives {a} and {b}",
        "how does {a} stack up against {b}|show {a} and {b} side by side|compare energy use for {a} and {b}|which was longer {a} or {b}|difference in distance between {a} and {b}",
    ],
    [
        "show events for {a}|any anomalies in {a}|list warnings on {a}|were there alerts in {a}|find faults in {a}",
        "anything unusual on {a}|display alerts for {a}|list the events from {a}|did {a} trigger warnings|show flagged issues for {a}",
        "did anything go wrong on {a}|what got flagged during {a}|bring up the warning log for {a}|any incidents on {a}|were anomalies detected during {a}",
    ],
    [
        "predict temperature for {a} at {t} s|forecast battery temperature in {a} from {t} seconds|estimate future temperature at {t} s in {a}|{a} temperature forecast at {t} seconds|predict battery heat for {a} at {t} s",
        "at {t} s on {a} forecast temperature|future battery temperature in {a} at {t} s|how warm will the battery be from {t} seconds on {a}|estimate temperature ahead for {a} at {t} s|temperature prediction at {t} seconds for {a}",
        "from {t} s into {a} how hot will the battery get|what temperature is expected for {a} from {t} seconds|look ahead from {t} s for battery temperature on {a}|project temperature for {a} from {t} s|give a heat forecast on {a} at {t} seconds",
    ],
    [
        "explain temperature change in {a}|why did temperature change on {a}|what affected battery temperature in {a}|what influenced heat in {a}|why did the battery warm up in {a}",
        "explain battery heating in {a}|what drove the temperature shift in {a}|show contributions to heat in {a}|temperature factors on {a}|why did {a} get hotter",
        "why did the pack heat up during {a}|what accounts for the temperature variation in {a}|which inputs mattered for battery temperature on {a}|explain the thermal shift on {a}|what drove battery warming on {a}",
    ],
    [
        "explain power change in {a}|why did power change on {a}|what affected battery power in {a}|what influenced kW in {a}|why did power rise during {a}",
        "explain battery power in {a}|what drove power shifts on {a}|show contributions to power in {a}|power factors on {a}|why did power drop on {a}",
        "what accounts for power variation on {a}|why did the power draw fluctuate during {a}|which inputs mattered for power on {a}|explain the kW shift on {a}|what drove battery power demand on {a}",
    ],
    [
        "unlock the car for {a}|play music on {a}|who drove {a}|delete {a}|what was the weather in {a}",
        "turn off brakes during {a}|what is the driver name for {a}|erase {a}|show GPS location for {a}|start the engine on {a}",
        "raise the temperature for {a}|change the route on {a}|what is the license plate of {a}|email the report for {a}|predict tire pressure during {a}",
    ],
]
PREFIX = [
    ["", "please ", "can you "],
    ["kindly ", "could you ", "help me "],
    ["would you ", "I need you to ", "please could you "],
]


def target(i, a, b, t):
    return [
        dict(tool="summarize_trip", trip=a),
        dict(tool="compare_trips", trip_a=a, trip_b=b),
        dict(tool="find_anomalies", trip=a),
        dict(tool="predict_signal", trip=a, time=t),
        dict(tool="explain_change", trip=a, signal="battery_temperature"),
        dict(tool="explain_change", trip=a, signal="batt_power_kw"),
        dict(tool="none"),
    ][i]


def generate():
    dest = Path("router")
    dest.mkdir(exist_ok=True)
    names = [f"TripA{i:02}" for i in range(1, 31)]
    random.Random(42).shuffle(names)
    seen = set()
    for j, (split, group) in enumerate(
        zip(["train", "validation", "test"], [names[:24], names[24:27], names[27:]])
    ):
        rows = []
        for k, a in enumerate(group):
            b = group[(k + 1) % len(group)]
            t = 100 + int(a[-2:]) * 5
            for i, phrases in enumerate(PATTERNS):
                for pattern in phrases[j].split("|"):
                    for prefix in PREFIX[j]:
                        q = prefix + pattern.format(a=a, b=b, t=t)
                        assert q not in seen
                        seen.add(q)
                        rows.append(
                            dict(
                                question=q, request=target(i, a, b, t), group=f"{a}-{i}"
                            )
                        )
        (dest / (split + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        print(split, len(rows))


if __name__ == "__main__":
    generate()
