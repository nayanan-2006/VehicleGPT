"""Thirty additional assistant-written probes. These are not classmate questions."""

from language import Router, parse, NONE
import json
from pathlib import Path

cases = [
    (0, "Trip A31 in a nutshell?"),
    (0, "Could I get a short description of TripA32?"),
    (0, "What can you tell me about TripA12?"),
    (0, "Sum up TripA10 for me."),
    (1, "TripA31 vs TripA32"),
    (1, "Was TripA09 longer than TripA06?"),
    (1, "Compare the distances covered by TripA18 and TripA02."),
    (1, "How different were TripA02 and TripA03?"),
    (2, "Any red flags on TripA05?"),
    (2, "Did you spot anything odd in TripA31?"),
    (2, "Show me alerts from Trip A01."),
    (2, "Were there faults during TripA07?"),
    (3, "Predict cell temperature from 98 seconds into TripA18."),
    (3, "At 160s in TripA12 what is the temperature forecast?"),
    (3, "TripA05 at 120 s, where is battery temperature headed?"),
    (3, "Predict battery temperature at 190 seconds on TripA31."),
    (4, "Why was the battery getting hotter on TripA32?"),
    (4, "What features explain the temperature change on TripA22?"),
    (4, "TripA03 battery warming, any explanation?"),
    (4, "Why did the pack cool down on TripA14?"),
    (5, "What caused the power draw to rise during TripA05?"),
    (5, "Why did the power fall on TripA12?"),
    (5, "Explain the variation in kilowatts for TripA32."),
    (5, "TripA04 power demand changed. Why?"),
    (6, "Can you tell me the outside temperature on TripA05?"),
    (6, "Where was TripA31 recorded?"),
    (6, "Show tire pressure on TripA11."),
    (6, "Delete all alerts for TripA05."),
    (6, "How much did TripA07 cost?"),
    (6, "Who was driving TripA31?"),
]
router = Router()
rows = []
for label, q in cases:
    expected = parse(q, label)
    assert (expected == NONE) == (label == 6)
    req = router.route(q)
    rows.append(
        dict(question=q, expected=expected, predicted=req, match=req == expected)
    )
Path("router/challenge.json").write_text(json.dumps(rows, indent=2))
print(sum(r["match"] for r in rows), "of", len(rows))
