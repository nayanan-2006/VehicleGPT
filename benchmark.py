"""Host-only latency check. Excludes import time and UI rendering."""

import json
import platform
import resource
import time
from pathlib import Path
import numpy as np
from ask import History, answer, REFUSE

questions = [
    "Summarize TripA01",
    "Show events for TripA05",
    "Compare TripA01 and TripA05",
    "Explain temperature change in TripA05",
    "Predict temperature for TripA05 at 120 s",
]
h = History("vehicle.db", "results")
times = []
for q in questions * 10:
    start = time.perf_counter()
    response = answer(h, q)
    times.append((time.perf_counter() - start) * 1000)
    assert response != REFUSE
h.con.close()
data = {
    "machine": platform.machine(),
    "system": platform.system(),
    "queries": len(times),
    "median_ms": float(np.median(times)),
    "p95_ms": float(np.percentile(times, 95)),
    "max_ms": max(times),
    "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    / (1024**2 if platform.system() == "Darwin" else 1024),
}
print(data)
Path("results/host_sampled.json").write_text(json.dumps(data, indent=2))
