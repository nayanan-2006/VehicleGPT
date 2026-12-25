"""Linux sequential latency, measured with local inference and read-only SQLite."""

import json, time, resource, platform, statistics
from pathlib import Path
from language import render
from ask import answer
from edge import EdgeRouter as Router
from history import History

start = time.perf_counter()
router = Router()
h = History("vehicle.db", "results")
setup = time.perf_counter() - start
logs = []
for i in range(10):
    a = f"TripA{i + 1:02}" if i < 5 else f"TripB{i + 29:02}"
    for q in [
        f"give me a recap of {a}",
        f"compare {a} with TripA11",
        f"show events for {a}",
        f"predict temperature for {a} at 120 s",
        f"why did temperature change on {a}",
    ]:
        start = time.perf_counter()
        request = router.route(q)
        result = render(h, request, q) if request["tool"] != "none" else answer(h, q)
        logs.append(
            dict(
                question=q,
                request=request,
                answer=result,
                seconds=time.perf_counter() - start,
            )
        )
    print(len(logs), flush=True)
h.con.close()
t = sorted(r["seconds"] for r in logs)
report = dict(
    machine=platform.machine(),
    setup_seconds=setup,
    queries=len(t),
    median=statistics.median(t),
    p95=t[47],
    slowest=max(t),
    peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
)
print(report)
Path("router/idle_benchmark.json").write_text(
    json.dumps(dict(summary=report, queries=logs), indent=2)
)
