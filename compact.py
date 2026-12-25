"""Turn an original BMW ZIP into small batches of one-second telemetry."""

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from forecast import read_trip, BASE


def compact(archive, dest):
    dest.mkdir(exist_ok=False, parents=True)
    audit = {"loaded": {}, "errors": {}}
    batch = 0
    size = 0
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        for entry in sorted(z.infolist(), key=lambda f: f.filename):
            name = Path(entry.filename).name
            match = re.fullmatch(r"trip([ab])(\d{2})\.csv", name, re.I)
            if not match:
                continue
            key = "Trip" + match[1].upper() + match[2]
            if key in audit["loaded"]:
                raise ValueError("Duplicate " + key)
            src = Path(tmp) / (key + ".csv")
            try:
                with z.open(entry) as r, src.open("wb") as w:
                    shutil.copyfileobj(r, w)
                df = read_trip(src)
                data = df[BASE].copy()
                data.insert(0, "time", df.time.dt.total_seconds())
                if len(data) < 60 or data[BASE].isna().all().any():
                    raise ValueError("Insufficient valid samples")
                payload = data.to_csv(index=False, sep=";").encode()
                if len(payload) > 28000000:
                    raise ValueError("Single trip too large")
                if size + len(payload) > 28000000:
                    batch += 1
                    size = 0
                with zipfile.ZipFile(
                    dest / f"trips-{batch + 1:02}.zip", "a", zipfile.ZIP_DEFLATED
                ) as out:
                    out.writestr(src.name, payload)
                size += len(payload)
                audit["loaded"][key] = len(data)
            except Exception as e:
                audit["errors"][entry.filename] = str(e)
    (dest / "audit.json").write_text(json.dumps(audit, indent=2))
    print("Loaded", len(audit["loaded"]), "errors", audit["errors"])
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    compact(args.archive, args.dest)
