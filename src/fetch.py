"""Verify the ten STATS-CEB files. Retrieve only missing files, unless --offline."""

import argparse
import csv
import hashlib
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path, nargs="?", default=Path("raw"))
p.add_argument("--offline", action="store_true")
args = p.parse_args()
if not args.offline:
    args.folder.mkdir(parents=True, exist_ok=True)
prefix = "https://raw.githubusercontent.com/Nathaniel-Han/End-to-End-CardEst-Benchmark/670cb8d4bf4cbfa32f94fdf17f33973d3fd67d1b/"
with (Path(__file__).resolve().parent.parent / "data" / "inputs.csv").open(
    encoding="utf8"
) as f:
    for row in csv.DictReader(f):
        name, url = row["name"], row["url"]
        if Path(name).name != name or not url.startswith(prefix):
            raise ValueError(name)
        path = args.folder / name
        new = not path.exists()
        if new and not args.offline:
            with urllib.request.urlopen(url, timeout=180) as stream:
                buf = stream.read()
        else:
            buf = path.read_bytes()
        if hashlib.sha256(buf).hexdigest() != row["sha256"]:
            raise ValueError("SHA-256 mismatch for " + name)
        if new:
            with path.open("xb") as dst:
                dst.write(buf)
        print("Verified", name)
