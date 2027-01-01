"""Combine the strongest verified lower and upper bounds from each search."""

import json
import shutil
from witness import here, pool, vw

out = here / "final"
out.mkdir(exist_ok=True)
for name in ("actual.csv", "catalogs.json"):
    shutil.copyfile(here / name, out / name)
rows = pool()
assert len(rows) == 525
with (out / "price_final.jsonl").open("w") as f:
    for i, old in enumerate(rows):
        best = old.copy()
        for name in ("found", "more", "polished", "improved"):
            path = here / name / f"{i}.json"
            if not path.exists():
                continue
            z = json.loads(path.read_text())
            if z["lo"] > best["lo"]:
                best.update(lo=z["lo"], dual=z["dual"])
            if z["up"] < best["up"]:
                best.update(up=z["up"], primal=z["primal"])
        vw.check(best)
        print(json.dumps(best, separators=(",", ":")), file=f)
