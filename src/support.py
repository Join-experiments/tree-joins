"""Check attainable counts against Z3, verify support floors and read scaling samples."""

import csv
import json
from collections import Counter
from statistics import median
from pathlib import Path

from cube import near, graph, floors
from scale import oracle

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    src = Path(__file__).resolve().parent.parent / "results"
    z = json.loads((src / "smt.json").read_text())
    count = Counter()
    for a in z["tests"]:
        b, A = near(a["domains"], a["relations"], a["slack"])
        assert (b, list(A)) == (a["b"], a["attainable"])
        assert a["z3"] == [
            ("sat" if k in A else "unsat")
            for k in (range(b - 1, b + a["slack"] + 1) if b else [0])
        ]
        count.update(a["z3"])
    for j in count:
        assert z["counts"][j] == count[j]
    print("Tree checks from stored solver answers", count)
    assert len(z["tests"]) == 144

    raw = json.loads((src / "unreduced.json").read_text())
    a = []
    for r in raw:
        adj, size = graph(r["ds"], r["rs"])
        b = max(floors(adj, size).values())
        assert b == r["b"] <= r["target"]
        if max(map(len, adj.values())) > 2:
            a.append(b)
    assert (len(raw), len(a), a.count(0), min(x for x in a if x)) == (146, 133, 123, 4205)
    assert min(r["b"] for r in raw if r["b"]) == 3255
    R = list(csv.DictReader((src / "scale.csv").open()))
    assert len(R) == 75
    for r in R:
        n = int(r["N"])
        s = int(r["s"])
        vals = [k - n - 3 for k in oracle(n) if k <= n + 3 + s]
        assert vals == list(map(int, r["excesses"].split()))
    for s in [4, 6, 8, 10, 12]:
        print(
            "ms at slack",
            s,
            [
                round(
                    median(
                        int(r["nanoseconds"]) / 1e6
                        for r in R
                        if int(r["N"]) == n and int(r["s"]) == s
                    ),
                    1,
                )
                for n in [100, 10**6, 10**60]
            ],
        )
