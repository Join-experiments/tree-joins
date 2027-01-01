"""Recompute the partition and capacity counts in Section 6."""

import csv
import json
from statistics import median
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent.parent / "results"


def read(fn):
    with (root / fn).open() as f:
        return list(csv.DictReader(f))


def data(fn):
    return json.loads((root / fn).read_text())


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    C = data("census.json")
    W = C["whole"]
    c = C["counts"]
    assert len(W) == 734 and sum(l == u for _, _, b, B, l, u in W) == 401
    assert min(l - B for _, _, b, B, l, u in W if l < u) == 22
    assert min(l - b for _, _, b, B, l, u in W if l < u) == 125
    assert c["met"] + c["excluded"] + c["reducible"] + c["open"] == c["eligible"] == 120158
    assert (c["buckets"], c["met"], c["excluded"], c["reducible"]) == (
        149025,
        50454,
        68833,
        732,
    )
    R = read("partition_results.csv")
    assert len(C["cases"]) == len(R) == c["open"] == 139
    assert len({str(r["rs"]) for r in C["cases"]}) == 110
    assert median(int(r["B"]) - int(r["b"]) for r in R) == 12
    tallies = []
    S = []
    catalogs = set()
    for t in range(7):
        n = a = win = 0
        distinct = set()
        for r, d in zip(R, C["cases"]):
            assert all(
                str(d[k]) == r[k]
                for k in ["b", "B", "query", "axis", "width", "bucket", "lo", "up"]
            )
            K = int(r["B"]) + t
            if not int(r["lo"]) <= K < int(r["up"]):
                continue
            n += 1
            if not r["side"] or max(int(r["prefix"]), int(r["side"])) > K:
                continue
            a += 1
            if min(map(int, r["totals"].split()), default=K + 1) > K:
                win += 1
                S.append(tuple(r[k] for k in ["query", "axis", "width", "bucket"]))
                distinct.add(str(d["rs"]))
        tallies.append((n, a, win, len(distinct)))
        catalogs.update(distinct)
    assert tallies == [
        (67, 0, 0, 0),
        (68, 6, 4, 3),
        (66, 21, 12, 6),
        (65, 24, 19, 11),
        (66, 26, 12, 9),
        (62, 28, 14, 11),
        (77, 30, 12, 11),
    ]
    assert (len(S), len(set(S)), len(catalogs)) == (73, 37, 25)
    assert {v[0] for v in S} == {"64", "70"}
    print("Partition sweep verified", tallies)
    T = read("bridge_times.csv")
    assert len(T) == 1390
    for m, expected in [("dp", 1.58), ("oracle", 0.18)]:
        times = []
        for i, r in enumerate(R):
            U = [z for z in T if int(z["id"]) == i and z["method"] == m]
            assert sorted(int(z["repeat"]) for z in U) == list(range(5))
            assert {int(z["capped_minimum"]) for z in U} == {
                min(map(int, r["totals"].split()), default=int(r["K"]) + 1)
            }
            times.append(median(int(z["ns"]) for z in U) / 1e6)
        print(m, "median ms", median(times))
        assert round(median(times), 2) == expected
    rows = read("identity.csv")
    assert len(rows) == 1020 and len({r["i"] for r in rows}) == 255
    assert len({(r["i"], r["model"]) for r in rows}) == len(rows)
    keys = ["A", "mindeg", "comparison", "anon"] + [
        lab + str(k) for k in [1, 4, 16] for lab in ["mass", "residual", "priced"]
    ]
    for r in rows:
        x = {k: int(r[k]) for k in keys + ["K", "upper"]}
        assert x["K"] > 0 and x["K"] & (x["K"] - 1) == 0
        assert x["mindeg"] <= x["comparison"] <= x["anon"] <= x["upper"]
        assert x["K"] < x["anon"] or x["upper"] <= x["K"]
        assert all(x[k] <= x["A"] for k in keys)
    counts = [sum(int(r[k]) > int(r["K"]) for r in rows) for k in keys]
    assert counts == [300, 19, 68, 69, 81, 81, 95, 103, 106, 125, 122, 128, 147]
    gains = [r for r in rows if int(r["anon"]) <= int(r["K"]) < int(r["priced1"])]
    assert (len(gains), len({r["i"] for r in gains}), len({r["parent"] for r in gains})) == (
        26,
        20,
        13,
    )
    assert Counter(r["model"] for r in gains) == {
        "flat": 16,
        "bayescard": 4,
        "deepdb": 5,
        "neurocard": 1,
    }
    print("Capacity tests verified", dict(zip(keys, counts)))


if __name__ == "__main__":
    main()
