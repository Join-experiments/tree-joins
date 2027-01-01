"""Check minimum decisions by specialized enumeration on two-key bridges.
The oracle expands short lists for an independent comparison."""

import csv
import json
import sys
import random
from pathlib import Path
from itertools import product
from time import perf_counter_ns
from collections import Counter
from statistics import median
import additive
from streams import dot, decode

base = Path(__file__).resolve().parent.parent / "results"


def merge(f, g, budget):
    # Pick the multiset of pairs of nonunit entries, padding other entries with ones.
    A = Counter(x for x in f if x != 1)
    B = Counter(x for x in g if x != 1)
    opts = sorted((x, y) for x in A for y in B if (x - 1) * (y - 1) <= budget)

    def visit(start, rows, remaining):
        units = len(f) - A.total() - B.total() - len(rows)
        if units >= 0:
            yield tuple(sorted([1] * units + list(A.elements()) + list(B.elements()) + rows))
        for i in range(start, len(opts)):
            a, b = opts[i]
            w = (a - 1) * (b - 1)
            if A[a] and B[b] and w <= remaining:
                A[a] -= 1
                B[b] -= 1
                yield from visit(i, rows + [a * b], remaining - w)
                A[a] += 1
                B[b] += 1

    yield from visit(0, [], budget)


def streams(r, k, t):
    d = decode(r["rs"][0][1][k])[::-1]
    fs = [decode(h[k]) for n, h in r["rs"][1:] if k in h]
    n = len(d)
    target = n
    tables = {(1,) * n}
    for f in fs:
        tables = {g for old in tables for g in merge(old, f, t + target - sum(old))}
        target += sum(f) - n
    return {
        tuple(x for x, num in zip(v, d) for _ in range(num))
        for v in tables
        if sum(x * num for x, num in zip(v, d)) <= t + target + sum(d) - n
    }


def oracle(r, t):
    A, B = [streams(r, k, t) for k in ("0", "1")]
    K = r["B"] + t
    return min([K + 1] + [dot(x, y) for x, y in product(A, B)])


def run(repeat=1):
    C = json.loads((base / "census.json").read_text())["cases"]
    data = list(csv.DictReader((base / "partition_results.csv").open()))
    assert len(data) == len(C)
    work = [(i, j, m) for i in range(len(C)) for j in range(repeat) for m in ["dp", "oracle"]]
    random.Random(62412).shuffle(work)
    rows = []
    for i, j, m in work:
        r = C[i]
        recorded = data[i]
        K = r["B"] + 6
        assert all(
            str(r[k]) == recorded[k] for k in ("query", "width", "axis", "bucket", "b", "B")
        )
        additive.clear()
        start = perf_counter_ns()
        if m == "dp":
            floor, A = additive.near(r["ds"], r["rs"], 6)
            ans = min(A, default=K + 1)
        else:
            ans = oracle(r, 6)
        ns = perf_counter_ns() - start
        assert ans == min(map(int, recorded["totals"].split()), default=K + 1), (
            i,
            ans,
            recorded,
        )
        rows.append([i, j, m, ns, ans])
    print("Decisions match on", len(C), "cases")
    if repeat == 5:
        with Path("bridge_times.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "repeat", "method", "ns", "capped_minimum"])
            w.writerows(rows)
        for m in ["dp", "oracle"]:
            times = [
                median([ns for i, j, method, ns, a in rows if id == i and m == method]) / 1e6
                for id in range(len(C))
            ]
            print(m, "ms median and max", median(times), max(times))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    run(5 if "--time" in sys.argv else 1)
