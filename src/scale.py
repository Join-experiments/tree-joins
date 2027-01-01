"""Measure the support algorithm as slack and label count vary."""

from pathlib import Path
from time import perf_counter_ns
from itertools import permutations
import csv
import platform
import sys
import random
import cube
from statistics import median


def instance(n):
    a = ((1, 2), (2, 2))
    return {0: 4, 1: 2}, [
        (n + 3, {0: ((1, 3), (n, 1)), 1: ((1, 1), (n + 2, 1))}),
        (6, {0: a}),
        (6, {0: a}),
        (3, {1: ((1, 1), (2, 1))}),
    ]


def oracle(n):
    # Choose the heavily repeated label first. A high Y can occur once or n+2 times.
    xs = set(permutations([1, 1, 2, 2]))
    out = set()
    for a in xs:
        for b in xs:
            v = [x * y for x, y in zip(a, b)]
            total = n * v[0] + sum(v[1:])
            for t in v:
                out.update([total + t, 2 * total - t])
    return sorted(out)


def main(out):
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    cases = [
        (n, s, k) for s in (4, 6, 8, 10, 12) for n in (100, 10**6, 10**60) for k in range(5)
    ]
    random.Random(2671).shuffle(cases)
    rows = []
    D = {}
    for n, s, k in cases:
        ds, rs = instance(n)
        for func in vars(cube).values():
            if hasattr(func, "cache_clear"):
                func.cache_clear()
        start = perf_counter_ns()
        b, vals = cube.near(ds, rs, s)
        elapsed = perf_counter_ns() - start
        assert b == n + 3 and min(oracle(n)) == b + 6
        assert list(vals) == [v for v in oracle(n) if v <= b + s]
        rows.append([n, s, k, elapsed, len(cube.shapes(s)), " ".join(str(v - b) for v in vals)])
        D.setdefault((n, s), []).append(elapsed / 1e6)
    with (out / "scale.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "s", "repeat", "nanoseconds", "shape_pairs", "excesses"])
        w.writerows(rows)
    print(platform.platform(), platform.processor(), sys.version)
    for k in sorted(D):
        print(k, round(median(D[k]), 2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
