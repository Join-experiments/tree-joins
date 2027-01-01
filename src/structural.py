"""Finite checks for prefix exactness and the bridge cover construction."""

from itertools import (
    combinations_with_replacement as cwr,
    permutations,
    product,
    accumulate,
    combinations,
)
from math import prod
from collections import Counter
from pathlib import Path
import json


def check():
    S = Counter()
    for n, k, h in [(2, 3, 3), (3, 2, 3), (4, 2, 2)]:
        L = list(cwr(range(1, h + 1), n))
        perm = {v: sorted(set(permutations(v))) for v in L}
        for F in cwr(L, k):
            loads = {
                tuple(sorted(map(prod, zip(*A))))
                for A in product([F[0]], *(perm[x] for x in F[1:]))
            }
            for d in cwr(range(1, h + 1), n):

                def prefix(loads, weights):
                    return tuple(
                        accumulate(sorted(v for v, w in zip(loads, weights) for _ in range(w)))
                    )

                candidates = {prefix(x, w) for x in loads for w in perm[d]}
                bound = tuple(map(min, zip(*candidates)))
                aligned = prefix(tuple(map(prod, zip(*F))), d[::-1])
                assert (bound in candidates) == (aligned[-1] == bound[-1])
                if len(set(d)) == 1:
                    assert (bound in candidates) == (sum(len(set(f)) > 1 for f in F) <= 1)
                S.update(prefix_catalogs=1, unattainable=int(bound not in candidates))
    for n in (2, 4, 6, 8):
        a = [3 * n + i for i in range(1, n + 1)]
        b = [10 * n - i for i in range(1, n + 1)]
        target = 2 * sum(x * y for x, y in zip(a, b))
        A = list(combinations(range(n), n // 2))
        for X, Y in product(A, A):
            xx = sorted(x * (1 + (i in X)) for i, x in enumerate(a))
            yy = sorted((y * (1 + (i in Y)) for i, y in enumerate(b)), reverse=True)
            score = sum(x * y for x, y in zip(xx, yy))
            assert score >= target and (score == target) == set(X).isdisjoint(Y)
            S["bridge_pairs"] += 1
    return dict(S)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    a = check()
    print(a)
    assert (
        a
        == json.loads(
            (Path(__file__).resolve().parent.parent / "results" / "checks.json").read_text()
        )["structural"]
    )
