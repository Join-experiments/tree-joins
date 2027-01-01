"""Small matching instances. Recover coefficients from evaluations by rational interpolation."""

from fractions import Fraction as F
from itertools import product, combinations, permutations
from math import prod
from random import Random
from pathlib import Path
from collections import Counter
import json


def pf(M):
    A = [[F(x) for x in row] for row in M]
    ans = F(1)
    for i in range(0, len(A), 2):
        j = next((j for j in range(i + 1, len(A)) if A[i][j]), None)
        if j is None:
            return F(0)
        if i + 1 != j:
            A[i + 1], A[j] = A[j], A[i + 1]
            for row in A:
                row[i + 1], row[j] = row[j], row[i + 1]
            ans = -ans
        p = A[i][i + 1]
        ans *= p
        for a, b in combinations(range(i + 2, len(A)), 2):
            A[a][b] -= (A[i][a] * A[i + 1][b] - A[i][b] * A[i + 1][a]) / p
            A[b][a] = -A[a][b]
    return ans


def weights(n, k):
    # Lagrange coefficients at 0,1,...,n for extracting degree k.
    for i in range(n + 1):
        a = [F(1)]
        for j in range(n + 1):
            if i == j:
                continue
            a = [(x - j * y) / (i - j) for x, y in zip([F(0)] + a, a + [F(0)])]
        yield a[k]


def test(C, t, rng, S, big=False):
    r = len(C[0])
    p = len(C)
    w = lambda x: prod(x) - 1 - sum(v - 1 for v in x)
    large = [(i, x) for i, h in enumerate(C) for x in h if x > 2]
    small = [sorted(set(x for x in h if x <= 2)) for h in C]
    types = [(i, v) for i, h in enumerate(small) for v in h]
    supply = [C[i].count(x) for i, x in types]
    assert len(large) <= 2 * r
    vertices = large + [None] * (2 * r - len(large))
    opts = []
    for a, b in combinations(range(2 * r), 2):
        L = [v for v in (vertices[a], vertices[b]) if v]
        known = dict(L)
        if len(L) != len(known):
            continue
        for row in product(*[([known[i]] if i in known else small[i]) for i in range(p)]):
            if w(row) > t:
                continue
            opts.append(
                (
                    a,
                    b,
                    rng.randint(1, 2 ** (32 if big else (4 * r - 1).bit_length())),
                    w(row),
                    [l for l, (i, x) in enumerate(types) if row[i] == x],
                )
            )
    W = [list(weights(r, k)) for k in supply]
    cost = [[x for x in weights(r * t, k)] for k in range(t + 1)]
    coeff = [0] * (t + 1)
    for ys in product(range(r + 1), repeat=len(W)):
        weight = prod(row[v] for row, v in zip(W, ys))
        if not weight:
            continue
        for z in range(r * t + 1):
            M = [[0] * (2 * r) for i in vertices]
            for a, b, h, k, pos in opts:
                M[a][b] += h * z**k * prod(ys[i] for i in pos)
                M[b][a] = -M[a][b]
            y = pf(M) * weight
            for k, row in enumerate(cost):
                coeff[k] += row[z] * y
            S["evaluations"] += 1
    exact = {
        sum(w(row) for row in zip(*P))
        for P in product([C[0]], *[set(permutations(v)) for v in C[1:]])
    }
    assert all(int(x) == x and (not x or i in exact) for i, x in enumerate(coeff))
    S["cancelled_coefficients"] += sum(i in exact and not x for i, x in enumerate(coeff))
    S["false_negative_decisions"] += int(min(exact) <= t and not any(coeff))
    S["feasible_decisions"] += int(min(exact) <= t)
    if big:
        assert all(bool(x) == (i in exact) for i, x in enumerate(coeff))
    S.update(graphs=1, coefficients=t + 1, nonzero=sum(bool(x) for x in coeff))


def main():
    rng = Random(314159)
    S = Counter()
    pairs = []
    # t<8 ensures any row with three large entries exceeds budget.
    for _ in range(32):
        C = [[rng.choice([1, 1, 2, 3]) for j in range(2)] for i in range(3)]
        if sum(x > 2 for h in C for x in h) > 4:
            continue
        t = rng.randint(1, 5)
        pairs.append((C, t))
        test(C, t, rng, S)
    for C in [
        [[3, 3, 3], [1, 1, 1], [1, 1, 2]],
        [[1, 3, 3], [1, 2, 2], [3, 3, 3]],
        [[1, 1, 1], [2, 2, 2], [1, 1, 1]],
    ]:
        pairs.append((C, 4))
        test(C, 4, rng, S)
    big = Counter()
    rng = Random(271828)
    for C, t in pairs:
        test(C, t, rng, big, True)
    S = {"small_range": dict(S), "wide_range": dict(big)}
    print(S)
    assert (
        S
        == json.loads(
            (Path(__file__).resolve().parent.parent / "results" / "checks.json").read_text()
        )["interpolate_check"]
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    main()
