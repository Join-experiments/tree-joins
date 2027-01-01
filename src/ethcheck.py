"""Exact arithmetic audit of the schedule-to-three-lists reduction."""

from itertools import combinations_with_replacement, product, permutations
from math import isqrt
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import json


def capacities(T, J, r):
    for h in product([r] + list(range(r + 1, J + 1)), repeat=T - 1):
        if sum(t for t in h if t > r) <= J:
            yield h


def lists(T, jobs, h):
    m = sum(jobs) // T
    internal = tuple(i + 1 for i, n in enumerate(h) for _ in range(n))
    L = (0,) * m + internal
    R = (T,) * m + internal
    if len(L) < len(jobs):
        return None
    return (jobs + (0,) * (len(L) - len(jobs)), L, R)


def schedule(T, jobs):
    m = sum(jobs) // T

    def score(s):
        a = [0] * m
        for p, i in zip(jobs, s):
            a[i] += p
        return sum(abs(x - T) for x in a)

    return min(map(score, product(range(m), repeat=len(jobs))))


def encode(V, T, n, alpha, g):
    N = len(V[0])
    R = 64 * g * T
    u = F(R + 1, R)
    A = 256
    assert F(3, A * A) < alpha / 256
    H = A * R * (2 + isqrt((N - 1) // n))
    z = [V[0], V[1], tuple(T - b for b in V[2])]
    f = {v: int(H * u**v) for w in z for v in w}
    assert max(f.values()) * g <= min(f.values()) * (g + 1)
    D = N + sum(F(f[v], H) / u**v - 1 for w in z for v in w)
    C = H**3 * u**T
    cut = int(C * (D + alpha * n / (32 * R**2)))
    return R, C, D, cut, f


def run(out):
    cnt = Counter()
    alpha = F(1, 32)
    for T in range(2, 5):
        for J in range(2, 6):
            for jobs in combinations_with_replacement(range(1, T + 2), J):
                if sum(jobs) != 2 * T:
                    continue
                L1 = schedule(T, jobs)
                best = 10**99
                smallest = 10**99
                cnt["schedules_instances"] += 1
                cnt["perfect"] += int(L1 == 0)
                for h in capacities(T, J, 1):
                    V = lists(T, jobs, h)
                    if not V or len(V[0]) > 6:
                        continue
                    cnt["triples_of_lists"] += 1
                    n = J
                    N = len(V[0])
                    R, C, D, cut, f = encode(V, T, n, alpha, 3)
                    U = sorted(set(permutations(V[0])))
                    E = sorted(set(permutations(V[2])))
                    lo = 10**99
                    score = 10**99
                    for p in U:
                        for b in E:
                            d = [x + y - w for x, y, w in zip(p, V[1], b)]
                            assert sum(d) == 0
                            sq = sum(x * x for x in d)
                            assert L1 <= sum(map(abs, d)) <= sq
                            val = sum(f[x] * f[y] * f[T - w] for x, y, w in zip(p, V[1], b))
                            y = (val / C - D) * R**2
                            assert F(sq, 16) <= y <= 2 * sq + F(3 * N, 256**2)
                            assert (val <= cut) == (sq == 0)
                            cnt["alignments"] += 1
                            cnt["backward"] += any(i > j for i, j in zip(V[1], b))
                            best = min(best, sq)
                            lo = min(lo, val)
                            score = min(score, sq)
                    assert (lo <= cut) == (score == 0)
                    smallest = min(smallest, lo - cut)
                assert (best == 0) == (L1 == 0) == (smallest <= 0)
    # Perfect schedules with all machines cutting at one hot coordinate.
    for m in range(2, 25):
        assert m > 1
        x = lists(2, (1,) * (2 * m), (1,))
        y = lists(2, (1,) * (2 * m), (m,))
        assert (
            x is None
            and y is not None
            and all(p + a == b for p, a, b in zip(y[0], y[1], reversed(y[2])))
        )
        cnt["hot_examples"] += 1
    print(cnt)
    assert dict(cnt) == json.loads((out / "checks.json").read_text())["ethcheck"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    run(Path(__file__).resolve().parent.parent / "results")
