"""Tiny exact polynomial Pfaffian expansion. This checks the matching reduction,
not the speed of the interpolation algorithm. No determinant or join DP oracle."""

from collections import Counter, defaultdict
from itertools import product, permutations, combinations
from functools import lru_cache
from math import prod, isqrt
from pathlib import Path
import random
import json

prime = 1000000007


def solve(V, s, rng, stats):
    p = len(V)
    n = len(V[0])
    c = max(0, n - sum(x.count(0) for x in V))
    if not c:
        return 0, True
    X = sorted([tuple(sorted(v for v in x if v)[:c]) for x in V], key=sum, reverse=True)
    b = c + sum(sum(v) - c for v in X)
    count = [c - x.count(1) for x in X]
    m = min(s, c)
    if not m:
        return b, sum(count) <= c
    t = 1 + isqrt(isqrt(s))

    def cost(w):
        return prod(w) - 1 - sum(x - 1 for x in w)

    @lru_cache(None)
    def visit(C, rem):
        q = len(C[0])
        if not q:
            return True
        # Enumerate one row with at least three large entries, or stop.
        if rem >= t**3:
            for w in product(*map(set, C)):
                if sum(x > t for x in w) < 3 or cost(w) > rem:
                    continue
                stats["exceptional_branches"] += 1
                nxt = []
                for a, x in zip(C, w):
                    u = list(a)
                    u.remove(x)
                    nxt.append(tuple(u))
                if visit(tuple(nxt), rem - cost(w)):
                    return True
        large = [(i, x) for i, a in enumerate(C) for x in a if x > t]
        if len(large) > 2 * q:
            return False
        vertices = large + [None] * (2 * q - len(large))
        stats["graphs"] += 1
        small = [sorted(set(x for x in a if x <= t)) for a in C]
        keys = [(i, v) for i, R in enumerate(small) for v in R]
        target = tuple(C[i].count(v) for i, v in keys)
        # Base 16 digits track multiplicities up to four. The high bit
        # of each digit detects borrow when testing componentwise order.
        assert q <= 4
        mask = sum(8 << (4 * i) for i in range(len(keys)))

        def pack(row):
            return sum(x << (4 * i) for i, x in enumerate(row))

        target = pack(target)
        E = defaultdict(list)
        for i, j in combinations(range(2 * q), 2):
            L = [v for v in [vertices[i], vertices[j]] if v]
            fixed = dict(L)
            if len(fixed) != len(L):
                continue
            for w in product(*[([fixed[k]] if k in fixed else small[k]) for k in range(p)]):
                if cost(w) > rem:
                    continue
                vec = tuple(int(w[k] == v) for k, v in keys)
                E[i, j].append((pack(vec), cost(w), rng.randrange(1, prime)))
                stats["options"] += 1

        @lru_cache(None)
        def pf(U):
            if not U:
                return {(0, 0): 1}
            a = U[0]
            R = defaultdict(int)
            for j in range(1, len(U)):
                for vec, c, h in E[a, U[j]]:
                    for (seq, d), coef in pf(U[1:j] + U[j + 1 :]).items():
                        if c + d > rem:
                            continue
                        z = vec + seq
                        if ((mask + target - z) & mask) != mask:
                            continue
                        R[z, c + d] = (R[z, c + d] + (1 if j % 2 else -1) * h * coef) % prime
            return R

        return any(z == target and u for (z, d), u in pf(tuple(range(2 * q))).items())

    for h in product(*(range(min(m, nz) + 1) for nz in count)):
        if sum(count) - sum(h) > c - m:
            continue
        Y = tuple((1,) * (m - k) + x[c - nz : c - nz + k] for x, k, nz in zip(X, h, count))
        if visit(Y, s):
            return b, True
    return b, False


def exact(V):
    # All alignments including zeros, eliminate the last permutation by sorting.
    return min(
        sum(
            x * y
            for x, y in zip(
                sorted(prod(row) for row in zip(V[0], *a)), sorted(V[-1], reverse=True)
            )
        )
        for a in product(*(set(permutations(c)) for c in V[1:-1]))
    )


def run(dest):
    rng = random.Random(23490)
    stats = Counter()
    for i in range(420):
        p = rng.randint(3, 5)
        n = rng.randint(2, 4)
        V = [
            [rng.randint(0 if i % 3 == 0 else 1, rng.choice([2, 3, 6])) for j in range(n)]
            for _ in range(p)
        ]
        opt = exact(V)
        b, _ = solve(V, 0, rng, stats)
        assert b <= opt
        for s in sorted({max(0, opt - b - 1), opt - b, rng.randrange(10)}):
            fl, v = solve(V, s, rng, stats)
            assert fl == b and v == (opt <= b + s), (V, opt, b, v, s)
            stats["yes" if v else "no"] += 1
        stats["instances"] += 1
    print(stats)
    assert dict(stats) == json.loads((dest / "checks.json").read_text())["pf_small"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    run(Path(__file__).resolve().parent.parent / "results")
