"""Exhaustive oracle on small random positive catalogs. No dynamic programming in the oracle."""

from collections import Counter
from itertools import product, permutations
from math import prod
from random import Random
import additive
from scale import oracle, instance


def brute(ds, rs):
    # Label the first incidence of each variable in degree order. Within
    # each relation, sort the first column by row permutation. Enumerate
    # all other permutations, including joint row placements.
    seen = set()
    tables = []
    for n, C in rs:
        choices = []
        for j, (x, H) in enumerate(C.items()):
            D = tuple(d for d, m in H for _ in range(m))
            degrees = [D] if x not in seen else set(permutations(D))
            seen.add(x)
            assignments = set()
            for d in degrees:
                seq = tuple(i for i, f in enumerate(d) for _ in range(f))
                if j:
                    assignments.update(permutations(seq))
                else:
                    assignments.add(seq)
            choices.append(assignments)
        tables.append([Counter(zip(*cols)) for cols in product(*choices)])
    labels = list(product(*(range(d) for d in ds.values())))
    # Count answers from table multiplicities, summing over variable assignments.
    vals = [
        [tuple(tab[tuple(x[i] for i in C)] for x in labels) for tab in opts]
        for (n, C), opts in zip(rs, tables)
    ]
    return {sum(prod(q) for q in zip(*tabs)) for tabs in product(*vals)}, prod(map(len, tables))


def cases():
    rng = Random(261225)
    shapes = [
        [(0,)] * 3,
        [(0,)] * 4,
        [(0, 1), (0,), (1,), (0,)],
        [(0, 1, 2), (0,), (1,), (2,)],
        [(0,), (0, 1), (1, 2), (2,), (1,)],
        [(0, 1), (0,), (0,), (1,), (1,)],
        [(0,), (0, 1), (1, 2), (2, 3), (3,)],
        [(0,), (0, 1), (1,), (1, 2), (2,), (2,)],
    ]
    for j in range(400):
        shape = shapes[j % len(shapes)].copy()
        rng.shuffle(shape)
        ds = {i: rng.choice([2, 2, 3]) for i in range(max(map(max, shape)) + 1)}
        rs = []
        for cols in shape:
            n = rng.randint(max(ds[i] for i in cols), 4 if len(cols) > 1 else 6)
            C = {}
            for i in cols:
                a = [1] * ds[i]
                for _ in range(n - len(a)):
                    a[rng.randrange(len(a))] += 1
                C[i] = tuple(sorted(Counter(a).items()))
            rs.append((n, C))
        yield ds, rs


def main():
    count = Counter()
    for j, (ds, rs) in enumerate(cases()):
        true, ways = brute(ds, rs)
        count.update(catalogs=1, enumerated=ways)
        B = sum(n for n, c in rs) - sum(
            (sum(x in c for n, c in rs) - 1) * m for x, m in ds.items()
        )
        assert min(true) >= B
        t = 6
        expected = tuple(sorted(v for v in true if v <= B + t))
        count["nonempty"] += bool(expected)
        count["gaps"] += int(bool(expected) and expected[-1] - expected[0] + 1 != len(expected))
        for root in [("r", i) for i in range(len(rs))] + [("x", i) for i in ds]:
            result = additive.near(ds, rs, t, root)
            assert result == (B, expected), (j, ds, rs, root, result, expected)
            count["roots"] += 1
    print(count)
    for N in [100, 10**6, 10**60]:
        for t in range(8):
            B, V = additive.near(*instance(N), t)
            assert B == N + 8 and list(V) == [v for v in oracle(N) if v <= B + t]
    # Unbounded difference between the support floor and additive floor.
    for H in [5, 100, 10**60]:
        seq = ((1, 1), (2, 1), (H, 1))
        for t in [0, 1, 2]:
            B, V = additive.near({0: 3}, [(H + 3, {0: seq})] * 2, t)
            assert B == 2 * H + 3 and V == tuple(sorted({H + 2 * 2 + H} if t else set()))
    # Even the number of keys and rows can be huge with no expansion.
    n = 10**60
    d = ((1, n - 1), (2, 1))
    assert additive.near({0: n}, [(n + 1, {0: d})] * 3, 4) == (n + 3, (n + 3, n + 4, n + 7))
    print("Checked controlled instances and large run counts.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main()
