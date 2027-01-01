"""Test the prefix characterization without a solver. Python 3.11, standard library."""

from collections import Counter
from itertools import accumulate, combinations_with_replacement, permutations, product
from math import prod
from functools import lru_cache


def prefixes(x):
    return tuple(accumulate(x))


def summary(streams):
    minima = tuple(map(min, zip(*(prefixes(x) for x in streams))))
    return tuple(sorted(b - a for a, b in zip((0,) + minima, minima)))


def hits(x, p, w):
    # w is the opposite stream in descending order.
    return all(
        a == b or hi == lo for a, b, hi, lo in zip(prefixes(x), prefixes(p), w, w[1:] + (0,))
    )


@lru_cache(maxsize=256)
def orderings(x):
    return set(permutations(x))


def exact_pair(X, Y, full):
    p, q = summary(X), summary(Y)
    pred = any(hits(y, q, p[::-1]) and any(hits(x, p, y[::-1]) for x in X) for y in Y)
    bound = sum(a * b for a, b in zip(p, q[::-1]))
    if full:
        opt = min(sum(a * b for a, b in zip(x, v)) for x in X for y in Y for v in orderings(y))
    else:
        opt = min(sum(a * b for a, b in zip(x, y[::-1])) for x, y in product(X, Y))
    assert bound <= opt and pred == (bound == opt)
    return bound, opt


def side(d, lists):
    # d fixes the repetition of each label. Enumerate all assignments of leaves.
    rows = set()
    for assignment in product(*(orderings(col) for col in lists)):
        rows.add(tuple(sorted(prod(t) for t, k in zip(zip(*assignment), d) for _ in range(k))))
    return rows


def check_structure(d, lists):
    assert all(v > 0 for col in lists for v in col)
    X = side(d, lists)
    p = summary(X)
    aligned = tuple(
        prod(t) for t, k in zip(zip(*lists), sorted(d, reverse=True)) for _ in range(k)
    )
    cheapest = sum(aligned) == min(map(sum, X))
    # An unattainable vector fails for strictly decreasing positive weights.
    w = tuple(range(sum(d), 0, -1))
    val = lambda x: sum(a * b for a, b in zip(x, w))
    assert cheapest == (p in X) == (val(p) == min(map(val, X)))
    if len(set(d)) == 1:
        assert cheapest == (sum(len(set(col)) > 1 for col in lists) <= 1)
    return cheapest


def test():
    if not __debug__:
        raise SystemExit("Run without -O")
    counts = Counter()
    for m in (2, 3, 4):
        values = list(combinations_with_replacement((1, 2, 3), m))
        for d in combinations_with_replacement((1, 2, 3), m):
            for k in range(1, 4 if m < 4 else 3):
                for lists in combinations_with_replacement(values, k):
                    counts["sides"] += 1
                    counts["universal"] += check_structure(d, lists)
    # Arbitrary sets of one or two sorted vectors, including zeros and ties.
    for n in range(1, 5):
        vectors = list(combinations_with_replacement(range(3), n))
        sides = list(combinations_with_replacement(vectors, 2))
        for X, Y in product(sides, repeat=2):
            b, L = exact_pair(X, Y, True)
            counts["pairs"] += 1
            counts["equal"] += b == L
    # The raw differences 1,5,3 are not sorted in this example.
    X = ((1, 5, 5), (3, 3, 3))
    assert summary(X) == (1, 3, 5)
    assert exact_pair(X, ((1, 2, 3),), True) == (14, 18)

    assert counts == Counter(
        sides=5373,
        universal=2621,
        pairs=17902,
        equal=17464,
    )
    print(dict(counts))


if __name__ == "__main__":
    test()
